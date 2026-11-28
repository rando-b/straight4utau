use crate::block::{Block, Context, Inlet, Io, Outlet, PortSpec};
use crate::{Error, Frame, SampleTime, StreamType};

/// Handle to a block, input or output inside a [`Graph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NodeId(usize);

enum Kind {
    Input,
    Output(Vec<Frame>),
    Block(Box<dyn Block>),
}

struct Node {
    name: String,
    kind: Kind,
    inputs: Vec<PortSpec>,
    outputs: Vec<PortSpec>,
    /// Frames waiting on each input port.
    inlets: Vec<Inlet>,
    /// Whether each input port has a source.
    connected: Vec<bool>,
    /// For each output port, the (node, input port) pairs it feeds.
    edges: Vec<Vec<(usize, usize)>>,
}

impl Node {
    fn new(name: String, kind: Kind, inputs: Vec<PortSpec>, outputs: Vec<PortSpec>) -> Self {
        Node {
            inlets: inputs.iter().map(|_| Inlet::new()).collect(),
            connected: vec![false; inputs.len()],
            edges: vec![Vec::new(); outputs.len()],
            name,
            kind,
            inputs,
            outputs,
        }
    }

    fn deliver(&mut self, port: usize, frame: Frame) {
        debug_assert_eq!(
            frame.payload.stream_type(),
            self.inputs[port].ty,
            "frame of the wrong type reached `{}`.{}",
            self.name,
            self.inputs[port].name
        );
        match &mut self.kind {
            Kind::Output(collected) => collected.push(frame),
            _ => {
                let inlet = &mut self.inlets[port];
                inlet.watermark = inlet.watermark.max(frame.horizon());
                inlet.frames.push_back(frame);
            }
        }
    }
}

/// Send one frame from an output port to everything connected to it.
fn route(nodes: &mut [Node], from: usize, port: usize, frame: Frame) {
    let count = nodes[from].edges[port].len();
    let mut frame = Some(frame);
    for k in 0..count {
        let (node, input) = nodes[from].edges[port][k];
        let copy = if k + 1 == count {
            frame.take()
        } else {
            frame.clone()
        };
        if let Some(copy) = copy {
            nodes[node].deliver(input, copy);
        }
    }
}

/// Tell everything connected to an output port that it is complete up to
/// `time`.
fn advance(nodes: &mut [Node], from: usize, port: usize, time: SampleTime) {
    for k in 0..nodes[from].edges[port].len() {
        let (node, input) = nodes[from].edges[port][k];
        let inlet = &mut nodes[node].inlets[input];
        inlet.watermark = inlet.watermark.max(time);
    }
}

/// A directed acyclic graph of blocks.
///
/// Feed frames in with [`push`](Graph::push), advance with
/// [`run`](Graph::run), read results with [`take`](Graph::take). Call
/// [`finish`](Graph::finish) once at the end of the stream.
pub struct Graph {
    ctx: Context,
    nodes: Vec<Node>,
    /// Node indices, sources first.
    order: Vec<usize>,
    scratch: Vec<Outlet>,
}

impl Graph {
    pub fn new(sample_rate: f64) -> Self {
        Graph {
            ctx: Context { sample_rate },
            nodes: Vec::new(),
            order: Vec::new(),
            scratch: Vec::new(),
        }
    }

    pub fn sample_rate(&self) -> f64 {
        self.ctx.sample_rate
    }

    /// Add a point where frames enter the graph. Its single port is `out`.
    pub fn input(&mut self, name: &str, ty: StreamType) -> NodeId {
        let ports = vec![PortSpec::new("out", ty)];
        self.insert(Node::new(name.into(), Kind::Input, Vec::new(), ports))
    }

    /// Add a point where frames leave the graph. Its single port is `in`.
    pub fn output(&mut self, name: &str, ty: StreamType) -> NodeId {
        let ports = vec![PortSpec::new("in", ty)];
        self.insert(Node::new(
            name.into(),
            Kind::Output(Vec::new()),
            ports,
            Vec::new(),
        ))
    }

    pub fn add(&mut self, mut block: impl Block + 'static) -> NodeId {
        block.prepare(&self.ctx);
        let spec = block.spec();
        let kind = Kind::Block(Box::new(block));
        self.insert(Node::new(spec.name.into(), kind, spec.inputs, spec.outputs))
    }

    fn insert(&mut self, node: Node) -> NodeId {
        self.nodes.push(node);
        self.sort();
        NodeId(self.nodes.len() - 1)
    }

    /// Connect an output port to an input port, by port name.
    pub fn connect(
        &mut self,
        from: NodeId,
        out_port: &str,
        to: NodeId,
        in_port: &str,
    ) -> Result<(), Error> {
        let source = &self.nodes[from.0];
        let target = &self.nodes[to.0];
        let unknown = |node: &Node, port: &str| Error::UnknownPort {
            node: node.name.clone(),
            port: port.into(),
        };
        let out = source
            .outputs
            .iter()
            .position(|p| p.name == out_port)
            .ok_or_else(|| unknown(source, out_port))?;
        let input = target
            .inputs
            .iter()
            .position(|p| p.name == in_port)
            .ok_or_else(|| unknown(target, in_port))?;

        let (from_ty, to_ty) = (source.outputs[out].ty, target.inputs[input].ty);
        if from_ty != to_ty {
            return Err(Error::TypeMismatch {
                from: source.name.clone(),
                from_ty,
                to: target.name.clone(),
                to_ty,
            });
        }
        if target.connected[input] {
            return Err(Error::AlreadyConnected {
                node: target.name.clone(),
                port: in_port.into(),
            });
        }
        if self.reaches(to.0, from.0) {
            return Err(Error::Cycle {
                from: source.name.clone(),
                to: target.name.clone(),
            });
        }

        self.nodes[from.0].edges[out].push((to.0, input));
        self.nodes[to.0].connected[input] = true;
        self.sort();
        Ok(())
    }

    /// Connect nodes in a row: the first output of each to the first input of
    /// the next.
    pub fn chain(&mut self, nodes: &[NodeId]) -> Result<(), Error> {
        for pair in nodes.windows(2) {
            let (from, to) = (pair[0], pair[1]);
            let out = self.nodes[from.0].outputs.first().map(|p| p.name);
            let input = self.nodes[to.0].inputs.first().map(|p| p.name);
            let (Some(out), Some(input)) = (out, input) else {
                let (node, port) = if out.is_none() {
                    (from, "output")
                } else {
                    (to, "input")
                };
                return Err(Error::UnknownPort {
                    node: self.nodes[node.0].name.clone(),
                    port: port.into(),
                });
            };
            self.connect(from, out, to, input)?;
        }
        Ok(())
    }

    /// Hand a frame to a graph input. Nothing is processed until
    /// [`run`](Graph::run).
    pub fn push(&mut self, input: NodeId, frame: Frame) -> Result<(), Error> {
        let node = &self.nodes[input.0];
        if !matches!(node.kind, Kind::Input) {
            return Err(Error::NotAnInput(node.name.clone()));
        }
        let (expected, got) = (node.outputs[0].ty, frame.payload.stream_type());
        if expected != got {
            return Err(Error::WrongFrameType {
                node: node.name.clone(),
                expected,
                got,
            });
        }
        route(&mut self.nodes, input.0, 0, frame);
        Ok(())
    }

    /// Promise that a graph input has received every frame timed before
    /// `time`. Pushing a frame already implies this up to the frame itself;
    /// sparse inputs such as marks need it to say "nothing more until here".
    pub fn advance(&mut self, input: NodeId, time: SampleTime) -> Result<(), Error> {
        let node = &self.nodes[input.0];
        if !matches!(node.kind, Kind::Input) {
            return Err(Error::NotAnInput(node.name.clone()));
        }
        advance(&mut self.nodes, input.0, 0, time);
        Ok(())
    }

    /// Process everything that has been pushed so far.
    pub fn run(&mut self) {
        self.pass(false);
    }

    /// End of stream: process what is left and make every block emit what it
    /// was holding back.
    pub fn finish(&mut self) {
        self.pass(true);
    }

    /// Take the frames collected at a graph output since the last call.
    pub fn take(&mut self, output: NodeId) -> Result<Vec<Frame>, Error> {
        let node = &mut self.nodes[output.0];
        match &mut node.kind {
            Kind::Output(collected) => Ok(std::mem::take(collected)),
            _ => Err(Error::NotAnOutput(node.name.clone())),
        }
    }

    /// Worst-case delay in samples from any input to any output.
    pub fn latency(&self) -> usize {
        let mut delay = vec![0usize; self.nodes.len()];
        let mut worst = 0;
        for &i in &self.order {
            let node = &self.nodes[i];
            let own = match &node.kind {
                Kind::Block(block) => block.latency(),
                _ => 0,
            };
            let after = delay[i] + own;
            if matches!(node.kind, Kind::Output(_)) {
                worst = worst.max(after);
            }
            for &(next, _) in node.edges.iter().flatten() {
                delay[next] = delay[next].max(after);
            }
        }
        worst
    }

    /// True if every block can run on a live stream.
    pub fn realtime(&self) -> bool {
        self.nodes.iter().all(|node| match &node.kind {
            Kind::Block(block) => block.realtime(),
            _ => true,
        })
    }

    /// One sweep over the blocks, sources first. Each block drains its inputs,
    /// so a single sweep moves every pushed frame as far as it can go.
    fn pass(&mut self, flush: bool) {
        for k in 0..self.order.len() {
            let i = self.order[k];
            let node = &mut self.nodes[i];
            let Kind::Block(block) = &mut node.kind else {
                continue;
            };
            let outputs = node.outputs.len();
            if self.scratch.len() < outputs {
                self.scratch.resize_with(outputs, Outlet::default);
            }
            if flush {
                // Everything upstream has already been flushed in this sweep.
                for inlet in &mut node.inlets {
                    inlet.watermark = SampleTime::MAX;
                }
            }
            let mut io = Io::new(&mut node.inlets, &mut self.scratch[..outputs]);
            block.process(&mut io);
            if flush {
                block.flush(&mut io);
            }
            for port in 0..outputs {
                let mut frames = std::mem::take(&mut self.scratch[port].frames);
                for frame in frames.drain(..) {
                    route(&mut self.nodes, i, port, frame);
                }
                self.scratch[port].frames = frames;
                if let Some(time) = self.scratch[port].watermark.take() {
                    advance(&mut self.nodes, i, port, time);
                }
            }
        }
    }

    /// Can `target` be reached from `start` by following connections?
    fn reaches(&self, start: usize, target: usize) -> bool {
        let mut seen = vec![false; self.nodes.len()];
        let mut stack = vec![start];
        while let Some(i) = stack.pop() {
            if i == target {
                return true;
            }
            if std::mem::replace(&mut seen[i], true) {
                continue;
            }
            stack.extend(self.nodes[i].edges.iter().flatten().map(|&(next, _)| next));
        }
        false
    }

    /// Recompute the processing order. `connect` refuses loops, so every node
    /// ends up in it.
    fn sort(&mut self) {
        let mut pending = vec![0usize; self.nodes.len()];
        for node in &self.nodes {
            for &(next, _) in node.edges.iter().flatten() {
                pending[next] += 1;
            }
        }
        let mut ready: Vec<usize> = (0..self.nodes.len()).filter(|&i| pending[i] == 0).collect();
        self.order.clear();
        while let Some(i) = ready.pop() {
            self.order.push(i);
            for &(next, _) in self.nodes[i].edges.iter().flatten() {
                pending[next] -= 1;
                if pending[next] == 0 {
                    ready.push(next);
                }
            }
        }
        debug_assert_eq!(self.order.len(), self.nodes.len());
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::{BlockSpec, Payload};

    /// Passes audio through and claims a fixed latency.
    struct Delay(usize);

    impl Block for Delay {
        fn spec(&self) -> BlockSpec {
            BlockSpec {
                name: "delay",
                inputs: vec![PortSpec::new("in", StreamType::Audio)],
                outputs: vec![PortSpec::new("out", StreamType::Audio)],
            }
        }

        fn process(&mut self, io: &mut Io<'_>) {
            while let Some(frame) = io.pop(0) {
                io.push(0, frame);
            }
        }

        fn latency(&self) -> usize {
            self.0
        }
    }

    #[test]
    fn frames_flow_through_a_chain_and_fan_out() {
        let mut g = Graph::new(48_000.0);
        let input = g.input("in", StreamType::Audio);
        let a = g.add(Delay(0));
        let b = g.add(Delay(0));
        let out_a = g.output("a", StreamType::Audio);
        let out_b = g.output("b", StreamType::Audio);
        g.chain(&[input, a, out_a]).unwrap();
        g.chain(&[input, b, out_b]).unwrap();

        g.push(input, Frame::audio(7, vec![1.0, 2.0])).unwrap();
        g.run();

        for out in [out_a, out_b] {
            let frames = g.take(out).unwrap();
            assert_eq!(frames.len(), 1);
            assert_eq!(frames[0].time, 7);
            assert!(matches!(&frames[0].payload, Payload::Audio(s) if s == &[1.0, 2.0]));
        }
    }

    /// Passes scalars through and records the input watermark on every call.
    struct Probe(Arc<Mutex<Vec<SampleTime>>>);

    impl Block for Probe {
        fn spec(&self) -> BlockSpec {
            BlockSpec {
                name: "probe",
                inputs: vec![PortSpec::new("in", StreamType::Scalar)],
                outputs: vec![PortSpec::new("out", StreamType::Scalar)],
            }
        }

        fn process(&mut self, io: &mut Io<'_>) {
            self.0.lock().unwrap().push(io.watermark(0));
            while let Some(frame) = io.pop(0) {
                let time = frame.time;
                io.push(0, frame);
                io.advance(0, time + 100);
            }
        }
    }

    #[test]
    fn watermarks_follow_frames_promises_and_the_end_of_stream() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let downstream = Arc::new(Mutex::new(Vec::new()));
        let mut g = Graph::new(48_000.0);
        let input = g.input("f0", StreamType::Scalar);
        let first = g.add(Probe(seen.clone()));
        let second = g.add(Probe(downstream.clone()));
        g.chain(&[input, first, second]).unwrap();

        g.run();
        g.push(input, Frame::scalar(40, 220.0)).unwrap();
        g.run();
        g.advance(input, 75).unwrap();
        g.run();
        g.finish();

        assert_eq!(
            *seen.lock().unwrap(),
            [SampleTime::MIN, 40, 75, SampleTime::MAX]
        );
        // The first probe promised 100 past the frame it forwarded.
        assert_eq!(
            *downstream.lock().unwrap(),
            [SampleTime::MIN, 140, 140, SampleTime::MAX]
        );
    }

    #[test]
    fn mismatched_stream_types_are_rejected() {
        let mut g = Graph::new(48_000.0);
        let input = g.input("f0", StreamType::Scalar);
        let block = g.add(Delay(0));
        let err = g.connect(input, "out", block, "in").unwrap_err();
        assert!(matches!(err, Error::TypeMismatch { .. }), "{err}");
    }

    #[test]
    fn loops_and_double_sources_are_rejected() {
        let mut g = Graph::new(48_000.0);
        let input = g.input("in", StreamType::Audio);
        let a = g.add(Delay(0));
        let b = g.add(Delay(0));
        g.chain(&[input, a, b]).unwrap();

        let err = g.connect(b, "out", a, "in").unwrap_err();
        assert!(matches!(err, Error::AlreadyConnected { .. }), "{err}");

        let mut g = Graph::new(48_000.0);
        let a = g.add(Delay(0));
        let b = g.add(Delay(0));
        g.connect(a, "out", b, "in").unwrap();
        let err = g.connect(b, "out", a, "in").unwrap_err();
        assert!(matches!(err, Error::Cycle { .. }), "{err}");
        let err = g.connect(a, "out", a, "in").unwrap_err();
        assert!(
            matches!(err, Error::AlreadyConnected { .. } | Error::Cycle { .. }),
            "{err}"
        );
    }

    #[test]
    fn latency_is_the_longest_path() {
        let mut g = Graph::new(48_000.0);
        let input = g.input("in", StreamType::Audio);
        let short = g.add(Delay(10));
        let long_a = g.add(Delay(100));
        let long_b = g.add(Delay(23));
        let out_short = g.output("short", StreamType::Audio);
        let out_long = g.output("long", StreamType::Audio);
        g.chain(&[input, short, out_short]).unwrap();
        g.chain(&[input, long_a, long_b, out_long]).unwrap();
        assert_eq!(g.latency(), 123);
        assert!(g.realtime());
    }
}
