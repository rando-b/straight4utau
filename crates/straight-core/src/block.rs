use std::collections::VecDeque;

use crate::{Frame, SampleTime, StreamType};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PortSpec {
    pub name: &'static str,
    pub ty: StreamType,
}

impl PortSpec {
    pub const fn new(name: &'static str, ty: StreamType) -> Self {
        PortSpec { name, ty }
    }
}

/// The shape of a block: its name and its ports, in index order.
#[derive(Clone, Debug)]
pub struct BlockSpec {
    pub name: &'static str,
    pub inputs: Vec<PortSpec>,
    pub outputs: Vec<PortSpec>,
}

/// Facts about the graph a block runs in.
#[derive(Clone, Copy, Debug)]
pub struct Context {
    pub sample_rate: f64,
}

/// Frames waiting on one input port, and how far that input is complete.
pub(crate) struct Inlet {
    pub(crate) frames: VecDeque<Frame>,
    pub(crate) watermark: SampleTime,
}

impl Inlet {
    pub(crate) fn new() -> Self {
        Inlet {
            frames: VecDeque::new(),
            watermark: SampleTime::MIN,
        }
    }
}

/// Frames a block emitted on one output port during a call.
#[derive(Default)]
pub(crate) struct Outlet {
    pub(crate) frames: Vec<Frame>,
    pub(crate) watermark: Option<SampleTime>,
}

/// A block's view of its ports during one call. Ports are addressed by their
/// index in [`BlockSpec`].
pub struct Io<'a> {
    inputs: &'a mut [Inlet],
    outputs: &'a mut [Outlet],
}

impl<'a> Io<'a> {
    pub(crate) fn new(inputs: &'a mut [Inlet], outputs: &'a mut [Outlet]) -> Self {
        Io { inputs, outputs }
    }

    /// Take the oldest waiting frame from an input.
    pub fn pop(&mut self, port: usize) -> Option<Frame> {
        self.inputs[port].frames.pop_front()
    }

    /// Look at the oldest waiting frame without taking it. Frames left on an
    /// input stay there for the next call.
    pub fn peek(&self, port: usize) -> Option<&Frame> {
        self.inputs[port].frames.front()
    }

    /// How far an input is complete: every frame timed before this has
    /// already been delivered. A block with several inputs uses it to tell
    /// "nothing happened there" from "not known yet", which matters for
    /// sparse streams such as pitch marks.
    pub fn watermark(&self, port: usize) -> SampleTime {
        self.inputs[port].watermark
    }

    /// True once an input will deliver nothing more.
    pub fn ended(&self, port: usize) -> bool {
        self.inputs[port].watermark == SampleTime::MAX
    }

    /// Emit a frame on an output. Frames on one port must go out in time
    /// order.
    pub fn push(&mut self, port: usize, frame: Frame) {
        self.outputs[port].frames.push(frame);
    }

    /// Promise that every frame timed before `time` has been emitted on an
    /// output. Emitting a frame already implies this up to the frame itself
    /// (up to its last sample for audio), so call it only to promise more.
    pub fn advance(&mut self, port: usize, time: SampleTime) {
        let mark = &mut self.outputs[port].watermark;
        *mark = Some(mark.map_or(time, |old| old.max(time)));
    }
}

/// One processing step in a graph.
///
/// A block consumes frames from its inputs and emits frames on its outputs.
/// The two need not match in count, rate or type: an STFT takes audio in and
/// emits one spectrum per hop.
pub trait Block: Send {
    fn spec(&self) -> BlockSpec;

    /// Called once when the block is added to a graph.
    fn prepare(&mut self, _ctx: &Context) {}

    /// Consume whatever is waiting on the inputs and emit what is ready.
    fn process(&mut self, io: &mut Io<'_>);

    /// The stream has ended: emit everything still held back. By now every
    /// input reports [`Io::ended`].
    fn flush(&mut self, _io: &mut Io<'_>) {}

    /// Worst-case delay in samples: once every input is complete up to time
    /// `t`, the outputs are complete up to at least `t - latency`.
    fn latency(&self) -> usize {
        0
    }

    /// False if the block cannot keep up with a live stream, which makes any
    /// graph containing it offline-only.
    fn realtime(&self) -> bool {
        true
    }
}

/// A boxed block is a block, so graphs can be built from blocks chosen at
/// run time.
impl<B: Block + ?Sized> Block for Box<B> {
    fn spec(&self) -> BlockSpec {
        (**self).spec()
    }

    fn prepare(&mut self, ctx: &Context) {
        (**self).prepare(ctx)
    }

    fn process(&mut self, io: &mut Io<'_>) {
        (**self).process(io)
    }

    fn flush(&mut self, io: &mut Io<'_>) {
        (**self).flush(io)
    }

    fn latency(&self) -> usize {
        (**self).latency()
    }

    fn realtime(&self) -> bool {
        (**self).realtime()
    }
}
