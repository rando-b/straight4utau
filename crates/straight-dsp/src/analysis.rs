//! Analysis that describes the audio around each frame of an F0 track.

use std::collections::VecDeque;

use straight_core::{
    Block, BlockSpec, Context, Frame, Io, Payload, PortSpec, SampleTime, StreamType,
};

use crate::buffer::{Sinc, Tape};

/// Audio as an analysis sees it: positions outside the stream read as its
/// nearest sample, so a window hanging over either end is filled with the
/// edge value.
pub(crate) struct Source<'a> {
    tape: &'a Tape,
    /// The final sample of the stream, once that is known.
    last: Option<SampleTime>,
    track: &'a [(SampleTime, f32)],
}

impl Source<'_> {
    pub(crate) fn sample(&self, time: SampleTime) -> f64 {
        if !self.tape.started() {
            return 0.0;
        }
        let time = time.max(self.tape.origin());
        self.tape.get(self.last.map_or(time, |last| time.min(last))) as f64
    }

    /// The audio at a position that may fall between samples. Outside the
    /// stream it reads as silence.
    pub(crate) fn between(&self, sinc: &Sinc, position: f64) -> f64 {
        f64::from(sinc.read(self.tape, position, 1.0))
    }

    /// The F0 frames around the one being analysed, in order of time: all
    /// that the analysis reaches and one more either side, for an analysis
    /// that [follows the pitch](FrameAnalysis::follows_pitch); otherwise
    /// only the frame itself.
    pub(crate) fn track(&self) -> &[(SampleTime, f32)] {
        self.track
    }
}

/// One kind of per-frame analysis, run by [`PerFrame`].
pub(crate) trait FrameAnalysis: Send {
    /// Name of the block.
    fn name(&self) -> &'static str;

    /// The output ports, in index order.
    fn outputs(&self) -> Vec<PortSpec>;

    fn prepare(&mut self, sample_rate: f64);

    /// How many samples past the frame time the analysis of a frame with
    /// this F0 reads.
    fn reach(&self, f0: f32) -> usize;

    /// The largest value [`reach`](FrameAnalysis::reach) can return.
    fn max_reach(&self) -> usize;

    /// True if the analysis wants the F0 frames around each frame as well,
    /// to follow the pitch as it moves. A frame is then analysed only once
    /// the F0 track has got as far as the audio it reads.
    fn follows_pitch(&self) -> bool {
        false
    }

    /// Describe the audio around `time`, where the pitch is `f0` Hz, or 0
    /// for unvoiced: push one payload per output port onto `out`.
    fn analyse(&mut self, audio: &Source<'_>, time: SampleTime, f0: f32, out: &mut Vec<Payload>);
}

/// A block that emits one frame on every output per frame of its F0 input,
/// at the same time, describing the audio around it.
pub(crate) struct PerFrame<A> {
    pub(crate) analysis: A,
    audio: Tape,
    pending: VecDeque<(SampleTime, f32)>,
    /// Frames already analysed that later ones may still reach.
    past: VecDeque<(SampleTime, f32)>,
    track: Vec<(SampleTime, f32)>,
    results: Vec<Payload>,
    frame_wait: usize,
}

impl<A: FrameAnalysis> PerFrame<A> {
    pub(crate) fn new(analysis: A) -> Self {
        PerFrame {
            analysis,
            audio: Tape::default(),
            pending: VecDeque::new(),
            past: VecDeque::new(),
            track: Vec::new(),
            results: Vec::new(),
            frame_wait: 0,
        }
    }
}

impl<A: FrameAnalysis> Block for PerFrame<A> {
    fn spec(&self) -> BlockSpec {
        BlockSpec {
            name: self.analysis.name(),
            inputs: vec![
                PortSpec::new("audio", StreamType::Audio),
                PortSpec::new("f0", StreamType::Scalar),
            ],
            outputs: self.analysis.outputs(),
        }
    }

    fn prepare(&mut self, ctx: &Context) {
        self.frame_wait = (0.010 * ctx.sample_rate).ceil() as usize;
        self.analysis.prepare(ctx.sample_rate);
    }

    fn process(&mut self, io: &mut Io<'_>) {
        self.audio.ingest(io, 0);
        while let Some(frame) = io.pop(1) {
            if let Payload::Scalar(f0) = frame.payload {
                self.pending.push_back((frame.time, f0));
            }
        }
        let ended = io.ended(0);
        let follows = self.analysis.follows_pitch();
        let max_reach = self.analysis.max_reach() as SampleTime;

        while let Some(&(time, f0)) = self.pending.front() {
            let reach = self.analysis.reach(f0) as SampleTime;
            if !ended && (!self.audio.started() || self.audio.end() <= time + reach) {
                break;
            }
            self.track.clear();
            if follows {
                // The frames up to the first one past the reach must be in.
                let ahead = self
                    .pending
                    .iter()
                    .position(|&(other, _)| other > time + reach);
                if ahead.is_none() && !io.ended(1) {
                    break;
                }
                let first = self
                    .past
                    .iter()
                    .rposition(|&(other, _)| other < time - reach)
                    .unwrap_or(0);
                self.track.extend(self.past.iter().skip(first));
                self.track.extend(
                    self.pending
                        .iter()
                        .take(ahead.map_or(self.pending.len(), |index| index + 1)),
                );
            } else {
                self.track.push((time, f0));
            }
            let source = Source {
                tape: &self.audio,
                last: (ended && self.audio.started()).then(|| self.audio.end() - 1),
                track: &self.track,
            };
            self.analysis.analyse(&source, time, f0, &mut self.results);
            for (port, payload) in self.results.drain(..).enumerate() {
                io.push(port, Frame::new(time, payload));
            }
            self.pending.pop_front();
            if follows {
                self.past.push_back((time, f0));
                // Keep what the next frame can reach, and one frame more.
                while self.past.len() > 1 && self.past[1].0 < time - max_reach {
                    self.past.pop_front();
                }
            }
        }

        // Nothing earlier than the next frame to analyse will be emitted or
        // read again.
        let next = self
            .pending
            .front()
            .map_or(io.watermark(1), |&(time, _)| time);
        for port in 0..self.analysis.outputs().len() {
            io.advance(port, next);
        }
        // The F0 input may not have said anything yet.
        if next > SampleTime::MIN {
            let keep = next.min(self.audio.end()) - self.analysis.max_reach() as SampleTime - 1;
            self.audio.discard_before(keep);
        }
    }

    fn latency(&self) -> usize {
        // An analysis that follows the pitch also waits for the F0 frame
        // past its reach; frames are taken to come at least every 10 ms.
        let wait = if self.analysis.follows_pitch() {
            self.frame_wait
        } else {
            0
        };
        self.analysis.max_reach() + wait + 1
    }
}
