use straight_core::{Block, BlockSpec, Context, Frame, Io, PortSpec, SampleTime, StreamType};

use crate::buffer::Track;

/// Makes an F0 track denser: the same pitch curve with frames as often as
/// asked.
///
/// Input and output are F0 tracks (Hz, 0 for unvoiced). Between two voiced
/// frames the pitch glides from one to the other; next to an unvoiced frame
/// it takes the nearer of the two. The output speaks for the same stretch
/// of time as the input, give or take its very last sample.
///
/// An analysis that makes one frame per F0 frame, such as
/// a spectral analysis block, describes the audio as
/// often as the F0 track has frames. A tracker's ten milliseconds are too
/// far apart for a high voice, whose periods are a quarter of that: what
/// happens between two frames is then guessed, not measured.
pub struct InterpolatePitch {
    seconds: f64,
    /// Time between output frames, in samples; even.
    hop: usize,
    /// Longest wait for the input frame after a given time, in samples.
    frame_wait: usize,
    track: Track,
    /// Start of the time the next frame speaks for.
    next: Option<SampleTime>,
    finished: bool,
}

impl InterpolatePitch {
    /// A frame every `seconds`, rounded to an even number of samples.
    pub fn every(seconds: f64) -> Self {
        assert!(
            seconds > 0.0,
            "frames must be some time apart, got {seconds}"
        );
        InterpolatePitch {
            seconds,
            hop: 2,
            frame_wait: 0,
            track: Track::default(),
            next: None,
            finished: false,
        }
    }
}

impl Block for InterpolatePitch {
    fn spec(&self) -> BlockSpec {
        BlockSpec {
            name: "interpolate_pitch",
            inputs: vec![PortSpec::new("in", StreamType::Scalar)],
            outputs: vec![PortSpec::new("out", StreamType::Scalar)],
        }
    }

    fn prepare(&mut self, ctx: &Context) {
        self.hop = (2 * (self.seconds * ctx.sample_rate / 2.0).round() as usize).max(2);
        self.frame_wait = (0.010 * ctx.sample_rate).ceil() as usize;
    }

    fn process(&mut self, io: &mut Io<'_>) {
        self.track.ingest(io, 0);
        if self.finished {
            return;
        }
        let Some(mut next) = self.next.or_else(|| self.track.begin()) else {
            self.finished = self.track.ended();
            return;
        };
        let hop = self.hop as SampleTime;
        let end = self.track.end();
        // Whole frames, each in the middle of the time it speaks for.
        while end.is_none_or(|end| next + hop <= end) {
            let Some(value) = self.track.at(next + hop / 2) else {
                break;
            };
            io.push(0, Frame::scalar(next + hop / 2, value));
            next += hop;
            self.track.discard_before(next);
        }
        if let Some(end) = end {
            // What is left is less than a frame's worth: one last frame is
            // placed so that, reaching as far outwards as inwards, it
            // speaks for all of it.
            if end > next && next > self.track.begin().unwrap_or(next) {
                let previous = next - hop + hop / 2;
                let reach = end - previous;
                let time = previous + 2 * (reach / 3) + (reach % 3).min(1);
                if let Some(value) = self.track.at(time) {
                    io.push(0, Frame::scalar(time, value));
                }
            }
            self.finished = true;
        }
        self.next = Some(next);
        io.advance(0, next + hop / 2);
    }

    fn latency(&self) -> usize {
        self.frame_wait + 1
    }
}

#[cfg(test)]
mod tests {
    use straight_core::{Frame, Graph, Payload, SampleTime, StreamType};

    use super::InterpolatePitch;
    use crate::testing::SAMPLE_RATE;

    #[test]
    fn dense_track_follows_the_sparse_one() {
        // A glide, an unvoiced gap and a steady note, a frame every 10 ms.
        let sparse: Vec<(SampleTime, f32)> = (0..60)
            .map(|m| {
                let hz = match m {
                    0..20 => 200.0 * 2f32.powf(m as f32 / 20.0),
                    20..30 => 0.0,
                    _ => 300.0,
                };
                (240 + 480 * m as SampleTime, hz)
            })
            .collect();
        let mut g = Graph::new(SAMPLE_RATE as f64);
        let input = g.input("f0", StreamType::Scalar);
        let dense = g.add(InterpolatePitch::every(0.0025));
        let output = g.output("out", StreamType::Scalar);
        g.chain(&[input, dense, output]).unwrap();
        let mut frames = Vec::new();
        for &(time, hz) in &sparse {
            g.push(input, Frame::scalar(time, hz)).unwrap();
            g.run();
            frames.extend(g.take(output).unwrap());
        }
        g.finish();
        frames.extend(g.take(output).unwrap());

        // Four frames for each one, covering the same 600 ms.
        assert_eq!(frames.len(), 240);
        for (index, frame) in frames.iter().enumerate() {
            assert_eq!(frame.time, 60 + 120 * index as SampleTime);
            let Payload::Scalar(hz) = frame.payload else {
                panic!("not a scalar frame")
            };
            let expected = match frame.time {
                // The glide holds its first value before the first frame.
                ..240 => 200.0,
                time @ 240..9_360 => 200.0 * 2f32.powf((time - 240) as f32 / 9_600.0),
                // Voicing changes half-way between frames.
                9_360..9_600 => 200.0 * 2f32.powf(0.95),
                9_600..14_400 => 0.0,
                _ => 300.0,
            };
            assert!(
                (hz - expected).abs() < 0.01,
                "frame at {}: {hz} Hz, expected {expected}",
                frame.time
            );
        }
    }
}
