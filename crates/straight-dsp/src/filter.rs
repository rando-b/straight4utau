use std::f64::consts::{PI, TAU};

use straight_core::{Block, BlockSpec, Context, Frame, Io, Payload, PortSpec, StreamType};

/// One second-order section of a filter, in transposed direct form II.
#[derive(Clone, Copy)]
struct Section {
    b: [f64; 3],
    a: [f64; 2],
    state: [f64; 2],
}

impl Section {
    fn run(&mut self, x: f64) -> f64 {
        let y = self.b[0] * x + self.state[0];
        self.state[0] = self.b[1] * x - self.a[0] * y + self.state[1];
        self.state[1] = self.b[2] * x - self.a[1] * y;
        y
    }
}

/// A Butterworth high-pass filter as a chain of second-order sections: what
/// `butter(order, 2 * hz / rate, 'high')` followed by `filter` is in MATLAB.
#[derive(Clone)]
pub(crate) struct Butterworth {
    sections: Vec<Section>,
}

impl Butterworth {
    /// A high-pass of even `order` with its corner at `hz`.
    pub(crate) fn high_pass(order: usize, hz: f64, sample_rate: f64) -> Self {
        assert!(
            order >= 2 && order.is_multiple_of(2),
            "the order must be even, got {order}"
        );
        let turn = TAU * hz / sample_rate;
        let (sin, cos) = turn.sin_cos();
        let sections = (0..order / 2)
            .map(|k| {
                // The poles of the analogue filter lie evenly on a circle.
                let q = 0.5 / (PI * (2 * k + 1) as f64 / (2 * order) as f64).cos();
                let alpha = sin / (2.0 * q);
                let a0 = 1.0 + alpha;
                Section {
                    b: [
                        (1.0 + cos) / 2.0 / a0,
                        -(1.0 + cos) / a0,
                        (1.0 + cos) / 2.0 / a0,
                    ],
                    a: [-2.0 * cos / a0, (1.0 - alpha) / a0],
                    state: [0.0; 2],
                }
            })
            .collect();
        Butterworth { sections }
    }

    /// Forget everything that has gone through.
    pub(crate) fn reset(&mut self) {
        for section in &mut self.sections {
            section.state = [0.0; 2];
        }
    }

    /// The next sample out for the next sample in.
    pub(crate) fn run(&mut self, x: f64) -> f64 {
        self.sections
            .iter_mut()
            .fold(x, |x, section| section.run(x))
    }
}

/// Takes out of a sound what lies below a frequency: a Butterworth
/// high-pass filter.
///
/// Audio in, audio out, sample for sample at the same times. The filter
/// has no delay to wait for, and it turns the phase of what is near its
/// corner, as any filter that does not look ahead must.
pub struct Highpass {
    order: usize,
    hz: f64,
    filter: Option<Butterworth>,
}

impl Highpass {
    /// A filter with its corner at `hz`, falling away below it by 36 dB
    /// per octave.
    pub fn new(hz: f64) -> Self {
        assert!(hz > 0.0, "the corner must be above 0 Hz, got {hz}");
        Highpass {
            order: 6,
            hz,
            filter: None,
        }
    }

    /// How steeply the filter falls away below its corner: 6 dB per octave
    /// for each unit of `order`, which must be even. The default is 6.
    pub fn order(mut self, order: usize) -> Self {
        assert!(
            order >= 2 && order.is_multiple_of(2),
            "the order must be even, got {order}"
        );
        self.order = order;
        self
    }
}

impl Block for Highpass {
    fn spec(&self) -> BlockSpec {
        BlockSpec {
            name: "highpass",
            inputs: vec![PortSpec::new("in", StreamType::Audio)],
            outputs: vec![PortSpec::new("out", StreamType::Audio)],
        }
    }

    fn prepare(&mut self, ctx: &Context) {
        assert!(
            self.hz < ctx.sample_rate / 2.0,
            "a corner of {} Hz is past half of {} Hz",
            self.hz,
            ctx.sample_rate
        );
        self.filter = Some(Butterworth::high_pass(self.order, self.hz, ctx.sample_rate));
    }

    fn process(&mut self, io: &mut Io<'_>) {
        let filter = self.filter.as_mut().expect("prepared");
        while let Some(frame) = io.pop(0) {
            if let Payload::Audio(samples) = frame.payload {
                let out = samples
                    .iter()
                    .map(|&x| filter.run(f64::from(x)) as f32)
                    .collect();
                io.push(0, Frame::audio(frame.time, out));
            }
        }
    }

    fn realtime(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use straight_core::{Frame, Graph, SampleTime, StreamType, collect_audio};

    use super::Highpass;
    use crate::testing::{SAMPLE_RATE, level_at};

    fn filtered(signal: &[f32], hz: f64, chunk: usize) -> Vec<f32> {
        let mut g = Graph::new(SAMPLE_RATE as f64);
        let input = g.input("in", StreamType::Audio);
        let filter = g.add(Highpass::new(hz));
        let output = g.output("out", StreamType::Audio);
        g.chain(&[input, filter, output]).unwrap();
        assert!(g.realtime());
        let mut frames = Vec::new();
        for (index, block) in signal.chunks(chunk).enumerate() {
            g.push(
                input,
                Frame::audio((index * chunk) as SampleTime, block.to_vec()),
            )
            .unwrap();
            g.run();
            frames.extend(g.take(output).unwrap());
        }
        g.finish();
        frames.extend(g.take(output).unwrap());
        let (start, out) = collect_audio(&frames);
        assert_eq!(start, 0);
        out
    }

    #[test]
    fn what_is_below_the_corner_goes_and_what_is_above_stays() {
        // A Butterworth filter of order 6 is 3 dB down at its corner, 36 dB
        // an octave below it, and flat well above.
        let tone = |hz: f32| -> Vec<f32> {
            (0..48_000)
                .map(|n| (std::f32::consts::TAU * hz * n as f32 / SAMPLE_RATE).sin())
                .collect()
        };
        for (hz, expected, within) in [
            (35.0f32, -36.1, 0.5),
            (70.0, -3.01, 0.1),
            (140.0, 0.0, 0.1),
            (1_000.0, 0.0, 0.01),
        ] {
            let signal = tone(hz);
            let out = filtered(&signal, 70.0, 480);
            assert_eq!(out.len(), signal.len());
            let db =
                20.0 * (level_at(&out[24_000..], hz) / level_at(&signal[24_000..], hz)).log10();
            println!("{hz} Hz through a 70 Hz high-pass: {db:+.2} dB");
            assert!(
                (db - expected).abs() < within,
                "{hz} Hz came out at {db:+.2} dB, not {expected:+.2}"
            );
        }
    }

    #[test]
    fn output_does_not_depend_on_how_input_is_chunked() {
        let signal = crate::testing::noise(9_600, 0.3);
        let whole = filtered(&signal, 300.0, signal.len());
        for chunk in [64, 1_000] {
            assert!(
                filtered(&signal, 300.0, chunk) == whole,
                "chunk size {chunk} changed the output"
            );
        }
    }
}
