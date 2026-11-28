use straight_core::{Block, BlockSpec, Frame, Io, PortSpec, SampleTime, StreamType};

use crate::buffer::{Sinc, Tape};

/// Plays audio faster or slower, as a tape would: pitch and formants go up
/// by the ratio and the duration goes down by it.
///
/// The timeline is scaled about time zero: what was heard at `t` is heard at
/// `t / ratio`. Played faster, the sound loses what would end up above half
/// the sample rate.
///
/// After a time stretch by the same ratio the duration is back where it was and only the
/// change of pitch is left.
///
/// With a ratio of 1 the audio passes through untouched.
pub struct Resample {
    ratio: f64,
    audio: Tape,
    /// The next output sample.
    next: SampleTime,
    sinc: Sinc,
}

impl Resample {
    /// `ratio` is the speed: 2 plays twice as fast, an octave up. Anything
    /// other than 1 makes the block offline-only.
    pub fn new(ratio: f64) -> Self {
        assert!(
            (0.125..=16.0).contains(&ratio),
            "speed ratio must be within 0.125..=16, got {ratio}"
        );
        Resample {
            ratio,
            audio: Tape::default(),
            next: 0,
            sinc: Sinc::default(),
        }
    }

    /// The share of the band that survives: played faster, everything above
    /// the new half sample rate has to go.
    fn cutoff(&self) -> f64 {
        (1.0 / self.ratio).min(1.0)
    }
}

impl Block for Resample {
    fn spec(&self) -> BlockSpec {
        BlockSpec {
            name: "resample",
            inputs: vec![PortSpec::new("in", StreamType::Audio)],
            outputs: vec![PortSpec::new("out", StreamType::Audio)],
        }
    }

    fn process(&mut self, io: &mut Io<'_>) {
        if self.ratio == 1.0 {
            while let Some(frame) = io.pop(0) {
                io.push(0, frame);
            }
            return;
        }

        let started = self.audio.started();
        self.audio.ingest(io, 0);
        if !self.audio.started() {
            return;
        }
        if !started {
            self.next = (self.audio.origin() as f64 / self.ratio).ceil() as SampleTime;
        }

        // A sample can be made once the input reaches as far as the kernel
        // does, or has ended.
        let (cutoff, ended) = (self.cutoff(), io.ended(0));
        let reach = Sinc::reach(cutoff);
        let end = self.audio.end() as f64;
        let first = self.next;
        let mut samples = Vec::new();
        loop {
            let position = self.next as f64 * self.ratio;
            let ready = if ended {
                position < end
            } else {
                position + reach < end
            };
            if !ready {
                break;
            }
            samples.push(self.sinc.read(&self.audio, position, cutoff));
            self.next += 1;
        }
        if !samples.is_empty() {
            io.push(0, Frame::audio(first, samples));
        }
        let position = self.next as f64 * self.ratio;
        self.audio
            .discard_before((position - reach).floor() as SampleTime - 1);
    }

    fn flush(&mut self, io: &mut Io<'_>) {
        self.process(io);
    }

    fn realtime(&self) -> bool {
        self.ratio == 1.0
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::TAU;

    use straight_core::{Graph, collect_audio};

    use super::*;
    use crate::testing::{SAMPLE_RATE, level_at, noise, rms};

    fn run(signal: &[f32], ratio: f64, chunk: usize) -> (SampleTime, Vec<f32>) {
        let mut g = Graph::new(SAMPLE_RATE as f64);
        let input = g.input("in", StreamType::Audio);
        let resample = g.add(Resample::new(ratio));
        let output = g.output("out", StreamType::Audio);
        g.chain(&[input, resample, output]).unwrap();
        assert_eq!(g.realtime(), ratio == 1.0);
        for (index, block) in signal.chunks(chunk).enumerate() {
            g.push(
                input,
                Frame::audio((index * chunk) as SampleTime, block.to_vec()),
            )
            .unwrap();
            g.run();
        }
        g.finish();
        collect_audio(&g.take(output).unwrap())
    }

    fn tone(len: usize, hz: f64) -> Vec<f32> {
        (0..len)
            .map(|n| 0.5 * (TAU * hz * n as f64 / SAMPLE_RATE as f64).sin() as f32)
            .collect()
    }

    #[test]
    fn a_ratio_of_one_changes_nothing() {
        let signal = noise(10_000, 0.5);
        let (start, out) = run(&signal, 1.0, 480);
        assert_eq!(start, 0);
        assert!(out == signal);
    }

    #[test]
    fn a_tone_moves_by_the_ratio_and_keeps_its_level() {
        let signal = tone(48_000, 1_000.0);
        for ratio in [0.5, 0.8, 1.25, 1.9] {
            let (start, out) = run(&signal, ratio, 480);
            assert_eq!(start, 0);
            let length = (signal.len() as f64 / ratio).ceil() as usize;
            assert_eq!(out.len(), length, "ratio {ratio}: length");
            let middle = &out[out.len() / 4..3 * out.len() / 4];
            let level = 2.0 * level_at(middle, (1_000.0 * ratio) as f32);
            println!("ratio {ratio}: level {level:.5}");
            assert!(
                (level - 0.5).abs() < 5e-4,
                "ratio {ratio}: the tone came out at {level:.5}"
            );
            // Nothing but the tone: the samples are the tone at its new
            // frequency, read where the timeline puts them.
            let worst = middle
                .iter()
                .enumerate()
                .map(|(i, &x)| {
                    let n = (out.len() / 4 + i) as f64 * ratio;
                    (x as f64 - 0.5 * (TAU * 1_000.0 * n / SAMPLE_RATE as f64).sin()).abs()
                })
                .fold(0.0, f64::max);
            println!("ratio {ratio}: worst error {worst:.1e}");
            assert!(worst < 1e-4, "ratio {ratio}: off by {worst:.1e}");
        }
    }

    #[test]
    fn playing_faster_keeps_out_what_would_fold_back() {
        // 15 kHz played twice as fast would be 30 kHz, past half the
        // sample rate.
        let signal = tone(48_000, 15_000.0);
        let (_, out) = run(&signal, 2.0, 480);
        let left = 20.0 * (rms(&out[2_000..22_000]) / rms(&signal)).log10();
        println!("left of a tone that cannot be kept: {left:.1} dB");
        assert!(left < -80.0, "{left:.1} dB of it folded back");
    }

    #[test]
    fn output_does_not_depend_on_how_input_is_chunked() {
        let signal = noise(20_000, 0.5);
        let whole = run(&signal, 1.31, signal.len());
        for chunk in [1, 64, 480, 4_096] {
            assert!(
                run(&signal, 1.31, chunk) == whole,
                "chunk size {chunk} changed the output"
            );
        }
    }
}
