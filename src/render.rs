use straight_core::{Error, Frame, Graph, Payload, SampleTime, StreamType, collect_audio};
use straight_dsp::{Highpass, Resample, StraightAperiodicity, StraightSpectrum, StraightSynth};

use crate::RATE;
use crate::pitch::Track;
use crate::utau::{Flags, Note, Request};

const SPECTRUM_HOP: usize = 2 * ((RATE + 1_000) / 2_000);
const AP_HOP: usize = 5 * SPECTRUM_HOP;
const CHUNK: usize = 4096;

pub struct Timing {
    source_len: f64,
    source_fixed: f64,
    output_len: f64,
    output_fixed: f64,
}

impl Timing {
    pub fn new(source_len: usize, request: &Request) -> Result<Self, String> {
        let source_len = source_len as f64;
        let source_fixed = (request.consonant * RATE as f64 / 1000.0).clamp(0.0, source_len);
        let output_fixed = source_fixed * 2.0_f64.powf(1.0 - request.velocity / 100.0);
        let output_len = request
            .length
            .map_or(output_fixed + source_len - source_fixed, |ms| {
                ms * RATE as f64 / 1000.0
            })
            .round();
        if output_len > f64::from((u32::MAX - 36) / 2) {
            return Err("requested length exceeds the size of a PCM16 WAV".into());
        }
        Ok(Self {
            source_len,
            source_fixed,
            output_len,
            output_fixed,
        })
    }

    fn sample_at(&self, output: usize) -> f64 {
        let output = output.min(self.len().saturating_sub(1)) as f64;
        let source = if output < self.output_fixed {
            output * self.source_fixed / self.output_fixed
        } else {
            self.source_fixed
                + (output - self.output_fixed) / (self.output_len - self.output_fixed)
                    * (self.source_len - self.source_fixed)
        };
        source.min(self.source_len - 1.0)
    }

    pub fn len(&self) -> usize {
        self.output_len as usize
    }
}

pub fn convert_rate(audio: Vec<f32>, rate: usize) -> Result<Vec<f32>, Error> {
    if rate == RATE {
        return Ok(audio);
    }
    let mut graph = Graph::new(rate as f64);
    let input = graph.input("audio", StreamType::Audio);
    let convert = graph.add(Resample::new(rate as f64 / RATE as f64));
    let output = graph.output("resampled", StreamType::Audio);
    graph.chain(&[input, convert, output])?;
    graph.push(input, Frame::audio(0, audio))?;
    graph.run();
    graph.finish();
    Ok(collect_audio(&graph.take(output)?).1)
}

struct Analysis {
    spectrum: Vec<Frame>,
    aperiodicity: Vec<Frame>,
}

fn analyse(audio: &[f32], track: &Track) -> Result<Analysis, Error> {
    let mut graph = Graph::new(RATE as f64);
    let source = graph.input("audio", StreamType::Audio);
    let dense = graph.input("dense F0", StreamType::Scalar);
    let sparse = graph.input("sparse F0", StreamType::Scalar);
    let highpass = graph.add(Highpass::new(70.0));
    let spectrum = graph.add(StraightSpectrum::new());
    let aperiodicity = graph.add(StraightAperiodicity::new().published());
    let envelope = graph.output("spectral envelope", StreamType::Vector);
    let share = graph.output("noise share", StreamType::Vector);

    graph.connect(source, "out", highpass, "in")?;
    graph.connect(highpass, "out", spectrum, "audio")?;
    graph.connect(dense, "out", spectrum, "f0")?;
    graph.connect(source, "out", aperiodicity, "audio")?;
    graph.connect(sparse, "out", aperiodicity, "f0")?;
    graph.connect(spectrum, "envelope", envelope, "in")?;
    graph.connect(aperiodicity, "aperiodicity", share, "in")?;

    let last = audio.len() - 1;
    let mut dense_times = positions(last, SPECTRUM_HOP).peekable();
    let mut sparse_times = positions(last, AP_HOP).peekable();
    for (index, chunk) in audio.chunks(CHUNK).enumerate() {
        let start = index * CHUNK;
        let end = start + chunk.len();
        graph.push(source, Frame::audio(start as SampleTime, chunk.to_vec()))?;
        for (port, times) in [(dense, &mut dense_times), (sparse, &mut sparse_times)] {
            while let Some(time) = times.next_if(|&time| time < end) {
                graph.push(
                    port,
                    Frame::scalar(time as SampleTime, track.at(time as f64)),
                )?;
            }
        }
        graph.run();
    }
    graph.finish();
    Ok(Analysis {
        spectrum: graph.take(envelope)?,
        aperiodicity: graph.take(share)?,
    })
}

fn positions(last: usize, hop: usize) -> impl Iterator<Item = usize> {
    (0..last).step_by(hop).chain([last])
}

pub fn render(
    audio: &[f32],
    track: &Track,
    timing: &Timing,
    request: &Request,
) -> Result<Vec<f32>, Error> {
    let length = timing.len();
    if length == 0 || request.volume == 0.0 || audio.iter().all(|&sample| sample == 0.0) {
        return Ok(vec![0.0; length]);
    }
    let analysis = analyse(audio, track)?;
    let reference = track.reference(timing.source_fixed);
    let mut graph = Graph::new(RATE as f64);
    let f0 = graph.input("target F0", StreamType::Scalar);
    let envelope = graph.input("spectral envelope", StreamType::Vector);
    let share = graph.input("noise share", StreamType::Vector);
    let synth = graph.add(StraightSynth::new().published());
    let output = graph.output("audio", StreamType::Audio);
    graph.connect(f0, "out", synth, "f0")?;
    graph.connect(envelope, "out", synth, "envelope")?;
    graph.connect(share, "out", synth, "aperiodicity")?;
    graph.connect(synth, "out", output, "in")?;

    // Evenly spaced frame centers give STRAIGHT an output timeline starting at 0.
    let count = length.div_ceil(SPECTRUM_HOP).max(2);
    for frame in 0..count {
        let time = frame * SPECTRUM_HOP + SPECTRUM_HOP / 2;
        let source = timing.sample_at(time);
        let hz = target_pitch(request, reference, track.at(source), time);
        let time = time as SampleTime;
        graph.push(f0, Frame::scalar(time, hz))?;
        let spectrum = transform(&analysis.spectrum, source, request.flags.formants);
        graph.push(envelope, Frame::vector(time, spectrum))?;
        if frame % (AP_HOP / SPECTRUM_HOP) == 0 || frame + 1 == count {
            let mut values = transform(&analysis.aperiodicity, source, request.flags.formants);
            breathiness(&mut values, &request.flags);
            graph.push(share, Frame::vector(time, values))?;
            graph.run();
        }
    }
    graph.finish();
    let (_, mut audio) = collect_audio(&graph.take(output)?);
    audio.truncate(length);
    for sample in &mut audio {
        *sample *= request.volume;
    }
    Ok(audio)
}

fn target_pitch(request: &Request, reference: f64, source: f32, time: usize) -> f32 {
    if source == 0.0 {
        return 0.0;
    }
    let source = f64::from(source);
    let base = match request.note {
        Note::Hertz(note) => note * (source / reference).powf(request.modulation),
        Note::Ratio(ratio) => source * ratio,
    };
    let ms = time as f64 * 1000.0 / RATE as f64;
    let cents = request.bend.cents(ms) + request.flags.tune_cents;
    let pitch = base.log2() + cents / 1200.0;
    pitch.exp2().clamp(50.0, RATE as f64 * 0.5 - 1.0) as f32
}

fn transform(frames: &[Frame], time: f64, formants: f64) -> Vec<f32> {
    let after = frames.partition_point(|frame| frame.time as f64 <= time);
    let left = &frames[after.saturating_sub(1)];
    let right = frames.get(after).unwrap_or(left);
    let (Payload::Vector(a), Payload::Vector(b)) = (&left.payload, &right.payload) else {
        unreachable!("STRAIGHT analysis outputs vectors");
    };
    let mix = if right.time == left.time {
        0.0
    } else {
        ((time - left.time as f64) / (right.time - left.time) as f64) as f32
    };
    let last = a.len() - 1;
    (0..a.len())
        .map(|bin| {
            let position = (bin as f64 / formants).min(last as f64);
            let index = position as usize;
            let next = (index + 1).min(last);
            let fraction = position.fract() as f32;
            let before = a[index] + (a[next] - a[index]) * fraction;
            let after = b[index] + (b[next] - b[index]) * fraction;
            before + (after - before) * mix
        })
        .collect()
}

fn breathiness(values: &mut [f32], flags: &Flags) {
    let breathiness = flags.breathiness;
    for value in values {
        *value = if breathiness >= 0.0 {
            *value + (1.0 - *value) * breathiness
        } else {
            // Leave the fully aperiodic frames at the noise level from analysis.
            *value + breathiness * *value * (1.0 - *value)
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;
    use std::ffi::OsString;

    fn request(args: &[&str]) -> Request {
        let args: Vec<_> = args.iter().map(OsString::from).collect();
        Request::parse(&args).unwrap()
    }

    #[test]
    fn velocity_changes_the_fixed_region_and_keeps_the_requested_length() {
        let timing = Timing::new(
            RATE,
            &request(&["in.wav", "out.wav", "A4", "200", "", "0", "500", "200"]),
        )
        .unwrap();
        assert_eq!(timing.len(), RATE / 2);
        assert_eq!(timing.sample_at(RATE / 20), (RATE / 10) as f64);
        assert_eq!(timing.sample_at(RATE / 10), (RATE / 5) as f64);
        assert_eq!(timing.sample_at(3 * RATE / 10), (3 * RATE / 5) as f64);
    }

    #[test]
    fn mode2_bend_reaches_the_synthesized_audio() {
        let input: Vec<_> = (0..RATE / 4)
            .map(|sample| 0.25 * (TAU * 220.0 * sample as f32 / RATE as f32).sin())
            .collect();
        let request = request(&[
            "in.wav",
            "out.wav",
            "A4",
            "100",
            "",
            "0",
            "421",
            "0",
            "0",
            "100",
            "0",
            "!120",
            "AA#30#JY#60#",
        ]);
        let timing = Timing::new(input.len(), &request).unwrap();
        let track = Track::analyse(&input, None, 0, RATE);
        let output = render(&input, &track, &timing, &request).unwrap();
        assert_eq!(output.len(), 18_566);
        let power = |start: usize, frequency: f32| {
            let samples = &output[start..start + RATE / 12];
            let (real, imaginary) =
                samples
                    .iter()
                    .enumerate()
                    .fold((0.0, 0.0), |(re, im), (n, &x)| {
                        let (sin, cos) = (TAU * n as f32 * frequency / RATE as f32).sin_cos();
                        (re + x * cos, im + x * sin)
                    });
            real * real + imaginary * imaginary
        };
        let first = RATE / 20;
        let second = RATE / 4;
        let raised = 440.0 * 2.0_f32.sqrt();
        assert!(power(first, 440.0) > 50.0 * power(first, raised));
        assert!(power(second, raised) > 50.0 * power(second, 440.0));
    }
}
