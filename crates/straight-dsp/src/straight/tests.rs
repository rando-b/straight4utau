use straight_core::{Frame, Graph, Payload, SampleTime, StreamType, collect_audio};

use super::{StraightAperiodicity, StraightSpectrum, StraightSynth, optimum_smoothing};
use crate::testing::{
    SAMPLE_RATE, feed, formant, level_at, measure_f0, noise, purity_db, rms, track, voiced,
};
use crate::{Highpass, InterpolatePitch, map_scalar};

/// F0 frames every millisecond at 48 kHz, each in the middle of its slice.
fn dense_track(len: usize, f0: impl Fn(usize) -> f32) -> Vec<(SampleTime, f32)> {
    (0..len / 48)
        .map(|m| ((24 + 48 * m) as SampleTime, f0(24 + 48 * m)))
        .collect()
}

/// Harmonics of equal amplitude up to nine tenths of the band, all at
/// their peak together once per period.
fn pulses(len: usize, f0: f64, amplitude: f64) -> Vec<f32> {
    let count = (0.45 * SAMPLE_RATE as f64 / f0) as usize;
    (0..len)
        .map(|n| {
            let phase = std::f64::consts::TAU * f0 * n as f64 / SAMPLE_RATE as f64;
            (1..=count)
                .map(|k| amplitude * (k as f64 * phase).cos())
                .sum::<f64>() as f32
        })
        .collect()
}

fn vectors(frames: Vec<Frame>, times: &[(SampleTime, f32)]) -> Vec<Vec<f32>> {
    assert_eq!(frames.len(), times.len());
    frames
        .into_iter()
        .zip(times)
        .map(|(frame, &(time, _))| {
            assert_eq!(frame.time, time);
            match frame.payload {
                Payload::Vector(values) => values,
                _ => panic!("not a vector frame"),
            }
        })
        .collect()
}

fn envelope(audio: &[f32], f0: &[(SampleTime, f32)], chunk: usize) -> Vec<Vec<f32>> {
    let mut g = Graph::new(SAMPLE_RATE as f64);
    let audio_in = g.input("audio", StreamType::Audio);
    let f0_in = g.input("f0", StreamType::Scalar);
    let spectrum = g.add(StraightSpectrum::new());
    let out = g.output("envelope", StreamType::Vector);
    g.connect(audio_in, "out", spectrum, "audio").unwrap();
    g.connect(f0_in, "out", spectrum, "f0").unwrap();
    g.connect(spectrum, "envelope", out, "in").unwrap();
    let mut frames = Vec::new();
    feed(&mut g, (audio_in, f0_in), audio, f0, chunk, |g, _| {
        frames.extend(g.take(out).unwrap());
    });
    frames.extend(g.take(out).unwrap());
    vectors(frames, f0)
}

#[test]
fn smoothing_weights_are_those_of_the_original() {
    // Worked out apart from this code, with a linear algebra library.
    let expected = [1.09735468, -0.23636187, 0.05035081, -0.01072454];
    let ours = optimum_smoothing();
    println!("smoothing weights: {ours:?}");
    for (a, b) in ours.iter().zip(expected) {
        assert!((a - b).abs() < 1e-7, "{a} is not {b}");
    }
}

const BINS: usize = 2_049;

fn hz(bin: usize) -> f64 {
    bin as f64 * SAMPLE_RATE as f64 / 4_096.0
}

fn db(ratio: f64) -> f64 {
    10.0 * ratio.log10()
}

#[test]
fn envelope_of_even_harmonics_is_flat_and_at_their_level() {
    for f0 in [70.0f64, 110.0, 163.7, 220.0, 440.0, 880.0] {
        let audio = pulses(24_000, f0, 0.01);
        let track = dense_track(audio.len(), |_| f0 as f32);
        let frames = envelope(&audio, &track, 4_800);
        // A harmonic of amplitude a at a period of N samples reads a²N/4.
        let expected = 0.01f64.powi(2) * SAMPLE_RATE as f64 / f0 / 4.0;
        let (mut sum, mut lo, mut hi, mut count) = (0.0, f64::MAX, f64::MIN, 0);
        for frame in &frames[150..350] {
            assert_eq!(frame.len(), BINS);
            for bin in (0..BINS).filter(|&b| hz(b) > 2.0 * f0 && hz(b) < 18_000.0) {
                let level = db(frame[bin] as f64 / expected);
                sum += level;
                lo = lo.min(level);
                hi = hi.max(level);
                count += 1;
            }
        }
        let mean = sum / count as f64;
        println!("harmonics at {f0} Hz: {mean:+.3} dB on average, {lo:+.3} to {hi:+.3}");
        assert!(mean.abs() < 0.1, "{f0} Hz: {mean:+.3} dB");
        assert!(lo > -0.5 && hi < 0.5, "{f0} Hz: {lo:+.3} to {hi:+.3} dB");
    }
}

#[test]
fn envelope_of_noise_is_at_its_power() {
    let audio = noise(96_000, 0.1);
    let variance = 0.1f64.powi(2) / 3.0;
    let track = dense_track(audio.len(), |_| 0.0);
    let frames = envelope(&audio, &track, 4_800);
    let mut mean = vec![0.0f64; BINS];
    for frame in &frames[100..1_900] {
        for (slot, &value) in mean.iter_mut().zip(frame) {
            *slot += value as f64 / 1_800.0;
        }
    }
    for (from, to) in [(80.0, 300.0), (300.0, 3_000.0), (3_000.0, 23_000.0)] {
        let band: Vec<f64> = (0..BINS)
            .filter(|&b| hz(b) >= from && hz(b) < to)
            .map(|b| mean[b])
            .collect();
        let level = db(band.iter().sum::<f64>() / band.len() as f64 / variance);
        println!("noise, {from} to {to} Hz: {level:+.3} dB");
        assert!(level.abs() < 0.3, "{from} to {to} Hz: {level:+.3} dB");
    }
}

/// A voice with vibrato that gives way to noise, and its pitch.
fn voice_then_noise(len: usize) -> (Vec<f32>, impl Fn(usize) -> f32) {
    let turn = len * 2 / 3;
    let f0 = move |n: usize| {
        if n < turn {
            220.0 * (1.0 + 0.06 * (std::f32::consts::TAU * 6.0 * n as f32 / SAMPLE_RATE).sin())
        } else {
            0.0
        }
    };
    let voice = voiced(len, |n| f0(n).max(1.0));
    let hiss = noise(len, 0.05);
    let audio = (0..len)
        .map(|n| {
            if n < turn {
                voice[n] + 0.02 * hiss[n]
            } else {
                hiss[n]
            }
        })
        .collect();
    (audio, f0)
}

#[test]
fn envelope_does_not_depend_on_how_input_is_chunked() {
    let (audio, f0) = voice_then_noise(36_000);
    let track = dense_track(audio.len(), f0);
    let whole = envelope(&audio, &track, 36_000);
    assert_eq!(whole, envelope(&audio, &track, 4_800));
    assert_eq!(whole, envelope(&audio, &track, 331));
}

#[test]
fn a_burst_among_quiet_is_not_spread_over_its_frame() {
    // Noise with 4 ms of louder noise in it, at half a second: 50 dB
    // louder, and 20 dB.
    for quiet in [0.001f32, 0.03] {
        let loud = noise(48_000, 0.3);
        let audio: Vec<f32> = (0..48_000)
            .map(|n| {
                if (24_000..24_192).contains(&n) {
                    loud[n]
                } else {
                    loud[n] * quiet / 0.3
                }
            })
            .collect();
        let step = 20.0 * f64::from(0.3 / quiet).log10();
        let track = dense_track(audio.len(), |_| 0.0);
        let frames = envelope(&audio, &track, 4_800);
        let level = |ms: usize| {
            let frame = &frames[ms];
            db(frame.iter().map(|&v| v as f64).sum::<f64>() / frame.len() as f64)
        };
        let floor = (300..400).map(level).sum::<f64>() / 100.0;
        let over = |ms: usize| level(ms) - floor;
        println!(
            "a burst {step:.1} dB over the quiet reads {:+.1} dB; 15 ms before {:+.1}, \
             10 ms before {:+.1}, 10 ms after {:+.1}, 20 ms after {:+.1}",
            over(502),
            over(485),
            over(490),
            over(510),
            over(520)
        );
        // It reads as loud as it is,
        assert!((over(502) - step).abs() < 1.0);
        // nothing of it is there 15 ms before or 20 ms after, though the
        // frame takes in 40 ms either side,
        for ms in (440..=485).chain(520..560) {
            assert!(over(ms).abs() < 1.5, "{ms} ms: {:+.1} dB", over(ms));
        }
        // and 10 ms either side it is at least 35 dB down, or down to
        // the quiet.
        for ms in [490, 510] {
            assert!(
                over(ms) < (step - 35.0).max(1.0),
                "{ms} ms: {:+.1} dB",
                over(ms)
            );
        }
        // What follows it is not swallowed for longer than it would be
        // masked.
        for ms in 508..520 {
            assert!(over(ms) > -12.0, "{ms} ms: {:+.1} dB", over(ms));
        }
    }
}

fn aperiodicity(
    audio: &[f32],
    f0: &[(SampleTime, f32)],
    chunk: usize,
    published: bool,
) -> Vec<Vec<f32>> {
    let mut g = Graph::new(SAMPLE_RATE as f64);
    let audio_in = g.input("audio", StreamType::Audio);
    let f0_in = g.input("f0", StreamType::Scalar);
    let block = if published {
        StraightAperiodicity::new().published()
    } else {
        StraightAperiodicity::new()
    };
    let block = g.add(block);
    let out = g.output("aperiodicity", StreamType::Vector);
    g.connect(audio_in, "out", block, "audio").unwrap();
    g.connect(f0_in, "out", block, "f0").unwrap();
    g.connect(block, "aperiodicity", out, "in").unwrap();
    let mut frames = Vec::new();
    feed(&mut g, (audio_in, f0_in), audio, f0, chunk, |g, _| {
        frames.extend(g.take(out).unwrap());
    });
    frames.extend(g.take(out).unwrap());
    vectors(frames, f0)
}

/// Frames every five milliseconds.
fn sparse_track(len: usize, f0: impl Fn(usize) -> f32) -> Vec<(SampleTime, f32)> {
    (0..len / 240)
        .map(|m| ((120 + 240 * m) as SampleTime, f0(120 + 240 * m)))
        .collect()
}

/// Mean over frames and frequency, up to 300 Hz, 1, 4, 10 and 20 kHz.
fn band_means(frames: &[Vec<f32>]) -> Vec<f64> {
    [
        (0.0, 300.0),
        (300.0, 1_000.0),
        (1_000.0, 4_000.0),
        (4_000.0, 10_000.0),
        (10_000.0, 20_000.0),
    ]
    .iter()
    .map(|&(from, to)| {
        let (mut sum, mut count) = (0.0, 0);
        for frame in frames {
            for bin in (0..frame.len()).filter(|&b| hz(b) >= from && hz(b) < to) {
                sum += frame[bin] as f64;
                count += 1;
            }
        }
        sum / count as f64
    })
    .collect()
}

#[test]
fn a_voice_without_noise_has_no_aperiodicity() {
    for f0 in [80.0f64, 220.0, 600.0] {
        let audio = pulses(48_000, f0, 0.01);
        let track = sparse_track(audio.len(), |_| f0 as f32);
        let frames = aperiodicity(&audio, &track, 4_800, false);
        let means = band_means(&frames[40..160]);
        println!("harmonics at {f0} Hz: {means:.3?}");
        assert!(
            means.iter().all(|&share| share < 0.02),
            "{f0} Hz: {means:.3?}"
        );
    }
    // A voice with vibrato, as far up as it has harmonics.
    let f0 = |n: usize| {
        220.0 * (1.0 + 0.06 * (std::f32::consts::TAU * 6.0 * n as f32 / SAMPLE_RATE).sin())
    };
    let audio = voiced(48_000, f0);
    let track = sparse_track(audio.len(), f0);
    let frames = aperiodicity(&audio, &track, 4_800, false);
    let means = band_means(&frames[40..160]);
    println!("a voice with vibrato: {means:.3?}");
    assert!(means[..3].iter().all(|&share| share < 0.02), "{means:.3?}");
}

#[test]
fn noise_added_to_a_voice_is_found_for_what_it_is() {
    for f0 in [80.0f64, 150.0, 400.0, 600.0] {
        let audio = pulses(48_000, f0, 0.01);
        let track = sparse_track(audio.len(), |_| f0 as f32);
        let harmonic = 0.01f64.powi(2) * SAMPLE_RATE as f64 / f0 / 4.0;
        for sigma in [0.003f32, 0.01, 0.03, 0.1, 0.3] {
            let hiss = noise(audio.len(), sigma * 3f32.sqrt());
            let mixed: Vec<f32> = audio.iter().zip(&hiss).map(|(a, b)| a + b).collect();
            // The share of the amplitude that is noise, at any frequency.
            let truth = (f64::from(sigma).powi(2) / (harmonic + f64::from(sigma).powi(2))).sqrt();
            let found = band_means(&aperiodicity(&mixed, &track, 4_800, false)[40..160]);
            let published = band_means(&aperiodicity(&mixed, &track, 4_800, true)[40..160]);
            println!(
                "{f0} Hz, noise share {truth:.3}: found {found:.3?}, as published {published:.3?}"
            );
            // Above the first harmonics, where it is measured rather
            // than held.
            for (&ours, &theirs) in found[1..].iter().zip(&published[1..]) {
                if truth < 0.7 {
                    assert!(
                        (ours - truth).abs() < 0.07,
                        "{f0} Hz: {ours:.3} for {truth:.3}"
                    );
                } else {
                    assert!(
                        ours > 0.75 && ours < truth + 0.1,
                        "{f0} Hz: {ours:.3} for {truth:.3}"
                    );
                }
                // The scale of the original reads noise low.
                if truth > 0.1 {
                    assert!(theirs < 0.85 * truth, "{f0} Hz: {theirs:.3} for {truth:.3}");
                    assert!(theirs > 0.6 * truth, "{f0} Hz: {theirs:.3} for {truth:.3}");
                }
            }
        }
    }
}

#[test]
fn noise_taken_for_a_voice_is_all_noise() {
    let hiss = noise(48_000, 0.1);
    let track = sparse_track(hiss.len(), |n| if n < 36_000 { 200.0 } else { 0.0 });
    let frames = aperiodicity(&hiss, &track, 4_800, false);
    let means = band_means(&frames[20..140]);
    println!("noise called 200 Hz: {means:.3?}");
    assert!(means.iter().all(|&share| share > 0.78), "{means:.3?}");
    // The scale of the original calls it two thirds noise.
    let published = band_means(&aperiodicity(&hiss, &track, 4_800, true)[20..140]);
    println!("as published: {published:.3?}");
    assert!(published.iter().all(|&share| share > 0.6 && share < 0.76));
    // Where no pitch is given there is nothing to measure.
    for frame in &frames[151..] {
        assert_eq!(frame.len(), BINS);
        assert!(frame.iter().all(|&share| share == 1.0));
    }
}

#[test]
fn aperiodicity_does_not_depend_on_how_input_is_chunked() {
    let (audio, f0) = voice_then_noise(36_000);
    let track = sparse_track(audio.len(), f0);
    let whole = aperiodicity(&audio, &track, 36_000, false);
    assert_eq!(whole, aperiodicity(&audio, &track, 4_800, false));
    assert_eq!(whole, aperiodicity(&audio, &track, 331, false));
}

/// Analyse, scale the pitch by `pitch`, and synthesise, the way the
/// original does: the envelope every millisecond, the aperiodicity every
/// five.
fn vocode(
    audio: &[f32],
    f0: &[(SampleTime, f32)],
    chunk: usize,
    pitch: f32,
    published: bool,
) -> Vec<f32> {
    let mut g = Graph::new(SAMPLE_RATE as f64);
    let audio_in = g.input("audio", StreamType::Audio);
    let f0_in = g.input("f0", StreamType::Scalar);
    let highpass = g.add(Highpass::new(70.0));
    let dense = g.add(InterpolatePitch::every(0.001));
    let sparse = g.add(InterpolatePitch::every(0.005));
    let spectrum = g.add(StraightSpectrum::new());
    let aperiodicity = g.add(StraightAperiodicity::new());
    let shift = g.add(map_scalar(move |_, hz| hz * pitch));
    let synth = if published {
        StraightSynth::new().published()
    } else {
        StraightSynth::new()
    };
    let synth = g.add(synth);
    let out = g.output("out", StreamType::Audio);
    g.connect(audio_in, "out", highpass, "in").unwrap();
    g.connect(f0_in, "out", dense, "in").unwrap();
    g.connect(f0_in, "out", sparse, "in").unwrap();
    g.connect(highpass, "out", spectrum, "audio").unwrap();
    g.connect(dense, "out", spectrum, "f0").unwrap();
    g.connect(audio_in, "out", aperiodicity, "audio").unwrap();
    g.connect(sparse, "out", aperiodicity, "f0").unwrap();
    g.connect(dense, "out", shift, "in").unwrap();
    g.connect(shift, "out", synth, "f0").unwrap();
    g.connect(spectrum, "envelope", synth, "envelope").unwrap();
    g.connect(aperiodicity, "aperiodicity", synth, "aperiodicity")
        .unwrap();
    g.connect(synth, "out", out, "in").unwrap();
    assert!(g.realtime());
    let latency = g.latency();

    let (mut frames, mut emitted) = (Vec::new(), 0);
    feed(&mut g, (audio_in, f0_in), audio, f0, chunk, |g, pushed| {
        for frame in g.take(out).unwrap() {
            if let Payload::Audio(samples) = &frame.payload {
                emitted += samples.len();
            }
            frames.push(frame);
        }
        assert!(
            emitted + latency >= pushed,
            "after {pushed} samples in, only {emitted} out: more than the declared latency {latency}"
        );
    });
    frames.extend(g.take(out).unwrap());
    let (start, audio) = collect_audio(&frames);
    assert_eq!(start, 0);
    audio
}

#[test]
fn a_voice_keeps_its_level_and_formant_at_any_pitch() {
    // The higher the voice, the less its harmonics show of a formant
    // 400 Hz wide: at 110 Hz the envelope has all of it, at 440 Hz a
    // harmonic either side.
    for (f0, formant_within, level_within) in [(110.0f32, 0.3, 0.3), (220.0, 1.6, 0.4)] {
        let audio = voiced(72_000, |_| f0);
        let frames = track(audio.len(), |_| f0);
        for pitch in [1.0f32, 1.5, 0.75] {
            let out = vocode(&audio, &frames, 4_800, pitch, false);
            assert_eq!(out.len(), audio.len());
            let (a, b) = (&audio[24_000..60_000], &out[24_000..60_000]);
            let level = 20.0 * (rms(b) / rms(a)).log10();
            let measured = measure_f0(b, f0 * pitch * 0.8, f0 * pitch * 1.25);
            let purity = purity_db(b, (f0 * pitch) as f64);
            // The harmonic nearest the formant, against what the formant
            // has there. Fewer harmonics carry the same power, each of
            // them more.
            let k = (1_000.0 / (f0 * pitch)).round();
            let there = k * f0 * pitch;
            let expected = 0.2 * formant(there) as f64 / 2.0 * f64::from(pitch).sqrt();
            let at = 20.0 * (level_at(b, there) / expected).log10();
            println!(
                "voice at {f0} Hz x {pitch}: level {level:+.2} dB, pitch {measured:.2} Hz, \
                 purity {purity:.1} dB, harmonic at {there} Hz {at:+.2} dB against the formant"
            );
            assert!(
                level.abs() < level_within,
                "{f0} Hz x {pitch}: {level:+.2} dB"
            );
            assert!((measured / (f0 * pitch) - 1.0).abs() < 2e-4);
            assert!(purity > 35.0, "{f0} Hz x {pitch}: purity {purity:.1} dB");
            assert!(
                at.abs() < formant_within,
                "{f0} Hz x {pitch}: formant {at:+.2} dB"
            );
        }
    }
    // A high voice comes back as it went in.
    let audio = voiced(72_000, |_| 440.0);
    let out = vocode(&audio, &track(audio.len(), |_| 440.0), 4_800, 1.0, false);
    let (a, b) = (&audio[24_000..60_000], &out[24_000..60_000]);
    let level = 20.0 * (rms(b) / rms(a)).log10();
    let purity = purity_db(b, 440.0);
    println!("voice at 440 Hz: level {level:+.2} dB, purity {purity:.1} dB");
    assert!(level.abs() < 1.5 && purity > 40.0);
    assert!((measure_f0(b, 350.0, 550.0) / 440.0 - 1.0).abs() < 2e-4);
}

#[test]
fn noise_comes_back_as_noise() {
    let hiss = noise(72_000, 0.1);
    let a = &hiss[24_000..60_000];
    let itself = purity_db(a, 200.0);
    let unvoiced = track(hiss.len(), |_| 0.0);
    let out = vocode(&hiss, &unvoiced, 4_800, 1.0, false);
    let level = 20.0 * (rms(&out[24_000..60_000]) / rms(a)).log10();
    println!("noise: level {level:+.2} dB");
    assert!(level.abs() < 0.3);
    // Called a voice, it is still not given a pitch.
    let called = track(hiss.len(), |_| 200.0);
    let out = vocode(&hiss, &called, 4_800, 1.0, false);
    let level = 20.0 * (rms(&out[24_000..60_000]) / rms(a)).log10();
    let purity = purity_db(&out[24_000..60_000], 200.0);
    println!(
        "noise called 200 Hz: level {level:+.2} dB, purity {purity:.1} dB (itself {itself:.1})"
    );
    assert!(level.abs() < 0.8);
    assert!(purity < itself + 3.5, "purity {purity:.1} dB");
}

#[test]
fn synthesis_does_not_depend_on_how_input_is_chunked() {
    let (audio, f0) = voice_then_noise(48_000);
    let frames = track(audio.len(), f0);
    let whole = vocode(&audio, &frames, 48_000, 1.2, false);
    assert!(rms(&whole[8_000..28_000]) > 0.01 && rms(&whole[36_000..44_000]) > 0.01);
    assert!(whole == vocode(&audio, &frames, 4_800, 1.2, false));
    assert!(whole == vocode(&audio, &frames, 997, 1.2, false));
}

#[test]
fn scatter_of_the_original_blurs_the_top_harmonics() {
    let audio = pulses(72_000, 220.0, 0.005);
    let frames = track(audio.len(), |_| 220.0);
    let ours = vocode(&audio, &frames, 4_800, 1.0, false);
    let theirs = vocode(&audio, &frames, 4_800, 1.0, true);
    let (source, a, b) = (
        &audio[24_000..60_000],
        &ours[24_000..60_000],
        &theirs[24_000..60_000],
    );
    // As loud either way,
    let level = 20.0 * (rms(b) / rms(a)).log10();
    println!("published against ours: level {level:+.2} dB");
    assert!(level.abs() < 0.2);
    // but with every pulse delayed by its own random amount above 4 kHz,
    // the harmonics up there stop being harmonics.
    for harmonic in [5.0f32, 10.0, 17.0, 21.0, 30.0, 40.0, 60.0] {
        let hz = 220.0 * harmonic;
        let against = |signal: &[f32]| 20.0 * (level_at(signal, hz) / level_at(source, hz)).log10();
        println!(
            "{hz} Hz: ours {:+.2} dB against the source, published {:+.2}",
            against(a),
            against(b)
        );
        assert!(against(a).abs() < 0.2);
        if hz < 3_800.0 {
            assert!(against(b).abs() < 0.2);
        } else if hz > 6_000.0 {
            assert!(against(b) < -5.0);
        }
    }
    let (clean, blurred) = (purity_db(a, 220.0), purity_db(b, 220.0));
    println!("purity: ours {clean:.1} dB, published {blurred:.1} dB");
    assert!(clean > 20.0 && blurred < 0.0);
}
