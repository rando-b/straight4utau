//! Signals and measurements shared by the tests.

use std::f32::consts::TAU;

use straight_core::{Frame, Graph, NodeId, SampleTime};

pub(crate) const SAMPLE_RATE: f32 = 48_000.0;

/// White noise in `-amplitude..amplitude`, deterministic.
pub(crate) fn noise(len: usize, amplitude: f32) -> Vec<f32> {
    let mut state = 0x2545_f491u32;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            amplitude * ((state >> 8) as f32 / (1u32 << 23) as f32 - 1.0)
        })
        .collect()
}

/// Level of the formant used by [`voiced`] at a frequency: a single resonance
/// at 1 kHz.
pub(crate) fn formant(freq: f32) -> f32 {
    1.0 / (1.0 + ((freq - 1_000.0) / 200.0).powi(2)) + 0.02
}

/// A voice-like tone: 20 harmonics of a pitch that follows `f0(sample)`,
/// shaped by a formant at 1 kHz. Harmonics peak together once per period.
pub(crate) fn voiced(len: usize, f0: impl Fn(usize) -> f32) -> Vec<f32> {
    let mut phase = 0.0f64;
    (0..len)
        .map(|n| {
            let pitch = f0(n);
            let sample: f64 = (1..=20)
                .map(|k| formant(k as f32 * pitch) as f64 * (k as f64 * phase).cos())
                .sum();
            phase = (phase + std::f64::consts::TAU * pitch as f64 / SAMPLE_RATE as f64)
                % std::f64::consts::TAU;
            (0.2 * sample) as f32
        })
        .collect()
}

/// How much of a steady tone's power sits on the harmonics of `pitch`, in dB
/// over everything in between. Jitter, roughness and a wrong pitch all pull
/// it down. Needs 32768 samples.
pub(crate) fn purity_db(signal: &[f32], pitch: f64) -> f64 {
    const SIZE: usize = 32_768;
    // Blackman-Harris: leakage 92 dB down, main lobe four bins either side.
    let mut work: Vec<f32> = (0..SIZE)
        .map(|n| {
            let x = std::f64::consts::TAU * n as f64 / SIZE as f64;
            let window =
                0.35875 - 0.48829 * x.cos() + 0.14128 * (2.0 * x).cos() - 0.01168 * (3.0 * x).cos();
            (signal[n] as f64 * window) as f32
        })
        .collect();
    let fft = realfft::RealFftPlanner::<f32>::new().plan_fft_forward(SIZE);
    let mut bins = fft.make_output_vec();
    fft.process(&mut work, &mut bins).unwrap();

    let resolution = SAMPLE_RATE as f64 / SIZE as f64;
    let mut on_harmonic = vec![false; bins.len()];
    let mut k = 1.0;
    while k * pitch < SAMPLE_RATE as f64 / 2.0 {
        let centre = (k * pitch / resolution).round() as usize;
        let last = (centre + 5).min(bins.len() - 1);
        on_harmonic[centre.saturating_sub(5)..=last].fill(true);
        k += 1.0;
    }
    let (mut tone, mut rest) = (0.0f64, 0.0f64);
    for (bin, value) in bins.iter().enumerate() {
        let power = value.norm_sqr() as f64;
        if on_harmonic[bin] {
            tone += power
        } else {
            rest += power
        }
    }
    10.0 * (tone / rest).log10()
}

pub(crate) fn rms(signal: &[f32]) -> f64 {
    (signal.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / signal.len() as f64).sqrt()
}

/// Pitch of a steady tone, from the autocorrelation peak between `lo` and
/// `hi` Hz.
pub(crate) fn measure_f0(signal: &[f32], lo: f32, hi: f32) -> f32 {
    let (shortest, longest) = ((SAMPLE_RATE / hi) as usize, (SAMPLE_RATE / lo) as usize);
    let window = signal.len() - longest - 1;
    let correlation = |lag: usize| -> f64 {
        (0..window)
            .map(|i| signal[i] as f64 * signal[i + lag] as f64)
            .sum()
    };
    let scores: Vec<f64> = (shortest - 1..=longest + 1).map(correlation).collect();
    let best = (1..scores.len() - 1)
        .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
        .unwrap();
    let (a, b, c) = (scores[best - 1], scores[best], scores[best + 1]);
    let lag = (shortest - 1 + best) as f64 + 0.5 * (a - c) / (a - 2.0 * b + c);
    SAMPLE_RATE / lag as f32
}

/// Magnitude of one frequency component of a signal.
pub(crate) fn level_at(signal: &[f32], freq: f32) -> f64 {
    let step = (TAU * freq / SAMPLE_RATE) as f64;
    let (mut re, mut im) = (0.0f64, 0.0f64);
    for (n, &x) in signal.iter().enumerate() {
        re += x as f64 * (step * n as f64).cos();
        im += x as f64 * (step * n as f64).sin();
    }
    re.hypot(im) / signal.len() as f64
}

/// Feed a graph `chunk` samples of audio at a time, together with every F0
/// frame the audio has reached, calling `after_each` after each piece, and
/// finish it.
pub(crate) fn feed(
    g: &mut Graph,
    (audio_in, f0_in): (NodeId, NodeId),
    audio: &[f32],
    f0: &[(SampleTime, f32)],
    chunk: usize,
    mut after_each: impl FnMut(&mut Graph, usize),
) {
    let (mut pushed, mut next) = (0, 0);
    for block in audio.chunks(chunk) {
        g.push(audio_in, Frame::audio(pushed as SampleTime, block.to_vec()))
            .unwrap();
        pushed += block.len();
        while next < f0.len() && f0[next].0 < pushed as SampleTime {
            g.push(f0_in, Frame::scalar(f0[next].0, f0[next].1))
                .unwrap();
            next += 1;
        }
        g.advance(f0_in, pushed as SampleTime).unwrap();
        g.run();
        after_each(g, pushed);
    }
    g.finish();
}

/// F0 frames every 10 ms at 48 kHz, each in the middle of its slice, with
/// the pitch `f0(sample)`.
pub(crate) fn track(len: usize, f0: impl Fn(usize) -> f32) -> Vec<(SampleTime, f32)> {
    (0..len / 480)
        .map(|m| ((240 + 480 * m) as SampleTime, f0(240 + 480 * m)))
        .collect()
}
