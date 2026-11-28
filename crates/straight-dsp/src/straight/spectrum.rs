use std::f64::consts::{PI, TAU};

use realfft::num_complex::Complex;
use straight_core::{Block, BlockSpec, Context, Io, Payload, PortSpec, SampleTime, StreamType};

use super::{ETA, HALF_FRAME, PC, envelope_size, lifter, optimum_smoothing, sigmoid, sinc2};
use crate::analysis::{FrameAnalysis, PerFrame, Source};
use crate::filter::Butterworth;
use crate::spectral::Fft;

/// The pitch unvoiced frames are analysed at, in Hz.
const UNVOICED_F0: f64 = 160.0;
/// Pitch periods either side of its middle that the window covers.
const WINDOW_REACH: f64 = 2.6;
/// Points of the window's table per pitch period.
const WINDOW_STEPS: usize = 256;
/// Share of the second window, the one that fills the gaps the first
/// leaves between pitch pulses.
const COMPLEMENT: f64 = 0.36;
/// How much of the detail lost to the window's length is put back.
const SHARPEN: f64 = 0.2;
/// What the envelope of a periodic sound comes out at, over the power that
/// white noise as loud as it would have.
const VOICED_LEVEL: f64 = 0.919_4;
/// The same for noise analysed as an unvoiced frame.
const UNVOICED_LEVEL: f64 = 1.0;

/// The spectral envelope of STRAIGHT (Kawahara et al., 1999): the shape of
/// a voice's spectrum with neither the harmonic comb nor the ripple that
/// the position of the pitch pulses under the window leaves.
///
/// Inputs are the audio and its F0 track (Hz, 0 for unvoiced). For every F0
/// frame it emits, at the same time, a vector with the power of the
/// envelope from 0 Hz to Nyquist, on the scale
/// WORLD's CheapTrick uses: the power white noise as loud
/// would have. The original takes a frame every millisecond.
///
/// The window is as long as the pitch asks, two periods and a little, and a
/// second window that looks between the pulses the first is centred on
/// takes away the dependence on where the pulses fall. The spectrum is
/// smoothed over one harmonic spacing by a kernel that undoes the blur of
/// the window, so the envelope passes through the harmonics instead of
/// under them.
///
/// Where there is no pitch, the loudness of a frame follows the audio
/// millisecond by millisecond wherever it changes abruptly, so the burst
/// of a consonant is not smeared over the length of the window.
///
/// The audio should have nothing below the voice in it: the original
/// removes everything under 70 Hz first, which [`Highpass`](crate::Highpass)
/// does.
pub struct StraightSpectrum {
    inner: PerFrame<Core>,
}

impl StraightSpectrum {
    pub fn new() -> Self {
        StraightSpectrum {
            inner: PerFrame::new(Core {
                sample_rate: 0.0,
                half: 0,
                table: window_table(),
                smoothing: [0.0; 3],
                sharpen: 0.0,
                safeguard: Vec::new(),
                fft: Fft::new(2),
                time: Vec::new(),
                freq: Vec::new(),
                other: Vec::new(),
                segment: Vec::new(),
                window: Vec::new(),
                power: Vec::new(),
                level: Vec::new(),
                ratio: Vec::new(),
                work: Vec::new(),
                timing: None,
            }),
        }
    }
}

impl Default for StraightSpectrum {
    fn default() -> Self {
        Self::new()
    }
}

/// The analysis window for a pitch of one, from its middle outwards:
/// a bell, `exp(-pi (x / ETA)^2)`, spread by a triangle one period either
/// side. `WINDOW_STEPS` values per period.
fn window_table() -> Vec<f64> {
    // The original cuts the bell where its 80 ms frame ends at 40 Hz.
    let bell = |x: f64| {
        if x.abs() <= WINDOW_REACH - 1.0 {
            (-PI * (x / ETA).powi(2)).exp()
        } else {
            0.0
        }
    };
    let steps = WINDOW_STEPS as i64;
    (0..=(WINDOW_REACH * WINDOW_STEPS as f64).ceil() as i64)
        .map(|i| {
            (-steps..=steps)
                .map(|j| {
                    let triangle = 1.0 - (j as f64 / steps as f64).abs();
                    triangle * bell((i - j) as f64 / steps as f64)
                })
                .sum()
        })
        .collect()
}

/// What tells the loudness of an unvoiced frame from moment to moment.
struct Timing {
    /// Keeps what is above 300 Hz: the sound whose loudness is followed.
    body: Butterworth,
    /// Keeps what is above 3 kHz: where a burst shows.
    air: Butterworth,
    /// What a sample's power is worth one sample later.
    decay: f64,
    /// One millisecond of raised cosine.
    hann: Vec<f64>,
    /// The analysis window of an unvoiced frame, squared, as seen through
    /// `hann`: `kernel[j]` weighs the sample `reach` before the frame's
    /// middle plus `j`.
    kernel: Vec<f64>,
    reach: usize,
    /// Samples in a millisecond.
    step: f64,
    /// Fifteen milliseconds of raised cosine, summing to one.
    impact: [f64; 15],
    followed: Vec<f64>,
    shown: Vec<f64>,
}

struct Core {
    sample_rate: f64,
    /// Samples in half a frame.
    half: usize,
    table: Vec<f64>,
    /// Weights of the smoothing kernel at 0, 1 and 2 harmonic spacings.
    smoothing: [f64; 3],
    /// How fast the gain on fine detail grows with its fineness.
    sharpen: f64,
    /// Lifter that takes out the very finest detail, where the smoothing
    /// kernels would otherwise let rounding noise through.
    safeguard: Vec<f64>,
    fft: Fft,
    time: Vec<f64>,
    freq: Vec<Complex<f64>>,
    other: Vec<Complex<f64>>,
    segment: Vec<f64>,
    window: Vec<f64>,
    power: Vec<f64>,
    level: Vec<f64>,
    ratio: Vec<f64>,
    work: Vec<f64>,
    timing: Option<Timing>,
}

impl Core {
    /// Fill `self.window` with the window for `pitch`, of unit energy, and
    /// return the range of samples it is not zero in.
    fn window_for(&mut self, pitch: f64) -> (usize, usize) {
        let middle = self.half as f64 - 1.0;
        let per_sample = pitch / self.sample_rate;
        let reach = (WINDOW_REACH / per_sample).ceil() as usize;
        let lo = (self.half - 1).saturating_sub(reach);
        let hi = (self.half + reach).min(self.window.len());
        let last = (self.table.len() - 1) as f64;
        let mut energy = 0.0;
        for i in lo..hi {
            let position = ((i as f64 - middle) * per_sample).abs() * WINDOW_STEPS as f64;
            let value = if position >= last {
                0.0
            } else {
                let base = position as usize;
                self.table[base]
                    + (self.table[base + 1] - self.table[base]) * (position - base as f64)
            };
            self.window[i] = value;
            energy += value * value;
        }
        let norm = energy.sqrt();
        self.window[lo..hi].iter_mut().for_each(|w| *w /= norm);
        (lo, hi)
    }

    /// How much louder or softer than its window makes it an unvoiced frame
    /// is, by the audio in `self.segment`: 1 where the sound is steady,
    /// and the loudness of the moment over that of the window around it
    /// where the sound changes abruptly.
    fn moment(&mut self) -> f64 {
        let timing = self.timing.as_mut().expect("prepared");
        let middle = self.half - 1;
        timing.body.reset();
        timing.air.reset();
        let (mut followed, mut shown) = (0.0, 0.0);
        for (i, &x) in self.segment.iter().enumerate() {
            followed = timing.decay * followed + timing.body.run(x).powi(2);
            shown = timing.decay * shown + timing.air.run(x).powi(2);
            timing.followed[i] = followed;
            timing.shown[i] = shown;
        }
        let hann = &timing.hann;
        let fast = |tape: &[f64], at: usize| -> f64 {
            hann.iter()
                .enumerate()
                .map(|(back, weight)| weight * tape[at - back])
                .sum()
        };

        // How much the top of the spectrum changes from one millisecond to
        // the next, against how much of it there is.
        let at = |k: i32| (middle as f64 + f64::from(k) * timing.step).round() as usize;
        let mut powers = [0.0f64; 16];
        for (slot, k) in powers.iter_mut().zip(-7..=8) {
            *slot = fast(&timing.shown, at(k));
        }
        let (mut present, mut change) = (0.0, 0.0);
        for (i, weight) in timing.impact.iter().enumerate() {
            present += weight * powers[i];
            change += weight * (powers[i + 1] - powers[i]).powi(2);
        }
        if present <= 0.0 {
            return 1.0;
        }
        let abrupt = sigmoid(((change.sqrt() / present).sqrt() - 0.75) * 20.0);

        let now = fast(&timing.followed, middle);
        let first = middle - timing.reach;
        let around: f64 = timing
            .kernel
            .iter()
            .zip(&timing.followed[first..])
            .map(|(weight, power)| weight * power)
            .sum();
        if around <= 0.0 {
            return 1.0;
        }
        abrupt * now / around + (1.0 - abrupt)
    }
}

impl FrameAnalysis for Core {
    fn name(&self) -> &'static str {
        "straight_spectrum"
    }

    fn outputs(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("envelope", StreamType::Vector)]
    }

    fn prepare(&mut self, sample_rate: f64) {
        self.sample_rate = sample_rate;
        self.half = (HALF_FRAME * sample_rate).round() as usize;
        let frame = 2 * self.half;
        let size = envelope_size(sample_rate);
        let bins = size / 2 + 1;
        self.fft = Fft::new(size);
        self.time = vec![0.0; size];
        self.freq = vec![Complex::default(); bins];
        self.other = vec![Complex::default(); bins];
        self.segment = vec![0.0; frame];
        self.window = vec![0.0; frame];
        self.power = vec![0.0; bins];
        self.level = vec![0.0; bins];
        self.ratio = vec![0.0; bins];
        self.safeguard = (0..bins)
            .map(|q| sigmoid(((size / 2 - q) as f64 - size as f64 / 30.0) / 2.0))
            .collect();

        let weights = optimum_smoothing();
        self.smoothing = [weights[0], weights[1], weights[2]];
        // The same kernel as a sum of splines, which tells how much it
        // blurs.
        let b4 = 4.0 * weights[3];
        let b3 = 3.0 * (weights[2] - b4 / 2.0);
        let b2 = 2.0 * (weights[1] - 2.0 / 3.0 * b3 - 3.0 / 4.0 * b4);
        let b1 = weights[0] - b2 - b3 - b4;
        self.sharpen =
            SHARPEN * (PI / (ETA * ETA) + PI * PI / 3.0 * (b1 + 4.0 * b2 + 9.0 * b3 + 16.0 * b4));

        // What follows the loudness of unvoiced frames.
        let step = sample_rate / 1_000.0;
        let length = step.round() as usize;
        let hann: Vec<f64> = (1..=length)
            .map(|j| 0.5 - 0.5 * (TAU * j as f64 / (length + 1) as f64).cos())
            .collect();
        let (lo, hi) = self.window_for(UNVOICED_F0);
        let middle = self.half - 1;
        let reach = middle - lo + length - 1;
        let kernel: Vec<f64> = (0..reach + hi - middle)
            .map(|j| {
                // The sample `j - reach` from the middle is seen by every
                // reading that the raised cosine lets reach back to it.
                (0..length)
                    .filter_map(|back| {
                        let index = (middle + j + back).checked_sub(reach)?;
                        (index >= lo && index < hi).then(|| hann[back] * self.window[index].powi(2))
                    })
                    .sum::<f64>()
            })
            .collect();
        let total: f64 = hann.iter().sum();
        let mut impact = [0.0; 15];
        for (j, weight) in impact.iter_mut().enumerate() {
            *weight = (0.5 - 0.5 * (TAU * (j + 1) as f64 / 16.0).cos()) / 8.0;
        }
        self.timing = Some(Timing {
            body: Butterworth::high_pass(6, 300.0, sample_rate),
            air: Butterworth::high_pass(6, 3_000.0, sample_rate),
            decay: (-1_400.0 / sample_rate).exp(),
            hann: hann.iter().map(|weight| weight / total).collect(),
            kernel: kernel.iter().map(|weight| weight / total).collect(),
            reach,
            step,
            impact,
            followed: vec![0.0; frame],
            shown: vec![0.0; frame],
        });
    }

    fn reach(&self, _f0: f32) -> usize {
        self.half
    }

    fn max_reach(&self) -> usize {
        self.half
    }

    fn analyse(&mut self, audio: &Source<'_>, time: SampleTime, f0: f32, out: &mut Vec<Payload>) {
        let (rate, size) = (self.sample_rate, self.fft.size);
        let bins = self.fft.bins();
        let voiced = f0 > 0.0;
        let pitch = if voiced { f64::from(f0) } else { UNVOICED_F0 };

        let first = time - self.half as SampleTime + 1;
        for (i, slot) in self.segment.iter_mut().enumerate() {
            *slot = audio.sample(first + i as SampleTime);
        }
        let mean = self.segment.iter().sum::<f64>() / self.segment.len() as f64;

        // The spectrum under the window, and under the window turned to
        // look between the pitch pulses the first is centred on; the two
        // together do not depend on where the pulses fall.
        let (lo, hi) = self.window_for(pitch);
        self.time.fill(0.0);
        for i in lo..hi {
            self.time[i] = (self.segment[i] - mean) * self.window[i];
        }
        self.fft.forward(&mut self.time, &mut self.freq);
        self.time.fill(0.0);
        let middle = self.half as f64 - 1.0;
        for i in lo..hi {
            let between = COMPLEMENT * (PI * (i as f64 - middle) * pitch / rate).sin();
            self.time[i] = (self.segment[i] - mean) * self.window[i] * between;
        }
        self.fft.forward(&mut self.time, &mut self.other);
        for ((power, a), b) in self.power.iter_mut().zip(&self.freq).zip(&self.other) {
            *power = (a.norm_sqr() + b.norm_sqr()).powf(PC / 2.0);
        }

        // Below half the pitch there is no harmonic to read: the spectrum
        // there is taken from above, mirrored around half the pitch.
        let f0_bin = pitch / rate * size as f64;
        let count = ((f0_bin / 2.0 + 1.0).floor() as usize).min(bins);
        self.work.clear();
        for k in 0..count {
            let position = f0_bin - k as f64;
            let base = (position as usize).min(bins - 2);
            self.work.push(
                self.power[base]
                    + (self.power[base + 1] - self.power[base]) * (position - base as f64),
            );
        }
        self.power[..count].copy_from_slice(&self.work);

        // The level around each frequency, over three harmonics either
        // side.
        self.level.copy_from_slice(&self.power);
        let safeguard = &self.safeguard;
        lifter(
            &mut self.fft,
            &mut self.time,
            &mut self.freq,
            &mut self.level,
            |q| sinc2(3.0 * pitch * q as f64 / rate) * safeguard[q],
        );
        // The spectrum against that level, smoothed over one harmonic
        // spacing by the kernel that undoes the blur of the window.
        for ((ratio, power), level) in self.ratio.iter_mut().zip(&self.power).zip(&mut self.level) {
            if *level == 0.0 {
                *level = f64::EPSILON;
            }
            *ratio = power / *level;
        }
        let [w0, w1, w2] = self.smoothing;
        let unity = w0 + 2.0 * w1 + 2.0 * w2;
        lifter(
            &mut self.fft,
            &mut self.time,
            &mut self.freq,
            &mut self.ratio,
            |q| {
                let x = pitch * q as f64 / rate;
                sinc2(x) * (w0 + 2.0 * w1 * (TAU * x).cos() + 2.0 * w2 * (2.0 * TAU * x).cos())
                    / unity
            },
        );
        // The kernel has negative parts, and what it makes negative is
        // bent back to nothing; the result is an amplitude again.
        for (ratio, level) in self.ratio.iter_mut().zip(&self.level) {
            let x = (*ratio * 4.0 / 1.4).abs();
            let bent = 0.25 * ((x + (-2.0 * x).exp().ln_1p()) * 1.4 + *ratio * 4.0) / 2.0;
            *ratio = (level * bent).max(0.0).powf(1.0 / PC);
        }

        let scale = if voiced {
            // Put back some of the detail that a window of this length
            // cannot see.
            let per_term = self.sharpen * (pitch / rate).powi(2);
            lifter(
                &mut self.fft,
                &mut self.time,
                &mut self.freq,
                &mut self.ratio,
                |q| (1.0 + per_term * (q * q) as f64).min(20.0),
            );
            1.0 / VOICED_LEVEL
        } else {
            self.moment() / UNVOICED_LEVEL
        };
        out.push(Payload::Vector(
            self.ratio
                .iter()
                .map(|&amplitude| (amplitude.max(0.0).powi(2) * scale) as f32)
                .collect(),
        ));
    }
}

impl Block for StraightSpectrum {
    fn spec(&self) -> BlockSpec {
        self.inner.spec()
    }

    fn prepare(&mut self, ctx: &Context) {
        self.inner.prepare(ctx)
    }

    fn process(&mut self, io: &mut Io<'_>) {
        self.inner.process(io)
    }

    fn latency(&self) -> usize {
        self.inner.latency()
    }
}
