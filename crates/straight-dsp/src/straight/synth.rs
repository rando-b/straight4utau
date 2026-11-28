use std::f64::consts::{PI, TAU};

use realfft::num_complex::Complex;
use straight_core::{Block, BlockSpec, Context, Io, PortSpec, SampleTime, StreamType};

use super::{at_bin, envelope_size, sigmoid};
use crate::buffer::{Curves, Ola, Track};
use crate::spectral::{Fft, Randn};

/// The lowest pitch that is sung, in Hz; a lower one is raised to it.
const LOWEST_F0: f64 = 50.0;
/// How often the noise of an unvoiced stretch takes a new shape, in Hz.
const UNVOICED_RATE: f64 = 1_000.0;
/// How far the original scatters the parts of a pulse above the corner
/// frequency in time, in seconds: the standard deviation of their delay.
const SCATTER: f64 = 0.000_5;
/// How fine the scatter is along frequency, in Hz.
const SCATTER_BAND: f64 = 70.0;
/// Above this frequency, in Hz, a pulse is scattered, over a transition
/// this wide.
const CORNER: f64 = 4_000.0;
const TRANSITION: f64 = 300.0;
/// How fast the noise of a voiced period dies away after its pulse, in
/// seconds.
const NOISE_DECAY: f64 = 0.010;

/// A pulse of the excitation: where it sits and what it excites.
struct Pulse {
    /// The sample nearest to the pulse.
    index: SampleTime,
    /// How far past `index` the pulse really is, in samples, -0.5 to 0.5.
    shift: f64,
    voiced: bool,
    /// The pitch period at the pulse, in samples.
    period: f64,
}

/// STRAIGHT synthesis (Kawahara et al., 1999): audio from an F0 track, a
/// spectral envelope and an aperiodicity.
///
/// A train of pulses one pitch period apart is shaped by the periodic part
/// of the envelope, and noise that swells with every pulse by the
/// aperiodic part. Each response is minimum-phase. Unvoiced stretches are
/// noise shaped by the whole envelope, a new shape every millisecond.
///
/// Inputs are the F0 track (Hz, 0 for unvoiced), the envelope (power,
/// 0 Hz to Nyquist) and the
/// aperiodicity (noise share of the amplitude, 0 to 1, 0 Hz to Nyquist).
/// Envelope and aperiodicity may have any number of values and any frame
/// times; they are read between their frames. Pulses are placed between
/// samples, and where a voiced stretch begins, a pulse begins it.
///
/// The output covers the time the F0 track speaks for.
pub struct StraightSynth {
    /// Standard deviation of the delay of a pulse's upper parts, in
    /// seconds.
    scatter: f64,
    sample_rate: f64,
    /// Longest wait for the frame after a given time, in samples.
    frame_wait: usize,

    f0: Track,
    envelope: Curves,
    aperiodicity: Curves,
    /// Next sample of the excitation to work out; `None` before the start
    /// of the output is known.
    cursor: Option<SampleTime>,
    /// Phase of the excitation at `cursor`; a pulse falls where it passes a
    /// whole turn.
    phase: f64,
    /// Whether the sample before `cursor` was voiced.
    voiced: bool,
    /// The latest pulse: it is rendered once the next one shows how long
    /// its noise lasts.
    pending: Option<Pulse>,
    out: Ola,
    finished: bool,

    fft: Fft,
    randn: Randn,
    /// Keeps the coarse part of a cepstrum.
    lifter: Vec<f64>,
    /// Fades a response in and out at the ends of its buffer.
    fade: Vec<f64>,
    /// Phase per sample of delay, per bin: a straight line that bends to
    /// nothing at Nyquist, so that a delayed response stays short.
    delay: Vec<f64>,
    /// How much of the scatter each bin gets.
    scattered: Vec<f64>,
    /// Smoothing of the scatter along frequency, from its middle outwards.
    blur: Vec<f64>,
    /// Turns the smoothed random numbers into steps of phase.
    scatter_scale: f64,

    amplitude: Vec<f64>,
    share: Vec<f64>,
    time: Vec<f64>,
    freq: Vec<Complex<f64>>,
    /// Logarithm of the minimum-phase response's spectrum.
    shaped: Vec<Complex<f64>>,
    spectrum: Vec<Complex<f64>>,
    delays: Vec<f64>,
    turn: Vec<f64>,
    response: Vec<f64>,
}

impl StraightSynth {
    pub fn new() -> Self {
        StraightSynth {
            scatter: 0.0,
            sample_rate: 0.0,
            frame_wait: 0,
            f0: Track::default(),
            envelope: Curves::default(),
            aperiodicity: Curves::default(),
            cursor: None,
            phase: TAU,
            voiced: false,
            pending: None,
            out: Ola::default(),
            finished: false,
            fft: Fft::new(2),
            randn: Randn::new(),
            lifter: Vec::new(),
            fade: Vec::new(),
            delay: Vec::new(),
            scattered: Vec::new(),
            blur: Vec::new(),
            scatter_scale: 0.0,
            amplitude: Vec::new(),
            share: Vec::new(),
            time: Vec::new(),
            freq: Vec::new(),
            shaped: Vec::new(),
            spectrum: Vec::new(),
            delays: Vec::new(),
            turn: Vec::new(),
            response: Vec::new(),
        }
    }

    /// Turn the amplitudes in `self.amplitude` into the logarithm of the
    /// spectrum of the minimum-phase response that has them, in
    /// `self.shaped`. `floor` is added to the amplitudes first.
    fn shape(&mut self, floor: f64) {
        let size = self.fft.size;
        for (slot, amplitude) in self.time.iter_mut().zip(&self.amplitude) {
            *slot = (amplitude + floor).ln();
        }
        for i in 1..size / 2 {
            self.time[size - i] = self.time[i];
        }
        self.fft.forward(&mut self.time, &mut self.freq);
        // Fold the cepstrum onto positive time, and keep its coarse part.
        let scale = 1.0 / size as f64;
        self.time[0] = self.freq[0].re * scale * self.lifter[0];
        for n in 1..size / 2 {
            self.time[n] = 2.0 * self.freq[n].re * scale * self.lifter[n];
        }
        self.time[size / 2..].fill(0.0);
        self.fft.forward(&mut self.time, &mut self.shaped);
    }

    /// Fill `self.time` with `count` samples of noise around zero, each
    /// multiplied by what `gain` gives for its place, and silence after.
    fn noise(&mut self, count: usize, gain: impl Fn(usize) -> f64) {
        self.time.fill(0.0);
        if count == 0 {
            return;
        }
        for slot in &mut self.time[..count] {
            *slot = self.randn.next();
        }
        let mean = self.time[..count].iter().sum::<f64>() / count as f64;
        for (i, slot) in self.time[..count].iter_mut().enumerate() {
            *slot = (*slot - mean) * gain(i);
        }
    }

    /// Turn `self.spectrum` into a response with its beginning in the
    /// middle of `self.response`: `weight` times it replaces what is there
    /// if `first`, and is added to it otherwise.
    fn respond(&mut self, weight: f64, first: bool) {
        let size = self.fft.size;
        self.fft.inverse(&mut self.spectrum, &mut self.time);
        let scale = weight / size as f64;
        for (j, slot) in self.response.iter_mut().enumerate() {
            let value = self.time[(j + size / 2) % size] * scale;
            *slot = if first { value } else { *slot + value };
        }
    }

    /// Add to the output what `pulse` excites: its periodic response and
    /// `noise_size` samples of shaped noise starting at it. False if the
    /// envelope or aperiodicity around the pulse has not arrived yet.
    fn render(&mut self, pulse: &Pulse, noise_size: usize) -> bool {
        let (size, bins) = (self.fft.size, self.fft.bins());
        let Some((before, after, along)) = self.envelope.around(pulse.index) else {
            return self.envelope.ended();
        };
        let mut loudest = 0.0f64;
        for (i, value) in self.amplitude.iter_mut().enumerate() {
            let (a, b) = (at_bin(before, i, bins).abs(), at_bin(after, i, bins).abs());
            *value = ((1.0 - along) * a + along * b).sqrt();
            loudest = loudest.max(*value);
        }
        let Some((before, after, along)) = self.aperiodicity.around(pulse.index) else {
            return self.aperiodicity.ended();
        };
        for (i, value) in self.share.iter_mut().enumerate() {
            let (a, b) = (at_bin(before, i, bins), at_bin(after, i, bins));
            *value = ((1.0 - along) * a + along * b).clamp(0.0, 1.0);
        }
        let noise_size = noise_size.min(size / 2);
        // A voiced pulse sounds even if the next one leaves it no time.
        if loudest <= 0.0 || (noise_size == 0 && !pulse.voiced) {
            return true;
        }

        if pulse.voiced {
            self.shape(loudest * 1e-6);

            // The pulse itself: a single sample, less a bump two periods
            // long that holds as much. A train of them has nothing at 0 Hz
            // and every harmonic whole.
            let half = (pulse.period.round() as usize).clamp(1, size / 2 - 1);
            self.time.fill(0.0);
            let mut total = 0.0;
            for j in 0..half {
                let bump = 0.5 - 0.5 * (TAU * (half - j) as f64 / (2 * half + 1) as f64).cos();
                self.time[j] = bump;
                total += bump;
                if j > 0 {
                    self.time[size - j] = bump;
                    total += bump;
                }
            }
            self.time.iter_mut().for_each(|x| *x /= -total);
            self.time[0] += 1.0;
            self.fft.forward(&mut self.time, &mut self.freq);

            // Each part of the pulse is delayed a little, by an amount
            // that wanders along frequency and is new for every pulse.
            for (slot, weight) in self.delays.iter_mut().zip(&self.scattered) {
                *slot = if self.scatter > 0.0 {
                    self.randn.next() * weight
                } else {
                    0.0
                };
            }
            let last = (bins - 1) as i64;
            let mirrored = |index: i64| -> usize {
                (if index < 0 {
                    -index
                } else if index > last {
                    2 * last - index
                } else {
                    index
                }) as usize
            };
            let mut phase = 0.0;
            for k in 0..bins {
                let mut step = self.blur[0] * self.delays[k];
                for (d, weight) in self.blur.iter().enumerate().skip(1) {
                    let (below, above) = (k as i64 - d as i64, k as i64 + d as i64);
                    step += weight * (self.delays[mirrored(below)] + self.delays[mirrored(above)]);
                }
                if k > 0 {
                    phase += step * self.scatter_scale;
                }
                self.turn[k] = phase;
            }

            for k in 0..bins {
                let periodic = (1.0 - self.share[k].powi(2)).max(0.0).sqrt();
                self.spectrum[k] = Complex::from_polar(
                    self.freq[k].re * self.shaped[k].re.exp() * periodic,
                    self.shaped[k].im - self.turn[k] - self.delay[k] * pulse.shift,
                );
            }
            self.respond(pulse.period.sqrt(), true);

            // The noise of the period: loudest at the pulse and dying away
            // after it, as loud on the whole as noise that does not.
            let length = noise_size.max(1) as f64 / self.sample_rate;
            let swell =
                (2.0 * length / NOISE_DECAY / (1.0 - (-2.0 * length / NOISE_DECAY).exp())).sqrt();
            let per_sample = 1.0 / (self.sample_rate * NOISE_DECAY);
            self.noise(noise_size, |i| swell * (-(i as f64) * per_sample).exp());
            self.fft.forward(&mut self.time, &mut self.spectrum);
            for k in 0..bins {
                self.spectrum[k] *= Complex::from_polar(
                    self.shaped[k].re.exp() * self.share[k],
                    self.shaped[k].im - self.delay[k] * pulse.shift,
                );
            }
            self.respond(1.0, false);
        } else {
            self.shape(loudest * 1e-5);
            self.noise(noise_size, |_| 1.0);
            self.fft.forward(&mut self.time, &mut self.spectrum);
            for (bin, shaped) in self.spectrum.iter_mut().zip(&self.shaped) {
                *bin *= Complex::from_polar(shaped.re.exp(), shaped.im);
            }
            self.respond(1.0, true);
        }

        let first = pulse.index - (size / 2) as SampleTime;
        for (j, (value, fade)) in self.response.iter().zip(&self.fade).enumerate() {
            self.out.add(first + j as SampleTime, (value * fade) as f32);
        }
        true
    }
}

impl StraightSynth {
    /// Scatter the parts of every pulse above 4 kHz in time, by half a
    /// millisecond or so and each pulse differently, as the original does
    /// to take the buzz out of the top of a voice. It takes the harmonics
    /// out of the top as well: what was a comb there comes out as noise
    /// that pulses with the pitch.
    pub fn published(mut self) -> Self {
        self.scatter = SCATTER;
        self
    }
}

impl Default for StraightSynth {
    fn default() -> Self {
        Self::new()
    }
}

impl Block for StraightSynth {
    fn spec(&self) -> BlockSpec {
        BlockSpec {
            name: "straight_synth",
            inputs: vec![
                PortSpec::new("f0", StreamType::Scalar),
                PortSpec::new("envelope", StreamType::Vector),
                PortSpec::new("aperiodicity", StreamType::Vector),
            ],
            outputs: vec![PortSpec::new("out", StreamType::Audio)],
        }
    }

    fn prepare(&mut self, ctx: &Context) {
        let rate = ctx.sample_rate;
        let size = envelope_size(rate);
        let bins = size / 2 + 1;
        self.sample_rate = rate;
        // Frames are taken to arrive at least every 10 ms.
        self.frame_wait = (0.010 * rate).ceil() as usize;
        self.fft = Fft::new(size);

        let hann = |j: usize| 0.5 - 0.5 * (TAU * (j + 1) as f64 / (size + 1) as f64).cos();
        self.lifter = (0..size / 2)
            .map(|n| sigmoid((0.5 - hann(n)) * 60.0))
            .collect();
        self.fade = (0..size).map(|j| sigmoid((hann(j) - 0.3) * 23.0)).collect();
        let bend = (1.0 - 15f64.exp()) / (1.0 + 15f64.exp());
        self.delay = (0..bins)
            .map(|k| {
                if k == 0 {
                    return 0.0;
                }
                let t = 2.0 * k as f64 / size as f64 - 1.0;
                let curve = (1.0 - (15.0 * t).exp()) / (1.0 + (15.0 * t).exp());
                PI * (t + curve - (1.0 + bend) * t)
            })
            .collect();
        self.scattered = (0..bins)
            .map(|k| sigmoid(((k + 1) as f64 * rate / size as f64 - CORNER) / TRANSITION))
            .collect();
        let spacing = rate / size as f64;
        let bell = |d: usize| (-0.25 * PI * (d as f64 * spacing / SCATTER_BAND).powi(2)).exp();
        let reach = (1..bins).find(|&d| bell(d) < 1e-9).unwrap_or(bins - 1);
        let total: f64 = bell(0) + 2.0 * (1..reach).map(bell).sum::<f64>();
        self.blur = (0..reach).map(|d| bell(d) / total).collect();
        self.scatter_scale =
            (size as f64 * SCATTER_BAND / rate).sqrt() * self.scatter * TAU * spacing;

        self.amplitude = vec![0.0; bins];
        self.share = vec![0.0; bins];
        self.time = vec![0.0; size];
        self.freq = vec![Complex::default(); bins];
        self.shaped = vec![Complex::default(); bins];
        self.spectrum = vec![Complex::default(); bins];
        self.delays = vec![0.0; bins];
        self.turn = vec![0.0; bins];
        self.response = vec![0.0; size];
    }

    fn process(&mut self, io: &mut Io<'_>) {
        self.f0.ingest(io, 0);
        self.envelope.ingest(io, 1);
        self.aperiodicity.ingest(io, 2);
        if self.finished {
            return;
        }
        let half = (self.fft.size / 2) as SampleTime;
        let mut cursor = match self.cursor {
            Some(cursor) => cursor,
            None => {
                let Some(begin) = self.f0.begin() else {
                    // A track of fewer than two frames speaks for no time.
                    self.finished = self.f0.ended();
                    return;
                };
                self.out.start = begin;
                begin
            }
        };
        let end = self.f0.end();

        while end.is_none_or(|end| cursor < end) {
            let Some(f0) = self.f0.at(cursor) else {
                break;
            };
            let voiced = f0 > 0.0;
            let pitch = if voiced {
                f64::from(f0).max(LOWEST_F0)
            } else {
                UNVOICED_RATE
            };
            let step = TAU * pitch / self.sample_rate;
            if voiced != self.voiced {
                // A stretch begins with a pulse of its own kind.
                self.phase = TAU;
            }
            let next = self.phase + step;
            if next >= TAU {
                // A pulse falls between this sample and the next.
                let shift = (TAU - self.phase) / step;
                let pulse = if shift > 0.5 {
                    Pulse {
                        index: cursor + 1,
                        shift: shift - 1.0,
                        voiced,
                        period: self.sample_rate / pitch,
                    }
                } else {
                    Pulse {
                        index: cursor,
                        shift,
                        voiced,
                        period: self.sample_rate / pitch,
                    }
                };
                if let Some(previous) = self.pending.take() {
                    let noise_size = (pulse.index - previous.index).max(0) as usize;
                    if !self.render(&previous, noise_size) {
                        self.pending = Some(previous);
                        break;
                    }
                    self.out.release_before(cursor - half, io);
                    self.envelope.discard_before(cursor);
                    self.aperiodicity.discard_before(cursor);
                }
                self.pending = Some(pulse);
                self.phase = next - TAU;
            } else {
                self.phase = next;
            }
            self.voiced = voiced;
            cursor += 1;
            self.f0.discard_before(cursor);
        }
        self.cursor = Some(cursor);

        if let Some(end) = end
            && cursor >= end
        {
            // The last pulse sounds until the end of the output.
            let rendered = match self.pending.take() {
                Some(last) => {
                    let noise_size = (end - last.index).max(0) as usize;
                    let done = self.render(&last, noise_size);
                    self.pending = Some(last);
                    done
                }
                None => true,
            };
            if rendered {
                self.out.release_before(end, io);
                self.finished = true;
            }
        }
    }

    fn latency(&self) -> usize {
        // Output is final half a response before the latest pulse, which may
        // be a whole period of the lowest pitch back, and the pitch is known
        // once the next F0 frame is in.
        let size = self.fft.size;
        size / 2 + size + self.frame_wait + 2
    }
}
