use std::f64::consts::{PI, TAU};

use realfft::num_complex::Complex;
use straight_core::{Block, BlockSpec, Context, Io, Payload, PortSpec, SampleTime, StreamType};

use super::{envelope_size, lifter, sigmoid};
use crate::analysis::{FrameAnalysis, PerFrame, Source};
use crate::buffer::Sinc;
use crate::spectral::Fft;

/// The pitch the voice is brought to before it is analysed, in Hz, and the
/// lowest pitch that is followed.
const WARPED_F0: f64 = 40.0;
/// Pitch periods either side of its middle that the window covers.
const WINDOW_REACH: f64 = 4.0;
/// How much lower than at the frame the pitch may get within the window
/// and still have all of the window filled.
const SLACK: f64 = 1.25;
/// Values on the axis of auditory bands the two envelopes are smoothed on.
const BANDS: usize = 1_025;
/// Detail of the spectrum finer than this, in seconds of its cosine
/// series, is not taken for harmonics.
const FINEST: f64 = 1.4 / WARPED_F0;

/// The aperiodicity of STRAIGHT (Kawahara et al., 2001): how much of a
/// voice is noise rather than harmonics, per frequency.
///
/// Inputs are the audio and its F0 track (Hz, 0 for unvoiced). For every F0
/// frame it emits, at the same time, a vector running from 0 Hz to Nyquist
/// with the noise share of the amplitude, the scale WORLD's D4C
/// uses: near 0 where the voice is purely periodic, 1 where it is all
/// noise. Unvoiced frames are 1 throughout. The original takes a frame
/// every five milliseconds.
///
/// The audio around a frame is read along its own pitch, so that the pitch
/// stands still however it moves, and its spectrum is then a comb of even
/// teeth. An envelope laid over the tops of the teeth and one laid through
/// the gaps between them tell, by how far apart they are, how much of the
/// sound is not in the teeth. Both are smoothed over the width of an
/// auditory band.
///
/// Below two and a half times the pitch the gaps are not trusted to tell,
/// because that is where hum and rumble get in. There the share of noise
/// is held to what the first three harmonics themselves show.
///
/// The original takes that last measure from its own pitch tracker; here
/// it is read off the spectrum, at the exact places between the harmonics
/// where a periodic sound leaves nothing.
pub struct StraightAperiodicity {
    inner: PerFrame<Core>,
}

impl StraightAperiodicity {
    pub fn new() -> Self {
        StraightAperiodicity {
            inner: PerFrame::new(Core {
                published: false,
                sample_rate: 0.0,
                bins: 0,
                half: 0,
                sinc: Sinc::default(),
                window: Vec::new(),
                window_energy: 0.0,
                fft: Fft::new(2),
                time: Vec::new(),
                freq: Vec::new(),
                raw: Vec::new(),
                smooth: Vec::new(),
                band_step: 0.0,
                hann: Vec::new(),
                knots: Vec::new(),
                tops: Vec::new(),
                gaps: Vec::new(),
                work: Vec::new(),
            }),
        }
    }
}

impl StraightAperiodicity {
    /// Read the share of noise off the two envelopes the way the original
    /// does: 1.6 times the ratio of their amplitudes, less 0.015. That
    /// reads noise low, by a third of its amplitude, and all noise as two
    /// thirds; without this the share is the one measured on voices with
    /// a known amount of noise in them.
    pub fn published(mut self) -> Self {
        self.inner.analysis.published = true;
        self
    }
}

impl Default for StraightAperiodicity {
    fn default() -> Self {
        Self::new()
    }
}

struct Core {
    published: bool,
    sample_rate: f64,
    /// Length of the output.
    bins: usize,
    /// Samples of the warped audio either side of the frame.
    half: usize,
    sinc: Sinc,
    window: Vec<f64>,
    window_energy: f64,
    fft: Fft,
    time: Vec<f64>,
    freq: Vec<Complex<f64>>,
    /// Power spectrum of the warped audio.
    raw: Vec<f64>,
    /// Its logarithm, with only as much detail left as harmonics make.
    smooth: Vec<f64>,
    /// Distance between values on the axis of auditory bands.
    band_step: f64,
    /// Smoothing over two auditory bands.
    hann: Vec<f64>,
    knots: Vec<(f64, f64)>,
    tops: Vec<f64>,
    gaps: Vec<f64>,
    work: Vec<f64>,
}

/// What the power in the gaps of the comb, over the power on its teeth,
/// comes to for a voice with no noise in it at all: the window and the
/// smoothing leave that much.
const CLEAN: f64 = 0.000_46;
/// How far under the noise its own gaps lie, as a ratio of powers: noise
/// is found at its lowest between the harmonics.
const GAPS: f64 = 0.25;
/// From this ratio of gaps to teeth on, the teeth are noise too, and the
/// ratio grows little however much more noise there is. Noise alone reads
/// 0.2 on average, a fifth more or less from frame to frame; `ALL_NOISE`
/// is under that, so that noise taken for a voice is not given a pitch.
const KNEE: f64 = 0.12;
const ALL_NOISE: f64 = 0.16;

/// The noise share of the amplitude for a ratio of the power in the gaps
/// of the comb to the power on its teeth. Measured on harmonics of equal
/// strength with white noise of known power added, at pitches from 80 to
/// 600 Hz.
fn noise_share(ratio: f64) -> f64 {
    let ratio = (ratio - CLEAN).max(0.0);
    let at_knee = KNEE / GAPS;
    let power = if ratio < KNEE {
        ratio / GAPS
    } else {
        at_knee + (ratio - KNEE) / (ALL_NOISE - KNEE) * (1.0 - at_knee)
    };
    power.clamp(1e-6, 1.0).sqrt()
}

/// Frequency in Hz on the scale of auditory bands (Glasberg & Moore).
fn erb_rate(hz: f64) -> f64 {
    21.4 * (0.004_37 * hz + 1.0).log10()
}

/// The pitch at `position`, in Hz, read between the frames of `track`.
/// Where the track has no pitch it reads as `fallback`.
fn pitch_at(track: &[(SampleTime, f32)], position: f64, fallback: f64) -> f64 {
    let value = |index: usize| {
        let hz = f64::from(track[index].1);
        if hz > 0.0 { hz } else { fallback }
    };
    let after = track.partition_point(|&(time, _)| time as f64 <= position);
    let hz = if after == 0 {
        track.first().map_or(fallback, |_| value(0))
    } else if after == track.len() {
        value(after - 1)
    } else {
        let (t0, t1) = (track[after - 1].0 as f64, track[after].0 as f64);
        let along = (position - t0) / (t1 - t0);
        (1.0 - along) * value(after - 1) + along * value(after)
    };
    hz.max(WARPED_F0)
}

/// Lay a curve through `knots`, pairs of place and value in order of place,
/// and read it at `step` times 0, 1, 2 and so on into `out`.
fn through(knots: &[(f64, f64)], step: f64, out: &mut [f64]) {
    let mut next = 1;
    for (i, slot) in out.iter_mut().enumerate() {
        let place = i as f64 * step;
        while next + 1 < knots.len() && knots[next].0 < place {
            next += 1;
        }
        let ((x0, y0), (x1, y1)) = (knots[next - 1], knots[next]);
        let along = ((place - x0) / (x1 - x0)).clamp(0.0, 1.0);
        *slot = y0 + (y1 - y0) * along;
    }
}

impl Core {
    fn real_reach(&self, pitch: f64) -> usize {
        (WINDOW_REACH * self.sample_rate / pitch * SLACK).ceil() as usize
            + Sinc::reach(1.0) as usize
            + 1
    }

    /// Smooth a curve on the axis of auditory bands over two bands, in
    /// place, mirroring it past both ends.
    fn smooth_bands(&mut self, upper: bool) {
        let curve = if upper {
            &mut self.tops
        } else {
            &mut self.gaps
        };
        let last = (curve.len() - 1) as i64;
        let centre = (self.hann.len() / 2) as i64;
        self.work.clear();
        self.work.extend((0..=last).map(|i| {
            self.hann
                .iter()
                .enumerate()
                .map(|(j, weight)| {
                    let index = i + j as i64 - centre;
                    let index = if index < 0 {
                        -index
                    } else if index > last {
                        2 * last - index
                    } else {
                        index
                    };
                    weight * curve[index as usize]
                })
                .sum::<f64>()
        }));
        curve.copy_from_slice(&self.work);
    }
}

impl FrameAnalysis for Core {
    fn name(&self) -> &'static str {
        "straight_aperiodicity"
    }

    fn outputs(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("aperiodicity", StreamType::Vector)]
    }

    fn prepare(&mut self, sample_rate: f64) {
        self.sample_rate = sample_rate;
        self.bins = envelope_size(sample_rate) / 2 + 1;
        let size = 1usize << ((6.7 * sample_rate / WARPED_F0).log2() + 1.0).ceil() as u32;
        self.fft = Fft::new(size);
        self.time = vec![0.0; size];
        self.freq = vec![Complex::default(); size / 2 + 1];
        self.raw = vec![0.0; size / 2 + 1];
        self.smooth = vec![0.0; size / 2 + 1];

        // The window at the warped pitch: a bell spread by a triangle two
        // periods either side, which leaves nothing of a periodic sound
        // half-way between its harmonics.
        let period = sample_rate / WARPED_F0;
        let spread = (2.0 * period).round() as usize;
        self.half = (WINDOW_REACH * period).round() as usize;
        let padded = 2 * (self.half + spread) + 1;
        let middle = (self.half + spread) as f64;
        let bell: Vec<f64> = (0..padded)
            .map(|i| (-PI * ((i as f64 - middle) / period).powi(2)).exp())
            .collect();
        // A triangle is a box summed over a box.
        let boxed = |input: &[f64]| -> Vec<f64> {
            let mut sum = 0.0;
            (0..input.len())
                .map(|i| {
                    sum += input[i];
                    if i >= spread {
                        sum -= input[i - spread];
                    }
                    sum
                })
                .collect()
        };
        let twice = boxed(&boxed(&bell));
        // Two boxes delay by a sample less than the length of one.
        self.window = (0..=2 * self.half)
            .map(|i| twice[i + spread + spread - 1])
            .collect();
        let total: f64 = self.window.iter().sum();
        self.window.iter_mut().for_each(|w| *w /= total);
        self.window_energy = self.window.iter().map(|w| w * w).sum();

        let top = erb_rate(sample_rate / 2.0);
        self.band_step = top / (BANDS - 1) as f64;
        let length = (2.0 / self.band_step).round() as usize | 1;
        let hann: Vec<f64> = (1..=length)
            .map(|j| 0.5 - 0.5 * (TAU * j as f64 / (length + 1) as f64).cos())
            .collect();
        let total: f64 = hann.iter().sum();
        self.hann = hann.iter().map(|weight| weight / total).collect();
        self.tops = vec![0.0; BANDS];
        self.gaps = vec![0.0; BANDS];
    }

    fn reach(&self, f0: f32) -> usize {
        if f0 > 0.0 {
            self.real_reach(f64::from(f0).max(WARPED_F0))
        } else {
            0
        }
    }

    fn max_reach(&self) -> usize {
        self.real_reach(WARPED_F0)
    }

    fn follows_pitch(&self) -> bool {
        true
    }

    fn analyse(&mut self, audio: &Source<'_>, time: SampleTime, f0: f32, out: &mut Vec<Payload>) {
        let all_noise = |bins: usize| Payload::Vector(vec![1.0; bins]);
        if f0 <= 0.0 {
            out.push(all_noise(self.bins));
            return;
        }
        let (rate, size) = (self.sample_rate, self.fft.size);
        let pitch = f64::from(f0).max(WARPED_F0);
        let track = audio.track();
        let limit = (self.real_reach(pitch) as f64 - Sinc::reach(1.0) - 1.0).max(0.0);

        // The audio read along its pitch: one sample for every step of
        // phase that a sample of a voice at the warped pitch would make.
        let centre = time as f64;
        self.time.fill(0.0);
        let mut peak = 0.0f64;
        for direction in [1.0, -1.0] {
            let mut position = centre;
            for n in 0..=self.half {
                if (position - centre).abs() > limit {
                    break;
                }
                if n > 0 || direction > 0.0 {
                    let index = if direction > 0.0 {
                        self.half + n
                    } else {
                        self.half - n
                    };
                    let value = audio.between(&self.sinc, position);
                    peak = peak.max(value.abs());
                    self.time[index] = value * self.window[index];
                }
                position += direction * WARPED_F0 / pitch_at(track, position, pitch);
            }
        }
        self.fft.forward(&mut self.time, &mut self.freq);
        // The original adds noise 100 dB under the loudest sample, so that
        // silence has a spectrum to take the logarithm of; here its power
        // is added to the spectrum.
        let floor = (peak * 1e-5).powi(2) * self.window_energy + f64::MIN_POSITIVE;
        for (power, bin) in self.raw.iter_mut().zip(&self.freq) {
            *power = bin.norm_sqr() + floor;
        }

        // The amplitude spectrum, each value averaged with its neighbours,
        // and of its logarithm only the detail as coarse as harmonics.
        let bins = size / 2 + 1;
        for k in 0..bins {
            let below = self.raw[if k == 0 { 1 } else { k - 1 }].sqrt();
            let above = self.raw[if k + 1 == bins { k - 1 } else { k + 1 }].sqrt();
            self.smooth[k] = ((2.0 * self.raw[k].sqrt() + below + above) / 4.0).ln();
        }
        lifter(
            &mut self.fft,
            &mut self.time,
            &mut self.freq,
            &mut self.smooth,
            |q| 1.0 / (1.0 + ((q as f64 / rate - FINEST) * 1_000.0).exp()),
        );

        // An envelope over the tops of the comb and one through its gaps,
        // on the axis of auditory bands, at the frequencies the voice
        // really has.
        let real_hz = |bin: usize| bin as f64 * rate / size as f64 * pitch / WARPED_F0;
        let top = erb_rate(rate / 2.0 * pitch / WARPED_F0);
        for upper in [true, false] {
            self.knots.clear();
            self.knots.push((0.0, 0.0));
            for k in 1..bins - 1 {
                let (before, here, after) =
                    (self.smooth[k - 1], self.smooth[k], self.smooth[k + 1]);
                let turns = if upper {
                    here > before && here > after
                } else {
                    here < before && here < after
                };
                if turns {
                    self.knots.push((erb_rate(real_hz(k)), (2.0 * here).exp()));
                }
            }
            if self.knots.len() < 2 {
                // Nothing to tell harmonics from noise by.
                out.push(all_noise(self.bins));
                return;
            }
            self.knots[0].1 = self.knots[1].1;
            let last = self.knots[self.knots.len() - 1].1;
            self.knots.push((top, last));
            let curve = if upper {
                &mut self.tops
            } else {
                &mut self.gaps
            };
            through(&self.knots, self.band_step, curve);
            self.smooth_bands(upper);
        }

        // What the first three harmonics stand out of: their power over
        // the power half-way between them, where a periodic sound has
        // none.
        let at = |harmonic: f64| harmonic * WARPED_F0 * size as f64 / rate;
        let mean = |harmonics: &[f64]| -> f64 {
            harmonics
                .iter()
                .map(|&h| self.raw[at(h).round() as usize])
                .sum::<f64>()
                / harmonics.len() as f64
        };
        let (carrier, between) = (mean(&[1.0, 2.0, 3.0]), mean(&[1.5, 2.5, 3.5]));
        // Noise alone has as much on its harmonics as between them, give
        // or take; only what stands twice as high counts as standing out.
        let clear = (carrier / (2.0 * between) - 1.0).max(0.0).sqrt();

        let published = self.published;
        let values = (0..self.bins)
            .map(|bin| {
                let hz = bin as f64 / (self.bins - 1) as f64 * rate / 2.0;
                let place = erb_rate(hz) / self.band_step;
                let base = (place as usize).min(BANDS - 2);
                let along = place - base as f64;
                let read = |curve: &[f64]| curve[base] + (curve[base + 1] - curve[base]) * along;
                let (tops, gaps) = (read(&self.tops), read(&self.gaps));
                // Low down, the gaps are no fuller than the harmonics
                // stand clear.
                let trusted = sigmoid((hz - 2.5 * pitch) / pitch * 4.0);
                let held = (trusted * clear + 1.0) / (clear + 1.0);
                let ratio = (gaps / tops).sqrt().min(held);
                if published {
                    (1.6 * ratio - 0.015).clamp(0.001, 1.0) as f32
                } else {
                    noise_share(ratio * ratio) as f32
                }
            })
            .collect();
        out.push(Payload::Vector(values));
    }
}

impl Block for StraightAperiodicity {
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
