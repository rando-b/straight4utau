use std::ffi::OsString;
use std::fs;
use std::path::Path;

use crate::RATE;

const F0_MIN: f64 = 50.0;
const F0_MAX: f64 = 1200.0;
const TRACK_HOP: usize = (RATE + 100) / 200;

pub struct Track {
    hop: usize,
    values: Vec<f32>,
}

impl Track {
    pub fn analyse(
        audio: &[f32],
        frq: Option<&Track>,
        source_start: usize,
        source_rate: usize,
    ) -> Self {
        let last = audio.len() - 1;
        let mut tracker = Tracker::new(audio);
        let values = (0..=last.div_ceil(TRACK_HOP))
            .map(|frame| {
                let time = (frame * TRACK_HOP).min(last);
                let source = source_start as f64 + time as f64 * source_rate as f64 / RATE as f64;
                if let Some(frq) = frq
                    && source / (frq.hop as f64) < frq.values.len() as f64
                {
                    return frq.at(source);
                }
                tracker.at(time)
            })
            .collect();
        Self {
            hop: TRACK_HOP,
            values,
        }
    }

    pub fn at(&self, sample: f64) -> f32 {
        let position = (sample / self.hop as f64).max(0.0);
        let index = position as usize;
        let [a, b] = match self.values.get(index..).unwrap_or_default() {
            [a, b, ..] => [*a, *b],
            _ => return self.values.last().copied().unwrap_or_default(),
        };
        let mix = position.fract() as f32;
        if a > 0.0 && b > 0.0 {
            a * (b / a).powf(mix)
        } else if mix < 0.5 {
            a
        } else {
            b
        }
    }

    pub fn reference(&self, consonant: f64) -> f64 {
        // Reference the vowel so a previous note in a VCV onset doesn't set the tuning.
        let voiced = |&hz: &f32| hz > 0.0;
        let start = (consonant / self.hop as f64).ceil() as usize;
        let mut pitches: Vec<_> = self
            .values
            .iter()
            .skip(start)
            .copied()
            .filter(voiced)
            .collect();
        if pitches.is_empty() {
            pitches.extend(self.values.iter().copied().filter(voiced));
        }
        let middle = pitches.len() / 2;
        if pitches.is_empty() {
            return 0.0;
        }
        f64::from(*pitches.select_nth_unstable_by(middle, f32::total_cmp).1)
    }

    pub fn read_frq(path: &Path) -> Option<Self> {
        let mut name = OsString::from(path.file_stem()?);
        name.push("_");
        name.push(path.extension()?);
        name.push(".frq");
        let data = fs::read(path.with_file_name(name)).ok()?;
        Self::parse_frq(&data)
    }

    fn parse_frq(data: &[u8]) -> Option<Self> {
        if !data.starts_with(b"FREQ0003") {
            return None;
        }
        let hop = usize::try_from(i32::from_le_bytes(data.get(8..12)?.try_into().ok()?)).ok()?;
        let count = usize::try_from(i32::from_le_bytes(data.get(36..40)?.try_into().ok()?)).ok()?;
        if hop == 0 || count == 0 {
            return None;
        }
        let end = count.checked_mul(16)?.checked_add(40)?;
        let (entries, _) = data.get(40..end)?.as_chunks::<16>();
        let values = entries
            .iter()
            .map(|entry| {
                let hz = f64::from_le_bytes(entry[..8].try_into().expect("FRQ entry is 16 bytes"));
                if (F0_MIN..=F0_MAX).contains(&hz) {
                    hz as f32
                } else {
                    0.0
                }
            })
            .collect();
        Some(Self { hop, values })
    }
}

// Normalized autocorrelation on a decimated copy. The short-lag peak preference
// avoids choosing two or three periods of an otherwise stable tone.
struct Tracker {
    audio: Vec<f32>,
    correlation: Vec<f32>,
}

impl Tracker {
    const DECIMATION: usize = 4;
    const RATE: f64 = RATE as f64 / Self::DECIMATION as f64;
    const MIN_LAG: usize = (Self::RATE / F0_MAX) as usize;
    const MAX_LAG: usize = (Self::RATE / F0_MIN) as usize + 1;
    const HALF_WINDOW: usize = (Self::RATE * 0.020) as usize;

    fn new(audio: &[f32]) -> Self {
        Self {
            audio: audio
                .chunks(Self::DECIMATION)
                .map(|chunk| chunk.iter().sum::<f32>() / chunk.len() as f32)
                .collect(),
            correlation: vec![0.0; Self::MAX_LAG + 2],
        }
    }

    fn at(&mut self, sample: usize) -> f32 {
        let center = sample / Self::DECIMATION;
        let start = center.saturating_sub(Self::HALF_WINDOW);
        let end = (center + Self::HALF_WINDOW + 1).min(self.audio.len());
        let window = &self.audio[start..end];
        let max_lag = Self::MAX_LAG.min(window.len() / 2);
        if max_lag <= Self::MIN_LAG {
            return 0.0;
        }
        let mean = window.iter().sum::<f32>() / window.len() as f32;
        let energy = window.iter().map(|&x| (x - mean).powi(2)).sum::<f32>();
        if energy < 1e-8 * window.len() as f32 {
            return 0.0;
        }
        for lag in Self::MIN_LAG - 1..=max_lag + 1 {
            let (mut product, mut power) = (0.0, 0.0);
            for (&a, &b) in window.iter().zip(&window[lag..]) {
                let (a, b) = (a - mean, b - mean);
                product += a * b;
                power += a * a + b * b;
            }
            self.correlation[lag] = 2.0 * product / power.max(f32::MIN_POSITIVE);
        }
        let corr = &self.correlation;
        let peaks = (Self::MIN_LAG..=max_lag)
            .filter(|&lag| corr[lag] > corr[lag - 1] && corr[lag] >= corr[lag + 1]);
        let max_peak = peaks.clone().map(|lag| corr[lag]).fold(0.0, f32::max);
        let threshold = (0.92 * max_peak).max(0.65);
        let Some(lag) = peaks.into_iter().find(|&lag| corr[lag] >= threshold) else {
            return 0.0;
        };
        let (left, peak, right) = (corr[lag - 1], corr[lag], corr[lag + 1]);
        let correction = 0.5 * (left - right) / (left - 2.0 * peak + right);
        let hz = Self::RATE / (lag as f64 + f64::from(correction));
        if (F0_MIN..=F0_MAX).contains(&hz) {
            hz as f32
        } else {
            0.0
        }
    }
}
