//! STRAIGHT (Kawahara, Masuda-Katsuse & de Cheveigné, 1999) as separate
//! blocks, after the legacy implementation its author made public:
//! [`StraightSpectrum`] estimates the spectral envelope with a window that
//! follows the pitch, [`StraightAperiodicity`] how much of the voice is
//! noise, and [`StraightSynth`] turns F0, envelope and aperiodicity back
//! into audio.
//!
//! The envelope speaks the same language as the
//! WORLD blocks: power from 0 Hz to Nyquist, at the
//! level white noise of the same power would have. The blocks of the two
//! vocoders can stand in for one another.

mod aperiodicity;
mod spectrum;
mod synth;

use std::f64::consts::PI;

use realfft::num_complex::Complex;

use crate::spectral::Fft;

pub use aperiodicity::StraightAperiodicity;
pub use spectrum::StraightSpectrum;
pub use synth::StraightSynth;

/// How much longer than its natural length the analysis window is.
const ETA: f64 = 1.0;

/// The power the amplitude spectrum is raised to before it is smoothed
/// along frequency.
const PC: f64 = 0.6;

/// Half the stretch of audio a frame of the envelope is taken from, in
/// seconds.
const HALF_FRAME: f64 = 0.040;

/// FFT size the envelope is worked out with: its curves have half as many
/// values and one.
fn envelope_size(sample_rate: f64) -> usize {
    let frame = 2 * (HALF_FRAME * sample_rate).round() as usize;
    frame.next_power_of_two().max(1024)
}

/// Change a curve running from 0 Hz to Nyquist by a gain on each term of
/// its cosine series, `gain(q)` for the term that ripples `q` times over
/// the whole circle of frequency.
fn lifter(
    fft: &mut Fft,
    time: &mut [f64],
    freq: &mut [Complex<f64>],
    curve: &mut [f64],
    gain: impl Fn(usize) -> f64,
) {
    let size = fft.size;
    time[..=size / 2].copy_from_slice(curve);
    for i in 1..size / 2 {
        time[size - i] = time[i];
    }
    fft.forward(time, freq);
    for (q, bin) in freq.iter_mut().enumerate() {
        *bin = Complex::new(bin.re * gain(q) / size as f64, 0.0);
    }
    fft.inverse(freq, time);
    curve.copy_from_slice(&time[..=size / 2]);
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Value `index` of a curve stretched to `bins` values.
fn at_bin(curve: &[f32], index: usize, bins: usize) -> f64 {
    if curve.len() == bins {
        return curve[index] as f64;
    }
    if curve.len() < 2 {
        return curve.first().copied().unwrap_or(0.0) as f64;
    }
    let position = index as f64 * (curve.len() - 1) as f64 / (bins - 1) as f64;
    let base = (position as usize).min(curve.len() - 2);
    let along = position - base as f64;
    (1.0 - along) * curve[base] as f64 + along * curve[base + 1] as f64
}

/// The square of `sin(pi x) / (pi x)`.
fn sinc2(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    let turn = PI * x;
    (turn.sin() / turn).powi(2)
}

/// The smoothing along frequency that undoes what the analysis window
/// blurred: its weights at 0, 1, 2 and 3 harmonic spacings from the middle.
///
/// The window spreads every harmonic over its neighbours, and smoothing
/// with a triangle one harmonic spacing either side spreads it further.
/// These weights are the least-squares answer to the question of which
/// mix of shifted triangles brings what was spread back to one point.
fn optimum_smoothing() -> [f64; 4] {
    // The triangle and the window's spectrum, 20 points to a harmonic
    // spacing, eight spacings either side.
    const PER: usize = 20;
    const SPAN: usize = 8;
    const COUNT: usize = 2 * SPAN + 1;
    let points = 2 * SPAN * PER + 1;
    let at = |i: usize| (i as f64 - (SPAN * PER) as f64) / PER as f64;
    let triangle = |i: usize| (1.0 - at(i).abs()).max(0.0);
    let window = |i: usize| (-PI * (at(i) * ETA * 1.4).powi(2)).exp().powf(PC);
    // The two together, read at whole harmonic spacings.
    let spread = |shift: usize| -> f64 {
        let centre = shift * PER;
        (0..points)
            .filter(|&j| centre + SPAN * PER >= j && centre + SPAN * PER - j < points)
            .map(|j| triangle(j) * window(centre + SPAN * PER - j))
            .sum()
    };
    let peak = spread(SPAN);
    let spread: Vec<f64> = (0..COUNT).map(|shift| spread(shift) / peak).collect();

    // Least squares: the spread, laid COUNT times side by side, is to sum
    // to a single point.
    let mut system = [[0.0f64; COUNT + 1]; COUNT];
    for (a, row) in system.iter_mut().enumerate() {
        for (b, cell) in row.iter_mut().take(COUNT).enumerate() {
            *cell = (0..COUNT)
                .filter(|&i| i + a >= b && i + a - b < COUNT)
                .map(|i| spread[i] * spread[i + a - b])
                .sum();
        }
        row[COUNT] = if a >= 1 { spread[COUNT - a] } else { 0.0 };
    }
    // Gaussian elimination with pivoting.
    for column in 0..COUNT {
        let pivot = (column..COUNT)
            .max_by(|&a, &b| system[a][column].abs().total_cmp(&system[b][column].abs()))
            .expect("the system has rows");
        system.swap(column, pivot);
        let cleared = system[column];
        for (row, cells) in system.iter_mut().enumerate() {
            if row != column {
                let factor = cells[column] / cleared[column];
                for (cell, with) in cells.iter_mut().zip(cleared).skip(column) {
                    *cell -= factor * with;
                }
            }
        }
    }
    let solved = |index: usize| system[index][COUNT] / system[index][index];
    let middle = SPAN + 1;
    [
        solved(middle),
        solved(middle + 1),
        solved(middle + 2),
        solved(middle + 3),
    ]
}

#[cfg(test)]
mod tests;
