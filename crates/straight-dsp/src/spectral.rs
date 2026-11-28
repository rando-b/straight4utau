//! Spectral tools shared by the analysis and synthesis blocks.

use std::sync::Arc;

use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

/// Real FFT in double precision with its work space.
pub(crate) struct Fft {
    pub(crate) size: usize,
    forward: Arc<dyn RealToComplex<f64>>,
    inverse: Arc<dyn ComplexToReal<f64>>,
    forward_scratch: Vec<Complex<f64>>,
    inverse_scratch: Vec<Complex<f64>>,
}

impl Fft {
    pub(crate) fn new(size: usize) -> Self {
        let mut planner = RealFftPlanner::<f64>::new();
        let (forward, inverse) = (
            planner.plan_fft_forward(size),
            planner.plan_fft_inverse(size),
        );
        Fft {
            size,
            forward_scratch: forward.make_scratch_vec(),
            inverse_scratch: inverse.make_scratch_vec(),
            forward,
            inverse,
        }
    }

    pub(crate) fn bins(&self) -> usize {
        self.size / 2 + 1
    }

    /// Spectrum of `time`, whose contents are destroyed.
    pub(crate) fn forward(&mut self, time: &mut [f64], freq: &mut [Complex<f64>]) {
        self.forward
            .process_with_scratch(time, freq, &mut self.forward_scratch)
            .expect("buffers match the FFT size");
    }

    /// Signal with spectrum `freq`, times the FFT size. `freq` is destroyed.
    pub(crate) fn inverse(&mut self, freq: &mut [Complex<f64>], time: &mut [f64]) {
        // A real signal has no imaginary part at 0 Hz or at Nyquist.
        freq[0].im = 0.0;
        freq[self.size / 2].im = 0.0;
        self.inverse
            .process_with_scratch(freq, time, &mut self.inverse_scratch)
            .expect("buffers match the FFT size");
    }
}

/// Normal random numbers the way WORLD makes them: twelve uniform values
/// summed. Using the same generator keeps the WORLD blocks comparable with
/// the reference implementation; the sequence is the same on every run.
pub(crate) struct Randn {
    state: [u32; 4],
}

impl Randn {
    pub(crate) fn new() -> Self {
        Randn {
            state: [123_456_789, 362_436_069, 521_288_629, 88_675_123],
        }
    }

    fn step(&mut self) -> u32 {
        let [x, y, z, w] = self.state;
        let t = x ^ (x << 11);
        let w = (w ^ (w >> 19)) ^ (t ^ (t >> 8));
        self.state = [y, z, self.state[3], w];
        w >> 4
    }

    pub(crate) fn next(&mut self) -> f64 {
        let sum = (0..12).fold(0u32, |sum, _| sum.wrapping_add(self.step()));
        sum as f64 / 268_435_456.0 - 6.0
    }
}
