//! DSP blocks used by the legacy STRAIGHT resampler.

mod analysis;
mod buffer;
mod filter;
mod resample;
mod spectral;
mod straight;

#[cfg(test)]
mod map;
#[cfg(test)]
mod testing;
#[cfg(test)]
mod track;

pub use filter::Highpass;
pub use resample::Resample;
pub use straight::{StraightAperiodicity, StraightSpectrum, StraightSynth};

#[cfg(test)]
use {map::map_scalar, track::InterpolatePitch};
