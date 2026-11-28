use std::any::Any;
use std::sync::Arc;

use num_complex::Complex32;

/// Position on the engine timeline, in samples at the graph sample rate.
pub type SampleTime = i64;

/// What a port carries. Checked when two ports are connected.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StreamType {
    /// Contiguous PCM samples.
    Audio,
    /// One complex spectrum per frame (STFT and friends).
    Spectrum,
    /// One real vector per frame: spectral envelope, band aperiodicity, ...
    Vector,
    /// One number per frame: F0, HNR, gain, ...
    Scalar,
    /// Instants with no value: pitch marks, glottal closures, onsets.
    Marks,
    /// A stream type defined outside the core, identified by name.
    Custom(&'static str),
}

#[derive(Clone, Debug)]
pub enum Payload {
    /// Samples starting at the frame time.
    Audio(Vec<f32>),
    /// Spectrum of the analysis window that starts at the frame time.
    Spectrum(Vec<Complex32>),
    Vector(Vec<f32>),
    Scalar(f32),
    /// An instant. It sits `offset` samples (0..1) past the frame time, so
    /// marks can fall between samples.
    Mark {
        offset: f32,
    },
    Custom {
        kind: &'static str,
        data: Arc<dyn Any + Send + Sync>,
    },
}

impl Payload {
    pub fn stream_type(&self) -> StreamType {
        match self {
            Payload::Audio(_) => StreamType::Audio,
            Payload::Spectrum(_) => StreamType::Spectrum,
            Payload::Vector(_) => StreamType::Vector,
            Payload::Scalar(_) => StreamType::Scalar,
            Payload::Mark { .. } => StreamType::Marks,
            Payload::Custom { kind, .. } => StreamType::Custom(kind),
        }
    }
}

/// A payload pinned to the timeline.
#[derive(Clone, Debug)]
pub struct Frame {
    pub time: SampleTime,
    pub payload: Payload,
}

impl Frame {
    pub fn new(time: SampleTime, payload: Payload) -> Self {
        Frame { time, payload }
    }

    pub fn audio(time: SampleTime, samples: Vec<f32>) -> Self {
        Frame::new(time, Payload::Audio(samples))
    }

    pub fn spectrum(time: SampleTime, bins: Vec<Complex32>) -> Self {
        Frame::new(time, Payload::Spectrum(bins))
    }

    pub fn vector(time: SampleTime, values: Vec<f32>) -> Self {
        Frame::new(time, Payload::Vector(values))
    }

    pub fn scalar(time: SampleTime, value: f32) -> Self {
        Frame::new(time, Payload::Scalar(value))
    }

    /// A mark exactly on a sample.
    pub fn mark(time: SampleTime) -> Self {
        Frame::new(time, Payload::Mark { offset: 0.0 })
    }

    /// A mark anywhere on the timeline, between samples included.
    pub fn mark_at(position: f64) -> Self {
        let time = position.floor();
        Frame::new(
            time as SampleTime,
            Payload::Mark {
                offset: (position - time) as f32,
            },
        )
    }

    /// Where the frame sits on the timeline: its time, plus the sub-sample
    /// offset if it is a mark.
    pub fn position(&self) -> f64 {
        match self.payload {
            Payload::Mark { offset } => self.time as f64 + offset as f64,
            _ => self.time as f64,
        }
    }

    /// How far this frame completes its stream: the time just past its last
    /// sample for audio, its own time for everything else.
    pub fn horizon(&self) -> SampleTime {
        match &self.payload {
            Payload::Audio(samples) => self.time + samples.len() as SampleTime,
            _ => self.time,
        }
    }
}

/// Lay audio frames out on one contiguous buffer.
///
/// Returns the time of the first sample and the samples. Gaps between frames
/// are silence; where frames overlap, the later one in the slice wins.
/// Non-audio frames are ignored.
pub fn collect_audio(frames: &[Frame]) -> (SampleTime, Vec<f32>) {
    let spans = || {
        frames.iter().filter_map(|f| match &f.payload {
            Payload::Audio(samples) => Some((f.time, samples)),
            _ => None,
        })
    };
    let Some(start) = spans().map(|(time, _)| time).min() else {
        return (0, Vec::new());
    };
    let end = spans()
        .map(|(time, samples)| time + samples.len() as SampleTime)
        .max()
        .unwrap_or(start);
    let mut out = vec![0.0; (end - start) as usize];
    for (time, samples) in spans() {
        let at = (time - start) as usize;
        out[at..at + samples.len()].copy_from_slice(samples);
    }
    (start, out)
}
