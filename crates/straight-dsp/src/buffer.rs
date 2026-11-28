//! Input buffers shared by blocks that look at more than one frame at a time.

use std::collections::VecDeque;
use std::f64::consts::PI;

use straight_core::{Complex32, Frame, Io, Payload, SampleTime};

/// A sliding stretch of audio addressed by timeline position.
#[derive(Default)]
pub(crate) struct Tape {
    start: SampleTime,
    data: VecDeque<f32>,
    started: bool,
    /// Time of the first sample that ever arrived.
    origin: SampleTime,
}

impl Tape {
    /// Take every waiting audio frame from an input.
    pub(crate) fn ingest(&mut self, io: &mut Io<'_>, port: usize) {
        while let Some(frame) = io.pop(port) {
            if let Payload::Audio(samples) = frame.payload {
                self.append(frame.time, &samples);
            }
        }
    }

    fn append(&mut self, time: SampleTime, samples: &[f32]) {
        if !self.started {
            self.start = time;
            self.origin = time;
            self.started = true;
        }
        let end = self.end();
        if time >= end {
            // A gap in the stream is silence.
            self.data
                .extend(std::iter::repeat_n(0.0, (time - end) as usize));
            self.data.extend(samples);
        } else {
            // Audio that overlaps what is already here is dropped.
            let skip = ((end - time) as usize).min(samples.len());
            self.data.extend(&samples[skip..]);
        }
    }

    /// True once any audio has arrived.
    pub(crate) fn started(&self) -> bool {
        self.started
    }

    /// Time of the first sample of the stream, held or not.
    pub(crate) fn origin(&self) -> SampleTime {
        self.origin
    }

    /// Time just past the newest sample.
    pub(crate) fn end(&self) -> SampleTime {
        self.start + self.data.len() as SampleTime
    }

    /// The sample at `time`, or silence outside what is held.
    pub(crate) fn get(&self, time: SampleTime) -> f32 {
        if time < self.start {
            return 0.0;
        }
        self.data
            .get((time - self.start) as usize)
            .copied()
            .unwrap_or(0.0)
    }

    /// Forget everything before `time`.
    pub(crate) fn discard_before(&mut self, time: SampleTime) {
        let count = ((time - self.start).max(0) as usize).min(self.data.len());
        self.data.drain(..count);
        self.start += count as SampleTime;
    }
}

/// Overlap-add output buffer addressed by timeline position. Finished audio
/// leaves on output port 0.
#[derive(Default)]
pub(crate) struct Ola {
    pub(crate) start: SampleTime,
    acc: VecDeque<f32>,
}

impl Ola {
    pub(crate) fn add(&mut self, time: SampleTime, value: f32) {
        if time < self.start {
            return;
        }
        let index = (time - self.start) as usize;
        if index >= self.acc.len() {
            self.acc.resize(index + 1, 0.0);
        }
        self.acc[index] += value;
    }

    /// Emit everything before `time` as finished audio. Stretches nothing was
    /// added to come out as silence.
    pub(crate) fn release_before(&mut self, time: SampleTime, io: &mut Io<'_>) {
        let count = (time - self.start).max(0) as usize;
        if count == 0 {
            return;
        }
        if self.acc.len() < count {
            self.acc.resize(count, 0.0);
        }
        let samples = self.acc.drain(..count).collect();
        io.push(0, Frame::audio(self.start, samples));
        self.start += count as SampleTime;
    }
}

/// Modified Bessel function of the first kind, order zero.
fn bessel_i0(x: f64) -> f64 {
    let quarter = x * x / 4.0;
    let (mut sum, mut term) = (1.0, 1.0);
    for k in 1..200 {
        term *= quarter / (k * k) as f64;
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

/// Zero crossings of a [`Sinc`] either side of its middle, before it is
/// widened to keep out what would alias.
const SINC_REACH: f64 = 16.0;

/// Points the window of a [`Sinc`] is tabulated at.
const SINC_TABLE: usize = 4_096;

/// Reads a [`Tape`] anywhere between its samples and at any speed: a
/// Kaiser-windowed sinc interpolator that is also the low-pass a faster
/// reading needs.
pub(crate) struct Sinc {
    /// Kaiser window over half the kernel, from its middle to its end.
    window: Vec<f64>,
}

impl Default for Sinc {
    fn default() -> Self {
        let window = (0..=SINC_TABLE)
            .map(|i| {
                let along = i as f64 / SINC_TABLE as f64;
                bessel_i0(9.0 * (1.0 - along * along).max(0.0).sqrt())
            })
            .collect();
        Sinc { window }
    }
}

impl Sinc {
    /// How far a reading reaches either side of its position, in samples.
    /// `cutoff` is the share of the band that is kept, 1 for all of it.
    pub(crate) fn reach(cutoff: f64) -> f64 {
        SINC_REACH / cutoff.min(1.0)
    }

    /// The tape at `position`, which may fall between samples, with
    /// everything above `cutoff` of the band taken out: read every
    /// `1 / cutoff` samples, nothing aliases.
    pub(crate) fn read(&self, tape: &Tape, position: f64, cutoff: f64) -> f32 {
        let cutoff = cutoff.min(1.0);
        let reach = Self::reach(cutoff);
        let first = (position - reach).ceil() as SampleTime;
        let last = (position + reach).floor() as SampleTime;

        // sin(PI * cutoff * (n - position)) for successive n, by rotation.
        let start = PI * cutoff * (first as f64 - position);
        let (mut sin, mut cos) = start.sin_cos();
        let (step_sin, step_cos) = (PI * cutoff).sin_cos();

        let (mut sum, mut gain) = (0.0f64, 0.0f64);
        for n in first..=last {
            let offset = n as f64 - position;
            let sinc = if offset.abs() < 1e-9 {
                1.0
            } else {
                sin / (PI * cutoff * offset)
            };
            let along = (offset.abs() / reach).min(1.0) * SINC_TABLE as f64;
            let base = (along as usize).min(SINC_TABLE - 1);
            let window = self.window[base]
                + (self.window[base + 1] - self.window[base]) * (along - base as f64);
            let weight = sinc * window;
            sum += weight * tape.get(n) as f64;
            gain += weight;
            (sin, cos) = (
                sin * step_cos + cos * step_sin,
                cos * step_cos - sin * step_sin,
            );
        }
        (sum / gain) as f32
    }
}

/// The stretch of time a track of frames speaks for. Each frame speaks for
/// the time nearer to it than to any other frame, and the end frames reach
/// as far outwards as inwards.
#[derive(Default)]
pub(crate) struct Span {
    /// Times of the first two frames that ever arrived.
    head: [Option<SampleTime>; 2],
    /// Times of the latest two frames.
    tail: [Option<SampleTime>; 2],
}

impl Span {
    /// Take note of a frame.
    pub(crate) fn note(&mut self, time: SampleTime) {
        match &mut self.head {
            [first @ None, _] => *first = Some(time),
            [_, second @ None] => *second = Some(time),
            _ => {}
        }
        self.tail = [self.tail[1], Some(time)];
    }

    /// Where the stretch begins. `None` until the first two frames are in.
    pub(crate) fn begin(&self) -> Option<SampleTime> {
        let (first, second) = (self.head[0]?, self.head[1]?);
        Some(first - (second - first + 1) / 2)
    }

    /// Where the stretch ends, given that no more frames will come. `None`
    /// for fewer than two frames.
    pub(crate) fn end(&self) -> Option<SampleTime> {
        let (previous, last) = (self.tail[0]?, self.tail[1]?);
        Some(last + (last - previous) / 2)
    }
}

/// A sparse track of pitch values in Hz, 0 meaning unvoiced, read between
/// its frames.
pub(crate) struct Track {
    frames: VecDeque<(SampleTime, f32)>,
    watermark: SampleTime,
    span: Span,
}

impl Default for Track {
    fn default() -> Self {
        Track {
            frames: VecDeque::new(),
            watermark: SampleTime::MIN,
            span: Span::default(),
        }
    }
}

impl Track {
    /// Take every waiting scalar frame from an input.
    pub(crate) fn ingest(&mut self, io: &mut Io<'_>, port: usize) {
        while let Some(frame) = io.pop(port) {
            if let Payload::Scalar(value) = frame.payload {
                self.frames.push_back((frame.time, value));
                self.span.note(frame.time);
            }
        }
        self.watermark = io.watermark(port);
    }

    /// Where the stretch of time the track speaks for begins; see [`Span`].
    /// `None` until the first two frames are in.
    pub(crate) fn begin(&self) -> Option<SampleTime> {
        self.span.begin()
    }

    /// Where the stretch of time the track speaks for ends. `None` until the
    /// track has ended.
    pub(crate) fn end(&self) -> Option<SampleTime> {
        if self.ended() { self.span.end() } else { None }
    }

    /// True once the track will get no more frames.
    pub(crate) fn ended(&self) -> bool {
        self.watermark == SampleTime::MAX
    }

    /// The pitch at `time`. Between two voiced frames it glides from one to
    /// the other; next to an unvoiced frame it takes the nearer of the two,
    /// so voicing changes half-way between frames. Outside the track it holds
    /// the nearest frame, and an empty finished track reads as 0.
    ///
    /// `None` while the frame after `time` has not arrived and may still
    /// come.
    pub(crate) fn at(&self, time: SampleTime) -> Option<f32> {
        let after = self.frames.partition_point(|&(t, _)| t <= time);
        let (previous, next) = (
            after.checked_sub(1).map(|i| self.frames[i]),
            self.frames.get(after).copied(),
        );
        if next.is_none() && self.watermark != SampleTime::MAX {
            return None;
        }
        Some(match (previous, next) {
            (None, None) => 0.0,
            (Some((_, value)), None) | (None, Some((_, value))) => value,
            (Some((t0, a)), Some((t1, b))) => {
                let along = (time - t0) as f32 / (t1 - t0) as f32;
                if a > 0.0 && b > 0.0 {
                    a * (b / a).powf(along)
                } else if along <= 0.5 {
                    a
                } else {
                    b
                }
            }
        })
    }

    /// Forget frames that can no longer be the value in force at or after
    /// `time`.
    pub(crate) fn discard_before(&mut self, time: SampleTime) {
        while self.frames.len() > 1 && self.frames[1].0 <= time {
            self.frames.pop_front();
        }
    }
}

/// What a [`Curves`] track can hold: the values of one kind of frame.
pub(crate) trait Element: Sized {
    fn take(payload: Payload) -> Option<Vec<Self>>;
}

impl Element for f32 {
    fn take(payload: Payload) -> Option<Vec<f32>> {
        match payload {
            Payload::Vector(values) => Some(values),
            _ => None,
        }
    }
}

impl Element for Complex32 {
    fn take(payload: Payload) -> Option<Vec<Complex32>> {
        match payload {
            Payload::Spectrum(values) => Some(values),
            _ => None,
        }
    }
}

/// The frames of a [`Curves`] track either side of a time.
pub(crate) struct Between<'a, T> {
    pub(crate) before: &'a [T],
    pub(crate) after: &'a [T],
    /// How far the time is from the first frame towards the second, 0 to 1.
    pub(crate) along: f64,
}

/// A track of vectors (spectral envelopes, harmonics and the like), read
/// between its frames.
pub(crate) struct Curves<T = f32> {
    frames: VecDeque<(SampleTime, Vec<T>)>,
    ended: bool,
    span: Span,
}

impl<T> Default for Curves<T> {
    fn default() -> Self {
        Curves {
            frames: VecDeque::new(),
            ended: false,
            span: Span::default(),
        }
    }
}

impl<T: Element> Curves<T> {
    /// Take every waiting frame from an input.
    pub(crate) fn ingest(&mut self, io: &mut Io<'_>, port: usize) {
        while let Some(frame) = io.pop(port) {
            if let Some(values) = T::take(frame.payload) {
                self.frames.push_back((frame.time, values));
                self.span.note(frame.time);
            }
        }
        self.ended = io.ended(port);
    }

    /// The frames either side of `time`. Outside the track both are the
    /// nearest frame.
    ///
    /// `None` while the frame after `time` has not arrived and may still
    /// come, and for a track that ended without a single frame.
    pub(crate) fn between(&self, time: SampleTime) -> Option<Between<'_, T>> {
        let after = self.frames.partition_point(|(t, _)| *t <= time);
        let previous = after.checked_sub(1).map(|i| &self.frames[i]);
        fn only<T>((_, values): &(SampleTime, Vec<T>)) -> Between<'_, T> {
            Between {
                before: values,
                after: values,
                along: 0.0,
            }
        }
        match (previous, self.frames.get(after)) {
            (Some((t0, a)), Some((t1, b))) => Some(Between {
                before: a,
                after: b,
                along: (time - t0) as f64 / (t1 - t0) as f64,
            }),
            (None, Some(first)) => Some(only(first)),
            (Some(last), None) if self.ended => Some(only(last)),
            _ => None,
        }
    }

    /// As [`between`](Curves::between), without the frame times.
    pub(crate) fn around(&self, time: SampleTime) -> Option<(&[T], &[T], f64)> {
        self.between(time)
            .map(|found| (found.before, found.after, found.along))
    }

    /// True once the track will get no more frames.
    pub(crate) fn ended(&self) -> bool {
        self.ended
    }

    /// Forget frames that can no longer be next to `time` or anything later.
    pub(crate) fn discard_before(&mut self, time: SampleTime) {
        while self.frames.len() > 1 && self.frames[1].0 <= time {
            self.frames.pop_front();
        }
    }
}
