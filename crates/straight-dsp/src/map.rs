use straight_core::{Block, BlockSpec, Io, Payload, PortSpec, SampleTime, StreamType};

/// A block made from a closure that edits scalar frames. See [`map_scalar`].
pub struct ScalarMap<F> {
    f: F,
}

/// Turn a closure into a block that replaces each value of a scalar stream.
///
/// The closure gets the frame time and the value and returns the new value.
/// Scaling an F0 track this way changes the pitch of whatever is synthesised
/// from it.
pub fn map_scalar<F>(f: F) -> ScalarMap<F>
where
    F: FnMut(SampleTime, f32) -> f32 + Send,
{
    ScalarMap { f }
}

impl<F> Block for ScalarMap<F>
where
    F: FnMut(SampleTime, f32) -> f32 + Send,
{
    fn spec(&self) -> BlockSpec {
        BlockSpec {
            name: "map_scalar",
            inputs: vec![PortSpec::new("in", StreamType::Scalar)],
            outputs: vec![PortSpec::new("out", StreamType::Scalar)],
        }
    }

    fn process(&mut self, io: &mut Io<'_>) {
        while let Some(mut frame) = io.pop(0) {
            if let Payload::Scalar(value) = &mut frame.payload {
                *value = (self.f)(frame.time, *value);
            }
            io.push(0, frame);
        }
        let complete = io.watermark(0);
        io.advance(0, complete);
    }
}
