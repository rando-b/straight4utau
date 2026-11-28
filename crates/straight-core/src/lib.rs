//! Timestamped streams, blocks, and the graph that runs them.
//!
//! Everything that flows between blocks is a [`Frame`]: a payload pinned to a
//! position on one shared sample timeline. Audio, STFT frames, F0 values and
//! pitch marks all travel the same way, so a block is free to consume one kind
//! of stream and produce another at a different rate.

mod block;
mod error;
mod frame;
mod graph;

pub use block::{Block, BlockSpec, Context, Io, PortSpec};
pub use error::Error;
pub use frame::{Frame, Payload, SampleTime, StreamType, collect_audio};
pub use graph::{Graph, NodeId};
pub use num_complex::Complex32;
