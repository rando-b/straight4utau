use std::fmt;

use crate::StreamType;

#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    UnknownPort {
        node: String,
        port: String,
    },
    TypeMismatch {
        from: String,
        from_ty: StreamType,
        to: String,
        to_ty: StreamType,
    },
    AlreadyConnected {
        node: String,
        port: String,
    },
    Cycle {
        from: String,
        to: String,
    },
    NotAnInput(String),
    NotAnOutput(String),
    WrongFrameType {
        node: String,
        expected: StreamType,
        got: StreamType,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::UnknownPort { node, port } => {
                write!(f, "block `{node}` has no port `{port}`")
            }
            Error::TypeMismatch {
                from,
                from_ty,
                to,
                to_ty,
            } => write!(
                f,
                "cannot connect `{from}` ({from_ty:?}) to `{to}` ({to_ty:?}): stream types differ"
            ),
            Error::AlreadyConnected { node, port } => {
                write!(f, "input `{port}` of `{node}` already has a source")
            }
            Error::Cycle { from, to } => {
                write!(f, "connecting `{from}` to `{to}` would create a loop")
            }
            Error::NotAnInput(node) => write!(f, "`{node}` is not a graph input"),
            Error::NotAnOutput(node) => write!(f, "`{node}` is not a graph output"),
            Error::WrongFrameType {
                node,
                expected,
                got,
            } => {
                write!(f, "input `{node}` expects {expected:?} frames, got {got:?}")
            }
        }
    }
}

impl std::error::Error for Error {}
