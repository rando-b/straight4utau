//! Reading and writing WAV files.

use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::Path;

/// How the samples of a file are written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// Whole numbers of this many bits: 8, 16, 24 or 32.
    Int(u16),
    /// Floating point of this many bits: 32 or 64.
    Float(u16),
}

/// Audio as it is in a file.
#[derive(Clone, Debug, PartialEq)]
pub struct Wav {
    /// Samples a second.
    pub rate: usize,
    /// The samples of each channel, full scale being -1 to 1.
    pub channels: Vec<Vec<f32>>,
    pub format: Format,
}

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    /// The file is not a WAV file, or is cut short.
    NotWav,
    /// A WAV file of a kind that is not read: what it is.
    Unsupported(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(error) => write!(f, "{error}"),
            Error::NotWav => write!(f, "not a WAV file"),
            Error::Unsupported(what) => write!(f, "unsupported WAV file: {what}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        Error::Io(error)
    }
}

const PCM: u16 = 1;
const IEEE_FLOAT: u16 = 3;
const EXTENSIBLE: u16 = 0xFFFE;

pub fn read(path: impl AsRef<Path>) -> Result<Wav, Error> {
    parse(&std::fs::read(path)?)
}

pub fn write(path: impl AsRef<Path>, wav: &Wav) -> Result<(), Error> {
    let path = path.as_ref();
    let data = bytes(wav)?;
    // The wavtool may open the render as soon as its destination appears.
    for attempt in 0..100 {
        let temporary = path.with_file_name(format!(
            ".straight4utau-{}-{attempt}.tmp",
            std::process::id()
        ));
        let mut file = match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
        {
            Ok(file) => file,
            Err(error) if error.kind() == ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error.into()),
        };
        let written = file.write_all(&data);
        drop(file);
        let result = written.and_then(|()| fs::rename(&temporary, path));
        if result.is_err() {
            let _ = fs::remove_file(temporary);
        }
        return Ok(result?);
    }
    Err(std::io::Error::new(
        ErrorKind::AlreadyExists,
        "could not create temporary WAV file",
    )
    .into())
}

/// Read a WAV file held in memory.
pub fn parse(file: &[u8]) -> Result<Wav, Error> {
    let u16_at = |at: usize| {
        file.get(at..at + 2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
    };
    let u32_at = |at: usize| {
        file.get(at..at + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    if file.get(..4) == Some(b"RF64") {
        return Err(Error::Unsupported("RF64, a file over 4 GB".into()));
    }
    if file.get(..4) != Some(b"RIFF") || file.get(8..12) != Some(b"WAVE") {
        return Err(Error::NotWav);
    }

    let mut layout = None;
    let mut at = 12;
    while let (Some(name), Some(size)) = (file.get(at..at + 4), u32_at(at + 4)) {
        let body = at + 8;
        if name == b"fmt " {
            if size < 16 {
                return Err(Error::NotWav);
            }
            let (Some(mut tag), Some(channels), Some(rate), Some(bits)) = (
                u16_at(body),
                u16_at(body + 2),
                u32_at(body + 4),
                u16_at(body + 14),
            ) else {
                return Err(Error::NotWav);
            };
            if tag == EXTENSIBLE {
                // The real format is the start of the identifier further in.
                if size < 40 {
                    return Err(Error::NotWav);
                }
                tag = u16_at(body + 24).ok_or(Error::NotWav)?;
            }
            let format = match (tag, bits) {
                (PCM, 8 | 16 | 24 | 32) => Format::Int(bits),
                (IEEE_FLOAT, 32 | 64) => Format::Float(bits),
                _ => {
                    return Err(Error::Unsupported(format!(
                        "format {tag} with {bits} bits a sample"
                    )));
                }
            };
            if channels == 0 || rate == 0 {
                return Err(Error::NotWav);
            }
            layout = Some((format, channels as usize, rate as usize));
        } else if name == b"data" {
            let (format, count, rate) = layout.ok_or(Error::NotWav)?;
            // A size of nothing or of everything means "to the end", as
            // programs that write while recording leave it.
            let end = match size {
                0 | u32::MAX => file.len(),
                size => (body + size as usize).min(file.len()),
            };
            let data = &file[body.min(end)..end];
            let width = match format {
                Format::Int(bits) | Format::Float(bits) => bits as usize / 8,
            };
            let mut channels = vec![Vec::with_capacity(data.len() / (width * count)); count];
            for frame in data.chunks_exact(width * count) {
                for (channel, sample) in channels.iter_mut().zip(frame.chunks_exact(width)) {
                    channel.push(match format {
                        Format::Int(8) => (sample[0] as f32 - 128.0) / 128.0,
                        Format::Int(16) => {
                            i16::from_le_bytes([sample[0], sample[1]]) as f32 / 32_768.0
                        }
                        Format::Int(24) => {
                            (i32::from_le_bytes([0, sample[0], sample[1], sample[2]]) >> 8) as f32
                                / 8_388_608.0
                        }
                        Format::Int(_) => {
                            (i32::from_le_bytes([sample[0], sample[1], sample[2], sample[3]])
                                as f64
                                / 2_147_483_648.0) as f32
                        }
                        Format::Float(32) => {
                            f32::from_le_bytes([sample[0], sample[1], sample[2], sample[3]])
                        }
                        Format::Float(_) => f64::from_le_bytes([
                            sample[0], sample[1], sample[2], sample[3], sample[4], sample[5],
                            sample[6], sample[7],
                        ]) as f32,
                    });
                }
            }
            return Ok(Wav {
                rate,
                channels,
                format,
            });
        }
        // Chunks are padded to an even length.
        at = body + size as usize + (size as usize & 1);
    }
    Err(Error::NotWav)
}

/// A WAV file of this audio. Whole-number formats cannot hold anything
/// over full scale: it is clipped.
pub fn bytes(wav: &Wav) -> Result<Vec<u8>, Error> {
    let (tag, bits) = match wav.format {
        Format::Int(bits @ (8 | 16 | 24 | 32)) => (PCM, bits),
        Format::Float(bits @ (32 | 64)) => (IEEE_FLOAT, bits),
        format => return Err(Error::Unsupported(format!("{format:?}"))),
    };
    let count = wav.channels.len();
    let length = wav.channels.first().map_or(0, Vec::len);
    if count == 0 || count > u16::MAX as usize {
        return Err(Error::Unsupported(format!("{count} channels")));
    }
    if wav.channels.iter().any(|channel| channel.len() != length) {
        return Err(Error::Unsupported("channels of different lengths".into()));
    }
    let width = bits as usize / 8;
    let data = length * count * width;
    if data > u32::MAX as usize - 36 {
        return Err(Error::Unsupported("more than 4 GB of audio".into()));
    }

    let mut file = Vec::with_capacity(44 + data);
    file.extend_from_slice(b"RIFF");
    file.extend_from_slice(&(36 + data as u32).to_le_bytes());
    file.extend_from_slice(b"WAVEfmt ");
    file.extend_from_slice(&16u32.to_le_bytes());
    file.extend_from_slice(&tag.to_le_bytes());
    file.extend_from_slice(&(count as u16).to_le_bytes());
    file.extend_from_slice(&(wav.rate as u32).to_le_bytes());
    file.extend_from_slice(&((wav.rate * count * width) as u32).to_le_bytes());
    file.extend_from_slice(&((count * width) as u16).to_le_bytes());
    file.extend_from_slice(&bits.to_le_bytes());
    file.extend_from_slice(b"data");
    file.extend_from_slice(&(data as u32).to_le_bytes());
    for index in 0..length {
        for channel in &wav.channels {
            let sample = channel[index];
            let whole = |scale: f64| (sample as f64 * scale).round().clamp(-scale, scale - 1.0);
            match wav.format {
                Format::Int(8) => file.push((whole(128.0) + 128.0) as u8),
                Format::Int(16) => file.extend_from_slice(&(whole(32_768.0) as i16).to_le_bytes()),
                Format::Int(24) => {
                    file.extend_from_slice(&(whole(8_388_608.0) as i32).to_le_bytes()[..3])
                }
                Format::Int(_) => {
                    file.extend_from_slice(&(whole(2_147_483_648.0) as i32).to_le_bytes())
                }
                Format::Float(32) => file.extend_from_slice(&sample.to_le_bytes()),
                Format::Float(_) => file.extend_from_slice(&(sample as f64).to_le_bytes()),
            }
        }
    }
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_format_comes_back_as_it_was_written() {
        let channels = vec![
            vec![0.0, 0.5, -0.5, 0.999, -1.0, 0.123_456],
            vec![0.25, -0.25, 0.0, -0.75, 0.75, -0.000_1],
        ];
        for (format, exact) in [
            (Format::Int(8), 1.0 / 128.0),
            (Format::Int(16), 1.0 / 32_768.0),
            (Format::Int(24), 1.0 / 8_388_608.0),
            (Format::Int(32), 1e-7),
            (Format::Float(32), 0.0),
            (Format::Float(64), 0.0),
        ] {
            let wav = Wav {
                rate: 48_000,
                channels: channels.clone(),
                format,
            };
            let back = parse(&bytes(&wav).unwrap()).unwrap();
            assert_eq!((back.rate, back.format), (48_000, format));
            assert_eq!(back.channels.len(), 2);
            for (was, is) in wav.channels.iter().zip(&back.channels) {
                assert_eq!(was.len(), is.len(), "{format:?}: length");
                for (a, b) in was.iter().zip(is) {
                    assert!((a - b).abs() <= exact, "{format:?}: {a} came back as {b}");
                }
            }
        }
    }

    #[test]
    fn what_is_over_full_scale_is_clipped_in_whole_numbers() {
        let wav = Wav {
            rate: 44_100,
            channels: vec![vec![1.5, -1.5]],
            format: Format::Int(16),
        };
        let back = parse(&bytes(&wav).unwrap()).unwrap();
        assert!((back.channels[0][0] - 32_767.0 / 32_768.0).abs() < 1e-9);
        assert_eq!(back.channels[0][1], -1.0);
    }

    #[test]
    fn other_chunks_and_the_long_header_are_read_past() {
        // A 24-bit file as recording programs write it: a chunk of notes
        // of odd length before the format, and the extensible header.
        let mut file = Vec::new();
        file.extend_from_slice(b"RIFF\0\0\0\0WAVE");
        file.extend_from_slice(b"LIST\x03\0\0\0abc\0");
        file.extend_from_slice(b"fmt \x28\0\0\0");
        file.extend_from_slice(&EXTENSIBLE.to_le_bytes());
        file.extend_from_slice(&1u16.to_le_bytes());
        file.extend_from_slice(&96_000u32.to_le_bytes());
        file.extend_from_slice(&288_000u32.to_le_bytes());
        file.extend_from_slice(&3u16.to_le_bytes());
        file.extend_from_slice(&24u16.to_le_bytes());
        file.extend_from_slice(&22u16.to_le_bytes());
        file.extend_from_slice(&24u16.to_le_bytes());
        file.extend_from_slice(&4u32.to_le_bytes());
        file.extend_from_slice(&PCM.to_le_bytes());
        file.extend_from_slice(&[0; 14]);
        file.extend_from_slice(b"data\x06\0\0\0");
        file.extend_from_slice(&[0, 0, 0x40, 0, 0, 0xC0]);
        let wav = parse(&file).unwrap();
        assert_eq!((wav.rate, wav.format), (96_000, Format::Int(24)));
        assert_eq!(wav.channels, vec![vec![0.5, -0.5]]);
    }

    #[test]
    fn what_is_not_a_wav_file_is_refused() {
        assert!(matches!(parse(b"ID3\x04 not audio"), Err(Error::NotWav)));
        assert!(matches!(parse(b""), Err(Error::NotWav)));
        assert!(matches!(
            parse(b"RF64\0\0\0\0WAVE"),
            Err(Error::Unsupported(_))
        ));
    }
}
