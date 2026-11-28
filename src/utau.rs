use std::ffi::{OsStr, OsString};
use std::path::PathBuf;

pub const USAGE: &str = "Usage: straight4utau input.wav output.wav note velocity \
    [flags [offset length [consonant [cutoff [volume [modulation [!tempo [pitchbend]]]]]]]]";

pub enum Note {
    Hertz(f64),
    Ratio(f64),
}

pub struct Request {
    pub input: PathBuf,
    pub output: PathBuf,
    pub note: Note,
    pub velocity: f64,
    pub flags: Flags,
    pub offset: f64,
    pub length: Option<f64>,
    pub consonant: f64,
    pub cutoff: f64,
    pub volume: f32,
    pub modulation: f64,
    pub bend: PitchBend,
}

impl Request {
    pub fn parse(args: &[OsString]) -> Result<Self, String> {
        if !(4..=13).contains(&args.len()) {
            return Err(USAGE.into());
        }
        let arg = |index: usize| {
            args.get(index)
                .map(|value| {
                    value
                        .to_str()
                        .ok_or_else(|| format!("invalid text in argument {}", index + 1))
                })
                .transpose()
        };
        let number = |index, name, default| {
            arg(index)?
                .filter(|value| !value.is_empty())
                .map_or(Ok(default), |value| finite(value, name))
        };
        let tempo = arg(11)?
            .filter(|value| !value.is_empty())
            .map_or(Ok(120.0), |value| {
                finite(value.strip_prefix('!').unwrap_or(value), "tempo")
            })?;
        if !(tempo > 0.0 && (625.0 / tempo).is_finite()) {
            return Err("tempo must be positive".into());
        }
        let length = arg(6)?
            .filter(|value| !value.is_empty())
            .map(|value| finite(value, "length"))
            .transpose()?;
        if length.is_some_and(|value| value < 0.0) {
            return Err("length must be nonnegative".into());
        }
        Ok(Self {
            input: PathBuf::from(&args[0]),
            output: PathBuf::from(&args[1]),
            note: note(arg(2)?.unwrap_or_default())?,
            velocity: number(3, "velocity", 100.0)?.clamp(0.0, 200.0),
            flags: Flags::parse(arg(4)?.unwrap_or_default()),
            offset: number(5, "offset", 0.0)?,
            length,
            consonant: number(7, "consonant", 0.0)?,
            cutoff: number(8, "cutoff", 0.0)?,
            volume: (number(9, "volume", 100.0)?.clamp(0.0, 200.0) / 100.0) as f32,
            modulation: number(10, "modulation", 0.0)?.clamp(-100.0, 100.0) / 100.0,
            bend: PitchBend::parse(arg(12)?.unwrap_or_default(), 625.0 / tempo)?,
        })
    }
}

pub fn is_help(arg: &OsStr) -> bool {
    arg == "--help" || arg == "-h" || arg == "/?"
}

fn finite(value: &str, name: &str) -> Result<f64, String> {
    value
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("invalid {name}: {value:?}"))
}

fn note(value: &str) -> Result<Note, String> {
    if let Ok(percent) = finite(value.trim_end_matches('%'), "pitch percent")
        && percent > 0.0
    {
        return Ok(Note::Ratio(percent / 100.0));
    }
    let invalid =
        || format!("invalid note: {value:?} (expected a note such as C#4 or a pitch percent)");
    let mut chars = value.chars().peekable();
    let semitone = match chars.next().map(|ch| ch.to_ascii_uppercase()) {
        Some('C') => 0,
        Some('D') => 2,
        Some('E') => 4,
        Some('F') => 5,
        Some('G') => 7,
        Some('A') => 9,
        Some('B') => 11,
        _ => return Err(invalid()),
    };
    let accidental = match chars.peek() {
        Some('#' | '♯') => 1,
        Some('b' | '♭') => -1,
        _ => 0,
    };
    if accidental != 0 {
        chars.next();
    }
    let octave: i32 = chars.collect::<String>().parse().map_err(|_| invalid())?;
    let midi = (i64::from(octave) + 1) * 12 + semitone + accidental;
    if !(0..=127).contains(&midi) {
        return Err(invalid());
    }
    Ok(Note::Hertz(
        440.0 * 2.0_f64.powf((midi as f64 - 69.0) / 12.0),
    ))
}

pub struct Flags {
    pub formants: f64,
    pub breathiness: f32,
    pub tune_cents: f64,
}

impl Flags {
    fn parse(text: &str) -> Self {
        let mut flags = Self {
            formants: 1.0,
            breathiness: 0.0,
            tune_cents: 0.0,
        };
        let bytes = text.as_bytes();
        let mut index = 0;
        while index < bytes.len() {
            let flag = bytes[index];
            index += 1;
            if !flag.is_ascii_alphabetic() {
                continue;
            }
            let start = index;
            if matches!(bytes.get(index), Some(b'+' | b'-')) {
                index += 1;
            }
            while bytes.get(index).is_some_and(u8::is_ascii_digit) {
                index += 1;
            }
            if let Ok(value) = text[start..index].parse::<i32>() {
                match flag {
                    b'g' => {
                        flags.formants = 2.0_f64.powf(-f64::from(value.clamp(-100, 100)) / 100.0)
                    }
                    b'B' => flags.breathiness = (value.clamp(0, 100) - 50) as f32 / 50.0,
                    b't' => flags.tune_cents = f64::from(value),
                    _ => {}
                }
            }
        }
        flags
    }
}

pub struct PitchBend {
    // Exclusive end and signed cents for each run. Long repeated sections stay compact.
    runs: Vec<(usize, i16)>,
    step_ms: f64,
}

impl PitchBend {
    fn parse(text: &str, step_ms: f64) -> Result<Self, String> {
        let mut data = text.as_bytes();
        let mut runs: Vec<(usize, i16)> = Vec::new();
        let invalid = || "invalid pitch bend (expected UTAU Base64/RLE)".to_string();
        while let Some(&first) = data.first() {
            if first == b'#' {
                let close = data[1..]
                    .iter()
                    .position(|&b| b == b'#')
                    .ok_or_else(invalid)?
                    + 1;
                let repeats = std::str::from_utf8(&data[1..close])
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .ok_or_else(invalid)?;
                let (end, _) = runs.last_mut().ok_or_else(invalid)?;
                *end = end.checked_add(repeats).ok_or_else(invalid)?;
                data = &data[close + 1..];
            } else {
                let second = *data.get(1).ok_or_else(invalid)?;
                let bits =
                    (digit(first).ok_or_else(invalid)? << 6) | digit(second).ok_or_else(invalid)?;
                let value = if bits >= 2048 { bits - 4096 } else { bits };
                let end = runs
                    .last()
                    .map_or(0, |run| run.0)
                    .checked_add(1)
                    .ok_or_else(invalid)?;
                runs.push((end, value));
                data = &data[2..];
            }
        }
        Ok(Self { runs, step_ms })
    }

    pub fn cents(&self, ms: f64) -> f64 {
        let position = ms / self.step_ms;
        let index = position as usize;
        let run = self.runs.partition_point(|&(end, _)| end <= index);
        let Some(&(end, value)) = self.runs.get(run) else {
            return self.runs.last().map_or(0.0, |&(_, cents)| f64::from(cents));
        };
        let next = self.runs.get(run + 1).map_or(value, |&(_, cents)| cents);
        let value = f64::from(value);
        if index + 1 == end {
            value + (f64::from(next) - value) * position.fract()
        } else {
            value
        }
    }
}

fn digit(byte: u8) -> Option<i16> {
    let digit = match byte {
        b'A'..=b'Z' => byte - b'A',
        b'a'..=b'z' => byte - b'a' + 26,
        b'0'..=b'9' => byte - b'0' + 52,
        b'+' => 62,
        b'/' => 63,
        _ => return None,
    };
    Some(i16::from(digit))
}
