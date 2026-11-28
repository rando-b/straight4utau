mod pitch;
mod render;
mod utau;
mod wav;

use std::ffi::OsString;
use std::path::Path;
use std::process::ExitCode;

use pitch::Track;
use render::Timing;
use utau::Request;
use wav::{Format, Wav};

const RATE: usize = 44_100;

fn main() -> ExitCode {
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    if args.len() == 1 && utau::is_help(&args[0]) {
        println!("{}", utau::USAGE);
        return ExitCode::SUCCESS;
    }
    if args.len() == 1 && args[0] == "--version" {
        println!("straight4utau {}", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }
    let request = match Request::parse(&args) {
        Ok(request) => request,
        Err(error) => {
            eprintln!("straight4utau: {error}");
            return ExitCode::from(2);
        }
    };
    match run(&request) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("straight4utau: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(request: &Request) -> Result<(), Box<dyn std::error::Error>> {
    let wav = wav::read(&request.input)
        .map_err(|error| format!("{}: {error}", request.input.display()))?;
    if same_path(&request.input, &request.output) {
        return Err("input and output must be different WAV files".into());
    }
    if !(8_000..=384_000).contains(&wav.rate) {
        return Err(format!("unsupported input sample rate: {} Hz", wav.rate).into());
    }
    let input_len = wav.channels[0].len();
    let to_samples = |ms: f64| (ms * wav.rate as f64 / 1000.0).round() as usize;
    let start = to_samples(request.offset).min(input_len);
    let end = if request.cutoff < 0.0 {
        start
            .saturating_add(to_samples(-request.cutoff))
            .min(input_len)
    } else {
        input_len.saturating_sub(to_samples(request.cutoff))
    };
    if start >= end {
        return Err("offset and cutoff select an empty interval".into());
    }

    let mut mono = vec![0.0; end - start];
    for channel in &wav.channels {
        for (sample, &value) in mono.iter_mut().zip(&channel[start..end]) {
            if value.is_finite() {
                *sample += value.clamp(-1.0, 1.0) / wav.channels.len() as f32;
            }
        }
    }
    let audio = render::convert_rate(mono, wav.rate)?;
    let timing = Timing::new(audio.len(), request)?;
    let frq = Track::read_frq(&request.input);
    let track = Track::analyse(&audio, frq.as_ref(), start, wav.rate);
    let samples = render::render(&audio, &track, &timing, request)?;
    if samples.len() != timing.len() {
        return Err("STRAIGHT synthesis returned an incomplete render".into());
    }
    let result = Wav {
        rate: RATE,
        channels: vec![samples],
        format: Format::Int(16),
    };
    wav::write(&request.output, &result)
        .map_err(|error| format!("{}: {error}", request.output.display()))?;
    Ok(())
}

fn same_path(input: &Path, output: &Path) -> bool {
    input == output
        || std::fs::canonicalize(input)
            .ok()
            .is_some_and(|path| std::fs::canonicalize(output).is_ok_and(|output| output == path))
}
