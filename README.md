# straight4utau
straight4utau is a Rust resampler for UTAU and OpenUtau. It uses legacy STRAIGHT for spectral envelope estimation, aperiodicity analysis, and synthesis. It reads the source pitch (F0) from an adjacent `_wav.frq` file in `FREQ0003` format or estimates it from the WAV with a built-in autocorrelation tracker.

## Build and install

Rust 1.88 or newer is required. Cargo writes the executable to `target/release`.

```sh
cargo build --locked --release
cargo test --locked --workspace
```

- In **UTAU on Windows**, select `straight4utau.exe` as **Tool 2 (resample)** in the project settings.
- In **OpenUtau**, place `straight4utau.exe` on Windows or `straight4utau` without an extension on macOS and Linux in the `Resamplers` folder. Set the track renderer to **Classic**, then select the resampler in the track settings. [OpenUtau documentation](https://openutau.com/Resamplers-and-Wavtools/)

## Resampler flags

| Flag | Effect |
| --- | --- |
| `g-100` to `g100` | Formant shift. Positive values lower the formants. |
| `B0` to `B100` | Breathiness. `B50` keeps the aperiodicity estimated by STRAIGHT. |
| `t` | Pitch adjustment in cents, such as `t-15`. |

The resampler ignores unknown flags. It accepts PCM and IEEE floating-point WAV input, mixes channels to mono, and writes 44.1 kHz PCM16 WAV output.

## Acknowledgments

- The vocoder is based on the original legacy STRAIGHT implementation published by Hideki Kawahara. [Upstream repository](https://github.com/HidekiKawahara/legacy_STRAIGHT)
- The Rust port of legacy STRAIGHT used in straight4utau was adapted from the original MATLAB code by [atlantida67](https://github.com/atlantida67).
