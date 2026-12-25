# Changelog

All notable changes to Neva Voice will be documented in this file.

## [0.3.0] - 2026-12-25

### Added

- Persistent voice inference daemon.
- Unix domain socket communication.
- Daemon lifecycle management through the CLI.
- Japanese speech synthesis with optional delivery instructions.
- Clipboard input and WAV audio export.
- Native macOS audio playback.
- Configurable graph compilation and MLX cache limits.
- Performance benchmarks and stability testing utilities.

### Performance

- Cached Irodori v5 reference latents.
- Compiled the DiT velocity function using MLX.
- Limited the default MLX memory cache to 1 GiB.
- Reduced observed warm CLI latency to approximately 1.8 seconds for a short Japanese utterance.

### Validation

- Verified numerical equivalence of cached reference latents in selected test cases.
- Conducted subjective listening comparisons for compiled inference.
- Completed 100 fixed-input stress test requests.
- Completed 50 dynamic-input stress test requests.
- Validated CLI speech generation, emotion instructions, audio export, and daemon lifecycle management.

### Known Limitations

- Compiled inference is not numerically identical to uncompiled inference.
- Streaming audio generation is not currently supported.
- Inference requests are processed sequentially.
- Internal Irodori-TTS API dependencies require compatibility validation when upgrading MLX Audio.
