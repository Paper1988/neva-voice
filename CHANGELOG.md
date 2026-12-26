# Changelog

All notable changes to Neva Voice will be documented in this file.

## [0.4.0] - 2026-12-26

### Added

- Asynchronous speech generation service.
- Thread-safe FIFO task queue.
- Dedicated inference worker with persistent model initialization.
- Concurrent IPC request handling.
- Task submission, retrieval, waiting, and cancellation.
- Task lifecycle states and execution timestamps.
- Queue statistics and worker health reporting.
- Pending task capacity limits.
- Bounded terminal task history with TTL-based expiration.
- Single-instance daemon protection using a process lock.
- Stale Unix domain socket recovery during startup.
- Structured IPC error codes and client exceptions.
- CLI restart command.
- Asynchronous service benchmarks and stress testing utilities.
- Task queue, concurrency, and daemon lifecycle tests.
- Ruff formatting, linting, and Pyright type checking.

### Changed

- Separated IPC request handling from model inference.
- Moved model initialization and inference into a dedicated worker thread.
- Preserved synchronous speech generation through the asynchronous task queue.
- Improved graceful shutdown to finish accepted inference tasks.
- Added request size, text length, instruction length, and timeout validation.
- Improved CLI error messages and exit codes.
- Validated output file extensions before submitting inference tasks.
- Preserved structured protocol errors across the server and client boundary.

### Fixed

- Prevented multiple daemon instances from acquiring the same service lock.
- Improved recovery from stale Unix domain sockets during startup.
- Prevented unbounded pending task and terminal history growth.
- Improved daemon startup failure reporting.
- Improved offline connection error handling.
- Prevented invalid CLI output formats from triggering unnecessary inference.
- Preserved Hugging Face repository ID handling during model loading.

### Performance

Release candidate measurements on a MacBook Air M5 with 24 GB of unified memory:

- Mean short-utterance latency: 0.667 seconds.
- Median short-utterance latency: 0.655 seconds.
- Mean task submission latency: 0.335 milliseconds.
- Mean queue latency: 0.030 milliseconds.
- Mean IPC ping during inference: 0.093 milliseconds.
- Mean mixed-input latency: 1.100 seconds.
- Completed 100 out of 100 mixed-input stress test requests.
- No sustained RSS growth observed during the stress test.

Measurements are environment-dependent and are not strictly controlled comparisons with previous releases.

### Validation

- Passed all 8 task queue unit tests.
- Passed all 3 concurrency integration tests.
- Passed the concurrent daemon startup test.
- Passed all 7 IPC validation checks.
- Passed all 5 client exception checks.
- Passed all 6 invalid CLI request checks.
- Verified offline connection handling and exit codes.
- Completed all 20 asynchronous benchmark requests.
- Completed all 100 mixed-input stress test requests.
- Passed project-wide Ruff checks.
- Passed Pyright checks for source code.

### Known Limitations

- Inference remains sequential.
- Running inference tasks cannot be cancelled.
- Wait timeouts do not cancel generation tasks.
- Task history does not survive daemon restarts.
- Streaming audio generation is not currently supported.
- Stale socket recovery is supported during startup, but stopping a stale daemon may fail.
- Internal Irodori-TTS API dependencies require compatibility validation when upgrading MLX Audio.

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
