# Neva Voice

A persistent, asynchronous local Japanese voice synthesis service for Shirase Neva, an original character created by Paper.

Built for Apple Silicon using MLX and Irodori-TTS, Neva Voice focuses on expressive speech synthesis, low inference latency, responsive task management, and efficient memory management.

## Features

- Local Japanese speech synthesis
- Natural language delivery and emotion instructions
- Persistent model inference daemon
- Unix domain socket IPC
- Asynchronous task submission and management
- Thread-safe FIFO task queue
- Dedicated inference worker
- Pending task cancellation
- Bounded task queue and history retention
- Structured protocol errors
- Single-instance daemon protection
- Graceful shutdown and restart
- Reference latent caching
- MLX graph compilation
- Configurable inference memory cache
- Clipboard input
- WAV audio export
- Native macOS audio playback

## Requirements

- macOS on Apple Silicon
- Python 3.12 or later
- uv
- A compatible voice reference audio file

## Installation

Install project dependencies:

```bash
uv sync
```

Place the voice reference audio at:

```text
voices/references/frost.wav
```

Voice reference assets are private and are not included in the repository.

Model weights are downloaded automatically when required.

## Usage

### Service Management

Start the voice daemon:

```bash
uv run neva-voice start
```

Check daemon status and task statistics:

```bash
uv run neva-voice status
```

Restart the daemon:

```bash
uv run neva-voice restart
```

Gracefully stop the daemon:

```bash
uv run neva-voice stop
```

The daemon finishes accepted inference tasks before shutting down.

The IPC control socket is available before the inference engine is initialized.
A reachable daemon is not necessarily ready to accept generation requests.
The lifecycle states are `starting`, `ready`, `stopping`, and `failed`;
`offline` is determined by the service manager. Only `ready` accepts new tasks.
`ping` reports IPC reachability, while `VoiceClient.lifecycle()` also returns
the daemon state, PID, and a unique instance ID.

Stopping during initialization waits for it to return and then exits without
becoming ready. If `start` times out, the daemon continues initializing; use
`status` or `stop` to manage it. Start, stop, and restart operations are
coordinated by a separate management lock; the daemon lock covers the entire
process lifetime including socket cleanup. Lock files are intentionally retained.

Before switching from v0.4.0, stop the old daemon using its original CLI.

A regular task error does not stop the inference worker. If the worker exits
unexpectedly, all running and pending tasks become failed, and new generation
requests are rejected. The daemon remains reachable in the `failed` state for
status, task history and shutdown; use `restart` to create a new instance.
Status and lifecycle responses include a `failure_reason` field (null when
no daemon failure has been recorded). Initialization failures still exit and
clean up automatically. Task history is not persisted across restarts.

The `speak` command generates audio in daemon-owned temporary storage
(`~/.neva-voice/temporary-audio/`), then copies the result into a private
CLI-owned temporary file before playback or export. The public
`VoiceClient.generate_temp()` returns an artifact ID and path; call
`release_temp(artifact_id)` after copying/consuming it. Release is idempotent.
Unreleased successful artifacts expire 300 seconds after task completion;
failed tasks and abandoned waits are cleaned after their terminal state.
The daemon checks for eligible cleanup once per second. A client timeout
does not cancel inference, and no active artifact is deleted by the sweep.
Graceful shutdown removes managed artifacts after writers and handlers
finish; startup recovers marked remnants of an abnormal exit. If shutdown
or expiry removes a result before the client opens it, the client must
request generation again. An already-open file can still be copied. A hard
kill of the CLI can leave its private playback copy for operating-system
temporary-directory cleanup; the daemon-owned inference artifact is still
reclaimed by the daemon.

The temporary directory is reserved for daemon artifacts. Explicit user
output paths outside it are not cleaned by the daemon. This does not
provide atomic output or overwrite guarantees.

### Speech Generation

Generate and play speech:

```bash
uv run neva-voice speak "おはよう。"
```

Control speech delivery:

```bash
uv run neva-voice speak "おかえり。" \
    --instruct "優しく、柔らかい声で話す。"
```

Read text from the clipboard:

```bash
uv run neva-voice speak --clipboard
```

Export audio without playback:

```bash
uv run neva-voice speak "おはよう。" \
    --no-play -o greeting.wav
```

### Asynchronous Tasks

Submit a generation task without waiting for inference:

```bash
uv run neva-voice submit "今日は何をしようかな。" \
    -o greeting.wav
```

The command returns a JSON object containing the task ID and its initial state.

Retrieve task information:

```bash
uv run neva-voice get <task-id>
```

Wait for a task to reach a terminal state:

```bash
uv run neva-voice wait <task-id>
```

Specify a custom wait timeout:

```bash
uv run neva-voice wait <task-id> --timeout 60
```

Cancel a pending task:

```bash
uv run neva-voice cancel <task-id>
```

Running inference tasks cannot currently be cancelled.

### Python Client

Neva Voice can also be controlled programmatically:

```python
from pathlib import Path

from neva_voice.client import VoiceClient

client = VoiceClient()

task = client.submit(
    text="おはよう。",
    output=Path("greeting.wav"),
    instruct="優しく、穏やかな声で話す。",
)

result = client.wait(task["id"])

if result["status"] == "completed":
    print(result["output"])
```

## Architecture

```mermaid
flowchart TD
    CLI[CLI]
    APP[Python Application]
    CLIENT[VoiceClient]
    IPC[Unix Domain Socket]
    SERVER[VoiceServer]
    QUEUE[TaskQueue]
    WORKER[InferenceWorker]
    ENGINE[VoiceEngine]
    CACHE[Reference Latent Cache]
    COMPILE[Compiled Velocity Function]
    MODEL[Irodori-TTS v5]
    AUDIO[WAV Audio]

    CLI --> CLIENT
    APP --> CLIENT
    CLIENT --> IPC
    IPC --> SERVER
    SERVER --> QUEUE
    QUEUE --> WORKER
    WORKER --> ENGINE
    ENGINE --> CACHE
    ENGINE --> COMPILE
    ENGINE --> MODEL
    MODEL --> AUDIO
```

The daemon separates request handling from model inference.

Concurrent IPC requests are handled independently, while a dedicated inference worker processes queued generation tasks sequentially.

The inference worker keeps the model and reference latents resident in memory, eliminating repeated model initialization and reference encoding between requests.

Control requests remain responsive while inference is running.

## Task Lifecycle

```mermaid
stateDiagram-v2
    [*] --> Pending
    Pending --> Running
    Pending --> Cancelled
    Pending --> Failed: worker lost
    Running --> Completed
    Running --> Failed
    Completed --> [*]
    Failed --> [*]
    Cancelled --> [*]
```

| State | Description |
|---|---|
| Pending | Waiting in the inference queue |
| Running | Currently being processed |
| Completed | Audio generation succeeded |
| Failed | Audio generation failed or the worker became unavailable |
| Cancelled | Cancelled before inference started |

Completed, failed, and cancelled tasks are terminal states.

Task history is retained in memory and pruned according to its capacity and retention limits.

## Service Limits

| Setting | Default |
|---|---:|
| Concurrent inference workers | 1 |
| Maximum pending tasks | 128 |
| Maximum retained terminal tasks | 1,000 |
| Task history TTL | 3,600 s |
| Maximum IPC request size | 64 KiB |
| Maximum text length | 2,000 characters |
| Maximum instruction length | 1,000 characters |
| Default wait timeout | 120 s |
| Maximum explicit wait timeout | 300 s |
| Socket read timeout | 5 s |
| MLX memory cache limit | 1 GiB |

History expiration is evaluated during queue operations rather than by a dedicated background cleanup process.

The MLX memory cache limit does not represent a limit on total inference memory usage.

## Error Handling

IPC failures include structured error codes.

| Error Code | Description |
|---|---|
| `INVALID_REQUEST` | Invalid request or argument |
| `REQUEST_TOO_LARGE` | IPC request exceeds the size limit |
| `UNKNOWN_ACTION` | Unsupported IPC action |
| `TASK_NOT_FOUND` | Task does not exist or has expired |
| `QUEUE_FULL` | Pending task capacity has been reached |
| `QUEUE_CLOSED` | The queue is no longer accepting tasks |
| `SERVICE_NOT_READY` | The daemon is not ready to accept generation |
| `INSTANCE_MISMATCH` | Shutdown targeted a different daemon instance |
| `TIMEOUT` | An operation exceeded its wait timeout |
| `GENERATION_FAILED` | Speech generation did not complete successfully |
| `INTERNAL_ERROR` | Unexpected server or protocol failure |

The Python client exposes structured protocol failures through `ProtocolError` and connection failures caused by a missing or refused daemon socket through `DaemonOfflineError`.

## Performance

Development benchmarks were conducted on a MacBook Air M5 with 24 GB of unified memory.

### v0.4.0 Release Candidate

| Metric | Result |
|---|---:|
| Mean short-utterance latency | 0.667 s |
| Median short-utterance latency | 0.655 s |
| Minimum observed latency | 0.651 s |
| Maximum observed latency | 0.734 s |
| Mean task submission latency | 0.335 ms |
| Mean queue latency | 0.030 ms |
| Mean IPC ping during inference | 0.093 ms |
| Maximum IPC ping during inference | 0.139 ms |
| Mean mixed-input latency | 1.100 s |
| Maximum mixed-input latency | 1.575 s |
| Mixed-input stress test | 100/100 |

### Historical Measurements

| Development Stage | Observed Latency |
|---|---:|
| Original CLI | 5.529 s |
| v0.3.0 optimized warm CLI | 1.815 s |
| v0.4.0 initial async benchmark | 1.567 s |
| v0.4.0 release candidate | 0.667 s |

Measurements from different development stages are not strictly controlled comparisons and may include different execution overheads.

Results vary depending on text length, model state, system load, power configuration, and thermal conditions.

### Memory Stability

During the final 100-request mixed-input stress test:

| Metric | Result |
|---|---:|
| Initial RSS | 3,023.08 MiB |
| Maximum sampled RSS | 3,026.45 MiB |
| Final RSS | 2,568.30 MiB |
| RSS change | -454.78 MiB |
| Failed requests | 0 |

No sustained RSS growth was observed during the test.

RSS measurements do not represent complete MLX unified memory usage and do not establish the absence of memory leaks.

## Testing

Run static analysis:

```bash
uv run ruff check .
uv run pyright
```

Run task queue unit tests:

```bash
uv run python -m unittest discover \
    -s tests -p "test_task_queue.py" -v
```

Run concurrency integration tests with the daemon running:

```bash
uv run neva-voice start

uv run python -m unittest discover \
    -s tests -p "test_concurrency.py" -v
```

Run worker failure unit tests:

```bash
uv run python -m unittest discover \
    -s tests -p "test_worker_failure.py" -v
```

Run temporary audio ownership unit tests:

```bash
uv run python -m unittest discover \
    -s tests -p "test_temporary_audio.py" -v
```

Run daemon lifecycle tests:

```bash
uv run python -m unittest discover \
    -s tests -p "test_lifecycle.py" -v
```

Lifecycle tests use an isolated temporary service directory and a mock engine.
They do not stop or modify your normal daemon. Unix socket integration tests
require an environment that permits local Unix domain sockets.

## Benchmarks

Performance and stability experiments are maintained in the `benchmarks/` directory.

Run benchmark scripts from the project root.

### Asynchronous Service

Start the daemon before running service benchmarks:

```bash
uv run neva-voice start
```

```bash
uv run python benchmarks/benchmark_async.py
uv run python benchmarks/stress_async.py
```

### Inference Engine

```bash
uv run python benchmarks/benchmark_cache.py
```

```bash
uv run python benchmarks/benchmark_compile.py
```

```bash
uv run python benchmarks/benchmark_cache_limit.py --limit 1
```

## Current Limitations

- Japanese speech synthesis is the primary supported use case.
- Inference requests are processed sequentially.
- Running inference tasks cannot be cancelled.
- Wait timeouts do not cancel the underlying generation task.
- Streaming audio generation is not currently supported.
- Task history is stored in memory and does not survive daemon restarts.
- Task history expiration does not delete generated audio files.
- Compiled inference is not numerically identical to uncompiled inference.
- The inference engine depends on internal Irodori-TTS APIs.
- Voice reference assets must be configured separately.
- Graceful stopping cannot forcibly interrupt a hung native inference or model initialization.
- A native crash that terminates the entire process cannot preserve in-memory task history.
- The current service manager is designed for macOS.

## Project Neva

Neva Voice is part of Project Neva, an independent creative and technical exploration centered on the original character Shirase Neva.

The project prioritizes character consistency, natural expression, local inference, and technical learning.
