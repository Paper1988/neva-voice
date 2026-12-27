import argparse
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

from neva_voice import speak
from neva_voice.client import VoiceClient
from neva_voice.lifecycle import DaemonLifecycle
from neva_voice.protocol import Action, ErrorCode, ProtocolError, validate_request
from neva_voice.task import TaskStatus
from neva_voice.task_queue import TaskQueue
from neva_voice.temporary_audio import (
    DIRECTORY_PREFIX,
    MARKER,
    TemporaryAudioStore,
    generate_temporary,
    temporary_root,
    validate_persistent_output,
)
from neva_voice.worker import InferenceWorker


class TemporaryAudioTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.store = TemporaryAudioStore(self.root / "temporary-audio", ttl=300)
        self.addCleanup(self.store.close)
        self.queue = TaskQueue()
        self.lifecycle = DaemonLifecycle(self.queue)
        self.lifecycle.finish_initialization(None)

    def test_release_is_idempotent_and_waits_for_terminal(self):
        artifact = self.store.allocate()
        self.store.release(artifact.id)
        self.store.release(artifact.id)
        self.store.sweep(now=1e12)
        self.assertTrue(artifact.output.parent.is_dir())
        artifact.output.write_bytes(b"mock audio")
        artifact.receipt.mark(TaskStatus.COMPLETED)
        self.store.sweep()
        self.assertFalse(artifact.output.parent.exists())
        self.store.release(artifact.id)
        self.store.sweep()

    def test_ttl_starts_at_terminal_not_allocation(self):
        artifact = self.store.allocate()
        self.store.sweep(now=1e12)
        self.assertTrue(artifact.output.parent.exists())
        artifact.output.write_bytes(b"mock audio")
        artifact.receipt.mark(TaskStatus.COMPLETED)
        deadline = artifact.receipt.finished_at + 300
        self.store.sweep(now=deadline - 0.001)
        self.assertTrue(artifact.output.exists())
        self.store.sweep(now=deadline)
        self.assertFalse(artifact.output.parent.exists())

    def test_failed_and_cancelled_artifacts_do_not_wait_for_ttl(self):
        for status in (TaskStatus.FAILED, TaskStatus.CANCELLED):
            artifact = self.store.allocate()
            artifact.output.write_bytes(b"partial")
            artifact.receipt.mark(status)
            self.store.sweep()
            self.assertFalse(artifact.output.parent.exists())

    def test_receipt_survives_task_history_eviction(self):
        queue = TaskQueue(max_history=1)
        artifact = self.store.allocate()
        task = queue.submit("hello", artifact.output, receipt=artifact.receipt)
        queue.take()
        artifact.output.write_bytes(b"mock audio")
        queue.complete(task["id"])
        other = queue.submit("other", self.root / "user.wav")
        queue.take()
        queue.complete(other["id"])

        with self.assertRaises(KeyError):
            queue.get(task["id"])
        self.assertTrue(artifact.receipt.finished.is_set())
        self.store.sweep(now=artifact.receipt.finished_at + 300)
        self.assertFalse(artifact.output.parent.exists())

    def test_rejected_submission_cleans_allocation(self):
        self.lifecycle.stop()
        with self.assertRaises(ProtocolError) as error:
            generate_temporary(self.lifecycle, self.store, "hello", None, 1)
        self.assertEqual(error.exception.code, ErrorCode.SERVICE_NOT_READY)
        self.assertEqual(list(self.store.root.iterdir()), [])

    def test_worker_timeout_does_not_remove_active_artifact(self):
        entered, release = Event(), Event()
        engine = Mock()

        def generate(**kwargs):
            entered.set()
            if not release.wait(5):
                raise RuntimeError("test gate timed out")
            kwargs["output"].write_bytes(b"mock audio")

        engine.generate.side_effect = generate
        worker = InferenceWorker(lambda: engine, self.queue)
        worker.start()
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(
                    generate_temporary, self.lifecycle, self.store, "hello", None, 0.2
                )
                self.assertTrue(entered.wait(2))
                with self.assertRaises(TimeoutError):
                    future.result(timeout=2)
                directories = list(self.store.root.iterdir())
                self.assertEqual(len(directories), 1)
                self.store.sweep(now=1e12)
                self.assertTrue(directories[0].is_dir())
                release.set()
            self.queue.close()
            worker.stop()
            self.store.sweep()
            self.assertFalse(directories[0].exists())
        finally:
            release.set()
            worker.stop()

    def test_abort_finishes_pending_and_running_receipts(self):
        artifacts = [self.store.allocate(), self.store.allocate()]
        for artifact in artifacts:
            self.lifecycle.submit("hello", artifact.output, None, receipt=artifact.receipt)
        self.queue.take()
        self.lifecycle.fail_worker("fatal")
        self.store.sweep()
        self.assertTrue(all(item.receipt.status == TaskStatus.FAILED for item in artifacts))
        self.assertEqual(list(self.store.root.iterdir()), [])

    def test_restart_recovers_only_owned_directories(self):
        artifact = self.store.allocate()
        artifact.output.write_bytes(b"stale")
        external = self.root / "user.wav"
        external.write_bytes(b"permanent")
        unrelated = self.store.root / "keep.txt"
        unrelated.write_text("keep")
        unmarked = self.store.root / f"{DIRECTORY_PREFIX}{'a' * 32}"
        unmarked.mkdir()
        (unmarked / "user.wav").write_bytes(b"not owned")
        symlink = self.store.root / f"{DIRECTORY_PREFIX}{'b' * 32}"
        symlink.symlink_to(self.root, target_is_directory=True)
        empty = self.store.root / f"{DIRECTORY_PREFIX}{'c' * 32}"
        empty.mkdir()

        recovered = TemporaryAudioStore(self.store.root)
        self.addCleanup(recovered.close)
        self.assertFalse(artifact.output.parent.exists())
        self.assertFalse(empty.exists())
        self.assertEqual(external.read_bytes(), b"permanent")
        self.assertEqual(unrelated.read_text(), "keep")
        self.assertTrue((unmarked / "user.wav").exists())
        self.assertTrue(symlink.is_symlink())

    def test_cleanup_failure_is_retried(self):
        artifact = self.store.allocate()
        artifact.output.write_bytes(b"mock audio")
        self.store.release(artifact.id)
        artifact.receipt.mark(TaskStatus.COMPLETED)
        with (
            patch("neva_voice.temporary_audio.Path.unlink", side_effect=OSError("busy")),
            self.assertLogs("neva_voice.temporary_audio", level="WARNING"),
        ):
            self.store.sweep()
        self.assertTrue((artifact.output.parent / MARKER).exists())
        self.store.sweep()
        self.assertFalse(artifact.output.parent.exists())

    def test_close_removes_owned_artifacts_only(self):
        artifact = self.store.allocate()
        artifact.output.write_bytes(b"mock audio")
        artifact.receipt.mark(TaskStatus.COMPLETED)
        outside = self.root / "permanent.wav"
        outside.write_bytes(b"keep")
        self.store.close()
        self.assertFalse(artifact.output.exists())
        self.assertEqual(outside.read_bytes(), b"keep")

    def test_reserved_path_rejected_including_symlink(self):
        with self.assertRaises(ProtocolError):
            validate_persistent_output(self.store.root / "user.wav", self.store.root)
        link = self.root / "link"
        link.symlink_to(self.store.root, target_is_directory=True)
        with self.assertRaises(ProtocolError):
            validate_persistent_output(link / "file.wav", self.store.root)
        self.assertEqual(
            validate_persistent_output(self.root / "user.wav", self.store.root),
            (self.root / "user.wav").resolve(),
        )

    def test_unsafe_root_is_rejected(self):
        link = self.root / "unsafe"
        link.symlink_to(self.store.root, target_is_directory=True)
        with self.assertRaises(RuntimeError):
            TemporaryAudioStore(link)

    def test_protocol_rejects_arbitrary_release_path(self):
        for invalid in ("../../user.wav", "/tmp/file", None, "x" * 32):
            with self.assertRaises(ProtocolError):
                validate_request({"action": Action.RELEASE_TEMP, "artifact_id": invalid})
        request = validate_request({
            "action": Action.RELEASE_TEMP,
            "artifact_id": "a" * 32,
        })
        self.assertEqual(request["artifact_id"], "a" * 32)

    def test_protocol_validates_generation_timeout(self):
        for timeout in (0, -1, 301, True, "2"):
            with self.assertRaises(ProtocolError):
                validate_request({
                    "action": Action.GENERATE_TEMP, "text": "hello", "wait_timeout": timeout
                })
        request = validate_request({"action": Action.GENERATE_TEMP, "text": "hello"})
        self.assertEqual(request["wait_timeout"], 120)
        self.assertNotIn("output", request)


class TemporaryClientTests(unittest.TestCase):
    def test_generate_temp_validates_and_returns_managed_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = VoiceClient(Path(tmp) / "daemon.sock")
            artifact_id = "a" * 32
            output = temporary_root(client.socket_path) / f"artifact-{artifact_id}" / "neva.wav"
            with patch.object(client, "request", return_value={
                "success": True, "artifact_id": artifact_id, "output": str(output),
            }) as request:
                self.assertEqual(client.generate_temp("hello", timeout=2), (artifact_id, output))
                request.assert_called_once_with(
                    Action.GENERATE_TEMP, timeout=7, text="hello", instruct=None,
                    wait_timeout=2,
                )

    def test_generate_temp_rejects_unrelated_response_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = VoiceClient(Path(tmp) / "daemon.sock")
            with (
                patch.object(client, "request", return_value={
                    "success": True,
                    "artifact_id": "a" * 32,
                    "output": str(Path(tmp) / "user.wav"),
                }),
                self.assertRaises(ProtocolError),
            ):
                client.generate_temp("hello")

    def test_release_temp_sends_only_artifact_id(self):
        client = VoiceClient()
        with patch.object(client, "request") as request:
            client.release_temp("a" * 32)
        request.assert_called_once_with(
            Action.RELEASE_TEMP, timeout=1.0, artifact_id="a" * 32
        )


class SpeakOwnershipTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.client = Mock(spec=VoiceClient)
        self.client.socket_path = self.root / "daemon.sock"
        self.source = self.root / "source.wav"
        self.source.write_bytes(b"mock audio")
        self.client.generate_temp.return_value = ("a" * 32, self.source)
        self.args = argparse.Namespace(
            clipboard=False, text="hello", no_play=True, output=self.root / "export.wav",
            instruct=None,
        )

    def test_successful_export_releases_artifact(self):
        with patch("neva_voice.VoiceClient", return_value=self.client):
            speak(self.args)
        self.assertEqual(self.args.output.read_bytes(), b"mock audio")
        self.client.release_temp.assert_called_once_with("a" * 32)
        self.client.generate.assert_not_called()

    def test_playback_uses_private_copy_after_release(self):
        self.args.no_play = False
        self.args.output = None
        self.client.release_temp.side_effect = lambda _: self.source.unlink()

        def play(command, **kwargs):
            self.assertEqual(command[0], "afplay")
            self.assertEqual(Path(command[1]).read_bytes(), b"mock audio")
            self.assertFalse(self.source.exists())

        with (
            patch("neva_voice.VoiceClient", return_value=self.client),
            patch("neva_voice.subprocess.run", side_effect=play),
        ):
            speak(self.args)
        self.client.release_temp.assert_called_once()

    def test_timeout_preserves_existing_output(self):
        self.args.output.write_bytes(b"existing")
        self.client.generate_temp.side_effect = TimeoutError()
        with (
            patch("neva_voice.VoiceClient", return_value=self.client),
            self.assertRaises(TimeoutError),
        ):
            speak(self.args)
        self.assertEqual(self.args.output.read_bytes(), b"existing")
        self.client.release_temp.assert_not_called()

    def test_interrupt_during_copy_releases_artifact(self):
        with (
            patch("neva_voice.VoiceClient", return_value=self.client),
            patch("neva_voice.shutil.copyfileobj", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            speak(self.args)
        self.client.release_temp.assert_called_once()
        self.assertFalse(self.args.output.exists())

    def test_release_failure_does_not_discard_successful_copy(self):
        self.client.release_temp.side_effect = OSError("daemon stopped")
        with patch("neva_voice.VoiceClient", return_value=self.client):
            speak(self.args)
        self.assertEqual(self.args.output.read_bytes(), b"mock audio")

    def test_cli_rejects_persistent_output_in_managed_root(self):
        self.args.output = temporary_root(self.client.socket_path) / "user.wav"
        with (
            patch("neva_voice.VoiceClient", return_value=self.client),
            self.assertRaises(ProtocolError),
        ):
            speak(self.args)
        self.client.generate_temp.assert_not_called()


if __name__ == "__main__":
    unittest.main()
