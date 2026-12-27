import json
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import Mock

from neva_voice.lifecycle import DaemonLifecycle
from neva_voice.lock import DaemonLock, LockBusyError
from neva_voice.protocol import Action, DaemonState, ErrorCode, ProtocolError
from neva_voice.runtime import cleanup_stale_socket
from neva_voice.service import VoiceService
from neva_voice.task_queue import TaskQueue
from neva_voice.temporary_audio import temporary_root
from neva_voice.worker import InferenceWorker


def eventually(predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("Condition not reached before deadline.")
        time.sleep(0.01)


class LifecycleStateTests(unittest.TestCase):
    def setUp(self):
        self.queue = TaskQueue()
        self.lifecycle = DaemonLifecycle(self.queue)
        self.output = Path("test.wav")

    def test_starting_rejects_and_ready_accepts(self):
        self.assertEqual(self.lifecycle.state, DaemonState.STARTING)
        with self.assertRaises(ProtocolError) as error:
            self.lifecycle.submit("hello", self.output, None)
        self.assertEqual(error.exception.code, ErrorCode.SERVICE_NOT_READY)
        self.lifecycle.finish_initialization(None)
        self.assertEqual(self.lifecycle.state, DaemonState.READY)
        self.assertEqual(self.lifecycle.submit("hello", self.output, None)["status"], "pending")

    def test_stop_during_initialization_never_revives(self):
        self.lifecycle.stop()
        self.lifecycle.finish_initialization(None)
        self.assertEqual(self.lifecycle.state, DaemonState.STOPPING)
        self.assertTrue(self.queue.stats()["closed"])

    def test_initialization_failure(self):
        self.lifecycle.finish_initialization(RuntimeError("mock failure"))
        self.assertEqual(self.lifecycle.state, DaemonState.FAILED)
        self.assertTrue(self.queue.stats()["closed"])

    def test_stop_rejects_stale_instance(self):
        self.lifecycle.finish_initialization(None)
        with self.assertRaises(ProtocolError) as error:
            self.lifecycle.stop("wrong-id")
        self.assertEqual(error.exception.code, ErrorCode.INSTANCE_MISMATCH)
        self.assertEqual(self.lifecycle.state, DaemonState.READY)

    def test_stop_drains_already_accepted(self):
        self.lifecycle.finish_initialization(None)
        accepted = self.lifecycle.submit("hello", self.output, None)
        self.lifecycle.stop()
        with self.assertRaises(ProtocolError):
            self.lifecycle.submit("late", self.output, None)
        task = self.queue.take()
        assert task is not None
        self.assertEqual(task["id"], accepted["id"])
        self.queue.complete(task["id"])
        self.assertIsNone(self.queue.take())

    def test_worker_initialization_is_nonblocking(self):
        entered, release = Event(), Event()

        def factory():
            entered.set()
            if not release.wait(5):
                raise RuntimeError("test gate timed out")
            return Mock()

        worker = InferenceWorker(factory, self.queue)
        worker.start(wait=False)
        try:
            self.assertTrue(entered.wait(2))
            self.assertFalse(worker.initialization_finished)
            self.lifecycle.stop()
        finally:
            release.set()
            worker.stop()
        self.assertTrue(worker.initialization_finished)
        self.assertIsNone(worker.startup_error)
        self.lifecycle.finish_initialization(worker.startup_error)
        self.assertEqual(self.lifecycle.state, DaemonState.STOPPING)

    def test_worker_initialization_failure_notification(self):
        def factory():
            raise RuntimeError("mock startup failure")

        worker = InferenceWorker(factory, self.queue)
        with self.assertLogs("neva_voice.worker", level="ERROR"):
            worker.start(wait=False)
            eventually(lambda: worker.initialization_finished)
            worker.stop()
        self.assertIsInstance(worker.startup_error, RuntimeError)

    def test_non_socket_file_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "daemon.sock"
            path.write_text("do not delete")
            with self.assertRaises(RuntimeError):
                cleanup_stale_socket(path)
            self.assertEqual(path.read_text(), "do not delete")

    def test_lifetime_lock_is_inherited_across_exec(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "daemon.lock"
            gate = Path(tmp) / "gate"
            with DaemonLock(path) as lock:
                fd = lock.fileno()
                proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        (
                            "import os,sys,time; from pathlib import Path; "
                            "fd=int(sys.argv[1]); os.fstat(fd); "
                            "p=Path(sys.argv[2]); "
                            "exec('while not p.exists(): time.sleep(.01)'); os.close(fd)"
                        ),
                        str(fd),
                        str(gate),
                    ],
                    pass_fds=(fd,),
                )
            try:
                with self.assertRaises(LockBusyError), DaemonLock(path):
                    self.fail("Parent close released child's lifetime lock")
            finally:
                gate.touch()
                proc.wait(timeout=5)
            with DaemonLock(path):
                pass

    def test_start_timeout_does_not_terminate_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            service = VoiceService(Path(tmp) / "daemon.sock")
            process = Mock()
            process.poll.return_value = None
            service._select_start = Mock(return_value=("instance", process))
            service.client.lifecycle = Mock(return_value={
                "pid": 1, "instance_id": "instance", "state": "starting",
            })
            with self.assertRaises(TimeoutError):
                service.start(timeout=0.05)
            process.terminate.assert_not_called()
            process.kill.assert_not_called()
            with DaemonLock(service.service_lock):
                pass

    def test_start_never_treats_stopping_as_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            service = VoiceService(Path(tmp) / "daemon.sock")
            with DaemonLock(service.daemon_lock):
                service.client.lifecycle = Mock(return_value={
                    "pid": 1, "instance_id": "instance", "state": "stopping",
                })
                with self.assertRaises(TimeoutError):
                    service.start(timeout=0.05)

    def test_management_lock_released_while_waiting_for_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            service = VoiceService(Path(tmp) / "daemon.sock")
            entered, release = Event(), Event()
            service._select_start = Mock(return_value=("instance", None))

            def readiness(*args):
                entered.set()
                if not release.wait(5):
                    raise AssertionError("test gate timed out")

            service._wait_ready = readiness
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(service.start)
                try:
                    self.assertTrue(entered.wait(2))
                    with DaemonLock(service.service_lock):
                        pass
                finally:
                    release.set()
                future.result(timeout=5)

    def test_restart_holds_management_lock_across_stop_and_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            service = VoiceService(Path(tmp) / "daemon.sock")
            calls = []

            def assert_locked():
                with self.assertRaises(LockBusyError), DaemonLock(service.service_lock):
                    self.fail("Management lock was released during restart")

            def stop(deadline):
                assert_locked()
                calls.append("stop")

            def launch(deadline):
                assert_locked()
                calls.append("launch")
                return "new-instance", None

            def wait(instance, process, deadline):
                with DaemonLock(service.service_lock):
                    calls.append(instance)

            service._stop_locked = stop
            service._select_start = launch
            service._wait_ready = wait
            service.restart()
            self.assertEqual(calls, ["stop", "launch", "new-instance"])

    def test_stop_waits_for_lifetime_lock_after_ipc_disappears(self):
        with tempfile.TemporaryDirectory() as tmp:
            service = VoiceService(Path(tmp) / "daemon.sock")
            entered = Event()
            lock = DaemonLock(service.daemon_lock)
            lock.__enter__()
            service.client.lifecycle = Mock(side_effect=ConnectionRefusedError)
            try:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    def stop():
                        entered.set()
                        service.stop(timeout=3)
                    future = pool.submit(stop)
                    try:
                        self.assertTrue(entered.wait(2))
                        eventually(lambda: service.client.lifecycle.called)
                        self.assertFalse(future.done())
                    finally:
                        lock.__exit__(None, None, None)
                    future.result(timeout=3)
            finally:
                lock.__exit__(None, None, None)


MOCK_PROGRAM = """
import sys, time
from pathlib import Path
from neva_voice.daemon import main
root = Path(sys.argv.pop(1))
def wait_for(path):
    end = time.monotonic() + 15
    while not path.exists():
        if time.monotonic() >= end:
            raise TimeoutError('mock gate timed out')
        time.sleep(.01)
class Engine:
    def __init__(self):
        (root / 'initializing').touch()
        wait_for(root / 'init-gate')
        if (root / 'fail').exists():
            raise RuntimeError('mock initialization failure')
    def generate(self, text, output, instruct=None):
        (root / 'generating').touch()
        wait_for(root / 'generate-gate')
        if text == 'fatal':
            raise SystemExit('mock fatal worker exit')
        if text == 'recoverable':
            raise RuntimeError('mock recoverable task error')
        output.write_bytes(b'mock wav')
        return output
main(Engine)
"""


class TrackingService(VoiceService):
    def __init__(self, path, command):
        super().__init__(path, command=command)
        self.processes = []

    def _launch(self, lock):
        instance, process = super()._launch(lock)
        self.processes.append(process)
        return instance, process


class LifecycleIPCTests(unittest.TestCase):
    def setUp(self):
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM):
                pass
        except OSError as exc:
            self.skipTest(f"Unix domain sockets unavailable: {exc}")
        self.tmp = tempfile.TemporaryDirectory(prefix="nv-", dir="/tmp")
        self.root = Path(self.tmp.name)
        self.init_gate = self.root / "init-gate"
        self.generate_gate = self.root / "generate-gate"
        self.service = TrackingService(
            self.root / "daemon.sock",
            [sys.executable, "-c", MOCK_PROGRAM, str(self.root)],
        )
        self.client = self.service.client
        self.addCleanup(self.cleanup_service)

    def cleanup_service(self):
        self.init_gate.touch()
        self.generate_gate.touch()
        try:
            self.service.stop(timeout=5)
        finally:
            for proc in self.service.processes:
                if proc.poll() is None:
                    proc.kill()
                proc.wait(timeout=5)
            self.tmp.cleanup()

    def test_concurrent_startup_and_restart(self):
        self.init_gate.touch()
        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(lambda _: self.service.start(timeout=8), range(5)))
        old = self.client.lifecycle()["instance_id"]
        self.assertEqual(len(self.service.processes), 1)
        self.service.restart()
        self.assertNotEqual(self.client.lifecycle()["instance_id"], old)
        self.service.stop(timeout=5)
        self.assertFalse(self.service.socket_path.exists())

    def test_repeated_start_stop(self):
        self.init_gate.touch()
        instances = set()
        for _ in range(3):
            self.service.start(timeout=5)
            instances.add(self.client.lifecycle()["instance_id"])
            self.service.stop(timeout=5)
            self.assertFalse(self.service.socket_path.exists())
            with DaemonLock(self.service.daemon_lock):
                pass
        self.assertEqual(len(instances), 3)

    def test_initialization_stop(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            start = pool.submit(self.service.start, 8)
            eventually(lambda: (self.root / "initializing").exists())
            self.assertEqual(self.client.lifecycle()["state"], "starting")
            stop = pool.submit(self.service.stop, 8)
            eventually(lambda: self.client.lifecycle()["state"] == "stopping")
            self.assertFalse(stop.done())
            self.init_gate.touch()
            with self.assertRaises(RuntimeError):
                start.result(timeout=5)
            stop.result(timeout=5)
        self.assertFalse(self.service.socket_path.exists())

    def test_start_timeout_keeps_daemon(self):
        with self.assertRaises(TimeoutError):
            self.service.start(timeout=0.3)
        eventually(lambda: (self.root / "initializing").exists())
        self.assertEqual(self.client.lifecycle()["state"], "starting")
        self.init_gate.touch()
        self.service.start(timeout=5)
        self.assertEqual(len(self.service.processes), 1)

    def test_startup_failure_cleans_up(self):
        (self.root / "fail").touch()
        self.init_gate.touch()
        with self.assertRaises(RuntimeError):
            self.service.start(timeout=5)
        eventually(lambda: not self.service.socket_path.exists())
        self.service.stop(timeout=5)

    def test_stale_socket_stop_and_restart(self):
        self.init_gate.touch()
        self.service.start(timeout=5)
        proc = self.service.processes[-1]
        proc.send_signal(signal.SIGKILL)
        proc.wait(timeout=5)
        self.assertTrue(self.service.socket_path.is_socket())
        self.service.stop(timeout=5)
        self.assertFalse(self.service.socket_path.exists())
        self.service.start(timeout=5)
        proc = self.service.processes[-1]
        proc.kill()
        proc.wait(timeout=5)
        self.service.restart()
        self.assertEqual(self.client.lifecycle()["state"], "ready")

    def test_draining_and_start_during_stop(self):
        self.init_gate.touch()
        self.service.start(timeout=5)
        old = self.client.lifecycle()["instance_id"]
        task = self.client.submit("hello", self.root / "output.wav")
        eventually(lambda: (self.root / "generating").exists())
        with ThreadPoolExecutor(max_workers=2) as pool:
            stop = pool.submit(self.service.stop, 8)
            eventually(lambda: self.client.lifecycle()["state"] == "stopping")
            with self.assertRaises(ProtocolError):
                self.client.submit("late", self.root / "late.wav")
            start = pool.submit(self.service.start, 8)
            self.assertFalse(start.done())
            self.generate_gate.touch()
            stop.result(timeout=5)
            start.result(timeout=5)
        self.assertTrue(Path(task["output"]).is_file())
        self.assertNotEqual(self.client.lifecycle()["instance_id"], old)

    def test_restart_stop_serialization(self):
        self.init_gate.touch()
        self.service.start(timeout=5)
        with ThreadPoolExecutor(max_workers=2) as pool:
            restart = pool.submit(self.service.restart)
            stop = pool.submit(self.service.stop, 8)
            stop.result(timeout=8)
            try:
                restart.result(timeout=8)
            except RuntimeError as exc:
                # The competing stop may cancel the new instance's readiness wait.
                self.assertRegex(str(exc), "Daemon (is stopping|exited)")
        self.service.stop(timeout=5)
        self.assertFalse(self.service.socket_path.exists())
        eventually(lambda: all(p.poll() is not None for p in self.service.processes))

    def test_recoverable_failure_keeps_daemon_ready(self):
        self.init_gate.touch()
        self.generate_gate.touch()
        self.service.start(timeout=5)
        instance = self.client.lifecycle()["instance_id"]
        failed = self.client.submit("recoverable", self.root / "failed.wav")
        following = self.client.submit("normal", self.root / "success.wav")
        failure = self.client.wait(failed["id"], timeout=3)
        self.assertEqual(failure["status"], "failed")
        self.assertEqual(failure["error"], "mock recoverable task error")
        self.assertEqual(self.client.wait(following["id"], timeout=3)["status"], "completed")
        self.assertEqual(self.client.lifecycle()["state"], "ready")
        self.assertEqual(self.client.lifecycle()["instance_id"], instance)

    def test_runtime_failure_retains_diagnostics_until_restart(self):
        self.init_gate.touch()
        self.service.start(timeout=5)
        old_instance = self.client.lifecycle()["instance_id"]
        running = self.client.submit("fatal", self.root / "fatal.wav")
        eventually(lambda: (self.root / "generating").exists())
        pending = self.client.submit("normal", self.root / "pending.wav")

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(self.client.wait, task["id"], 4)
                for task in (running, pending)
            ]
            self.generate_gate.touch()
            for future in futures:
                self.assertEqual(future.result(timeout=5)["status"], "failed")

        eventually(lambda: not self.client.status(timeout=1)["worker_alive"])
        info = self.client.status(timeout=1)
        self.assertEqual(info["state"], "failed")
        self.assertIn("SystemExit", info["failure_reason"])
        self.assertEqual(info["stats"]["failed"], 2)
        self.assertEqual(info["stats"]["pending"], 0)
        self.assertEqual(info["stats"]["running"], 0)
        self.assertTrue(self.client.ping())
        self.assertEqual(self.client.get(running["id"])["status"], "failed")
        self.assertFalse(self.client.cancel(pending["id"]))

        with self.assertRaises(ProtocolError) as error:
            self.client.submit("late", self.root / "late.wav")
        self.assertEqual(error.exception.code, ErrorCode.SERVICE_NOT_READY)
        with self.assertRaises(ProtocolError) as error:
            self.client.request(
                Action.GENERATE, timeout=2.0, text="late",
                output=str(self.root / "late.wav"), instruct=None,
            )
        self.assertEqual(error.exception.code, ErrorCode.SERVICE_NOT_READY)
        with self.assertRaisesRegex(RuntimeError, "Daemon failed"):
            self.service.start(timeout=3)
        self.assertEqual(len(self.service.processes), 1)
        self.assertIsNone(self.service.processes[0].poll())

        self.service.restart()
        self.assertNotEqual(self.client.lifecycle()["instance_id"], old_instance)
        with self.assertRaises(ProtocolError) as error:
            self.client.get(running["id"])
        self.assertEqual(error.exception.code, ErrorCode.TASK_NOT_FOUND)
        task = self.client.submit("normal", self.root / "recovered.wav")
        self.assertEqual(self.client.wait(task["id"], timeout=3)["status"], "completed")

    def test_synchronous_generate_gets_structured_failure(self):
        self.init_gate.touch()
        self.service.start(timeout=5)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(
                self.client.request,
                Action.GENERATE,
                timeout=5.0,
                text="fatal",
                output=str(self.root / "fatal.wav"),
                instruct=None,
            )
            try:
                eventually(lambda: (self.root / "generating").exists())
            finally:
                self.generate_gate.touch()
            with self.assertRaises(ProtocolError) as error:
                future.result(timeout=6)
            self.assertEqual(error.exception.code, ErrorCode.GENERATION_FAILED)
        self.assertEqual(self.client.lifecycle()["state"], "failed")

    def test_fatal_worker_exit_during_drain_does_not_hang_stop(self):
        self.init_gate.touch()
        self.service.start(timeout=5)
        self.client.submit("fatal", self.root / "fatal.wav")
        eventually(lambda: (self.root / "generating").exists())
        self.client.submit("normal", self.root / "pending.wav")
        with ThreadPoolExecutor(max_workers=1) as pool:
            stop = pool.submit(self.service.stop, 5)
            try:
                eventually(lambda: self.client.lifecycle()["state"] == "stopping")
            finally:
                self.generate_gate.touch()
            stop.result(timeout=6)
        self.assertFalse(self.service.socket_path.exists())
        self.assertFalse((self.root / "pending.wav").exists())
        eventually(lambda: self.service.processes[0].poll() is not None)

    def test_temporary_audio_release_and_persistent_output(self):
        self.init_gate.touch()
        self.generate_gate.touch()
        self.service.start(timeout=5)
        artifact_id, output = self.client.generate_temp("hello", timeout=3)
        self.assertEqual(output.read_bytes(), b"mock wav")
        permanent = self.root / "permanent.wav"
        permanent.write_bytes(output.read_bytes())
        self.client.release_temp(artifact_id)
        self.client.release_temp(artifact_id)
        eventually(lambda: not output.parent.exists())
        self.assertEqual(permanent.read_bytes(), b"mock wav")

        with self.assertRaises(ProtocolError) as error:
            self.client.submit("hello", temporary_root(self.service.socket_path) / "user.wav")
        self.assertEqual(error.exception.code, ErrorCode.INVALID_REQUEST)
        self.assertEqual(permanent.read_bytes(), b"mock wav")

    def test_temporary_audio_timeout_does_not_remove_running_output(self):
        self.init_gate.touch()
        self.service.start(timeout=5)
        root = temporary_root(self.service.socket_path)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self.client.generate_temp, "hello", timeout=0.5)
            try:
                eventually(lambda: (self.root / "generating").exists())
                with self.assertRaises(ProtocolError) as error:
                    future.result(timeout=3)
                self.assertEqual(error.exception.code, ErrorCode.TIMEOUT)
                directories = list(root.iterdir())
                self.assertEqual(len(directories), 1)
                self.assertTrue(directories[0].is_dir())
            finally:
                self.generate_gate.touch()
            eventually(lambda: not list(root.iterdir()))

    def test_temporary_audio_client_disconnect_reclaims_output(self):
        self.init_gate.touch()
        self.service.start(timeout=5)
        root = temporary_root(self.service.socket_path)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.connect(str(self.service.socket_path))
            message = {
                "action": Action.GENERATE_TEMP,
                "text": "hello",
                "wait_timeout": 5,
            }
            sock.sendall((json.dumps(message) + "\n").encode("utf-8"))
            eventually(lambda: (self.root / "generating").exists())
            # Close the read side before allowing the daemon to reply.
            sock.shutdown(socket.SHUT_RDWR)
        self.assertEqual(len(list(root.iterdir())), 1)
        self.generate_gate.touch()
        eventually(lambda: not list(root.iterdir()))

    def test_temporary_audio_recovers_after_daemon_crash(self):
        self.init_gate.touch()
        self.generate_gate.touch()
        self.service.start(timeout=5)
        _, output = self.client.generate_temp("hello", timeout=3)
        permanent = self.root / "permanent.wav"
        permanent.write_bytes(output.read_bytes())
        process = self.service.processes[-1]
        process.kill()
        process.wait(timeout=5)
        self.assertTrue(output.exists())
        self.service.restart()
        self.assertFalse(output.parent.exists())
        self.assertEqual(permanent.read_bytes(), b"mock wav")

    def test_temporary_audio_worker_failure_is_reclaimed(self):
        self.init_gate.touch()
        self.generate_gate.touch()
        self.service.start(timeout=5)
        with self.assertRaises(ProtocolError) as error:
            self.client.generate_temp("fatal", timeout=3)
        self.assertEqual(error.exception.code, ErrorCode.GENERATION_FAILED)
        self.assertEqual(self.client.lifecycle()["state"], "failed")
        root = temporary_root(self.service.socket_path)
        eventually(lambda: not list(root.iterdir()))

    def test_temporary_audio_stop_cleans_unreleased_output(self):
        self.init_gate.touch()
        self.generate_gate.touch()
        self.service.start(timeout=5)
        _, output = self.client.generate_temp("hello", timeout=3)
        self.assertTrue(output.exists())
        self.service.stop(timeout=5)
        self.assertFalse(output.parent.exists())



if __name__ == "__main__":
    unittest.main()
