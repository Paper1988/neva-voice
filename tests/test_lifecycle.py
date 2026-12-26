import re
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor

from neva_voice.client import VoiceClient
from neva_voice.service import VoiceService


class LifecycleTests(unittest.TestCase):
    def test_concurrent_startup(self) -> None:
        service = VoiceService()
        service.stop()

        def start_daemon() -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "from neva_voice import main; main()",
                    "start",
                ],
                capture_output=True,
                text=True,
                timeout=45,
                check=False,
            )

        try:
            with ThreadPoolExecutor(max_workers=5) as pool:
                results = list(
                    pool.map(
                        lambda _: start_daemon(),
                        range(5),
                    )
                )

            pids = set()

            for i, result in enumerate(results, 1):
                print(f"\nCLI {i}: {result.stdout.strip()}")

                self.assertEqual(
                    result.returncode,
                    0,
                    result.stderr,
                )

                match = re.search(
                    r"PID: (\d+)",
                    result.stdout,
                )

                assert match is not None
                pids.add(int(match.group(1)))

            self.assertEqual(len(pids), 1)

            client = VoiceClient()

            self.assertTrue(client.ping())
            self.assertEqual(client.get_pid(), next(iter(pids)))
            self.assertTrue(client.status()["worker_alive"])

            print(f"\nAll clients connected to PID: {pids}")

        finally:
            service.stop()


if __name__ == "__main__":
    unittest.main()
