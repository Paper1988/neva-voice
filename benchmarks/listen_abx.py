import random
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "outputs/benchmark_dynamic"

CASES = [
    "short",
    "short_alt",
    "happy",
    "tired",
    "long",
]

score = 0

for case in CASES:
    files = [
        ROOT / f"{case}_baseline.wav",
        ROOT / f"{case}_compiled.wav",
    ]

    random.shuffle(files)
    answer = random.randrange(2)

    print(f"\n=== {case} ===")
    print("Commands: a / b / x / 1 / 2")

    while True:
        choice = input("> ").strip().lower()

        match choice:
            case "a":
                subprocess.run(["afplay", str(files[0])], check=True)
            case "b":
                subprocess.run(["afplay", str(files[1])], check=True)
            case "x":
                subprocess.run(["afplay", str(files[answer])], check=True)
            case "1" | "2":
                correct = int(choice) - 1 == answer
                score += int(correct)
                print("Correct!" if correct else "Incorrect.")
                break
            case "f":
                print("Respect paid. Indistinguishable.")
                break

print(f"\nScore: {score}/{len(CASES)}")
