"""Check the source snapshot and reproduce the throughput summaries."""
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT / "notes" / name).read_bytes())


def main():
    paths = set()
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, path = line.split("  ", 1)
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Hash mismatch for {path}")
        paths.add(path)
    if len(paths) != 9:
        raise ValueError("Expected nine runtime files")
    print("9 runtime files verified")
    for device, runs in load("throughput.json").items():
        for run in runs:
            samples = run["rounds"]
            rate = mean(samples[1:])
            if len(samples) != 4 or not math.isclose(rate, run["Total tok/s"]):
                raise ValueError(f"Unexpected rounds for {device}")
            print(device, run["input_len"], f"{rate:.2f} tok/s")
    rows = load("figure-recompute.json")
    for length in ("4K", "16K"):
        rates = [row[length]["mean"] for row in rows]
        print("C500", length, f"{rates[-1] / rates[0] - 1:+.2%}")


if __name__ == "__main__":
    main()
