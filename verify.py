"""Recompute the published comparisons from archived measurements, without a GPU."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "experiments"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(name):
    return json.loads((DATA / name).read_bytes())


def verify_sources():
    files = {}
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, path = line.split("  ", 1)
        check(hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected, path)
        files[path] = expected
    check(len(files) == 9, "Expected nine runtime files")
    print("9 runtime files verified")
    return files["vllm-plugin-FL/vllm_fl/ops/prefill_gqa_kernel.py"]


def benchmarks():
    groups = defaultdict(list)
    with (DATA / "runs.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            key = r["test"], r["variant"], int(r["input"])
            expected = 256 if key[0] in ("tianshu", "c500") and key[2] == 4096 else 128
            check((r["output"], r["concurrency"], int(r["requests"])) == ("1024", "64", expected), key)
            groups[key].append(float(r["total_tok_s"]))
    check(len(groups) == 22, "Expected 22 test groups")
    for key, values in groups.items():
        check(len(values) == 4 and all(math.isfinite(x) and x > 0 for x in values), key)
    rates = {k: mean(v[1:]) for k, v in groups.items()}
    for device, runs in read("../notes/throughput.json").items():
        for run in runs:
            key = device, "final", run["input_len"]
            check(groups[key] == run["rounds"] and math.isclose(rates[key], run["Total tok/s"]), key)
    for length, label in [(4096, "4K"), (16384, "16K")]:
        for device, version in [("tianshu", "repeat"), ("c500", "final")]:
            base = rates[device, "baseline", length]
            end = rates[device, version, length]
            print(f"{device} {label} vs baseline: {base:.2f} -> {end:.2f} ({end/base:.2f}x)")
        chart = read("../notes/figure-recompute.json")
        check(len(chart) == 5, "Expected five configurations")
        for variant, point in zip("ABCDE", chart):
            key = "ablation", variant, length
            kept = groups[key][1:]
            check(math.isclose(rates[key], point[label]["mean"]), key)
            check([min(kept), max(kept)] == point[label]["range"], key)
        gain = rates["ablation", "E", length] / rates["ablation", "A", length] - 1
        print(f"C500 {label} same instance A to E: {gain:+.2%}")
    print(f'8-warps service: {rates["warp","trial",4096]/rates["warp","control",4096]-1:+.2%}')


def probes(kernel):
    a = read("attention.json")
    check(a["completed"] and a["sha256"] == kernel, "Attention kernel mismatch")
    for group, mode, count in [("cases", "check", 65), ("decode", "eager", 20), ("decode", "graph", 20)]:
        values = [case[mode] for case in a[group]]
        check(len(values) == count and all(v["finite"] and v["outside_tolerance"] == 0 for v in values), mode)
        print(mode, count, "max abs", max(v["max_abs"] for v in values))
    quant = read("quant.json")
    check({(r["rows"], r["width"]) for r in quant} == {(m,k) for m in (1024,1537,2048) for k in (2048,6144)}, "Shapes")
    for case in quant:
        base, trial = [case["variants"][key] for key in ("baseline-1x4", "1x8")]
        for v in (base, trial):
            check(v["replay_equal"] and v["int8_diff"] == v["scale_bits_diff"] == 0, "Quantization mismatch")
            check(len(v["samples_us"]) == 7 and median(v["samples_us"]) == v["median_us"], "Timing")
        print(case["rows"], case["width"], f'8-warps latency: {trial["median_us"]/base["median_us"]-1:+.2%}')
    pairs = read("fidelity.json")
    check(len(pairs) == 18, "Expected 18 prefix pairs")
    longest = [pairs[s] for s in ("s1-4096", "s2-4096")]
    n = sum(x["positions"] for x in longest)
    hits = sum(x["top1_matches"] for x in longest)
    delta = sum((x["int8_nll"] - x["bf16_nll"]) * x["positions"] for x in longest) / n
    print(f"Top-1: {hits}/{n} ({hits/n:.2%}), NLL delta {delta:+.6f} nat/token")
    profile = read("profile.json")
    for size in ("4k", "16k"):
        for op in ("gate_up_1536_cta", "qkv_320_cta"):
            bf, i8 = [profile[f"{dtype}-{size}/{size}_mixed"][op]["median_us"] for dtype in ("bf16","int8")]
            print(size, op, f"median latency: {i8/bf-1:+.1%}")


if __name__ == "__main__":
    fingerprint = verify_sources()
    benchmarks()
    probes(fingerprint)
