"""Check exact-output alternatives for the deployed C500 row quantizer."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys

import torch
import triton
import triton.language as tl

def capture(fn):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn()
    graph.replay()
    return graph, output


def measure(fn, repetitions):
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(repetitions):
        fn()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) / repetitions


@triton.jit
def grouped_rows(x, output, scales, rows, width: tl.constexpr, rows_per_cta: tl.constexpr,
                 block: tl.constexpr):
    row = tl.program_id(0) * rows_per_cta + tl.arange(0, rows_per_cta)
    column = tl.arange(0, block)
    offset = row[:, None] * width + column[None, :]
    mask = (row < rows)[:, None] & (column < width)[None, :]
    values = tl.load(x + offset, mask, other=0.0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(values), 1) / 127.0, 1e-12)
    normalized = values / scale[:, None]
    magnitude = tl.minimum(tl.floor(tl.abs(normalized) + 0.5), 127.0)
    quantized = tl.where(normalized < 0, -magnitude, magnitude).to(tl.int8)
    tl.store(output + offset, quantized, mask)
    tl.store(scales + row, scale, row < rows)


def probe(rows, width, baseline):
    x = torch.randn((4, rows, width), device="cuda", dtype=torch.bfloat16)
    x[:, 0] = 0
    x[:, 1] *= 1e-10
    x[:, 2, width // 2] = 100
    block = triton.next_power_of_2(width)
    plans = [("baseline-1x4", 1, 4)]
    plans += [(f"1x{warps}", 1, warps) for warps in (1, 2, 8, 16)]
    plans += [(f"{r}x{w}", r, w) for r, w in ((2, 4), (2, 8), (4, 4), (4, 8), (8, 8), (8, 16))]
    reference = None
    results = {}
    graphs = {}
    for name, group, warps in plans:
        quantized = torch.empty_like(x, dtype=torch.int8)
        scales = torch.empty((4, rows), device=x.device, dtype=torch.float32)

        def launch(name=name, group=group, warps=warps, quantized=quantized, scales=scales):
            for i in range(x.shape[0]):
                if group == 1:
                    baseline[(rows,)](x[i], quantized[i], scales[i], width, block, num_warps=warps)
                else:
                    grouped_rows[(triton.cdiv(rows, group),)](
                        x[i], quantized[i], scales[i], rows, width, group, block, num_warps=warps,
                    )
            return quantized, scales

        record = results[name] = {"rows_per_cta": group, "warps": warps}
        try:
            current = tuple(t.clone() for t in launch())
            if reference is None:
                reference = current
            record["int8_diff"] = int((current[0] != reference[0]).sum())
            record["scale_bits_diff"] = int((current[1].view(torch.int32) != reference[1].view(torch.int32)).sum())
            graph, replay = capture(launch)
            torch.cuda.synchronize()
            record["replay_equal"] = all(torch.equal(a, b) for a, b in zip(current, replay))
            if record["int8_diff"] == record["scale_bits_diff"] == 0 and record["replay_equal"]:
                graphs[name] = (graph, launch, [])
        except Exception as error:
            record["error"] = str(error)
            if name == "baseline-1x4":
                raise

    for reverse in (False, True, False, True, False, True, False):
        for name in reversed(graphs) if reverse else graphs:
            graph, _, samples = graphs[name]
            samples.append(measure(graph.replay, 32) / x.shape[0] * 1000)
    for name, (_, _, samples) in graphs.items():
        results[name].update(median_us=median(samples), samples_us=samples)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source.resolve()))
    from flag_gems.runtime.backend._metax.ops.mm import _c500_quantize_rows

    torch.manual_seed(0x13528fe)
    records = []
    with torch.inference_mode():
        for width in (2048, 6144):
            for rows in (1024, 1537, 2048):
                measurements = probe(rows, width, _c500_quantize_rows)
                records.append({"rows": rows, "width": width, "variants": measurements})
                args.output.write_text(json.dumps(records, indent=2) + "\n")
                print(rows, width, [(name, round(v["median_us"], 3))
                                   for name, v in measurements.items() if "median_us" in v], flush=True)


if __name__ == "__main__":
    main()
