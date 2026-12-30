"""MetaX C500 zero-sort top-p filter and fused exponential sampling patch.

Replaces ``vllm.v1.sample.ops.topk_topp_sampler.apply_top_k_top_p`` and
``sample_with_exponential_noise`` with single-CTA radix-select top-p filtering
(avoiding multi-pass full-vocab radix sort and scatter) plus a two-stage
split-k ``probs.div(q).argmax(-1)`` sampler.
"""

from __future__ import annotations

import sys

import torch
import triton
import triton.language as tl
import vllm.v1.sample.ops.topk_topp_sampler as topk_topp_sampler

_RADIX_TOP_P_BLOCK_N = 16384
_RADIX_TOP_P_NUM_WARPS = 16
_DIV_ARGMAX_BLOCK_N = 1024
_DIV_ARGMAX_NUM_WARPS = 4
_DIV_ARGMAX_SPLIT_K = 16


@triton.jit
def _fp32_to_u32_ord(x):
    """Map finite/infinite IEEE-754 fp32 values to order-preserving uint32 keys."""
    bits = x.to(tl.uint32, bitcast=True)
    neg = (bits >> 31) != 0
    return tl.where(neg, ~bits, bits ^ 0x80000000)


@triton.jit
def _radix_select_top_p_kernel(
    logits_ptr,
    p_ptr,
    stride_p,
    n_cols,
    BLOCK_N: tl.constexpr,
):
    """In-place 4-way radix-select top-p masking for one batch row per CTA."""
    row = tl.program_id(0).to(tl.int64)
    row_off = row * n_cols
    p_val = tl.load(p_ptr + row * stride_p).to(tl.float32)

    row_max = tl.full((), -float("inf"), dtype=tl.float32)
    min_u = tl.full((), 0xFFFFFFFF, dtype=tl.uint32)
    max_u = tl.full((), 0, dtype=tl.uint32)
    has_bad = tl.zeros((), dtype=tl.int32)
    has_low_bits = tl.zeros((), dtype=tl.int32)
    sum_exp = tl.zeros((), dtype=tl.float32)

    num_tiles = tl.cdiv(n_cols, BLOCK_N)
    for t in range(0, num_tiles):
        cols = t * BLOCK_N + tl.arange(0, BLOCK_N)
        in_b = cols < n_cols
        x = tl.load(logits_ptr + row_off + cols, mask=in_b, other=-float("inf"))
        bits = x.to(tl.uint32, bitcast=True)
        abs_bits = bits & 0x7FFFFFFF
        # Abort before mutating if any element is NaN or +inf (matches PyTorch no-op).
        is_bad = ((abs_bits > 0x7F800000) | (bits == 0x7F800000)) & in_b
        has_fp32_only = in_b & ((bits & 0x0000FFFF) != 0)
        tile_flags = tl.max(tl.where(is_bad, 2, has_fp32_only.to(tl.int32)), axis=0)
        has_bad |= (tile_flags == 2).to(tl.int32)
        has_low_bits |= (tile_flags == 1).to(tl.int32)

        tile_max = tl.max(x, axis=0)
        new_max = tl.maximum(row_max, tile_max)
        scale = tl.where(row_max > -float("inf"), tl.exp(row_max - new_max), 0.0)
        tile_exp = tl.where(in_b & (x > -float("inf")), tl.exp(x - new_max), 0.0)
        sum_exp = sum_exp * scale + tl.sum(tile_exp, axis=0)
        row_max = new_max

        u = _fp32_to_u32_ord(x)
        min_u = tl.minimum(
            min_u,
            tl.min(tl.where(in_b, u, tl.full((), 0xFFFFFFFF, dtype=tl.uint32)), axis=0),
        )
        max_u = tl.maximum(
            max_u,
            tl.max(tl.where(in_b, u, tl.zeros((), dtype=tl.uint32)), axis=0),
        )

    if (has_bad != 0) | (row_max == -float("inf")):
        return

    key_shift = tl.where(has_low_bits == 0, 16, 0)
    min_u = min_u >> key_shift
    max_u = max_u >> key_shift
    target = (1.0 - p_val) * sum_exp
    lo_u = min_u
    hi_u = max_u
    mass_below = tl.zeros((), dtype=tl.float32)

    if p_val <= 0.0:
        lo_u = max_u
        hi_u = max_u
    else:
        while lo_u < hi_u:
            span = hi_u.to(tl.uint64) - lo_u.to(tl.uint64)
            q1 = (lo_u.to(tl.uint64) + ((span + 3) >> 2)).to(tl.uint32)
            q2 = (lo_u.to(tl.uint64) + ((span + 1) >> 1)).to(tl.uint32)
            q3 = (lo_u.to(tl.uint64) + (((3 * span) + 3) >> 2)).to(tl.uint32)

            m0 = tl.zeros((), dtype=tl.float32)
            m1 = tl.zeros((), dtype=tl.float32)
            m2 = tl.zeros((), dtype=tl.float32)

            for t in range(0, num_tiles):
                cols = t * BLOCK_N + tl.arange(0, BLOCK_N)
                in_b = cols < n_cols
                x = tl.load(logits_ptr + row_off + cols, mask=in_b, other=-float("inf"))
                u = _fp32_to_u32_ord(x) >> key_shift
                in_win = in_b & (u >= lo_u) & (u < q3)
                e = tl.where(in_win & (x > -float("inf")), tl.exp(x - row_max), 0.0)
                m0 += tl.sum(tl.where(u < q1, e, 0.0), axis=0)
                m1 += tl.sum(tl.where((u >= q1) & (u < q2), e, 0.0), axis=0)
                m2 += tl.sum(tl.where((u >= q2) & (u < q3), e, 0.0), axis=0)

            c1 = mass_below + m0
            c2 = c1 + m1
            c3 = c2 + m2
            if c1 > target:
                hi_u = q1 - 1
            elif c2 > target:
                lo_u = q1
                hi_u = q2 - 1
                mass_below = c1
            elif c3 > target:
                lo_u = q2
                hi_u = q3 - 1
                mass_below = c2
            else:
                lo_u = q3
                mass_below = c3

    t_u = lo_u
    tie_count = tl.zeros((), dtype=tl.int32)
    tie_prob = tl.zeros((), dtype=tl.float32)
    for t in range(0, num_tiles):
        cols = t * BLOCK_N + tl.arange(0, BLOCK_N)
        in_b = cols < n_cols
        x = tl.load(logits_ptr + row_off + cols, mask=in_b, other=-float("inf"))
        u = _fp32_to_u32_ord(x) >> key_shift
        is_t = in_b & (u == t_u)
        cnt_t = tl.sum(is_t.to(tl.int32), axis=0)
        if cnt_t > 0:
            tie_count += cnt_t
            e_t = tl.max(tl.where(is_t & (x > -float("inf")), tl.exp(x - row_max), 0.0), axis=0)
            tie_prob = tl.maximum(tie_prob, e_t)

    drop_ties = tl.zeros((), dtype=tl.int32)
    if p_val <= 0.0:
        drop_ties = tl.maximum(tie_count - 1, 0)
    elif (tie_count > 1) & (tie_prob > 0.0):
        rem = target - mass_below
        if rem >= 0.0:
            drop_ties = tl.floor(rem / tie_prob).to(tl.int32)
        cap = tl.where(t_u == max_u, tie_count - 1, tie_count)
        drop_ties = tl.minimum(drop_ties, cap)
    elif (tie_count > 1) & (tie_prob == 0.0) & (t_u != max_u) & (mass_below <= target):
        drop_ties = tie_count
    elif (tie_count == 1) & (t_u != max_u) & ((mass_below + tie_prob) <= target):
        drop_ties = 1

    seen_ties = tl.zeros((), dtype=tl.int32)
    for t in range(0, num_tiles):
        cols = t * BLOCK_N + tl.arange(0, BLOCK_N)
        in_b = cols < n_cols
        x = tl.load(logits_ptr + row_off + cols, mask=in_b, other=-float("inf"))
        u = _fp32_to_u32_ord(x) >> key_shift
        is_t = in_b & (u == t_u)
        tie_rank = tl.cumsum(is_t.to(tl.int32), axis=0) + seen_ties
        seen_ties += tl.sum(is_t.to(tl.int32), axis=0)
        drop_mask = (u < t_u) | (is_t & (tie_rank <= drop_ties))
        out_val = tl.where(drop_mask, -float("inf"), x)
        tl.store(logits_ptr + row_off + cols, out_val, mask=in_b)


@triton.jit
def _div_argmax_stage1_kernel(
    probs_ptr,
    q_ptr,
    out_val_ptr,
    out_idx_ptr,
    n_cols,
    split_k,
    BLOCK_N: tl.constexpr,
):
    """Find per-split-chunk max(probs / q) and earliest argmax index."""
    pid_row = tl.program_id(0).to(tl.int64)
    pid_sp = tl.program_id(1)
    row_off = pid_row * n_cols
    chunk = tl.cdiv(n_cols, split_k)
    c_start = pid_sp * chunk
    c_end = tl.minimum(c_start + chunk, n_cols)

    best_val = tl.full((), -float("inf"), dtype=tl.float32)
    best_idx = tl.full((), 1 << 60, dtype=tl.int64)

    for base in range(c_start, c_end, BLOCK_N):
        cols = base + tl.arange(0, BLOCK_N)
        in_b = cols < c_end
        p = tl.load(probs_ptr + row_off + cols, mask=in_b, other=0.0)
        qv = tl.load(q_ptr + row_off + cols, mask=in_b, other=1.0)
        score = tl.where(in_b, p / qv, -float("inf"))
        t_max = tl.max(score, axis=0)
        is_tmax = (score == t_max) & in_b
        # Break equal ties toward the smallest index (matching torch.argmax).
        t_idx = tl.min(tl.where(is_tmax, cols.to(tl.int64), 1 << 60), axis=0)
        better = (t_max > best_val) | ((t_max == best_val) & (t_idx < best_idx))
        best_val = tl.where(better, t_max, best_val)
        best_idx = tl.where(better, t_idx, best_idx)

    # Guard empty tail split or all-NaN scores before writing partial output.
    is_bad_chunk = (c_start >= c_end) | (best_idx >= (1 << 60))
    best_val = tl.where(is_bad_chunk, -float("inf"), best_val)
    fallback_idx = tl.where(
        c_start < n_cols, c_start.to(tl.int64), tl.zeros((), dtype=tl.int64)
    )
    best_idx = tl.where(is_bad_chunk, fallback_idx, best_idx)

    out_off = pid_row * split_k + pid_sp
    tl.store(out_val_ptr + out_off, best_val)
    tl.store(out_idx_ptr + out_off, best_idx)


@triton.jit
def _div_argmax_stage2_kernel(
    vals_ptr,
    idxs_ptr,
    out_ptr,
    n_cols,
    split_k,
    BLOCK_S: tl.constexpr,
):
    """Reduce split-k partial maxima into final row argmax token index."""
    pid_row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_S)
    in_b = offs < split_k
    vals = tl.load(vals_ptr + pid_row * split_k + offs, mask=in_b, other=-float("inf"))
    idxs = tl.load(idxs_ptr + pid_row * split_k + offs, mask=in_b, other=1 << 60)
    g_max = tl.max(vals, axis=0)
    is_max = (vals == g_max) & in_b
    ans = tl.min(tl.where(is_max, idxs, 1 << 60), axis=0)
    ans = tl.where((g_max == g_max) & (ans < n_cols), ans, 0)
    tl.store(out_ptr + pid_row, ans)


def _can_use_radix_top_p(
    logits: torch.Tensor, k: torch.Tensor | None, p: torch.Tensor | None
) -> bool:
    return (
        p is not None
        and k is None
        and logits.is_cuda
        and p.is_cuda
        and logits.ndim == 2
        and logits.shape[0] > 0
        and logits.shape[1] >= 1
        and logits.dtype == torch.float32
        and logits.is_contiguous()
        and p.ndim == 1
        and p.shape[0] == logits.shape[0]
        and p.dtype == torch.float32
    )


def _apply_top_p_radix_select(logits: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    n_rows, n_cols = logits.shape
    _radix_select_top_p_kernel[(n_rows,)](
        logits,
        p,
        p.stride(0),
        n_cols,
        BLOCK_N=_RADIX_TOP_P_BLOCK_N,
        num_warps=_RADIX_TOP_P_NUM_WARPS,
    )
    return logits


def _apply_top_k_top_p_metax(
    logits: torch.Tensor, k: torch.Tensor | None, p: torch.Tensor | None
) -> torch.Tensor:
    if p is None and k is None:
        return logits
    if not _can_use_radix_top_p(logits, k, p):
        return topk_topp_sampler.apply_top_k_top_p_pytorch(logits, k, p)
    return _apply_top_p_radix_select(logits, p)


def _can_use_fused_sample_with_exp(probs: torch.Tensor, q: torch.Tensor) -> bool:
    return (
        probs.is_cuda
        and q.is_cuda
        and probs.ndim == 2
        and probs.shape == q.shape
        and probs.shape[0] > 0
        and probs.shape[1] >= 1
        and probs.dtype == torch.float32
        and q.dtype == torch.float32
        and probs.is_contiguous()
        and q.is_contiguous()
    )


def _sample_with_exponential_noise_metax(
    probs: torch.Tensor, q: torch.Tensor
) -> torch.Tensor:
    if not _can_use_fused_sample_with_exp(probs, q):
        return probs.div_(q).argmax(dim=-1).view(-1)
    n_rows, n_cols = probs.shape
    split_k = _DIV_ARGMAX_SPLIT_K
    part_vals = torch.empty((n_rows, split_k), device=probs.device, dtype=torch.float32)
    part_idxs = torch.empty((n_rows, split_k), device=probs.device, dtype=torch.int64)
    out = torch.empty((n_rows,), device=probs.device, dtype=torch.int64)
    _div_argmax_stage1_kernel[(n_rows, split_k)](
        probs,
        q,
        part_vals,
        part_idxs,
        n_cols,
        split_k,
        BLOCK_N=_DIV_ARGMAX_BLOCK_N,
        num_warps=_DIV_ARGMAX_NUM_WARPS,
    )
    _div_argmax_stage2_kernel[(n_rows,)](
        part_vals,
        part_idxs,
        out,
        n_cols,
        split_k,
        BLOCK_S=split_k,
        num_warps=1,
    )
    return out


topk_topp_sampler.apply_top_k_top_p = _apply_top_k_top_p_metax
topk_topp_sampler.sample_with_exponential_noise = _sample_with_exponential_noise_metax
_rejection_sampler = sys.modules.get("vllm.v1.sample.rejection_sampler")
if _rejection_sampler is not None:
    _rejection_sampler.apply_top_k_top_p = _apply_top_k_top_p_metax
