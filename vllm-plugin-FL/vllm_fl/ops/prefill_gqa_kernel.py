# SPDX-License-Identifier: Apache-2.0
# Grouped-query reuse with the baseline softmax and KV tile order.
# Derived from the tested v2_single variant of the independent prototype.
import logging

import torch
import triton
import triton.language as tl
from vllm.v1.attention.ops.triton_attention_helpers import resolve_seq_and_query_len, softmax_step

LONG_QUERY_MIN = 1024
logger = logging.getLogger(__name__)
_announced_adaptive = False
_announced_short_query = False
_announced_all_short = False

@triton.jit
def _paged_step(Q, K, V, BT, M, L, ACC, POS, ND, NT, j,
                KVH, KV_LEN, BT_BASE, PAGE: tl.constexpr,
                KS0: tl.constexpr, KS1: tl.constexpr, KS2: tl.constexpr,
                KS3: tl.constexpr, VS0: tl.constexpr, VS1: tl.constexpr,
                VS2: tl.constexpr, VS3: tl.constexpr,
                SCALE: tl.constexpr, CAUSAL: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr, LOOKUP_PER_PAGE: tl.constexpr, FULL_TILE: tl.constexpr = False):
    n = j * BN + NT
    valid = n < KV_LEN
    if LOOKUP_PER_PAGE:
        page = j * (BN // PAGE) + tl.arange(0, BN // PAGE)
        if FULL_TILE:
            page_ids = tl.load(BT + BT_BASE + page).to(tl.int64)
        else:
            page_ids = tl.load(BT + BT_BASE + page, mask=page * PAGE < KV_LEN, other=0).to(tl.int64)
        physical = tl.reshape(tl.broadcast_to(page_ids[:, None], (BN // PAGE, PAGE)), (BN,))
    else:
        physical = tl.load(BT + BT_BASE + n // PAGE, mask=valid, other=0).to(tl.int64)
    ko = physical[None, :] * KS0 + (n % PAGE)[None, :] * KS1 + KVH * KS2 + ND[:, None] * KS3
    vo = physical[:, None] * VS0 + (n % PAGE)[:, None] * VS1 + KVH * VS2 + ND[None, :] * VS3
    if FULL_TILE:
        key = tl.load(K + ko)
        value = tl.load(V + vo)
    else:
        key = tl.load(K + ko, mask=valid[None, :], other=0.0)
        value = tl.load(V + vo, mask=valid[:, None], other=0.0)
    scores = tl.zeros((BM, BN), dtype=tl.float32)
    scores += SCALE * tl.dot(Q, key)
    if not FULL_TILE:
        scores = tl.where(valid[None, :], scores, float('-inf'))
    if CAUSAL:
        scores = tl.where(n[None, :] <= POS[:, None], scores, float('-inf'))
    M, L, probabilities, alpha = softmax_step(scores, M, L)
    ACC = ACC * alpha[:, None]
    ACC += tl.dot(probabilities.to(value.dtype), value)
    return M, L, ACC


@triton.jit
def paged_gqa_prefill_kernel(Q, K, V, O, BT, CU, SEQ,
                            NSEQ, BTS: tl.constexpr,
                            QS0: tl.constexpr, QS1: tl.constexpr,
                            OS0: tl.constexpr, OS1: tl.constexpr,
                            KS0: tl.constexpr, KS1: tl.constexpr,
                            KS2: tl.constexpr, KS3: tl.constexpr,
                            VS0: tl.constexpr, VS1: tl.constexpr,
                            VS2: tl.constexpr, VS3: tl.constexpr,
                            PAGE: tl.constexpr, SCALE: tl.constexpr,
                            BQ: tl.constexpr, G: tl.constexpr,
                            BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr,
                            QUERY_GROUP: tl.constexpr, LONG_MIN: tl.constexpr, TOKEN_KV_LIMIT: tl.constexpr):
    if QUERY_GROUP == 3:
        seq = tl.program_id(0)
        begin = tl.load(CU + seq)
        qlen = tl.load(CU + seq + 1) - begin
        if qlen != 1:
            return
        qb = 0
        kvlen = tl.load(SEQ + seq)
        if TOKEN_KV_LIMIT and kvlen >= TOKEN_KV_LIMIT:
            return
    else:
        seq, qb, begin, qlen, kvlen = resolve_seq_and_query_len(CU, SEQ, tl.program_id(0), NSEQ, BQ)
    if qb * BQ >= qlen:
        return
    if QUERY_GROUP == 1:
        if qlen < LONG_MIN:
            return
    elif QUERY_GROUP == 2:
        if qlen <= 1 or qlen >= LONG_MIN:
            return
    kvh = tl.program_id(1)
    r = tl.arange(0, BM)
    d = tl.arange(0, D)
    n = tl.arange(0, BN)
    qp = qb * BQ + r // G
    head = kvh * G + r % G
    query = tl.load(Q + (begin + qp)[:, None] * QS0 + head[:, None] * QS1 + d[None, :],
                    mask=(qp < qlen)[:, None], other=0.0)
    pos = kvlen - qlen + qp
    m = tl.full((BM,), float('-inf'), tl.float32)
    l = tl.full((BM,), 1.0, tl.float32)
    acc = tl.zeros((BM, D), tl.float32)
    final_end = tl.cdiv(kvlen - qlen + tl.minimum((qb + 1) * BQ, qlen), BN)
    if QUERY_GROUP == 1 and kvlen - qlen >= 2048:
        # Prefix tiles before the earliest query position are fully visible.
        first_masked_tile = (kvlen - qlen + qb * BQ + 1) // BN
        for j in range(0, first_masked_tile):
            m, l, acc = _paged_step(query, K, V, BT, m, l, acc, pos, d, n, j,
                                    kvh, kvlen, seq * BTS, PAGE,
                                    KS0, KS1, KS2, KS3, VS0, VS1, VS2, VS3,
                                    SCALE, False, BM, BN, D, True, True)
        for j in range(first_masked_tile, final_end):
            m, l, acc = _paged_step(query, K, V, BT, m, l, acc, pos, d, n, j,
                                    kvh, kvlen, seq * BTS, PAGE,
                                    KS0, KS1, KS2, KS3, VS0, VS1, VS2, VS3,
                                    SCALE, True, BM, BN, D, QUERY_GROUP != 0)
    else:
        for j in range(0, final_end):
            m, l, acc = _paged_step(query, K, V, BT, m, l, acc, pos, d, n, j,
                                    kvh, kvlen, seq * BTS, PAGE,
                                    KS0, KS1, KS2, KS3, VS0, VS1, VS2, VS3,
                                    SCALE, True, BM, BN, D, QUERY_GROUP != 0)
    result = (acc / l[:, None]).to(O.dtype.element_ty)
    tl.store(O + (begin + qp)[:, None] * OS0 + head[:, None] * OS1 + d[None, :],
             result, mask=(qp < qlen)[:, None])


def _launch(q, k, v, out, cu, seq, table, query_tile, query_group=0, *, token_kv_limit=0):
    blocks = q.shape[0] // query_tile + len(seq)
    kv_tile = 32
    options = {}
    if query_group == 1:
        kv_tile = 128
        options["num_warps"] = 16
    elif query_group == 2:
        kv_tile = 64
        options["num_warps"] = 8
    elif query_group == 3:
        blocks = len(seq)
        options["num_warps"] = 4
    if query_group:
        options["num_stages"] = 1
    paged_gqa_prefill_kernel[(blocks, 2)](
        q, k, v, out, table, cu, seq, len(seq), table.stride(0),
        q.stride(0), q.stride(1), out.stride(0), out.stride(1),
        *k.stride(), *v.stride(), k.shape[1], 128 ** -0.5,
        query_tile, 8, query_tile * 8, kv_tile, 128, query_group, LONG_QUERY_MIN, token_kv_limit,
        **options,
    )


@triton.jit
def token_reduce(O, CU, SEQ, M_IN, L_IN, A_IN, OS0: tl.constexpr, OS1: tl.constexpr,
                 BN: tl.constexpr, SEGMENTS: tl.constexpr, MIN_KV: tl.constexpr):
    sequence = tl.program_id(0)
    head = tl.program_id(1)
    begin = tl.load(CU + sequence)
    if tl.load(CU + sequence + 1) != begin + 1:
        return
    d = tl.arange(0, 128)
    s = tl.arange(0, SEGMENTS)
    kv_len = tl.load(SEQ + sequence)
    if kv_len < MIN_KV:
        return
    tiles = tl.cdiv(kv_len, BN)
    per_segment = tl.cdiv(tiles, SEGMENTS)
    valid = s * per_segment < tiles
    offset = (sequence * 16 + head) * SEGMENTS + s
    m = tl.load(M_IN + offset, mask=valid, other=float("-inf"))
    l = tl.load(L_IN + offset, mask=valid, other=0.0)
    a = tl.load(A_IN + offset[:, None] * 128 + d[None, :],
                mask=valid[:, None], other=0.0)
    weight = tl.where(valid, tl.exp(m - tl.max(m, 0)), 0.0)
    denominator = tl.sum(weight * l, 0)
    result = tl.where(denominator > 0, tl.sum(weight[:, None] * a, 0) / denominator, 0.0)
    tl.store(O + begin * OS0 + head * OS1 + d, result)


@triton.jit
def decode_page_partials(Q, K, V, CU, SEQ, BT, PARTIAL, MAXIMA, SUMS, SCALE,
                         QS0: tl.constexpr, QS1: tl.constexpr, BTS: tl.constexpr,
                         KS0: tl.constexpr, KS1: tl.constexpr,
                         KS2: tl.constexpr, KS3: tl.constexpr,
                         VS0: tl.constexpr, VS1: tl.constexpr,
                         VS2: tl.constexpr, VS3: tl.constexpr,
                         SEGMENTS: tl.constexpr, BN: tl.constexpr,
                         SEQUENCE_INDEXED: tl.constexpr = False, MIN_KV: tl.constexpr = 0):
    seq = tl.program_id(0)
    kv_head = tl.program_id(1)
    segment = tl.program_id(2)
    begin = tl.load(CU + seq)
    if tl.load(CU + seq + 1) != begin + 1:
        return
    length = tl.load(SEQ + seq)
    if MIN_KV and length < MIN_KV:
        return
    # Segment boundaries are in native 16-token pages, even for larger inner tiles.
    segment_pages = tl.cdiv(length, SEGMENTS * 16)
    page_begin = segment * segment_pages
    if page_begin * 16 >= length:
        return
    page_end = tl.minimum(page_begin + segment_pages, tl.cdiv(length, 16))

    row = tl.arange(0, 16)
    dim = tl.arange(0, 128)
    token = tl.arange(0, BN)
    head = kv_head * 8 + row % 8
    q = tl.load(Q + begin * QS0 + head[:, None] * QS1 + dim[None, :],
                mask=(row < 8)[:, None], other=0.0)
    maximum = tl.full((16,), float("-inf"), tl.float32)
    total = tl.full((16,), 1.0, tl.float32)
    accumulator = tl.zeros((16, 128), tl.float32)
    full_end = tl.minimum(page_end, length // 16)
    needs_online = True
    if length >= 8192:
        first_block = tl.load(BT + seq * BTS + page_begin).to(tl.int64)
        first_valid = page_begin * 16 + token < length
        first_key = tl.load(K + first_block * KS0 + token[None, :] * KS1
                            + kv_head * KS2 + dim[:, None] * KS3,
                            mask=first_valid[None, :], other=0.0)
        first_scores = SCALE * tl.dot(q, first_key)
        anchor = tl.max(tl.where(first_valid[None, :], first_scores, float("-inf")), 1)
        fixed_sum = tl.full((16,), 0.0, tl.float32)
        fixed_acc = tl.zeros((16, 128), tl.float32)
        for page in tl.range(page_begin, full_end, loop_unroll_factor=4):
            physical = tl.load(BT + seq * BTS + page).to(tl.int64)
            key = tl.load(K + physical * KS0 + token[None, :] * KS1
                          + kv_head * KS2 + dim[:, None] * KS3)
            value = tl.load(V + physical * VS0 + token[:, None] * VS1
                            + kv_head * VS2 + dim[None, :] * VS3)
            scores = SCALE * tl.dot(q, key)
            probabilities = tl.exp(scores - anchor[:, None])
            fixed_sum += tl.sum(probabilities, 1)
            fixed_acc = tl.dot(probabilities.to(value.dtype), value, fixed_acc)
        if full_end < page_end:
            physical = tl.load(BT + seq * BTS + full_end).to(tl.int64)
            valid = full_end * 16 + token < length
            key = tl.load(K + physical * KS0 + token[None, :] * KS1
                          + kv_head * KS2 + dim[:, None] * KS3, mask=valid[None, :], other=0.0)
            value = tl.load(V + physical * VS0 + token[:, None] * VS1
                            + kv_head * VS2 + dim[None, :] * VS3, mask=valid[:, None], other=0.0)
            scores = SCALE * tl.dot(q, key)
            probabilities = tl.exp(tl.where(valid[None, :], scores - anchor[:, None], float("-inf")))
            fixed_sum += tl.sum(probabilities, 1)
            fixed_acc = tl.dot(probabilities.to(value.dtype), value, fixed_acc)
        valid_sum = (fixed_sum > 0.0) & (fixed_sum < 4294967296.0)
        valid_acc = tl.abs(fixed_acc) < (3.402823466e38 / SEGMENTS)
        needs_online = (tl.sum((~valid_sum).to(tl.int32), 0) != 0
                        or tl.sum(tl.sum((~valid_acc).to(tl.int32), 1), 0) != 0)
        if not needs_online:
            # The native reducer rescales the numerator and denominator by the same anchor.
            maximum = anchor
            total = fixed_sum
            accumulator = fixed_acc

    if needs_online:
        for page in tl.range(page_begin, full_end, loop_unroll_factor=4):
            physical = tl.load(BT + seq * BTS + page).to(tl.int64)
            key = tl.load(K + physical * KS0 + token[None, :] * KS1
                          + kv_head * KS2 + dim[:, None] * KS3)
            value = tl.load(V + physical * VS0 + token[:, None] * VS1
                            + kv_head * VS2 + dim[None, :] * VS3)
            scores = SCALE * tl.dot(q, key)
            maximum, total, probabilities, alpha = softmax_step(scores, maximum, total)
            accumulator = accumulator * alpha[:, None]
            accumulator += tl.dot(probabilities.to(value.dtype), value)

        if full_end < page_end:
            physical = tl.load(BT + seq * BTS + full_end).to(tl.int64)
            valid = full_end * 16 + token < length
            key = tl.load(K + physical * KS0 + token[None, :] * KS1
                          + kv_head * KS2 + dim[:, None] * KS3, mask=valid[None, :], other=0.0)
            value = tl.load(V + physical * VS0 + token[:, None] * VS1
                            + kv_head * VS2 + dim[None, :] * VS3, mask=valid[:, None], other=0.0)
            scores = SCALE * tl.dot(q, key)
            scores = tl.where(valid[None, :], scores, float("-inf"))
            maximum, total, probabilities, alpha = softmax_step(scores, maximum, total)
            accumulator = accumulator * alpha[:, None]
            accumulator += tl.dot(probabilities.to(value.dtype), value)

    # Same packed partial, maxima, and sum layout read by reduce_segments.
    partial_row = seq if SEQUENCE_INDEXED else begin
    offset = (partial_row.to(tl.int64) * 16 + head) * SEGMENTS + segment
    tl.store(PARTIAL + offset[:, None] * 128 + dim[None, :], accumulator, mask=(row < 8)[:, None])
    tl.store(MAXIMA + offset, maximum, mask=row < 8)
    tl.store(SUMS + offset, total, mask=row < 8)


TOKEN_KV_MIN = 4096
TOKEN_SEGMENTS = 16


def _run_segmented_tokens(q, k, v, out, cu, seq, table):
    shape = (len(seq), 16, TOKEN_SEGMENTS)
    maxima = q.new_empty(shape, dtype=torch.float32)
    sums = torch.empty_like(maxima)
    accumulators = q.new_empty((*shape, 128), dtype=torch.float32)
    decode_page_partials[(len(seq), 2, TOKEN_SEGMENTS)](
        q, k, v, cu, seq, table, accumulators, maxima, sums, 128 ** -0.5,
        q.stride(0), q.stride(1), table.stride(0), *k.stride(), *v.stride(),
        TOKEN_SEGMENTS, 16, True, TOKEN_KV_MIN, num_warps=1, num_stages=1,
    )
    token_reduce[(len(seq), 16)](
        out, cu, seq, maxima, sums, accumulators, out.stride(0), out.stride(1),
        16, TOKEN_SEGMENTS, TOKEN_KV_MIN, num_warps=4, num_stages=1,
    )


def launch_decode_full_pages(params):
    return decode_page_partials[(params["num_seqs"], 2, 16)](
        params["query_ptr"], params["key_cache_ptr"], params["value_cache_ptr"],
        params["query_start_len_ptr"], params["seq_lens_ptr"], params["block_tables_ptr"],
        params["segm_output_ptr"], params["segm_max_ptr"], params["segm_expsum_ptr"], params["scale"],
        params["query_stride_0"], params["query_stride_1"], params["block_table_stride"],
        *(params[f"stride_k_cache_{i}"] for i in range(4)),
        *(params[f"stride_v_cache_{i}"] for i in range(4)),
        16, 16, num_warps=1, num_stages=1,
    )


def run_prefill_gqa(q, k, v, out, cu, seq, table, max_query=0):
    global _announced_adaptive, _announced_short_query, _announced_all_short
    assert q.shape[1:] == (16, 128) and k.shape[2:] == (2, 128)
    assert q.dtype in (torch.bfloat16, torch.float16) and k.dtype == v.dtype == q.dtype
    assert q.stride(2) == out.stride(2) == 1
    assert k.shape == v.shape and out.shape == q.shape
    assert cu.dtype == seq.dtype == table.dtype == torch.int32
    if (128 <= max_query < LONG_QUERY_MIN and len(seq) > 1
            and q.dtype == torch.bfloat16 and k.shape[1] == 16):
        _launch(q, k, v, out, cu, seq, table, 2, 3, token_kv_limit=TOKEN_KV_MIN)
        _run_segmented_tokens(q, k, v, out, cu, seq, table)
        _launch(q, k, v, out, cu, seq, table, 16, 2)
        if not _announced_all_short:
            logger.warning("PrefillGQA-short-query: first all-short mixed split; BQ16, token KV>=4096 segmented")
            _announced_all_short = True
        return
    if max_query < LONG_QUERY_MIN or q.dtype != torch.bfloat16 or k.shape[1] != 16:
        _launch(q, k, v, out, cu, seq, table, 8)
        return
    if len(seq) == 1:
        _launch(q, k, v, out, cu, seq, table, 16)
    else:
        # Long Prefill, one-token requests, and other short requests write disjoint rows.
        _launch(q, k, v, out, cu, seq, table, 32, 1)
        _launch(q, k, v, out, cu, seq, table, 2, 3, token_kv_limit=TOKEN_KV_MIN)
        _run_segmented_tokens(q, k, v, out, cu, seq, table)
        _launch(q, k, v, out, cu, seq, table, 16, 2)
        if not _announced_short_query:
            logger.warning("PrefillGQA-short-query: first mixed split; token KV>=4096 segmented, short BQ16 BN64 w8; stages=1 longBN128; long full tiles unmasked from prefix>=2048")
            _announced_short_query = True
    if not _announced_adaptive:
        logger.warning("PrefillGQA-v3: first adaptive call; max_query=%d sequences=%d",
                       max_query, len(seq))
        _announced_adaptive = True

