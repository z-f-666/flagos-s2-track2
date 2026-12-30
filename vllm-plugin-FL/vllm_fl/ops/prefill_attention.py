# SPDX-License-Identifier: Apache-2.0
"""Shape-based prefill optimization inside the existing Triton attention backend.

No existing backend is selected or disabled here. Unsupported calls retain the
original unified_attention function, including pure decode and quantized caches.
"""
import logging

import torch
from vllm.v1.kv_cache_interface import KVQuantMode
from vllm.v1.attention.ops.triton_unified_attention import unified_attention as _original

from vllm_fl.ops.prefill_gqa_kernel import launch_decode_full_pages, run_prefill_gqa

logger = logging.getLogger(__name__)
_announced = False
_installed = False


def _supports(p):
    # Only host metadata is inspected: no device synchronization or content tests.
    if type(p.get('max_seqlen_q')) is not int or p['max_seqlen_q'] < 128:
        return False
    if p.get('causal') is not True:
        return False
    if type(p.get('softmax_scale')) not in (int, float) or p['softmax_scale'] != 128 ** -0.5:
        return False
    window = p.get('window_size')
    if type(window) not in (tuple, list) or tuple(window) != (-1, -1):
        return False
    if type(p.get('softcap', 0.0)) not in (int, float) or p.get('softcap', 0.0) != 0:
        return False
    if p.get('kv_quant_mode', KVQuantMode.NONE) != KVQuantMode.NONE:
        return False
    if p.get('chunk_lookback', -1) != -1 or p.get('use_td', False):
        return False
    if any(p.get(key) is not None for key in (
        'alibi_slopes', 'qq_bias', 'sinks', 'mm_prefix_range', 'output_scale',
        'k_scale_cache', 'v_scale_cache',
    )):
        return False
    names = ('q', 'k', 'v', 'out', 'cu_seqlens_q', 'seqused_k', 'block_table')
    if any(not isinstance(p.get(name), torch.Tensor) for name in names):
        return False
    q, k, v, out, cu, seq, table = (p[name] for name in names)
    if q.ndim != 3 or k.ndim != 4 or v.ndim != 4 or out.ndim != 3:
        return False
    if q.shape[0] < 128 or q.shape[1:] != (16, 128) or k.shape[2:] != (2, 128):
        return False
    if k.shape != v.shape or out.shape != q.shape or k.shape[1] not in (16, 32):
        return False
    if q.dtype not in (torch.bfloat16, torch.float16):
        return False
    if any(t.dtype != q.dtype for t in (k, v, out)):
        return False
    if q.device.type != 'cuda' or any(t.device != q.device for t in (k, v, out, cu, seq, table)):
        return False
    if cu.ndim != 1 or seq.ndim != 1 or table.ndim != 2:
        return False
    if cu.shape[0] != seq.shape[0] + 1 or table.shape[0] != seq.shape[0]:
        return False
    if any(t.dtype != torch.int32 for t in (cu, seq, table)):
        return False
    if cu.stride(0) != 1 or seq.stride(0) != 1 or table.stride(1) != 1:
        return False
    if q.stride(2) != 1 or out.stride(2) != 1:
        return False
    if out.stride(1) != 128 or out.stride(0) < 16 * 128:
        return False
    return True


def optimized_unified_attention(*args, **kwargs):
    global _announced
    # Native backend uses keyword arguments. Positional callers retain the
    # complete original ABI without costly signature binding on the decode path.
    if args or not _supports(kwargs):
        return _original(*args, **kwargs)
    if not _announced:
        logger.warning('PrefillGQA: first optimized call; tokens=%s max_query=%s dtype=%s',
                       kwargs['q'].shape[0], kwargs['max_seqlen_q'], kwargs['q'].dtype)
        _announced = True
    return run_prefill_gqa(kwargs['q'], kwargs['k'], kwargs['v'], kwargs['out'],
                           kwargs['cu_seqlens_q'], kwargs['seqused_k'], kwargs['block_table'],
                           max_query=kwargs['max_seqlen_q'])



class _V5DecodeLaunch:
    """Use the tested launch configuration for the BF16 paged GQA Decode path."""

    def __init__(self, kernel):
        self.kernel = kernel
        self.announced = False

    def __getitem__(self, grid):
        launch = self.kernel[grid]
        if len(grid) != 3 or grid[-1] != 16:
            return launch

        def dispatch(**params):
            if (
                params["HEAD_SIZE"] == 128 and params["BLOCK_SIZE"] == 16
                and params["num_query_heads"] == 16 and params["num_queries_per_kv"] == 8
                and params["query_ptr"].dtype == torch.bfloat16
                and params["key_cache_ptr"].dtype == params["value_cache_ptr"].dtype == torch.bfloat16
                and params["KV_QUANT_MODE"] == KVQuantMode.NONE
                and params["USE_CAUSAL"] and not params["USE_PER_SEQ_CAUSAL"]
                and params["SLIDING_WINDOW"] == 0
                and not any(params[name] for name in (
                    "USE_ALIBI_SLOPES", "USE_QQ_BIAS", "USE_SOFTCAP", "USE_SINKS",
                    "USE_MM_PREFIX", "USE_FP8", "USE_TD",
                ))
                and "num_warps" not in params and "num_stages" not in params
            ):
                full_pages = (
                    grid[1] == 2 and params["IS_3D"] and params["TILE_SIZE"] == 16
                    and params.get("CHUNK_LOOKBACK", -1) == -1
                    and not params.get("USE_TD_QO", False)
                    and params["query_ptr"].stride(-1) == 1
                )
                if full_pages:
                    result = launch_decode_full_pages(params)
                else:
                    result = launch(**params, num_warps=1, num_stages=1)
                if full_pages and not self.announced:
                    logger.warning("PrefillGQA-v5: first tuned 3D Decode launch; warps=1 stages=1; full-page KV; fixed shift KV>=8192 (raw partials); sequences=%d", params["num_seqs"])
                    self.announced = True
                return result
            return launch(**params)

        return dispatch


def install_prefill_attention():
    global _installed
    if _installed:
        return True
    from vllm.platforms import current_platform
    if getattr(current_platform, 'vendor_name', None) != 'iluvatar':
        return False
    from vllm.v1.attention.backends import triton_attn
    if triton_attn.unified_attention is not _original:
        raise RuntimeError('Unexpected unified_attention override; refuse to replace it')
    from vllm.v1.attention.ops import triton_unified_attention as native_attention
    native_attention.kernel_unified_attention = _V5DecodeLaunch(
        native_attention.kernel_unified_attention)
    triton_attn.unified_attention = optimized_unified_attention
    _installed = True
    logger.warning('PrefillGQA: installed custom prefill kernel; original backend selection retained')
    return True
