from . import accelerator_compat
from . import functorch_config_patch
from . import fix_standalone_compile
from . import pynccl_wrapper
from . import cuda_wrapper
from . import utils_patch
from . import chunk_delta_h
from . import topk_topp_sampler
from . import gdn_linear_attn  # noqa: F401 — register MacaGatedDeltaNetAttention

# --------------------------------------------------
# MetaX C550 does not support third-party Triton kernels (Triton upgrade required).
# Disable them so FLA decode ops (fused_recurrent_gated_delta_rule etc.) fall back
# to the non-Triton path handled by mcoplib, producing correct output.
# TODO: remove when MetaX Triton support is available.
import vllm.utils.import_utils as iu
iu.has_triton_kernels = lambda: False


import torch
import triton
import vllm.envs as envs
from flag_gems.runtime.backend._metax.ops.mm import _c500_blocked_nt, _c500_packed_subtiles, _c500_padded_nt, _metax_mm_m_bucket
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import UnquantizedLinearMethod


_blocked_logger = init_logger(__name__)
_blocked_weight_names = set()
_padded_used = False
_decode_reuse_used = False
_down_pack_used = False
_output_pack_used = False
_PADDED_TILE_CONFIGS = {
    (1, 2560, 2048): (16, 32, 64, 'basic', 4, 1, 4),
    (1, 12288, 2048): (32, 64, 64, 'basic', 4, 1, 4),
    (8, 2560, 2048): (16, 32, 64, 'basic', 4, 1, 4),
    (8, 12288, 2048): (16, 32, 64, 'basic', 4, 1, 4),
    (16, 2560, 2048): (16, 32, 64, 'basic', 4, 1, 4),
    (16, 12288, 2048): (16, 32, 64, 'basic', 4, 1, 4),
    (32, 2048, 2048): (32, 32, 64, 'basic', 4, 1, 4),
    (32, 2048, 6144): (32, 32, 64, 'basic', 4, 1, 4),
    (32, 2560, 2048): (32, 32, 64, 'basic', 4, 1, 4),
    (32, 12288, 2048): (32, 64, 64, 'basic', 4, 1, 4),
    (64, 2048, 2048): (32, 64, 64, 'basic', 4, 1, 4),
    (64, 2048, 6144): (32, 64, 64, 'basic', 4, 1, 4),
    (64, 2560, 2048): (32, 64, 64, 'basic', 4, 1, 4),
    (64, 12288, 2048): (64, 64, 64, 'basic', 4, 1, 2),
    (128, 2048, 2048): (64, 64, 64, 'cpasync', 4, 1, 3),
    (128, 2048, 6144): (64, 64, 64, 'cpasync', 4, 1, 3),
    (128, 2560, 2048): (64, 64, 64, 'cpasync', 4, 1, 3),
    (128, 12288, 2048): (64, 64, 64, 'basic', 4, 1, 4),
    (256, 2048, 2048): (64, 64, 64, 'basic', 4, 1, 2),
    (256, 2048, 6144): (64, 64, 64, 'basic', 4, 1, 4),
    (256, 2560, 2048): (64, 64, 64, 'basic', 4, 1, 2),
    (256, 12288, 2048): (64, 64, 64, 'basic', 4, 1, 4),
    (512, 2048, 2048): (64, 64, 64, 'basic', 4, 1, 4),
    (512, 2048, 6144): (64, 64, 64, 'basic', 4, 1, 4),
    (512, 2560, 2048): (64, 64, 64, 'basic', 4, 1, 2),
    (512, 12288, 2048): (64, 64, 64, 'basic', 4, 1, 4),
    (2048, 2048, 2048): (128, 128, 32, 'basic', 8, 1, 2),
    (2048, 2048, 6144): (64, 64, 64, 'basic', 4, 1, 4),
    (2048, 2560, 2048): (128, 128, 32, 'basic', 8, 1, 2),
    (2048, 12288, 2048): (128, 128, 32, 'basic', 8, 1, 2),
}
_blocked_used = False
_base_create = UnquantizedLinearMethod.create_weights
_base_load = UnquantizedLinearMethod.process_weights_after_loading
_base_apply = UnquantizedLinearMethod.apply


@torch.library.custom_op("flag_gems::c500_blocked_linear", mutates_args=())
def _blocked_linear(x: torch.Tensor, weight: torch.Tensor, packed: torch.Tensor | None) -> torch.Tensor:
    global _output_pack_used, _blocked_used, _padded_used, _down_pack_used, _decode_reuse_used
    if x.ndim != 2 or not x.is_contiguous():
        return torch.nn.functional.linear(x, weight)

    m, k = x.shape
    n = weight.shape[0]
    if m < 1024 or packed is None:
        config = _PADDED_TILE_CONFIGS.get((_metax_mm_m_bucket(m), n, k))
        if config is None:
            return torch.nn.functional.linear(x, weight)
        block_m, block_n, block_k, pipeline, warps, ctas, stages = config
        output = x.new_empty((m, n))
        grid = (triton.cdiv(m, block_m) * triton.cdiv(n, block_n),)
        if packed is not None and 32 < m <= 64 and (n, k) in ((2560, 2048), (2048, 6144)):
            _c500_packed_subtiles[grid](
                x, packed, output, m, n, k, block_m, block_n, block_k,
                8, m % block_m == 0, n % block_n == 0, k % block_k == 0,
                pipeline=pipeline, num_warps=warps, num_ctas=ctas, num_stages=stages,
            )
            if not _decode_reuse_used:
                _blocked_logger.info("C500 packed decode reuse active (M, N, K) = (%s, %s, %s)", m, n, k)
                _decode_reuse_used = True
            return output
        _c500_padded_nt[grid](
            x, weight, output, m, n, k, block_m, block_n, block_k,
            8, m % block_m == 0, n % block_n == 0, k % block_k == 0, weight.stride(0),
            pipeline=pipeline, num_warps=warps, num_ctas=ctas, num_stages=stages,
        )
        if not _padded_used:
            _blocked_logger.info("C500 padded BF16 linear active (M, N, K) = (%s, %s, %s)", m, n, k)
            _padded_used = True
        return output

    output = x.new_empty((m, n))
    block_m, block_n, block_k = 128, 128, 32
    grid = (triton.cdiv(m, block_m) * triton.cdiv(n, block_n),)
    _c500_blocked_nt[grid](
        x, packed, output, m, n, k, block_m, block_n, block_k,
        8, m % block_m == 0, True, True,
        pipeline="basic", num_warps=8, num_stages=2, num_ctas=1,
    )
    if (n, k) == (2048, 2048) and not _output_pack_used:
        _blocked_logger.info("C500 packed BF16 output projection active (M, N, K) = (%s, %s, %s)", m, n, k)
        _output_pack_used = True
    if k == 6144 and not _down_pack_used:
        _blocked_logger.info("C500 packed BF16 MLP down active (M, N, K) = (%s, %s, %s)", m, n, k)
        _down_pack_used = True
    if not _blocked_used:
        _blocked_logger.info("C500 blocked BF16 linear active (M, N, K) = (%s, %s, %s)", m, n, k)
        _blocked_used = True
    return output


@_blocked_linear.register_fake
def _fake_blocked_linear(x, weight, packed):
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


def _create_with_packed_buffer(self, layer, *args, **kwargs):
    result = _base_create(self, layer, *args, **kwargs)
    layer.register_buffer("_flag_gems_c500_packed", None, persistent=False)
    layer._flag_gems_c500_padded = False
    layer.register_buffer("_flag_gems_c500_int8_scale", None, persistent=False)
    return result


def _load_with_packed_bf16(self, layer):
    _base_load(self, layer)
    weight = getattr(layer, "weight", None)
    if (
        weight is None
        or getattr(layer, "tp_size", None) != 1
        or not weight.is_cuda
        or weight.ndim != 2
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or tuple(weight.shape) not in ((2048, 2048), (2560, 2048), (12288, 2048), (2048, 6144))
        or "C500" not in torch.cuda.get_device_name(weight.device)
        or envs.VLLM_BATCH_INVARIANT
    ):
        return

    n, k = weight.shape
    storage = weight.detach()
    if (n, k) in ((12288, 2048), (2048, 6144), (2560, 2048), (2048, 2048)):
        scale = storage.abs().amax(dim=1).float().clamp_min(1e-12) / 127.0
        storage = torch.round(storage.float() / scale[:, None]).clamp(-127, 127).to(torch.int8)
        layer._flag_gems_c500_int8_scale = scale
    layer._flag_gems_c500_packed = storage.view(n // 128, 128, k // 32, 32).transpose(1, 2).contiguous()
    with torch.no_grad():
        padded = torch.empty_strided((n, k), (k + 64, 1), device=weight.device, dtype=weight.dtype)
        padded.copy_(weight)
        weight.data = padded
    layer._flag_gems_c500_padded = True
    if n not in _blocked_weight_names:
        _blocked_logger.info("C500 packed BF16 linear weight (N, K) = (%s, %s)", n, k)
        _blocked_weight_names.add(n)


def _apply_with_packed_bf16(self, layer, x, bias=None):
    packed = layer._flag_gems_c500_packed
    if not layer._flag_gems_c500_padded or bias is not None or x.dtype != torch.bfloat16 or torch.is_grad_enabled():
        return _base_apply(self, layer, x, bias)
    scales = layer._flag_gems_c500_int8_scale
    if scales is not None and x.ndim == 2 and x.is_contiguous():
        return _int8_ffn_linear(x, layer.weight, packed, scales, False)
    return _blocked_linear(x, layer.weight, packed if scales is None else None)


UnquantizedLinearMethod.create_weights = _create_with_packed_buffer
UnquantizedLinearMethod.process_weights_after_loading = _load_with_packed_bf16
UnquantizedLinearMethod.apply = _apply_with_packed_bf16



from vllm.model_executor.models.llama import LlamaMLP
from vllm_fl.ops.activation import SiluAndMulFL, _silu_and_mul
from flag_gems.runtime.backend._metax.ops.mm import _c500_packed_gate_up


_base_llama_mlp_forward = LlamaMLP.forward
_gate_up_fusion_used = False
_gate_up_small_used = False


@torch.library.custom_op("flag_gems::c500_packed_gate_up", mutates_args=())
def _packed_gate_up(x: torch.Tensor, weight: torch.Tensor, packed: torch.Tensor) -> torch.Tensor:
    global _gate_up_fusion_used, _gate_up_small_used
    m, k = x.shape
    n = 12288
    # The vLLM graph is shared by several batch sizes. Keep this decision at
    # kernel launch time, with real dimensions, outside of graph tracing.
    if m < 1024:
        projection = _blocked_linear(x, weight, packed)
        if not _gate_up_small_used:
            _blocked_logger.info("C500 gate/up small-batch path active (M, N, K) = (%s, %s, %s)", m, n, k)
            _gate_up_small_used = True
        return _silu_and_mul(None, projection)

    output = x.new_empty((m, n // 2))
    block_m, block_n, block_k = 128, 128, 32
    grid = (triton.cdiv(m, block_m) * triton.cdiv(n, block_n),)
    _c500_packed_gate_up[grid](
        x, packed, output, m, n, k, block_m, block_n, block_k,
        8, m % block_m == 0, True, True,
        pipeline="basic", num_warps=8, num_stages=2, num_ctas=1,
    )
    if not _gate_up_fusion_used:
        _blocked_logger.info("C500 packed gate/up SiLU active (M, N, K) = (%s, %s, %s)", m, n, k)
        _gate_up_fusion_used = True
    return output


@_packed_gate_up.register_fake
def _fake_packed_gate_up(x, weight, packed):
    return x.new_empty((x.shape[0], 6144))


def _llama_mlp_with_packed_gate_up(self, x):
    gate_up = self.gate_up_proj
    packed = getattr(gate_up, "_flag_gems_c500_packed", None)
    if (
        packed is None
        or gate_up.weight.shape != (12288, 2048)
        or gate_up.bias is not None
        or not isinstance(self.act_fn, SiluAndMulFL)
        or x.ndim != 2
        or x.shape[1] != 2048
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or torch.is_grad_enabled()
    ):
        return _base_llama_mlp_forward(self, x)
    scales = gate_up._flag_gems_c500_int8_scale
    if scales is None:
        activated = _packed_gate_up(x, gate_up.weight, packed)
    else:
        activated = _int8_ffn_linear(x, gate_up.weight, packed, scales, True)
    output, _ = self.down_proj(activated)
    return output


LlamaMLP.forward = _llama_mlp_with_packed_gate_up



from flag_gems.runtime.backend._metax.ops.mm import _c500_native_int8, _c500_quantize_rows


_int8_shapes_logged = set()


@torch.library.custom_op("flag_gems::c500_native_int8_ffn", mutates_args=())
def _int8_ffn_linear(
    x: torch.Tensor, weight: torch.Tensor, packed: torch.Tensor,
    scale: torch.Tensor, fuse_gate_up: bool,
) -> torch.Tensor:
    m, k = x.shape
    n = weight.shape[0]
    if m < 1024:
        projected = _blocked_linear(x, weight, None)
        if fuse_gate_up:
            return _silu_and_mul(None, projected)
        return projected

    quantized = torch.empty_like(x, dtype=torch.int8)
    row_scale = x.new_empty((m,), dtype=torch.float32)
    _c500_quantize_rows[(m,)](x, quantized, row_scale, k, triton.next_power_of_2(k), num_warps=4)
    output = x.new_empty((m, n // 2 if fuse_gate_up else n))
    block_m, block_n, block_k = 128, 128, 64
    grid = (triton.cdiv(m, block_m) * triton.cdiv(n, block_n),)
    _c500_native_int8[grid](
        quantized, packed, output, scale, row_scale,
        m, n, k, block_m, block_n, block_k, 8, m % block_m == 0, True, True, fuse_gate_up,
        pipeline="basic", num_warps=8, num_stages=2, num_ctas=1,
    )
    if (n, k) not in _int8_shapes_logged:
        _blocked_logger.info("C500 native INT8 linear active (M, N, K) = (%s, %s, %s)", m, n, k)
        _int8_shapes_logged.add((n, k))
    return output


@_int8_ffn_linear.register_fake
def _fake_int8_ffn_linear(x, weight, packed, scale, fuse_gate_up):
    n = weight.shape[0]
    return x.new_empty((x.shape[0], n // 2 if fuse_gate_up else n))
