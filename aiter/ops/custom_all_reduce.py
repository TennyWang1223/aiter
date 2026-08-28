# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.


import torch

from ..jit.core import compile_ops

MD_NAME = "module_custom_all_reduce"
GFX1250_MD_NAME = "module_custom_all_reduce_gfx1250"
FUSED_AR_MHC_MD_NAME = "module_fused_ar_mhc"


@compile_ops("module_custom_all_reduce", develop=True)
def init_custom_ar(
    meta_ptr: int,
    rank_data_ptr: int,
    rank_data_sz: int,
    ipc_handle_ptrs: list[int],
    offsets: list[int],
    rank: int,
    fully_connected: bool,
) -> int: ...


@compile_ops("module_custom_all_reduce", develop=True)
def all_reduce(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    use_new: bool,
    open_fp8_quant: bool,
    reg_inp_ptr: int,
    reg_inp_bytes: int,
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def alloc_cas_flags(_fa: int) -> int: ...


@compile_ops("module_custom_all_reduce", develop=True)
def init_cas_peers(_fa: int, all_ptrs: list[int]) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def init_cas_peers_ipc(
    _fa: int, ipc_handle_ptrs: list[int], offsets: list[int]
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def all_reduce_cas(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    use_new: bool,
    open_fp8_quant: bool,
    reg_inp_ptr: int,
    reg_inp_bytes: int,
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def alloc_ll_poc_scratch(_fa: int) -> int: ...


@compile_ops("module_custom_all_reduce", develop=True)
def init_ll_poc_peers_ipc(
    _fa: int, ipc_handle_ptrs: list[int], offsets: list[int]
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def all_reduce_ll(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    threads_per_block: int = 256,
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def alloc_ll128_scratch(_fa: int) -> int: ...


@compile_ops("module_custom_all_reduce", develop=True)
def init_ll128_peers_ipc(
    _fa: int, ipc_handle_ptrs: list[int], offsets: list[int]
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def all_reduce_ll128_16lane(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    threads_per_block: int = 1024,
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def all_reduce_ll128_16lane_split(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    threads_per_block: int = 512,
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def reduce_scatter(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    m: int,
    n: int,
    k: int,
    split_dim: int,
    reg_ptr: int,
    reg_bytes: int,
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def all_gather_reg(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    dim: int,
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def all_gather_unreg(
    _fa: int,
    inp: torch.Tensor,
    reg_buffer: int,
    out: torch.Tensor,
    reg_bytes: int,
    dim: int,
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def fused_allreduce_rmsnorm(
    _fa: int,
    inp: torch.Tensor,
    res_inp: torch.Tensor,
    res_out: torch.Tensor,
    out: torch.Tensor,
    w: torch.Tensor,
    eps: float,
    reg_ptr: int,
    reg_bytes: int,
    use_1stage: bool,
    gemma_norm: bool = False,
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def fused_allreduce_rmsnorm_pad(
    _fa: int,
    inp: torch.Tensor,
    res_inp: torch.Tensor,
    res_out: torch.Tensor,
    out: torch.Tensor,
    w: torch.Tensor,
    eps: float,
    reg_ptr: int,
    reg_bytes: int,
    use_1stage: bool,
    gemma_norm: bool = False,
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def fused_allreduce_rmsnorm_quant(
    _fa: int,
    inp: torch.Tensor,
    res_inp: torch.Tensor,
    res_out: torch.Tensor,
    out: torch.Tensor,
    scale_out: torch.Tensor,
    w: torch.Tensor,
    eps: float,
    reg_ptr: int,
    reg_bytes: int,
    use_1stage: bool,
    gemma_norm: bool = False,
    bf16_out_ptr: int = 0,
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def fused_allreduce_rmsnorm_quant_per_group(
    _fa: int,
    inp: torch.Tensor,
    res_inp: torch.Tensor,
    res_out: torch.Tensor,
    out: torch.Tensor,
    scale_out: torch.Tensor,
    w: torch.Tensor,
    eps: float,
    group_size: int,
    reg_ptr: int,
    reg_bytes: int,
    use_1stage: bool,
    bf16_out_ptr: int = 0,
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def fused_allreduce_rmsnorm_mxfp4_quant(
    _fa: int,
    inp: torch.Tensor,
    res_inp: torch.Tensor,
    res_out: torch.Tensor,
    out: torch.Tensor,
    scale_out: torch.Tensor,
    w: torch.Tensor,
    eps: float,
    reg_ptr: int,
    reg_bytes: int,
    use_1stage: bool,
    bf16_out_ptr: int = 0,
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def fused_qknorm_allreduce(
    _fa: int,
    qkv_in: torch.Tensor,
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    eps: float,
    reg_ptr: int,
    reg_bytes: int,
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def fused_qknorm_allreduce_rope(
    _fa: int,
    qkv_in: torch.Tensor,
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    position_ids: torch.Tensor,
    head_dim: int,
    rotary_dim: int,
    eps: float,
    reg_ptr: int,
    reg_bytes: int,
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def dispose(_fa: int) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def meta_size() -> int: ...


@compile_ops("module_custom_all_reduce", develop=True)
def register_input_buffer(
    _fa: int, self_ptr: int, ipc_handle_ptrs: list[int], offsets: list[int]
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def register_output_buffer(
    _fa: int, self_ptr: int, ipc_handle_ptrs: list[int], offsets: list[int]
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def get_graph_buffer_count(_fa: int) -> int: ...


@compile_ops("module_custom_all_reduce", develop=True)
def get_graph_buffer_ipc_meta(_fa: int, handle_out: int, offset_out: int) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def register_graph_buffers(
    _fa: int, handle_ptrs: list[int], offset_ptrs: list[int]
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def allocate_meta_buffer(size: int) -> int: ...


@compile_ops("module_custom_all_reduce", develop=True)
def free_meta_buffer(ptr: int) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def get_meta_buffer_ipc_handle(inp_ptr: int, out_handle_ptr: int) -> None: ...


# ---- gfx1250 (MI450) dedicated module ----


@compile_ops(GFX1250_MD_NAME, fc_name="init_custom_ar", develop=True)
def init_custom_ar_gfx1250(
    meta_ptr: int,
    rank_data_ptr: int,
    rank_data_sz: int,
    all_meta_ptrs: list[int],
    rank: int,
    fully_connected: bool,
) -> int: ...


@compile_ops(GFX1250_MD_NAME, fc_name="all_reduce", develop=True)
def all_reduce_gfx1250(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    use_new: bool,
    open_fp8_quant: bool,
    reg_inp_ptr: int,
    reg_inp_bytes: int,
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="reduce_scatter", develop=True)
def reduce_scatter_gfx1250(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    m: int,
    n: int,
    k: int,
    split_dim: int,
    reg_ptr: int,
    reg_bytes: int,
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="all_gather", develop=True)
def all_gather_gfx1250(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    dim: int,
    reg_inp_ptr: int,
    reg_inp_bytes: int,
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="p2p_bw_test", develop=True)
def p2p_bw_test_gfx1250(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    unroll: int,
    threads: int,
    blocks: int,
    reg_inp_ptr: int,
    reg_inp_bytes: int,
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="alloc_ll128_scratch", develop=True)
def alloc_ll128_scratch_gfx1250(_fa: int) -> int: ...


@compile_ops(GFX1250_MD_NAME, fc_name="init_ll128_peers", develop=True)
def init_ll128_peers_gfx1250(_fa: int, all_ptrs: list[int]) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="init_ll128_peers_ipc", develop=True)
def init_ll128_peers_ipc_gfx1250(
    _fa: int, ipc_handle_ptrs: list[int], offsets: list[int]
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="all_reduce_ll128", develop=True)
def all_reduce_ll128_gfx1250(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="all_reduce_ll128v_8lane", develop=True)
def all_reduce_ll128v_8lane_gfx1250(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="all_reduce_ll128v_16lane_pair", develop=True)
def all_reduce_ll128v_16lane_pair_gfx1250(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    threads_per_block: int = 1024,
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="all_reduce_ll128v_16lane_pair_unroll", develop=True)
def all_reduce_ll128v_16lane_pair_unroll_gfx1250(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    threads_per_block: int = 1024,
    unroll_factor: int = 2,
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="alloc_cas_flags", develop=True)
def alloc_cas_flags_gfx1250(_fa: int) -> int: ...


@compile_ops(GFX1250_MD_NAME, fc_name="init_cas_peers", develop=True)
def init_cas_peers_gfx1250(_fa: int, all_ptrs: list[int]) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="init_cas_peers_ipc", develop=True)
def init_cas_peers_ipc_gfx1250(
    _fa: int, ipc_handle_ptrs: list[int], offsets: list[int]
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="all_reduce_cas_2shot", develop=True)
def all_reduce_cas_2shot_gfx1250(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    reg_inp_ptr: int = 0,
    reg_inp_bytes: int = 0,
    threads_per_block: int = 256,
    unroll_factor: int = 4,
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="alloc_ll_2shot_scratch", develop=True)
def alloc_ll_2shot_scratch_gfx1250(_fa: int) -> int: ...


@compile_ops(GFX1250_MD_NAME, fc_name="init_ll_2shot_peers", develop=True)
def init_ll_2shot_peers_gfx1250(_fa: int, all_ptrs: list[int]) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="init_ll_2shot_peers_ipc", develop=True)
def init_ll_2shot_peers_ipc_gfx1250(
    _fa: int, ipc_handle_ptrs: list[int], offsets: list[int]
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="alloc_ll_poc_scratch", develop=True)
def alloc_ll_poc_scratch_gfx1250(_fa: int) -> int: ...


@compile_ops(GFX1250_MD_NAME, fc_name="init_ll_poc_peers_ipc", develop=True)
def init_ll_poc_peers_ipc_gfx1250(
    _fa: int, ipc_handle_ptrs: list[int], offsets: list[int]
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="all_reduce_ll", develop=True)
def all_reduce_ll_gfx1250(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    threads_per_block: int = 256,
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="all_reduce_ll_regcache", develop=True)
def all_reduce_ll_regcache_gfx1250(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    threads_per_block: int = 256,
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="all_reduce_ll_dwordx4", develop=True)
def all_reduce_ll_dwordx4_gfx1250(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    threads_per_block: int = 256,
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="all_reduce_ll_2shot", develop=True)
def all_reduce_ll_2shot_gfx1250(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    threads_per_block: int = 256,
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="alloc_ll128_unroll2_scratch", develop=True)
def alloc_ll128_unroll2_scratch_gfx1250(_fa: int) -> int: ...


@compile_ops(GFX1250_MD_NAME, fc_name="init_ll128_unroll2_peers", develop=True)
def init_ll128_unroll2_peers_gfx1250(_fa: int, all_ptrs: list[int]) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="init_ll128_unroll2_peers_ipc", develop=True)
def init_ll128_unroll2_peers_ipc_gfx1250(
    _fa: int, ipc_handle_ptrs: list[int], offsets: list[int]
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="all_reduce_ll128_unroll2", develop=True)
def all_reduce_ll128_unroll2_gfx1250(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    threads_per_block: int = 256,
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="all_reduce_ll128_unroll2_lastflag", develop=True)
def all_reduce_ll128_unroll2_lastflag_gfx1250(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    threads_per_block: int = 256,
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="alloc_flaglast_scratch", develop=True)
def alloc_flaglast_scratch_gfx1250(_fa: int) -> int: ...


@compile_ops(GFX1250_MD_NAME, fc_name="init_flaglast_peers", develop=True)
def init_flaglast_peers_gfx1250(_fa: int, all_ptrs: list[int]) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="init_flaglast_peers_ipc", develop=True)
def init_flaglast_peers_ipc_gfx1250(
    _fa: int, ipc_handle_ptrs: list[int], offsets: list[int]
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="all_reduce_flaglast", develop=True)
def all_reduce_flaglast_gfx1250(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    threads_per_block: int = 256,
    unroll_factor: int = 4,
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="all_reduce_flaglast_2shot", develop=True)
def all_reduce_flaglast_2shot_gfx1250(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    threads_per_block: int = 256,
    unroll_factor: int = 4,
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="alloc_ll128_unroll4_scratch", develop=True)
def alloc_ll128_unroll4_scratch_gfx1250(_fa: int) -> int: ...


@compile_ops(GFX1250_MD_NAME, fc_name="init_ll128_unroll4_peers", develop=True)
def init_ll128_unroll4_peers_gfx1250(_fa: int, all_ptrs: list[int]) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="init_ll128_unroll4_peers_ipc", develop=True)
def init_ll128_unroll4_peers_ipc_gfx1250(
    _fa: int, ipc_handle_ptrs: list[int], offsets: list[int]
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="all_reduce_ll128_unroll4", develop=True)
def all_reduce_ll128_unroll4_gfx1250(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    threads_per_block: int = 256,
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="all_reduce_ll128v_16lane_pair_2shot", develop=True)
def all_reduce_ll128v_16lane_pair_2shot_gfx1250(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    threads_per_block: int = 1024,
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="all_reduce_ll128v_16lane_pair_2shot_unroll", develop=True)
def all_reduce_ll128v_16lane_pair_2shot_unroll_gfx1250(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    threads_per_block: int = 1024,
    unroll_factor: int = 2,
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="dispose", develop=True)
def dispose_gfx1250(_fa: int) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="meta_size", develop=True)
def meta_size_gfx1250() -> int: ...


@compile_ops(GFX1250_MD_NAME, fc_name="register_input_buffer", develop=True)
def register_input_buffer_gfx1250(
    _fa: int, self_ptr: int, all_ptrs: list[int]
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="register_output_buffer", develop=True)
def register_output_buffer_gfx1250(
    _fa: int, self_ptr: int, all_ptrs: list[int]
) -> None: ...


# ---- gfx1250 IPC transport (ROCm >= 7.15) ----
# Same signatures as the old-arch IPC ops (handles + offsets), so the Python
# IPC init/register path is shared; only the C++ symbol (gfx1250 kernel) differs.


@compile_ops(GFX1250_MD_NAME, fc_name="init_custom_ar_ipc", develop=True)
def init_custom_ar_gfx1250_ipc(
    meta_ptr: int,
    rank_data_ptr: int,
    rank_data_sz: int,
    ipc_handle_ptrs: list[int],
    offsets: list[int],
    rank: int,
    fully_connected: bool,
) -> int: ...


@compile_ops(GFX1250_MD_NAME, fc_name="register_input_buffer_ipc", develop=True)
def register_input_buffer_gfx1250_ipc(
    _fa: int, self_ptr: int, ipc_handle_ptrs: list[int], offsets: list[int]
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="register_output_buffer_ipc", develop=True)
def register_output_buffer_gfx1250_ipc(
    _fa: int, self_ptr: int, ipc_handle_ptrs: list[int], offsets: list[int]
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="get_graph_buffer_count", develop=True)
def get_graph_buffer_count_gfx1250(_fa: int) -> int: ...


@compile_ops(GFX1250_MD_NAME, fc_name="get_graph_buffer_ptrs", develop=True)
def get_graph_buffer_ptrs_gfx1250(_fa: int, ptrs_out: int) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="register_graph_buffers", develop=True)
def register_graph_buffers_gfx1250(_fa: int, ptrs_per_rank: list[int]) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="start_sync_latency", develop=True)
def start_sync_latency_gfx1250(_fa: int, blocks: int) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="end_sync_latency", develop=True)
def end_sync_latency_gfx1250(_fa: int, blocks: int) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="two_sync_latency", develop=True)
def two_sync_latency_gfx1250(_fa: int, blocks: int) -> None: ...


@compile_ops(FUSED_AR_MHC_MD_NAME)
def fused_allreduce_mhc_post_only(
    _fa: int,
    inp: torch.Tensor,
    next_residual: torch.Tensor,
    residual_in: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    use_new: bool = True,
    open_fp8_quant: bool = False,
    reg_ptr: int = 0,
    reg_bytes: int = 0,
) -> None: ...


@compile_ops(FUSED_AR_MHC_MD_NAME)
def fused_allreduce_mhc_post_one_stage(
    _fa: int,
    inp: torch.Tensor,
    next_residual: torch.Tensor,
    residual_in: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    use_new: bool = True,
    open_fp8_quant: bool = False,
    reg_ptr: int = 0,
    reg_bytes: int = 0,
) -> None: ...


@compile_ops(FUSED_AR_MHC_MD_NAME)
def fused_allreduce_mhc_post_split(
    _fa: int,
    inp: torch.Tensor,
    next_residual: torch.Tensor,
    residual_in: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    use_new: bool = True,
    open_fp8_quant: bool = False,
    reg_ptr: int = 0,
    reg_bytes: int = 0,
) -> None: ...


def _launch_fused_allreduce_mhc_post(
    _fa: int,
    inp: torch.Tensor,
    residual_in: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    *,
    next_residual: torch.Tensor | None = None,
    split_path: bool = False,
    use_new: bool = True,
    open_fp8_quant: bool = False,
    reg_ptr: int = 0,
    reg_bytes: int = 0,
) -> torch.Tensor:
    if post_layer_mix.ndim == 3:
        post_layer_mix = post_layer_mix.squeeze(-1)
    if next_residual is None:
        next_residual = torch.empty_like(residual_in)
    launch_fn = (
        fused_allreduce_mhc_post_split if split_path else fused_allreduce_mhc_post_only
    )
    launch_fn(
        _fa,
        inp,
        next_residual,
        residual_in,
        post_layer_mix,
        comb_res_mix,
        use_new,
        open_fp8_quant,
        reg_ptr,
        reg_bytes,
    )
    return next_residual


def launch_fused_allreduce_mhc_post_only(
    _fa: int,
    inp: torch.Tensor,
    residual_in: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    *,
    use_new: bool = True,
    open_fp8_quant: bool = False,
    reg_ptr: int = 0,
    reg_bytes: int = 0,
) -> torch.Tensor:
    """Launch fused custom AllReduce + MHC post (no pre / RMSNorm)."""
    return _launch_fused_allreduce_mhc_post(
        _fa,
        inp,
        residual_in,
        post_layer_mix,
        comb_res_mix,
        split_path=False,
        use_new=use_new,
        open_fp8_quant=open_fp8_quant,
        reg_ptr=reg_ptr,
        reg_bytes=reg_bytes,
    )


def launch_fused_allreduce_mhc_post_split(
    _fa: int,
    inp: torch.Tensor,
    residual_in: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    *,
    next_residual: torch.Tensor | None = None,
    use_new: bool = True,
    open_fp8_quant: bool = False,
    reg_ptr: int = 0,
    reg_bytes: int = 0,
) -> torch.Tensor:
    """Launch 2-stage split AR + MHC post (large-M optimized path)."""
    return _launch_fused_allreduce_mhc_post(
        _fa,
        inp,
        residual_in,
        post_layer_mix,
        comb_res_mix,
        next_residual=next_residual,
        split_path=True,
        use_new=use_new,
        open_fp8_quant=open_fp8_quant,
        reg_ptr=reg_ptr,
        reg_bytes=reg_bytes,
    )
