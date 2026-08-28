# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Perf benchmark for gfx1250 (MI450) LL 1-shot allreduce optimisation variants.
# Compares the baseline LL kernel against two optimised variants:
#   - ll_regcache: register-cached (eliminates one HBM read per packet)
#   - ll_dwordx4:  16B local read + two LL msgs per iteration
#
# Input sizes: 1024 ~ 128*8192 elements (LL small-message sweet-spot).
#
# Usage:
#   python bench_gfx1250_ll_opts_allreduce.py                          # all 3 variants
#   python bench_gfx1250_ll_opts_allreduce.py --variant ll,ll_regcache # subset
#   python bench_gfx1250_ll_opts_allreduce.py -m graph -o results.csv
#   python bench_gfx1250_ll_opts_allreduce.py --block-size 256,512

import argparse
import os
import sys

os.environ.setdefault("ENABLE_CK", "0")

from multiprocessing import (
    Pool,
    TimeoutError as MpTimeoutError,
    freeze_support,
    set_start_method,
)

import torch
import torch.distributed as dist
import pandas as pd

from aiter import dtypes, logger
from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port
from aiter.test_common import benchmark, checkAllclose, perftest

set_start_method("spawn", force=True)

_INIT_TIMEOUT_SEC = 180

_VARIANT_OPS = {
    "ll":          "all_reduce_ll_gfx1250",
    "ll_regcache": "all_reduce_ll_regcache_gfx1250",
    "ll_dwordx4":  "all_reduce_ll_dwordx4_gfx1250",
}

_K = 1024
ELEM_NUMS = [
    1 * _K,
    2 * _K,
    4 * _K,
    8 * _K,
    16 * _K,
    32 * _K,
    64 * _K,
    128 * _K,
    256 * _K,
    512 * _K,
    128 * 8192,
]
_N_COL = 8192


def elem_num_to_shape(elem_num: int) -> tuple:
    if elem_num < 8 * _K:
        return (1, elem_num)
    assert elem_num % _N_COL == 0, f"elem_num {elem_num} not divisible by {_N_COL}"
    return (elem_num // _N_COL, _N_COL)


def _worker(
    tp_size: int,
    rank: int,
    tensor_on_cpu: torch.Tensor,
    distributed_init_method: str,
    variant: str,
    block_size: int,
    with_graph: bool,
):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)

    import aiter as ops
    from aiter.dist.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        ensure_model_parallel_initialized,
        get_tp_group,
        graph_capture,
        init_distributed_environment,
        set_custom_all_reduce,
    )

    set_custom_all_reduce(True)
    os.environ["AITER_GFX1250_IPC_INIT"] = "ll_poc"

    try:
        init_distributed_environment(
            world_size=tp_size,
            rank=rank,
            distributed_init_method=distributed_init_method,
        )
        ensure_model_parallel_initialized(tp_size, 1)
    except RuntimeError as e:
        err_msg = str(e)
        if "hipExtMallocWithFlags" in err_msg or "hipIpc" in err_msg:
            logger.error("RANK %d: IPC init failed. Error: %s", rank, err_msg)
        raise

    x = tensor_on_cpu.to(device)

    tp_group = get_tp_group()
    group = tp_group.device_group

    ca = tp_group.device_communicator.ca_comm
    assert ca is not None and not ca.disabled
    ca_ptr = ca._ptr

    op_fn = getattr(ops, _VARIANT_OPS[variant])

    def do_all_reduce(inp):
        out = torch.empty_like(inp)
        op_fn(ca_ptr, inp, out, block_size)
        return out

    dist.all_reduce(torch.zeros(1, device=device), group=group)
    torch.cuda.synchronize()

    if with_graph:
        graph = torch.cuda.CUDAGraph()
        with graph_capture() as gc:
            with torch.cuda.graph(graph, stream=gc.stream):
                out = do_all_reduce(x)
        out.fill_(0)

        @perftest()
        def run_ca():
            graph.replay()

        _, us = run_ca()
        out = (out, us)
    else:

        @perftest()
        def run_ca(inp):
            return do_all_reduce(inp)

        out = run_ca(x)

    if dist.is_initialized():
        destroy_model_parallel()
        destroy_distributed_environment()
        torch.cuda.empty_cache()

    return out


@benchmark()
def bench_one(
    tp_size: int,
    shape: tuple,
    dtype: torch.dtype,
    variant: str,
    block_size: int,
    with_graph: bool,
    distributed_init_method: str,
):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "49376"
    pool = Pool(processes=tp_size)
    ref = torch.zeros(shape, dtype=dtype)
    rets = []
    for i in range(tp_size):
        x = torch.randn(shape, dtype=dtype)
        ref += x
        rets.append(
            pool.apply_async(
                _worker,
                args=(tp_size, i, x, distributed_init_method,
                      variant, block_size, with_graph),
            )
        )
    pool.close()

    results = []
    try:
        for r in rets:
            results.append(r.get(timeout=_INIT_TIMEOUT_SEC))
    except Exception as e:
        pool.terminate()
        pool.join()
        if isinstance(e, (MpTimeoutError, TimeoutError)):
            raise RuntimeError(
                f"Worker timed out after {_INIT_TIMEOUT_SEC}s — likely hung in "
                f"IPC/VMM handle exchange or kernel flag spin."
            ) from e
        raise
    pool.join()

    all_us = [us for _, us in results]
    max_err = 0.0
    for out, _ in results:
        err = checkAllclose(ref, out.to(ref), msg="")
        max_err = max(max_err, err)

    min_us = min(all_us)
    max_us = max(all_us)

    elem_num = 1
    for s in shape:
        elem_num *= s
    elem_size = torch.tensor([], dtype=dtype).element_size()
    s_bytes = elem_num * elem_size

    t_s = max_us * 1e-6
    algbw = s_bytes / t_s / 1e9 if t_s > 0 else 0.0
    busbw = (tp_size - 1) * s_bytes / t_s / 1e9 if t_s > 0 else 0.0

    return {
        "variant": variant,
        "block_size": block_size,
        "elem_num": elem_num,
        "S_bytes": s_bytes,
        "min_us": min_us,
        "max_us": max_us,
        "algbw_GBps": algbw,
        "busbw_GBps": busbw,
        "err": max_err,
    }


parser = argparse.ArgumentParser(
    description="LL optimisation variants benchmark for gfx1250 allreduce"
)
parser.add_argument(
    "-t", "--tp-size", type=int, default=4, choices=[2, 4],
)
parser.add_argument(
    "-m", "--mode", type=str, default="both",
    choices=["eager", "graph", "both"],
)
parser.add_argument(
    "--variant", type=str, default=None,
    help="comma-separated list of variants (default: all). "
         f"Available: {','.join(_VARIANT_OPS.keys())}",
)
parser.add_argument(
    "--block-size", type=str, default="256",
    help="comma-separated list of threads-per-block (default: 256)",
)
parser.add_argument(
    "--dtype", type=str, default="bf16", choices=["bf16", "fp16"],
)
parser.add_argument(
    "-o", "--out-csv", type=str, default=None,
)


if __name__ == "__main__":
    freeze_support()
    args = parser.parse_args()

    num_gpus = torch.cuda.device_count()
    if num_gpus < args.tp_size:
        logger.error("Need %d GPUs, have %d", args.tp_size, num_gpus)
        sys.exit(1)

    if args.mode == "both":
        graph_flags = [False, True]
    elif args.mode == "eager":
        graph_flags = [False]
    else:
        graph_flags = [True]

    dtype = dtypes.d_dtypes[args.dtype]

    variants = (
        args.variant.split(",") if args.variant
        else list(_VARIANT_OPS.keys())
    )
    for v in variants:
        if v not in _VARIANT_OPS:
            logger.error("Unknown variant %r. Available: %s", v, list(_VARIANT_OPS.keys()))
            sys.exit(1)

    block_sizes = [int(b) for b in args.block_size.split(",")]
    for bs in block_sizes:
        if bs not in (256, 512, 1024):
            logger.error("Invalid block size %d. Must be 256, 512, or 1024.", bs)
            sys.exit(1)

    rows = []
    for with_graph in graph_flags:
        for variant in variants:
            for block_size in block_sizes:
                for elem_num in ELEM_NUMS:
                    shape = elem_num_to_shape(elem_num)
                    init_method = get_distributed_init_method(get_ip(), get_open_port())
                    ret = bench_one(
                        args.tp_size,
                        shape,
                        dtype,
                        variant,
                        block_size,
                        with_graph,
                        init_method,
                    )
                    ret["mode"] = "graph" if with_graph else "eager"
                    ret["shape"] = str(shape)
                    rows.append(ret)

    df = pd.DataFrame(rows)
    show_cols = [
        "mode",
        "variant",
        "block_size",
        "shape",
        "elem_num",
        "S_bytes",
        "min_us",
        "max_us",
        "algbw_GBps",
        "busbw_GBps",
        "err",
    ]
    show_cols = [c for c in show_cols if c in df.columns]
    logger.info(
        "gfx1250 LL opts bench (tp=%d, %s):\n%s",
        args.tp_size,
        args.dtype,
        df[show_cols].to_markdown(index=False, floatfmt=".2f"),
    )

    if args.out_csv:
        df[show_cols].to_csv(args.out_csv, index=False)
        logger.info("wrote results to %s", args.out_csv)
