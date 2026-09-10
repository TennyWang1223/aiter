# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Fine-grained boundary benchmark for gfx1250 custom allreduce dispatch.
# Tests three kernel families at narrow row-count intervals (32..128 rows,
# ncol=8192, bf16) under CUDA-graph mode to find precise crossover points.
#
# Kernels under test:
#   - ll128_unroll2 (block 256/512/1024)  →  all_reduce_ll128_unroll2_gfx1250
#   - ll                                   →  all_reduce_ll_gfx1250
#   - cas_2shot                            →  all_reduce_cas_2shot_gfx1250
#
# Usage:
#   python bench_gfx1250_dispatch_boundary.py                    # default: all kernels
#   python bench_gfx1250_dispatch_boundary.py -o boundary.csv    # save csv
#   python bench_gfx1250_dispatch_boundary.py -t 2               # tp=2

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
_N_COL = 8192

SHAPES = [
    (32, 8192),
    (40, 8192),
    (48, 8192),
    (56, 8192),
    (64, 8192),
    (72, 8192),
    (80, 8192),
    (88, 8192),
    (96, 8192),
    (104, 8192),
    (112, 8192),
    (120, 8192),
    (128, 8192),
]

# (variant_key, op_name, is_pull_model, block_size_or_None, ipc_init)
KERNEL_CONFIGS = [
    ("ll128_unroll2_b256",  "all_reduce_ll128_unroll2_gfx1250", False, 256,  "ll128_unroll2"),
    ("ll128_unroll2_b512",  "all_reduce_ll128_unroll2_gfx1250", False, 512,  "ll128_unroll2"),
    ("ll128_unroll2_b1024", "all_reduce_ll128_unroll2_gfx1250", False, 1024, "ll128_unroll2"),
    ("ll",                  "all_reduce_ll_gfx1250",            False, 256,  "ll_poc"),
    ("cas_2shot",           "all_reduce_cas_2shot_gfx1250",     True,  None, "cas"),
]


def _worker(
    tp_size: int,
    rank: int,
    tensor_on_cpu: torch.Tensor,
    distributed_init_method: str,
    op_name: str,
    is_pull: bool,
    block_size: int | None,
    ipc_init: str = "",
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
    if ipc_init:
        os.environ["AITER_GFX1250_IPC_INIT"] = ipc_init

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

    op_fn = getattr(ops, op_name)

    if is_pull:
        reg_ptr = ca._pool["input"].data_ptr
        reg_bytes = ca._pool["input"].max_size

        def do_all_reduce(inp):
            out = torch.empty_like(inp)
            op_fn(ca_ptr, inp, out, reg_ptr, reg_bytes)
            return out
    else:
        def do_all_reduce(inp):
            out = torch.empty_like(inp)
            op_fn(ca_ptr, inp, out, block_size)
            return out

    dist.all_reduce(torch.zeros(1, device=device), group=group)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with graph_capture() as gc:
        with torch.cuda.graph(graph, stream=gc.stream):
            out = do_all_reduce(x)
    out.fill_(0)

    @perftest()
    def run_ca():
        graph.replay()

    _, us = run_ca()

    if dist.is_initialized():
        destroy_model_parallel()
        destroy_distributed_environment()
        torch.cuda.empty_cache()

    return (out, us)


@benchmark()
def bench_one(
    tp_size: int,
    shape: tuple,
    dtype: torch.dtype,
    op_name: str,
    is_pull: bool,
    block_size: int | None,
    distributed_init_method: str,
    ipc_init: str = "",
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
                      op_name, is_pull, block_size, ipc_init),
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

    elem_num = shape[0] * shape[1]
    elem_size = torch.tensor([], dtype=dtype).element_size()
    s_bytes = elem_num * elem_size

    t_s = max_us * 1e-6
    algbw = s_bytes / t_s / 1e9 if t_s > 0 else 0.0
    if is_pull:
        busbw = 2.0 * (tp_size - 1) / tp_size * s_bytes / t_s / 1e9 if t_s > 0 else 0.0
    else:
        busbw = (tp_size - 1) * s_bytes / t_s / 1e9 if t_s > 0 else 0.0

    return {
        "elem_num": elem_num,
        "S_bytes": s_bytes,
        "min_us": min_us,
        "max_us": max_us,
        "algbw_GBps": algbw,
        "busbw_GBps": busbw,
        "err": max_err,
    }


parser = argparse.ArgumentParser(
    description="Fine-grained dispatch boundary benchmark for gfx1250 custom allreduce"
)
parser.add_argument(
    "-t", "--tp-size", type=int, default=4, choices=[2, 4],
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

    dtype = dtypes.d_dtypes["bf16"]

    rows = []
    for variant_key, op_name, is_pull, block_size, ipc_init in KERNEL_CONFIGS:
        for shape in SHAPES:
            init_method = get_distributed_init_method(get_ip(), get_open_port())
            ret = bench_one(
                args.tp_size,
                shape,
                dtype,
                op_name,
                is_pull,
                block_size,
                init_method,
                ipc_init,
            )
            ret["kernel"] = variant_key
            ret["shape"] = f"{shape[0]}x{shape[1]}"
            rows.append(ret)

    df = pd.DataFrame(rows)

    show_cols = [
        "kernel",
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
        "gfx1250 dispatch boundary bench (tp=%d, bf16, graph mode):\n%s",
        args.tp_size,
        df[show_cols].to_markdown(index=False, floatfmt=".2f"),
    )

    pivot = df.pivot_table(
        index="shape", columns="kernel", values="max_us", aggfunc="first"
    )
    kernel_order = [k for k, _, _, _ in KERNEL_CONFIGS]
    pivot = pivot[[c for c in kernel_order if c in pivot.columns]]
    pivot["best_kernel"] = pivot.idxmin(axis=1)
    logger.info(
        "\nLatency pivot (max_us) with best kernel per shape:\n%s",
        pivot.to_markdown(floatfmt=".2f"),
    )

    if args.out_csv:
        df[show_cols].to_csv(args.out_csv, index=False)
        logger.info("wrote results to %s", args.out_csv)
