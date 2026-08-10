# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Perf benchmark for gfx9 CAS-sync custom all-reduce. Compares the existing
# start_sync/end_sync barriers (baseline) against the CAS barrier variant
# (cas_sync). Both go through the same dispatch logic (one-shot vs two-shot,
# naive / write_mode selection) — only the barrier implementation differs.
#
# Usage:
#   python bench_gfx9_cas_allreduce.py -t 8
#   python bench_gfx9_cas_allreduce.py --variant cas -t 4
#   python bench_gfx9_cas_allreduce.py --variant baseline,cas -m eager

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

# variant -> communicator method name
_VARIANT_METHODS = {
    "baseline": "all_reduce",
    "cas": "all_reduce_cas",
    "ll": "all_reduce_ll",
    "ll128_16lane": "all_reduce_ll128_16lane",
    "ll128_split": "all_reduce_ll128_16lane_split",
}

# Variants that take no registered_input kwarg (call method(inp, out=out)).
_NO_REG_VARIANTS = {"ll", "ll128_16lane", "ll128_split"}

# Variants whose threads_per_block is swept (one row per block size).
_BS_SWEEP_VARIANTS = {"ll128_16lane", "ll128_split"}
_BS_SWEEP = [256, 512, 1024]

_K = 1024
_M = 1024 * 1024
# input elem count from 1024 up to 4096*8192 (== 32 MiB elems), doubling each step.
ELEM_NUMS = [
    1 * _K, 2 * _K, 4 * _K, 8 * _K,
    16 * _K, 32 * _K, 64 * _K, 128 * _K,
    256 * _K, 512 * _K,
    1 * _M, 2 * _M, 4 * _M, 8 * _M,
    16 * _M, 32 * _M,  # 32 * _M == 4096 * 8192
]
_N_COL = 8192


def elem_num_to_shape(elem_num: int) -> tuple:
    if elem_num < 8 * _K:
        return (1, elem_num)
    assert elem_num % _N_COL == 0
    return (elem_num // _N_COL, _N_COL)


def _worker(
    tp_size, rank, tensor_on_cpu, distributed_init_method, variant, with_graph,
    block_size=None,
):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)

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
    init_distributed_environment(
        world_size=tp_size,
        rank=rank,
        distributed_init_method=distributed_init_method,
    )
    ensure_model_parallel_initialized(tp_size, 1)

    x = tensor_on_cpu.to(device)
    tp_group = get_tp_group()
    group = tp_group.device_group
    ca = tp_group.device_communicator.ca_comm
    assert ca is not None and not ca.disabled
    method = getattr(ca, _VARIANT_METHODS[variant])
    no_reg = variant in _NO_REG_VARIANTS

    def do_all_reduce(inp):
        if no_reg:
            # LL / LL128: kernel reads inp locally, publishes into peers'
            # scratch. Optional per-variant threads_per_block override.
            if block_size is not None:
                return method(inp, threads_per_block=block_size)
            return method(inp)
        # registered_input=False -> communicator copies inp into the
        # pre-registered IPC input buffer, matching the baseline path.
        return method(inp, registered_input=False)

    dist.all_reduce(torch.zeros(1, device=device), group=group)
    torch.cuda.synchronize()

    if with_graph:
        graph = torch.cuda.CUDAGraph()
        with graph_capture() as gc:
            with torch.cuda.graph(graph, stream=gc.stream):
                result = do_all_reduce(x)
        result.fill_(0)

        @perftest()
        def run_ca():
            graph.replay()

        _, us = run_ca()
        result = (result, us)
    else:
        @perftest()
        def run_ca(inp):
            return do_all_reduce(inp)

        result = run_ca(x)

    if dist.is_initialized():
        destroy_model_parallel()
        destroy_distributed_environment()
        torch.cuda.empty_cache()
    return result


@benchmark()
def bench_one(
    tp_size, shape, dtype, variant, with_graph, distributed_init_method,
    block_size=None,
):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "49377"
    pool = Pool(processes=tp_size)
    ref = torch.zeros(shape, dtype=dtype)
    rets = []
    for i in range(tp_size):
        x = torch.randn(shape, dtype=dtype)
        ref += x
        rets.append(
            pool.apply_async(
                _worker,
                args=(
                    tp_size, i, x, distributed_init_method, variant, with_graph,
                    block_size,
                ),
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
            raise RuntimeError(f"Worker timed out after {_INIT_TIMEOUT_SEC}s") from e
        raise
    pool.join()

    all_us = [us for _, us in results]
    max_err = 0.0
    for out, _ in results:
        err = checkAllclose(ref, out.to(ref), msg="")
        max_err = max(max_err, err)

    min_us, max_us = min(all_us), max(all_us)
    elem_num = 1
    for s in shape:
        elem_num *= s
    s_bytes = elem_num * torch.tensor([], dtype=dtype).element_size()
    t_s = max_us * 1e-6
    algbw = s_bytes / t_s / 1e9 if t_s > 0 else 0.0
    busbw = 2.0 * (tp_size - 1) / tp_size * s_bytes / t_s / 1e9 if t_s > 0 else 0.0

    return {
        "variant": variant,
        "block_size": block_size if block_size is not None else "",
        "elem_num": elem_num,
        "S_bytes": s_bytes,
        "min_us": min_us,
        "max_us": max_us,
        "algbw_GBps": algbw,
        "busbw_GBps": busbw,
        "err": max_err,
    }


parser = argparse.ArgumentParser(
    description="Perf benchmark for gfx9 CAS-sync custom all-reduce"
)
parser.add_argument("-t", "--tp-size", type=int, default=8, choices=[2, 4, 8])
parser.add_argument(
    "-m", "--mode", type=str, default="both", choices=["eager", "graph", "both"]
)
parser.add_argument(
    "--variant",
    type=str,
    default=None,
    help=f"comma-separated variants (default: all). "
    f"Available: {','.join(_VARIANT_METHODS.keys())}",
)
parser.add_argument("-o", "--out-csv", type=str, default=None)

if __name__ == "__main__":
    freeze_support()
    args = parser.parse_args()

    num_gpus = torch.cuda.device_count()
    if num_gpus < args.tp_size:
        logger.error("Need %d GPUs, have %d", args.tp_size, num_gpus)
        sys.exit(1)

    graph_flags = {"both": [False, True], "eager": [False], "graph": [True]}[args.mode]
    dtype = dtypes.d_dtypes["bf16"]
    variants = args.variant.split(",") if args.variant else list(_VARIANT_METHODS.keys())
    for v in variants:
        if v not in _VARIANT_METHODS:
            logger.error("Unknown variant %r", v)
            sys.exit(1)

    rows = []
    for with_graph in graph_flags:
        for variant in variants:
            block_sizes = _BS_SWEEP if variant in _BS_SWEEP_VARIANTS else [None]
            for block_size in block_sizes:
                for elem_num in ELEM_NUMS:
                    shape = elem_num_to_shape(elem_num)
                    ret = bench_one(
                        args.tp_size,
                        shape,
                        dtype,
                        variant,
                        with_graph,
                        get_distributed_init_method(get_ip(), get_open_port()),
                        block_size=block_size,
                    )
                    ret["mode"] = "graph" if with_graph else "eager"
                    ret["shape"] = str(shape)
                    rows.append(ret)

    df = pd.DataFrame(rows)
    show_cols = [
        "mode", "variant", "block_size", "shape", "elem_num", "S_bytes",
        "min_us", "max_us", "algbw_GBps", "busbw_GBps", "err",
    ]
    show_cols = [c for c in show_cols if c in df.columns]
    logger.info(
        "gfx9 CAS-sync allreduce bench (tp=%d, bf16):\n%s",
        args.tp_size,
        df[show_cols].to_markdown(index=False, floatfmt=".2f"),
    )
    if args.out_csv:
        df[show_cols].to_csv(args.out_csv, index=False)
        logger.info("wrote results to %s", args.out_csv)
