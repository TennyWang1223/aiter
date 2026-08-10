# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Workload for thread-trace capture of the gfx9 LL / LL128 POC all-reduce
# kernels (ar_ll_gfx9 / ar_ll128v_16lane_pair_gfx9 in custom_all_reduce.cuh).
# Spawns a tp_size distributed group and launches the chosen kernel variant
# 10 times in eager or CUDA-graph mode. Wrap externally with the tracer of your
# choice (e.g. rocprofv3 --att).
#
# Usage:
#   python att_gfx9_ll_runner.py --variant ll128 -s 128,8192 --mode eager
#   python att_gfx9_ll_runner.py --variant ll -t 8 -s 512,8192 --mode graph

import argparse
import os
import sys

os.environ.setdefault("ENABLE_CK", "0")

from multiprocessing import Pool, freeze_support, set_start_method
from multiprocessing import TimeoutError as MpTimeoutError

import torch

from aiter import dtypes, logger
from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port

set_start_method("spawn", force=True)

_INIT_TIMEOUT_SEC = 180
_ITERS = 10

# variant -> (communicator method name, default threads_per_block)
#   ll     -> ar_ll_gfx9
#   ll128  -> ar_ll128v_16lane_pair_gfx9
_VARIANTS = {
    "ll": ("all_reduce_ll", 256),
    "ll128": ("all_reduce_ll128_16lane", 1024),
    "ll128_split": ("all_reduce_ll128_16lane_split", 512),
}


def _worker(tp_size, rank, tensor_on_cpu, init_method, variant, block_size, with_graph):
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
        world_size=tp_size, rank=rank, distributed_init_method=init_method
    )
    ensure_model_parallel_initialized(tp_size, 1)

    x = tensor_on_cpu.to(device)
    out = torch.empty_like(x)
    ca = get_tp_group().device_communicator.ca_comm
    assert ca is not None and not ca.disabled
    method_name = _VARIANTS[variant][0]
    method = getattr(ca, method_name)

    def one_launch():
        method(x, out=out, threads_per_block=block_size)

    one_launch()  # warmup
    torch.cuda.synchronize()

    if with_graph:
        graph = torch.cuda.CUDAGraph()
        with graph_capture() as gc:
            with torch.cuda.graph(graph, stream=gc.stream):
                one_launch()
        torch.cuda.synchronize()
        for _ in range(_ITERS):
            graph.replay()
    else:
        for _ in range(_ITERS):
            one_launch()
    torch.cuda.synchronize()

    destroy_model_parallel()
    destroy_distributed_environment()
    torch.cuda.empty_cache()
    return rank


def main():
    parser = argparse.ArgumentParser(
        description="gfx9 LL / LL128 POC all-reduce trace workload (10 iters)"
    )
    parser.add_argument("-t", "--tp-size", type=int, default=8, choices=[2, 4, 8])
    parser.add_argument(
        "-d", "--dtype", type=str, default="bf16", choices=["fp16", "bf16"]
    )
    parser.add_argument(
        "-s", "--shape", type=dtypes.str2tuple, default=(128, 8192),
        help="input shape, e.g. 128,8192",
    )
    parser.add_argument(
        "--variant", type=str, default="ll128", choices=list(_VARIANTS.keys())
    )
    parser.add_argument(
        "-b", "--block-size", type=int, default=None,
        help="threads_per_block override (default: 256 for ll, 1024 for ll128)",
    )
    parser.add_argument(
        "-m", "--mode", type=str, default="eager", choices=["eager", "graph"]
    )
    args = parser.parse_args()

    num_gpus = torch.cuda.device_count()
    if args.tp_size > num_gpus:
        logger.error("Need %d GPUs but only %d available", args.tp_size, num_gpus)
        sys.exit(1)

    dtype = dtypes.d_dtypes[args.dtype]
    block_size = args.block_size or _VARIANTS[args.variant][1]
    with_graph = args.mode == "graph"
    init_method = get_distributed_init_method(get_ip(), get_open_port())

    pool = Pool(processes=args.tp_size)
    rets = []
    for i in range(args.tp_size):
        x = torch.randn(args.shape, dtype=dtype)
        rets.append(
            pool.apply_async(
                _worker,
                args=(
                    args.tp_size, i, x, init_method, args.variant, block_size,
                    with_graph,
                ),
            )
        )
    pool.close()
    try:
        for r in rets:
            r.get(timeout=_INIT_TIMEOUT_SEC)
    except Exception as e:
        pool.terminate()
        pool.join()
        if isinstance(e, (MpTimeoutError, TimeoutError)):
            raise RuntimeError(f"Worker timed out after {_INIT_TIMEOUT_SEC}s") from e
        raise
    pool.join()

    logger.info(
        "done: variant=%s tp=%d shape=%s dtype=%s block=%d mode=%s iters=%d",
        args.variant, args.tp_size, tuple(args.shape), args.dtype, block_size,
        args.mode, _ITERS,
    )


if __name__ == "__main__":
    freeze_support()
    main()
