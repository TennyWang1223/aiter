# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Perf benchmark for the gfx9 (m, 7168) LL smem-repacked all-reduce variant
# (ar_ll_gfx9_variation -> all_reduce_ll_m7168). bf16 only, fixed 512
# threads/block. Reuses the LL POC scratch/peers (auto-initialised for gfx9).
#
# Usage:
#   python bench_gfx9_ll_m7168_allreduce.py                 # tp=8, graph
#   python bench_gfx9_ll_m7168_allreduce.py -t 4 -m both
#   python bench_gfx9_ll_m7168_allreduce.py -o results.csv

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

# (m, 7168) cases: elem count = 7168 * m.
_N_COL = 7168
_SIZES_M = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]


def _worker(
    tp_size: int,
    rank: int,
    tensor_on_cpu: torch.Tensor,
    distributed_init_method: str,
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
    ca_ptr = ca._ptr

    def do_all_reduce(inp):
        out = torch.empty_like(inp)
        ops.all_reduce_ll_m7168(ca_ptr, inp, out, 512)
        return out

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
    tp_size: int,
    shape: tuple,
    dtype: torch.dtype,
    with_graph: bool,
    distributed_init_method: str,
):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "49378"
    pool = Pool(processes=tp_size)
    ref = torch.zeros(shape, dtype=dtype)
    rets = []
    for i in range(tp_size):
        x = torch.randn(shape, dtype=dtype)
        ref += x
        rets.append(
            pool.apply_async(
                _worker,
                args=(tp_size, i, x, distributed_init_method, with_graph),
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
                f"IPC handle exchange or kernel flag spin."
            ) from e
        raise
    pool.join()

    all_us = [us for _, us in results]
    max_err = 0.0
    for out, _ in results:
        err = checkAllclose(ref, out.to(ref), msg="")
        max_err = max(max_err, err)

    min_us, max_us = min(all_us), max(all_us)
    elem_num = shape[0] * shape[1]
    s_bytes = elem_num * torch.tensor([], dtype=dtype).element_size()
    t_s = max_us * 1e-6
    algbw = s_bytes / t_s / 1e9 if t_s > 0 else 0.0
    # 2-shot bus bandwidth: 2*(N-1)/N * S / t (actual interconnect traffic).
    busbw = 2.0 * (tp_size - 1) / tp_size * s_bytes / t_s / 1e9 if t_s > 0 else 0.0

    return {
        "m": shape[0],
        "elem_num": elem_num,
        "S_bytes": s_bytes,
        "min_us": min_us,
        "max_us": max_us,
        "algbw_GBps": algbw,
        "busbw_GBps": busbw,
        "err": max_err,
    }


parser = argparse.ArgumentParser(
    description="Perf benchmark for gfx9 (m,7168) LL all_reduce_ll_m7168 variant"
)
parser.add_argument("-t", "--tp-size", type=int, default=8, choices=[2, 4, 8])
parser.add_argument(
    "-m", "--mode", type=str, default="graph", choices=["eager", "graph", "both"]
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

    rows = []
    for with_graph in graph_flags:
        for m in _SIZES_M:
            shape = (m, _N_COL)
            ret = bench_one(
                args.tp_size,
                shape,
                dtype,
                with_graph,
                get_distributed_init_method(get_ip(), get_open_port()),
            )
            ret["mode"] = "graph" if with_graph else "eager"
            ret["shape"] = str(shape)
            rows.append(ret)

    df = pd.DataFrame(rows)
    show_cols = [
        "mode", "shape", "m", "elem_num", "S_bytes",
        "min_us", "max_us", "algbw_GBps", "busbw_GBps", "err",
    ]
    show_cols = [c for c in show_cols if c in df.columns]
    logger.info(
        "gfx9 (m,7168) LL all_reduce_ll_m7168 bench (tp=%d, bf16):\n%s",
        args.tp_size,
        df[show_cols].to_markdown(index=False, floatfmt=".2f"),
    )
    if args.out_csv:
        df[show_cols].to_csv(args.out_csv, index=False)
        logger.info("wrote results to %s", args.out_csv)
