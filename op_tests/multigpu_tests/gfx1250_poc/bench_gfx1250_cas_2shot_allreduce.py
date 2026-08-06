# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Perf benchmark for gfx1250 CAS-based 2-shot allreduce (RCCL-style
# putFlag/waitFlag with unrolled RS+AG, pull model).
# Compares against 1-shot naive and LL128 16lane-pair 2-shot.
#
# Usage:
#   python bench_gfx1250_cas_2shot_allreduce.py -t 4
#   python bench_gfx1250_cas_2shot_allreduce.py --variant cas_2shot -t 4
#   python bench_gfx1250_cas_2shot_allreduce.py --variant cas_2shot,16lane_pair_2shot -m eager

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
    "cas_2shot":         "all_reduce_cas_2shot_gfx1250",
    "16lane_pair":       "all_reduce_ll128v_16lane_pair_gfx1250",
    "16lane_pair_2shot": "all_reduce_ll128v_16lane_pair_2shot_gfx1250",
}

# Variants that need registered input/output buffers (pull model)
_PULL_VARIANTS = {"cas_2shot"}

_K = 1024
_M = 1024 * 1024
ELEM_NUMS = [
    1 * _K,  2 * _K,  4 * _K,  8 * _K,
    16 * _K, 32 * _K, 64 * _K, 128 * _K,
    256 * _K, 512 * _K,
    1 * _M,  2 * _M,  4 * _M,  8 * _M,
    16 * _M, 32 * _M, 64 * _M, 128 * _M, 256 * _M,
]
_N_COL = 8192


def elem_num_to_shape(elem_num: int) -> tuple:
    if elem_num < 8 * _K:
        return (1, elem_num)
    assert elem_num % _N_COL == 0
    return (elem_num // _N_COL, _N_COL)


def _worker(
    tp_size, rank, tensor_on_cpu, distributed_init_method, variant, with_graph,
):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)

    import aiter as ops
    from aiter.dist.parallel_state import (
        destroy_distributed_environment, destroy_model_parallel,
        ensure_model_parallel_initialized, get_tp_group, graph_capture,
        init_distributed_environment, set_custom_all_reduce,
    )

    set_custom_all_reduce(True)
    try:
        init_distributed_environment(
            world_size=tp_size, rank=rank,
            distributed_init_method=distributed_init_method,
        )
        ensure_model_parallel_initialized(tp_size, 1)
    except RuntimeError as e:
        if "hipExtMallocWithFlags" in str(e) or "hipIpc" in str(e):
            logger.error("RANK %d: IPC init failed. Error: %s", rank, str(e))
        raise

    x = tensor_on_cpu.to(device)
    tp_group = get_tp_group()
    group = tp_group.device_group
    ca = tp_group.device_communicator.ca_comm
    assert ca is not None and not ca.disabled
    ca_ptr = ca._ptr
    op_fn = getattr(ops, _VARIANT_OPS[variant])

    is_pull = variant in _PULL_VARIANTS

    if is_pull:
        reg_ptr = ca._pool["input"].data_ptr
        reg_bytes = ca._pool["input"].max_size

        def do_all_reduce(inp):
            out = torch.empty_like(inp)
            op_fn(ca_ptr, inp, out, reg_ptr, reg_bytes)
            return out
    else:
        def do_all_reduce(inp):
            o = torch.empty_like(inp)
            op_fn(ca_ptr, inp, o)
            return o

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
def bench_one(tp_size, shape, dtype, variant, with_graph, distributed_init_method):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "49376"
    pool = Pool(processes=tp_size)
    ref = torch.zeros(shape, dtype=dtype)
    rets = []
    for i in range(tp_size):
        x = torch.randn(shape, dtype=dtype)
        ref += x
        rets.append(pool.apply_async(
            _worker, args=(tp_size, i, x, distributed_init_method, variant, with_graph)))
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
    if "2shot" in variant:
        busbw = 2.0 * (tp_size - 1) / tp_size * s_bytes / t_s / 1e9 if t_s > 0 else 0.0
    else:
        busbw = (tp_size - 1) * s_bytes / t_s / 1e9 if t_s > 0 else 0.0

    return {
        "variant": variant, "elem_num": elem_num, "S_bytes": s_bytes,
        "min_us": min_us, "max_us": max_us,
        "algbw_GBps": algbw, "busbw_GBps": busbw, "err": max_err,
    }


parser = argparse.ArgumentParser(
    description="Perf benchmark for gfx1250 CAS 2-shot allreduce"
)
parser.add_argument("-t", "--tp-size", type=int, default=4, choices=[2, 4])
parser.add_argument("-m", "--mode", type=str, default="both",
                    choices=["eager", "graph", "both"])
parser.add_argument("--variant", type=str, default=None,
                    help=f"comma-separated variants (default: all). "
                         f"Available: {','.join(_VARIANT_OPS.keys())}")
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
    variants = args.variant.split(",") if args.variant else list(_VARIANT_OPS.keys())
    for v in variants:
        if v not in _VARIANT_OPS:
            logger.error("Unknown variant %r", v)
            sys.exit(1)

    rows = []
    for with_graph in graph_flags:
        for variant in variants:
            for elem_num in ELEM_NUMS:
                shape = elem_num_to_shape(elem_num)
                ret = bench_one(
                    args.tp_size, shape, dtype, variant, with_graph,
                    get_distributed_init_method(get_ip(), get_open_port()))
                ret["mode"] = "graph" if with_graph else "eager"
                ret["shape"] = str(shape)
                rows.append(ret)

    df = pd.DataFrame(rows)
    show_cols = ["mode", "variant", "shape", "elem_num", "S_bytes",
                 "min_us", "max_us", "algbw_GBps", "busbw_GBps", "err"]
    show_cols = [c for c in show_cols if c in df.columns]
    logger.info("gfx1250 CAS 2-shot bench (tp=%d, bf16):\n%s",
                args.tp_size, df[show_cols].to_markdown(index=False, floatfmt=".2f"))
    if args.out_csv:
        df[show_cols].to_csv(args.out_csv, index=False)
        logger.info("wrote results to %s", args.out_csv)
