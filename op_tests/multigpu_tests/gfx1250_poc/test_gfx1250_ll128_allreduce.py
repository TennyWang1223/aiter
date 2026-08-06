# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Test for LL128 allreduce kernel variants on gfx1250:
#   ll128          — original 16-lane 8B scalar
#   8lane          — variant A: 8-lane b128 vectorised
#   16lane_pair    — variant B: 16-lane paired b128
#
# Usage:
#   python test_gfx1250_ll128_allreduce.py                         # all variants
#   python test_gfx1250_ll128_allreduce.py --variant 8lane         # single variant
#   python test_gfx1250_ll128_allreduce.py -t 4 -s 128,8192       # tp=4, single shape

import argparse
import os
import sys

os.environ.setdefault("ENABLE_CK", "0")

from multiprocessing import Pool, freeze_support, set_start_method
from multiprocessing import TimeoutError as MpTimeoutError

import torch
import torch.distributed as dist

from aiter import dtypes, logger
from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port
from aiter.test_common import checkAllclose

set_start_method("spawn", force=True)

_INIT_TIMEOUT_SEC = 120

_VARIANT_OPS = {
    "ll128": "all_reduce_ll128_gfx1250",
    "8lane": "all_reduce_ll128v_8lane_gfx1250",
    "16lane_pair": "all_reduce_ll128v_16lane_pair_gfx1250",
    "16lane_pair_2shot": "all_reduce_ll128v_16lane_pair_2shot_gfx1250",
    "ll_2shot": "all_reduce_ll_2shot_gfx1250",
}


def _worker(
    tp_size: int,
    rank: int,
    tensor_on_cpu: torch.Tensor,
    distributed_init_method: str,
    variant: str,
):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)

    import aiter as ops
    from aiter.dist.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        ensure_model_parallel_initialized,
        get_tp_group,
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
    out = torch.empty_like(x)

    ca_comm = get_tp_group().device_communicator.ca_comm
    assert ca_comm is not None and not ca_comm.disabled

    op_fn = getattr(ops, _VARIANT_OPS[variant])
    op_fn(ca_comm._ptr, x, out)
    torch.cuda.synchronize()

    result = out.cpu()

    destroy_model_parallel()
    destroy_distributed_environment()
    torch.cuda.empty_cache()
    return result


def test_ll128(tp_size, shape, dtype, distributed_init_method, variant):
    pool = Pool(processes=tp_size)
    ref = torch.zeros(shape, dtype=dtype)
    rets = []
    for i in range(tp_size):
        x = torch.randn(shape, dtype=dtype)
        ref += x
        rets.append(
            pool.apply_async(
                _worker,
                args=(tp_size, i, x, distributed_init_method, variant),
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
                f"Worker timed out after {_INIT_TIMEOUT_SEC}s — likely hung "
                f"in LL128 IPC handle exchange or kernel flag spin."
            ) from e
        raise
    pool.join()

    max_err = 0.0
    for out in results:
        msg = f"ll128[{variant}]: tp={tp_size} {shape=} {dtype=}"
        err = checkAllclose(ref, out, msg=msg)
        max_err = max(max_err, err)
    logger.info(
        "PASS  variant=%s tp=%d shape=%s dtype=%s  max_err=%.6f",
        variant, tp_size, shape, dtype, max_err,
    )


if __name__ == "__main__":
    freeze_support()
    parser = argparse.ArgumentParser(
        description="Test LL128 allreduce variants on gfx1250"
    )
    parser.add_argument(
        "-t", "--tp-size", type=int, choices=[2, 4], default=2,
    )
    parser.add_argument(
        "-d", "--dtype", type=str, choices=["fp16", "bf16"], default="bf16",
    )
    parser.add_argument(
        "-s", "--shape", type=dtypes.str2tuple, default=None,
    )
    parser.add_argument(
        "--variant", type=str,
        choices=list(_VARIANT_OPS.keys()),
        default=None,
        help="kernel variant to test (default: all)",
    )
    args = parser.parse_args()

    num_gpus = torch.cuda.device_count()
    if args.tp_size > num_gpus:
        logger.error("Need %d GPUs but only %d available", args.tp_size, num_gpus)
        sys.exit(1)

    dtype = dtypes.d_dtypes[args.dtype]
    shapes = [args.shape] if args.shape else [
        (1, 7168),
        (128, 8192),
        (512, 8192),
    ]
    variants = [args.variant] if args.variant else list(_VARIANT_OPS.keys())
    init_method = get_distributed_init_method(get_ip(), get_open_port())

    for variant in variants:
        for shape in shapes:
            test_ll128(args.tp_size, shape, dtype, init_method, variant)
