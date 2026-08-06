# Quick correctness check for 2-shot allreduce kernels.
# Usage:  python quick_check_2shot.py [-t 2|4]

import argparse
import os
import sys

os.environ.setdefault("ENABLE_CK", "0")

from multiprocessing import Pool, freeze_support, set_start_method

import torch

from aiter import logger
from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port
from aiter.test_common import checkAllclose

set_start_method("spawn", force=True)


def _worker(tp_size, rank, tensor_on_cpu, init_method, op_name, pull_model):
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
        world_size=tp_size, rank=rank,
        distributed_init_method=init_method,
    )
    ensure_model_parallel_initialized(tp_size, 1)

    x = tensor_on_cpu.to(device)
    out = torch.empty_like(x)

    ca = get_tp_group().device_communicator.ca_comm
    ca_ptr = ca._ptr
    op_fn = getattr(ops, op_name)

    if pull_model:
        reg_ptr = ca._pool["input"].data_ptr
        reg_bytes = ca._pool["input"].max_size
        op_fn(ca_ptr, x, out, reg_ptr, reg_bytes)
    else:
        op_fn(ca_ptr, x, out)

    torch.cuda.synchronize()
    result = out.cpu()
    destroy_model_parallel()
    destroy_distributed_environment()
    torch.cuda.empty_cache()
    return result


def run_check(tp_size, shape, dtype, init_method, variant, op_name, pull_model=False):
    pool = Pool(processes=tp_size)
    ref = torch.zeros(shape, dtype=dtype)
    rets = []
    for i in range(tp_size):
        x = torch.randn(shape, dtype=dtype)
        ref += x
        rets.append(pool.apply_async(
            _worker, args=(tp_size, i, x, init_method, op_name, pull_model)))
    pool.close()
    results = [r.get(timeout=60) for r in rets]
    pool.join()

    max_err = 0.0
    for out in results:
        err = checkAllclose(ref, out, msg=f"{variant} tp={tp_size} {shape}")
        max_err = max(max_err, err)
    tag = "PASS" if max_err < 0.01 else "FAIL"
    logger.info("%s  %s  tp=%d  shape=%s  max_err=%.6f", tag, variant, tp_size, shape, max_err)


if __name__ == "__main__":
    freeze_support()
    p = argparse.ArgumentParser()
    p.add_argument("-t", "--tp-size", type=int, default=2, choices=[2, 4])
    args = p.parse_args()

    if torch.cuda.device_count() < args.tp_size:
        logger.error("Need %d GPUs", args.tp_size)
        sys.exit(1)

    shape = (128, 8192)
    dtype = torch.bfloat16

    init_method = get_distributed_init_method(get_ip(), get_open_port())
    run_check(args.tp_size, shape, dtype, init_method,
              "16lane_pair_2shot", "all_reduce_ll128v_16lane_pair_2shot_gfx1250")

    init_method = get_distributed_init_method(get_ip(), get_open_port())
    run_check(args.tp_size, (1, 7168), dtype, init_method,
              "ll_2shot", "all_reduce_ll_2shot_gfx1250")

    init_method = get_distributed_init_method(get_ip(), get_open_port())
    run_check(args.tp_size, shape, dtype, init_method,
              "cas_2shot", "all_reduce_cas_2shot_gfx1250", pull_model=True)
