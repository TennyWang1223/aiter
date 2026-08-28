#pragma once
/*
 * Copyright (C) Advanced Micro Devices, Inc. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * Self-contained gfx1250 (MI450) custom allreduce.
 * Does NOT include aiter_hip_common.h (avoids CK dependency).
 */
#include "opus/opus.hpp"
#include "hip_float8.h"
#include <type_traits>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

// ---------------------------------------------------------------------------
// Utilities copied from aiter_hip_common.h to stay CK-free
// ---------------------------------------------------------------------------
#ifndef HIP_CALL
#define HIP_CALL(call)                                                       \
    do                                                                       \
    {                                                                        \
        hipError_t err = call;                                               \
        if(err != hipSuccess) [[unlikely]]                                   \
        {                                                                    \
            std::cerr << "[AITER] " << __FILE__ << ":" << __LINE__           \
                      << " fail to call " #call " ---> [HIP error]("        \
                      << hipGetErrorString(err) << ')' << std::endl;         \
            std::abort();                                                    \
        }                                                                    \
    } while(0)
#endif

#ifndef DINLINE
#define DINLINE __device__ __forceinline__
#endif

namespace aiter {

// ---------------------------------------------------------------------------
// Constants & data structures
// ---------------------------------------------------------------------------
constexpr int kMaxBlocks = 512;

struct Signal
{
    alignas(128) uint32_t start[kMaxBlocks][8];
    alignas(128) uint32_t end[kMaxBlocks][8];
    alignas(128) uint32_t _flag[kMaxBlocks];
};

struct __align__(16) RankData
{
    const void* ptrs[8];
};

struct __align__(16) RankSignals
{
    Signal* signals[8];
};

// ---------------------------------------------------------------------------
// Scalar cast helpers
// ---------------------------------------------------------------------------
template <typename inp_dtype>
DINLINE opus::fp32_t upcast_s(inp_dtype val)
{ return opus::cast<opus::fp32_t>(val); }

template <>
DINLINE opus::fp32_t upcast_s<opus::fp32_t>(opus::fp32_t val)
{ return val; }

template <typename out_dtype>
DINLINE out_dtype downcast_s(opus::fp32_t val)
{ return opus::cast<out_dtype>(val); }

template <>
DINLINE opus::fp32_t downcast_s<opus::fp32_t>(opus::fp32_t val)
{ return val; }

// ---------------------------------------------------------------------------
// LL (low-latency) small-message all-reduce
// ---------------------------------------------------------------------------
// Ported from the standalone PoC (formerly custom_all_reduce_ll_poc.*), now
// folded into the gfx1250 path. Flag-in-data, zero GPU barrier: each 16B line
// carries 8B payload + two 4B epoch flags. A rank publishes its sendbuff into
// every peer's staging scratch, then polls its own scratch for the peers' lines
// (spinning on the flag) and reduces in fp32. The scratch lives appended to the
// shared Signal meta buffer (offset kLLScratchOffset), so no extra cross-rank
// exchange is needed — peer scratch base = (char*)sg_.signals[i] + off.

// gfx1250 AR supports world_size <= 4; size scratch for the max.
constexpr int    kLLMaxRanks       = 4;
// Route to LL when bytes <= this (matches RCCL DDA_ALLREDUCE_LL_THRESHOLD).
constexpr size_t kLLArMaxBytes     = 131072;            // 128 KiB
// Hard per-message payload cap (one slot). Comfortably above the routing
// threshold so all dtypes at <=128 KiB fit.
constexpr size_t kLLScratchCapBytes = 262144;           // 256 KiB
// Per-rank staging slot capacity, in 8-byte packets.
constexpr size_t kLLPackCapacity   = kLLScratchCapBytes / 8;  // 32768

// 16-byte LL line: two (4B data, 4B flag) pairs carrying 8B of payload.
union LLPackedMsg
{
    struct
    {
        uint32_t data0;
        uint32_t flag0;
        uint32_t data1;
        uint32_t flag1;
    };
    uint4 raw;
};
static_assert(sizeof(LLPackedMsg) == 16, "LLPackedMsg must be exactly 16 bytes");

// Per-rank scratch footprint: 2 banks * kLLMaxRanks slots * slotStride * 16B.
// 4 MiB at the 256 KiB / 4-rank defaults. Uniform across ranks so the
// double-buffered slot layout is identical everywhere.
constexpr size_t llScratchBytes()
{
    return (size_t)2 * kLLMaxRanks * kLLPackCapacity * sizeof(LLPackedMsg);
}

// Byte offset of the LL scratch within the shared meta buffer: right after the
// Signal struct, 128-byte aligned. The meta buffer (see meta_size()) is sized
// kLLScratchOffset + llScratchBytes() and zero-initialized, which doubles as the
// LL flag reset (flag 0 == cleared line).
constexpr size_t kLLScratchOffset =
    ((sizeof(Signal) + 127) / 128) * 128;

// ---------------------------------------------------------------------------
// LL 2-shot POC: independently-allocated scratch (not in meta buffer).
// ---------------------------------------------------------------------------
// Mirrors the LL128 scratch model — each rank hipMalloc's its own scratch,
// exchanges pointers via IPC. This removes the 256 KiB meta-buffer cap so
// large messages can be benchmarked through the LL 2-shot path.
// Default cap: 512 MiB (same as LL128). Set AITER_LL_2SHOT_SCRATCH_CAP_MB
// to override.
inline size_t ll2shotScratchCapBytes()
{
    static const size_t cap = []() {
        const char* e = std::getenv("AITER_LL_2SHOT_SCRATCH_CAP_MB");
        size_t mb = 512;
        if(e)
        {
            size_t v = std::strtoull(e, nullptr, 10);
            if(v > 0)
                mb = v;
        }
        return mb * 1024 * 1024;
    }();
    return cap;
}

// Per-rank slot capacity in 8-byte packets for LL 2-shot.
inline size_t ll2shotSlotCapPk()
{
    return ll2shotScratchCapBytes() / 8;
}

// Total scratch per rank: 2 banks * nRanks * slotCapPk * 16B (LLPackedMsg).
// The 2-shot kernel subdivides each bank into two stages (RS input + reduced
// result), so it treats this as 2 banks * 2 stages * nRanks * (slotCapPk/2) --
// same bytes, but the per-call chunk is capped at slotCapPk/2 (see launcher).
inline size_t ll2shotScratchBytes(int nRanks)
{
    return (size_t)2 * nRanks * ll2shotSlotCapPk() * sizeof(LLPackedMsg);
}

// gfx1250 128-bit global load/store at *system* scope ("" == system). A single
// 16B transaction keeps a line's data and flags atomic w.r.t. a peer reader.
//
// Type aliases live outside the #if so that __device__ function bodies that
// reference them survive the host-pass type check (HIP compiles every .cu
// file twice; the host pass parses __device__ bodies without codegen).
using llx_v4u      = __attribute__((__vector_size__(4 * sizeof(unsigned int)))) unsigned int;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1250__) &&                   \
    __has_builtin(__builtin_amdgcn_global_store_b128) &&                         \
    __has_builtin(__builtin_amdgcn_global_load_b128)
#define AITER_GFX1250_HAVE_B128 1
using llx_v4u_gptr = __attribute__((address_space(1))) llx_v4u*;
#else
#define AITER_GFX1250_HAVE_B128 0
using llx_v4u_gptr = llx_v4u*;
#endif

DINLINE void ll_store_b128(uint32_t* dst, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3)
{
#if AITER_GFX1250_HAVE_B128
    union
    {
        llx_v4u  v;
        uint32_t w[4];
    } u;
    u.w[0] = a0;
    u.w[1] = a1;
    u.w[2] = a2;
    u.w[3] = a3;
    __builtin_amdgcn_global_store_b128((llx_v4u_gptr)dst, u.v, "");
#else
    __builtin_nontemporal_store(a0, dst + 0);
    __builtin_nontemporal_store(a1, dst + 1);
    __builtin_nontemporal_store(a2, dst + 2);
    __builtin_nontemporal_store(a3, dst + 3);
#endif
    asm volatile("" ::: "memory");
}

DINLINE void ll_load_b128(
    const uint32_t* src, uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3)
{
    asm volatile("" ::: "memory");
#if AITER_GFX1250_HAVE_B128
    union
    {
        llx_v4u  v;
        uint32_t w[4];
    } u;
    u.v = __builtin_amdgcn_global_load_b128((llx_v4u_gptr)src, "");
    o0  = u.w[0];
    o1  = u.w[1];
    o2  = u.w[2];
    o3  = u.w[3];
#else
    o0 = __builtin_nontemporal_load(src + 0);
    o1 = __builtin_nontemporal_load(src + 1);
    o2 = __builtin_nontemporal_load(src + 2);
    o3 = __builtin_nontemporal_load(src + 3);
#endif
}

// LL flat all-reduce. 1D grid over 8-byte packets.
//
// Phase 1 (publish): rank writes its full sendbuff into every peer's scratch at
// slot[rank], as LL lines carrying the epoch flag.
// Phase 2 (reduce): rank polls its own scratch slots for the other ranks
// (waiting on the flag), sums them with its own sendbuff (fp32 accumulation),
// and writes recvbuff. Self is read directly from sendbuff.
//
// Graph-safe device epoch: each block owns a persistent device flag
// block_flags[blockIdx.x] that the kernel itself bumps (mirrors Signal::_flag).
// A packet is always published+consumed by the same (blockIdx, threadIdx) on
// every rank, so only the *same block across ranks* must agree on the flag; each
// block runs once per launch, keeping per-block flags in lockstep. Scratch is
// double-buffered (bank = epoch & 1); the per-epoch flag disambiguates stale
// lines, so no clearing is needed and it survives CUDA-graph replay.
template <typename T, int ngpus, int BLOCK_SIZE = 256>
__global__ void __launch_bounds__(BLOCK_SIZE) ar_ll_gfx1250(
    T* const* __restrict__ peer_scratch, // ngpus scratch bases (device table)
    T* __restrict__ recvbuff,
    const T* __restrict__ sendbuff,
    size_t nPk,          // number of 8-byte packets = bytes / 8
    int rank,
    uint32_t* __restrict__ block_flags, // device array[gridDim.x], persisted
    size_t slotStridePk = kLLPackCapacity) // per-rank slot capacity in packets
{
    constexpr int LP = 8 / sizeof(T); // elements per 8-byte payload
    using PL         = typename opus::vector_t<T, LP>;
    using AL         = typename opus::vector_t<opus::fp32_t, LP>;
    const size_t slot = slotStridePk;

    __shared__ uint32_t s_flag;
    if(threadIdx.x == 0)
    {
        uint32_t f = block_flags[blockIdx.x] + 1u;
        if(f == 0u)
            f = 1u; // flag is never 0 (0 == cleared scratch)
        s_flag = f;
    }
    __syncthreads();
    const uint32_t flag        = s_flag;
    const size_t   bankOffPkts = (size_t)(flag & 1u) * (size_t)ngpus * slot;

    const size_t gtid   = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;

    const uint32_t* in = reinterpret_cast<const uint32_t*>(sendbuff);

    // Phase 1: publish my payload into every peer's slot[rank].
    for(size_t pk = gtid; pk < nPk; pk += stride)
    {
        const uint32_t d0 = in[2 * pk];
        const uint32_t d1 = in[2 * pk + 1];
#pragma unroll
        for(int r = 1; r < ngpus; ++r)
        {
            int          peer = (rank + r) % ngpus;
            LLPackedMsg* dst  = reinterpret_cast<LLPackedMsg*>(peer_scratch[peer]) +
                               bankOffPkts + (size_t)rank * slot;
            ll_store_b128(reinterpret_cast<uint32_t*>(&dst[pk]), d0, flag, d1, flag);
        }
    }

    // Phase 2: poll my slots for the other ranks, reduce with my own data.
    LLPackedMsg* myBase =
        reinterpret_cast<LLPackedMsg*>(peer_scratch[rank]) + bankOffPkts;
    for(size_t pk = gtid; pk < nPk; pk += stride)
    {
        PL selfv = *reinterpret_cast<const PL*>(&in[2 * pk]);
        AL acc;
#pragma unroll
        for(int j = 0; j < LP; ++j)
            acc[j] = upcast_s(selfv[j]);

        for(int r = 1; r < ngpus; ++r)
        {
            int                   peer = (rank + r) % ngpus;
            volatile LLPackedMsg* src  = myBase + (size_t)peer * slot;
            uint32_t d0, f0, d1, f1;
            do
            {
                ll_load_b128(
                    reinterpret_cast<const uint32_t*>(const_cast<LLPackedMsg*>(&src[pk])),
                    d0, f0, d1, f1);
            } while(f0 != flag || f1 != flag);

            const uint32_t w[2] = {d0, d1};
            PL             pv   = *reinterpret_cast<const PL*>(w);
#pragma unroll
            for(int j = 0; j < LP; ++j)
                acc[j] += upcast_s(pv[j]);
        }

        PL ov;
#pragma unroll
        for(int j = 0; j < LP; ++j)
            ov[j] = downcast_s<T>(acc[j]);
        reinterpret_cast<PL*>(recvbuff)[pk] = ov;
    }

    if(threadIdx.x == 0)
        block_flags[blockIdx.x] = flag;
}

// ---------------------------------------------------------------------------
// LL regcache: register-cached variant of the 1-shot flat allreduce.
// ---------------------------------------------------------------------------
// Identical to ar_ll_gfx1250 except sendbuff data read in Phase 1 is held in
// registers and reused in Phase 2, eliminating one HBM read per packet.
// MAX_ITERS bounds the per-thread register array; 2 covers up to 128*8192
// bf16 elements with BLOCK_SIZE=256 and kMaxBlocks=512.
template <typename T, int ngpus, int BLOCK_SIZE = 256, int MAX_ITERS = 2>
__global__ void __launch_bounds__(BLOCK_SIZE) ar_ll_regcache_gfx1250(
    T* const* __restrict__ peer_scratch,
    T* __restrict__ recvbuff,
    const T* __restrict__ sendbuff,
    size_t nPk,
    int rank,
    uint32_t* __restrict__ block_flags,
    size_t slotStridePk = kLLPackCapacity)
{
    constexpr int LP = 8 / sizeof(T);
    using PL         = typename opus::vector_t<T, LP>;
    using AL         = typename opus::vector_t<opus::fp32_t, LP>;
    const size_t slot = slotStridePk;

    __shared__ uint32_t s_flag;
    if(threadIdx.x == 0)
    {
        uint32_t f = block_flags[blockIdx.x] + 1u;
        if(f == 0u)
            f = 1u;
        s_flag = f;
    }
    __syncthreads();
    const uint32_t flag        = s_flag;
    const size_t   bankOffPkts = (size_t)(flag & 1u) * (size_t)ngpus * slot;

    const size_t gtid   = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;

    const uint32_t* in = reinterpret_cast<const uint32_t*>(sendbuff);

    uint32_t reg_d0[MAX_ITERS];
    uint32_t reg_d1[MAX_ITERS];

    // Phase 1: read sendbuff into register cache and publish to peers.
    int iter = 0;
    for(size_t pk = gtid; pk < nPk; pk += stride, ++iter)
    {
        const uint32_t d0 = in[2 * pk];
        const uint32_t d1 = in[2 * pk + 1];
        reg_d0[iter] = d0;
        reg_d1[iter] = d1;
#pragma unroll
        for(int r = 1; r < ngpus; ++r)
        {
            int          peer = (rank + r) % ngpus;
            LLPackedMsg* dst  = reinterpret_cast<LLPackedMsg*>(peer_scratch[peer]) +
                               bankOffPkts + (size_t)rank * slot;
            ll_store_b128(reinterpret_cast<uint32_t*>(&dst[pk]), d0, flag, d1, flag);
        }
    }

    // Phase 2: reduce using cached registers (no re-read from HBM).
    LLPackedMsg* myBase =
        reinterpret_cast<LLPackedMsg*>(peer_scratch[rank]) + bankOffPkts;
    iter = 0;
    for(size_t pk = gtid; pk < nPk; pk += stride, ++iter)
    {
        const uint32_t w[2] = {reg_d0[iter], reg_d1[iter]};
        PL selfv = *reinterpret_cast<const PL*>(w);
        AL acc;
#pragma unroll
        for(int j = 0; j < LP; ++j)
            acc[j] = upcast_s(selfv[j]);

        for(int r = 1; r < ngpus; ++r)
        {
            int                   peer = (rank + r) % ngpus;
            volatile LLPackedMsg* src  = myBase + (size_t)peer * slot;
            uint32_t d0, f0, d1, f1;
            do
            {
                ll_load_b128(
                    reinterpret_cast<const uint32_t*>(const_cast<LLPackedMsg*>(&src[pk])),
                    d0, f0, d1, f1);
            } while(f0 != flag || f1 != flag);

            const uint32_t pw[2] = {d0, d1};
            PL             pv   = *reinterpret_cast<const PL*>(pw);
#pragma unroll
            for(int j = 0; j < LP; ++j)
                acc[j] += upcast_s(pv[j]);
        }

        PL ov;
#pragma unroll
        for(int j = 0; j < LP; ++j)
            ov[j] = downcast_s<T>(acc[j]);
        reinterpret_cast<PL*>(recvbuff)[pk] = ov;
    }

    if(threadIdx.x == 0)
        block_flags[blockIdx.x] = flag;
}

// ---------------------------------------------------------------------------
// LL dwordx4: 16B-read variant of the 1-shot flat allreduce.
// ---------------------------------------------------------------------------
// Each thread loads 16B (dwordx4 / b128) from sendbuff per iteration — two
// 8-byte packets — and sends two LL messages per peer. The local HBM read
// is still done in both phases (no register cache), but the wider load
// improves bandwidth utilization on the local read path.
template <typename T, int ngpus, int BLOCK_SIZE = 256>
__global__ void __launch_bounds__(BLOCK_SIZE) ar_ll_dwordx4_gfx1250(
    T* const* __restrict__ peer_scratch,
    T* __restrict__ recvbuff,
    const T* __restrict__ sendbuff,
    size_t nPk,
    int rank,
    uint32_t* __restrict__ block_flags,
    size_t slotStridePk = kLLPackCapacity)
{
    constexpr int LP = 8 / sizeof(T);
    using PL         = typename opus::vector_t<T, LP>;
    using AL         = typename opus::vector_t<opus::fp32_t, LP>;
    const size_t slot = slotStridePk;

    __shared__ uint32_t s_flag;
    if(threadIdx.x == 0)
    {
        uint32_t f = block_flags[blockIdx.x] + 1u;
        if(f == 0u)
            f = 1u;
        s_flag = f;
    }
    __syncthreads();
    const uint32_t flag        = s_flag;
    const size_t   bankOffPkts = (size_t)(flag & 1u) * (size_t)ngpus * slot;

    const size_t gtid   = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;

    const size_t nPkPairs = nPk >> 1;
    const uint32_t* in = reinterpret_cast<const uint32_t*>(sendbuff);

    // Phase 1: read 16B (2 packets) from sendbuff, publish two LL msgs per peer.
    for(size_t pp = gtid; pp < nPkPairs; pp += stride)
    {
        const size_t pk0 = pp * 2;
        uint32_t a0, a1, a2, a3;
        ll_load_b128(&in[2 * pk0], a0, a1, a2, a3);
        // a0,a1 = packet pk0 (d0,d1); a2,a3 = packet pk0+1 (d0,d1)
#pragma unroll
        for(int r = 1; r < ngpus; ++r)
        {
            int          peer = (rank + r) % ngpus;
            LLPackedMsg* dst  = reinterpret_cast<LLPackedMsg*>(peer_scratch[peer]) +
                               bankOffPkts + (size_t)rank * slot;
            ll_store_b128(reinterpret_cast<uint32_t*>(&dst[pk0]),     a0, flag, a1, flag);
            ll_store_b128(reinterpret_cast<uint32_t*>(&dst[pk0 + 1]), a2, flag, a3, flag);
        }
    }

    // Phase 2: read 16B again, poll two LL msgs per peer, reduce, write output.
    LLPackedMsg* myBase =
        reinterpret_cast<LLPackedMsg*>(peer_scratch[rank]) + bankOffPkts;
    for(size_t pp = gtid; pp < nPkPairs; pp += stride)
    {
        const size_t pk0 = pp * 2;
        uint32_t a0, a1, a2, a3;
        ll_load_b128(&in[2 * pk0], a0, a1, a2, a3);

        const uint32_t sw0[2] = {a0, a1};
        const uint32_t sw1[2] = {a2, a3};
        PL selfv0 = *reinterpret_cast<const PL*>(sw0);
        PL selfv1 = *reinterpret_cast<const PL*>(sw1);
        AL acc0, acc1;
#pragma unroll
        for(int j = 0; j < LP; ++j)
        {
            acc0[j] = upcast_s(selfv0[j]);
            acc1[j] = upcast_s(selfv1[j]);
        }

        for(int r = 1; r < ngpus; ++r)
        {
            int                   peer = (rank + r) % ngpus;
            volatile LLPackedMsg* src  = myBase + (size_t)peer * slot;

            uint32_t d0, f0, d1, f1;
            do
            {
                ll_load_b128(
                    reinterpret_cast<const uint32_t*>(const_cast<LLPackedMsg*>(&src[pk0])),
                    d0, f0, d1, f1);
            } while(f0 != flag || f1 != flag);
            const uint32_t pw0[2] = {d0, d1};
            PL pv0 = *reinterpret_cast<const PL*>(pw0);
#pragma unroll
            for(int j = 0; j < LP; ++j)
                acc0[j] += upcast_s(pv0[j]);

            do
            {
                ll_load_b128(
                    reinterpret_cast<const uint32_t*>(const_cast<LLPackedMsg*>(&src[pk0 + 1])),
                    d0, f0, d1, f1);
            } while(f0 != flag || f1 != flag);
            const uint32_t pw1[2] = {d0, d1};
            PL pv1 = *reinterpret_cast<const PL*>(pw1);
#pragma unroll
            for(int j = 0; j < LP; ++j)
                acc1[j] += upcast_s(pv1[j]);
        }

        PL ov0, ov1;
#pragma unroll
        for(int j = 0; j < LP; ++j)
        {
            ov0[j] = downcast_s<T>(acc0[j]);
            ov1[j] = downcast_s<T>(acc1[j]);
        }
        reinterpret_cast<PL*>(recvbuff)[pk0]     = ov0;
        reinterpret_cast<PL*>(recvbuff)[pk0 + 1] = ov1;
    }

    if(threadIdx.x == 0)
        block_flags[blockIdx.x] = flag;
}

// ---------------------------------------------------------------------------
// LL (16B line) 2-shot allreduce (fused reduce-scatter + allgather)
// ---------------------------------------------------------------------------
// Single-kernel 2-shot using the 16B LL line (LLPackedMsg), structured like the
// rccl DDA two-shot tier:
//
//   * ONE device epoch for the whole kernel (read at entry, written once at
//     exit) — flagAG is not a separate epoch, both stages carry the same flag.
//   * bank = flag & 1 double-buffers across CALLS (tolerates cross-device skew).
//   * Within the selected bank, two stages: stage A (bankOff) holds the RS input
//     peers publish; stage B (bankOffNext) holds the reduced result. Distinct
//     regions, so phase 2 can read stage A while publishing stage B, and the
//     shared flag never collides between them.
//   * Phase 2 fuses reduce + local write + remote publish: the reduced line
//     stays in registers and is published straight to peers, so recvbuff is
//     never re-read from HBM.
//
// Same thread covers the same chunk packets in every phase — no grid barrier.
// The bank spans 2 stages, so the launcher caps chunkPk at slotCap/2.

template <typename T, int ngpus, int BLOCK_SIZE = 256>
__global__ void __launch_bounds__(BLOCK_SIZE) ar_ll_2shot_gfx1250(
    T* const* __restrict__ peer_scratch,
    T* __restrict__ recvbuff,
    const T* __restrict__ sendbuff,
    size_t nPk,          // total 8-byte packets (full message)
    int rank,
    uint32_t* __restrict__ block_flags,
    size_t slotStridePk) // per-rank slot capacity in 8B packets
{
    constexpr int LP = 8 / sizeof(T);
    using PL         = typename opus::vector_t<T, LP>;
    using AL         = typename opus::vector_t<opus::fp32_t, LP>;
    const size_t slot = slotStridePk;

    const size_t chunkPk = nPk / (size_t)ngpus;

    const size_t gtid   = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;

    const size_t   myChunkPkOff = (size_t)rank * chunkPk;
    const uint32_t* in          = reinterpret_cast<const uint32_t*>(sendbuff);

    // One epoch for the whole kernel: tid 0 reads this block's persistent flag
    // and bumps it. Skip 0 as 2 (not 1) to preserve parity, so bank = flag & 1
    // keeps alternating cleanly across calls. Nothing is baked into a graph
    // capture — the flag is derived on device every launch.
    __shared__ uint32_t s_flag;
    if(threadIdx.x == 0)
    {
        uint32_t f = block_flags[blockIdx.x] + 1u;
        if(f == 0u)
            f = 2u;
        s_flag = f;
    }
    __syncthreads();
    const uint32_t flag        = s_flag;
    // bank (flag&1) double-buffers across calls; the bank spans two stages, each
    // ngpus*slot packets: stage A (RS input) at bankOff, stage B (reduced) after.
    const size_t   bankOff     = (size_t)(flag & 1u) * (size_t)ngpus * slot * 2;
    const size_t   bankOffNext = bankOff + (size_t)ngpus * slot;

    // ---- Phase 1: RS publish. Push each peer *its own* chunk into stage A of
    // that peer's scratch, slot[rank]. Data-index outer / peer inner so a thread
    // sprays one packet to every peer before advancing (matches rccl). ----
    for(size_t pk = gtid; pk < chunkPk; pk += stride)
    {
#pragma unroll
        for(int r = 1; r < ngpus; ++r)
        {
            const int    peer          = (rank + r) % ngpus;
            const size_t peerChunkPkOff = (size_t)peer * chunkPk;
            const uint32_t d0 = in[2 * (peerChunkPkOff + pk)];
            const uint32_t d1 = in[2 * (peerChunkPkOff + pk) + 1];
            LLPackedMsg* dst  = reinterpret_cast<LLPackedMsg*>(peer_scratch[peer]) +
                               bankOff + (size_t)rank * slot;
            ll_store_b128(reinterpret_cast<uint32_t*>(&dst[pk]), d0, flag, d1, flag);
        }
    }

    // ---- Phase 2: reduce my chunk, write it locally, and publish the reduced
    // line straight to every peer's stage B — fused, so the result never leaves
    // registers to be re-read from HBM. Self is read directly from sendbuff. ----
    LLPackedMsg* myBase = reinterpret_cast<LLPackedMsg*>(peer_scratch[rank]) + bankOff;
    for(size_t pk = gtid; pk < chunkPk; pk += stride)
    {
        PL selfv = *reinterpret_cast<const PL*>(&in[2 * (myChunkPkOff + pk)]);
        AL acc;
#pragma unroll
        for(int j = 0; j < LP; ++j)
            acc[j] = upcast_s(selfv[j]);

        for(int r = 1; r < ngpus; ++r)
        {
            const int             peer = (rank + r) % ngpus;
            volatile LLPackedMsg* src  = myBase + (size_t)peer * slot;
            uint32_t d0, f0, d1, f1;
            do
            {
                ll_load_b128(
                    reinterpret_cast<const uint32_t*>(const_cast<LLPackedMsg*>(&src[pk])),
                    d0, f0, d1, f1);
            } while(f0 != flag || f1 != flag);

            const uint32_t w[2] = {d0, d1};
            PL             pv   = *reinterpret_cast<const PL*>(w);
#pragma unroll
            for(int j = 0; j < LP; ++j)
                acc[j] += upcast_s(pv[j]);
        }

        PL ov;
#pragma unroll
        for(int j = 0; j < LP; ++j)
            ov[j] = downcast_s<T>(acc[j]);

        // local: my chunk of recvbuff.
        reinterpret_cast<PL*>(recvbuff)[myChunkPkOff + pk] = ov;

        // remote: publish the same line (from registers) to every peer's stage B.
        const uint32_t o0 = reinterpret_cast<const uint32_t*>(&ov)[0];
        const uint32_t o1 = reinterpret_cast<const uint32_t*>(&ov)[1];
#pragma unroll
        for(int r = 1; r < ngpus; ++r)
        {
            const int    peer = (rank + r) % ngpus;
            LLPackedMsg* dst  = reinterpret_cast<LLPackedMsg*>(peer_scratch[peer]) +
                               bankOffNext + (size_t)rank * slot;
            ll_store_b128(reinterpret_cast<uint32_t*>(&dst[pk]), o0, flag, o1, flag);
        }
    }

    // ---- Phase 3: AG gather. Poll stage B for each peer's reduced chunk and
    // write it to that peer's slice of recvbuff. Data-index outer / peer inner
    // (matches rccl). ----
    myBase = reinterpret_cast<LLPackedMsg*>(peer_scratch[rank]) + bankOffNext;
    for(size_t pk = gtid; pk < chunkPk; pk += stride)
    {
#pragma unroll
        for(int r = 1; r < ngpus; ++r)
        {
            const int             peer          = (rank + r) % ngpus;
            const size_t          peerChunkPkOff = (size_t)peer * chunkPk;
            volatile LLPackedMsg* src           = myBase + (size_t)peer * slot;
            uint32_t d0, f0, d1, f1;
            do
            {
                ll_load_b128(
                    reinterpret_cast<const uint32_t*>(const_cast<LLPackedMsg*>(&src[pk])),
                    d0, f0, d1, f1);
            } while(f0 != flag || f1 != flag);

            const uint32_t w[2] = {d0, d1};
            PL pv = *reinterpret_cast<const PL*>(w);
            reinterpret_cast<PL*>(recvbuff)[peerChunkPkOff + pk] = pv;
        }
    }

    // Single epoch write-back at exit (no mid-kernel flag round-trip).
    if(threadIdx.x == 0)
        block_flags[blockIdx.x] = flag;
}

// ---------------------------------------------------------------------------
// LL128 (128-byte line) low-latency all-reduce
// ---------------------------------------------------------------------------
// Ported from rccl DDA fabric LL128 (ddaAllReduceFlatLL128). 128B line = 16 x
// uint64: words 0..14 carry 120B payload, word 15 is the epoch flag. 16 lanes
// cooperate per line; flag-last unfenced ordering relies on gfx1250 preserving
// per-lane program-order visibility of system-scope stores.
// Efficiency: 120/128 = 93.75% (vs 50% for the 16B LL line above).

constexpr int    kLL128MaxBlocks = 256;
constexpr int    kLL128LineElems = 16;
constexpr int    kLL128DataElems = 15;
constexpr int    kLL128FlagElem  = 15;
constexpr int    kLL128Lanes     = 16;
constexpr size_t kLL128LineBytes = 128;
constexpr size_t kLL128DataBytes = 120; // 15 * 8

struct LLLine128
{
    uint64_t w[kLL128LineElems];
};
static_assert(sizeof(LLLine128) == 128, "LLLine128 must be exactly 128 bytes");

__host__ __device__ __forceinline__ size_t ll128NumLines(size_t nWords)
{
    return (nWords + (size_t)kLL128DataElems - 1) / (size_t)kLL128DataElems;
}

// Default scratch cap for the LL128 bench path. Each rank pre-allocates
// scratch for messages up to this size. Set AITER_LL128_SCRATCH_CAP_MB to
// override. Default 512 MiB covers all bench test cases (up to 256M bf16
// elements = 512 MiB). Scratch = 2 banks * nRanks * ceil(cap/120) * 128B,
// e.g. ~4.2 GiB per rank at 4 ranks / 512 MiB cap.
inline size_t ll128ScratchCapBytes()
{
    static const size_t cap = []() {
        const char* e = std::getenv("AITER_LL128_SCRATCH_CAP_MB");
        size_t mb = 512; // 512 MiB covers the full bench sweep
        if(e)
        {
            size_t v = std::strtoull(e, nullptr, 10);
            if(v > 0)
                mb = v;
        }
        return mb * 1024 * 1024;
    }();
    return cap;
}

inline size_t ll128SlotCapLines()
{
    // Use the smallest payload-per-line across all LL128 variants so the
    // scratch is large enough for every variant:
    //   original/16lane_pair: 120B payload (15 × 8B)
    //   8lane:                112B payload (7 × 16B)
    constexpr size_t minPayload = 112;
    return (ll128ScratchCapBytes() + minPayload - 1) / minPayload;
}

// LL128 scratch for a given rank count:
// 2 banks * nRanks * slotCapLines * 128B.
inline size_t ll128ScratchBytes(int nRanks)
{
    return (size_t)2 * nRanks * ll128SlotCapLines() * sizeof(LLLine128);
}

// LL128 unroll2 (8-lane / 16B-per-lane, 1-shot POC) scratch. Each 8-lane group
// stores 2 x 128B lines = 256B carrying 240B payload (15 x 16B packs). Per rank
// the kernel lays out 2 banks * nRanks region * groups * 256B, where
// groups = ceil(capBytes / 240). Reuses the shared LL128 cap env.
inline size_t ll128Unroll2ScratchBytes(int nRanks)
{
    const size_t groups = (ll128ScratchCapBytes() + 239) / 240;
    return (size_t)2 * nRanks * groups * 256;
}

// LL128 unroll4 (8-lane / 16B-per-lane, 1-shot POC) scratch. Each 8-lane group
// stores 4 x 128B lines = 512B carrying 480B payload (30 x 16B packs). Per rank
// the kernel lays out 2 banks * nRanks region * groups * 512B, where
// groups = ceil(capBytes / 480).
inline size_t ll128Unroll4ScratchBytes(int nRanks)
{
    const size_t groups = (ll128ScratchCapBytes() + 479) / 480;
    return (size_t)2 * nRanks * groups * 512;
}

// Separated-flag scratch. Each rank stores data region (capPacks × 16B)
// + flag region (capPacks/minUnroll × 16B). Allocated for worst case
// (unroll=1): flag region = data region, so 2 × capBytes per rank per bank.
inline size_t sepFlagScratchBytes(int nRanks)
{
    const size_t capPacks = ll128ScratchCapBytes() / 16;
    const size_t capFlags = capPacks; // worst case: unroll=1
    return (size_t)2 * nRanks * (capPacks + capFlags) * 16;
}

// ---- 8B system-scope load/store (aiter style: nontemporal + global AS) ----
using ll128_u64_gptr = __attribute__((address_space(1))) uint64_t*;

DINLINE void ll128_store_word(uint64_t* p, uint64_t v)
{
    __builtin_nontemporal_store(v, (ll128_u64_gptr)p);
    asm volatile("" ::: "memory");
}

DINLINE uint64_t ll128_load_word(const uint64_t* p)
{
    asm volatile("" ::: "memory");
    return __builtin_nontemporal_load((ll128_u64_gptr)const_cast<uint64_t*>(p));
}

// ---- Reduction: add two 8B payload words element-wise (mirrors rccl) ----
// Each 8B word is split into two 4B halves; each half holds sizeof(T)-packed
// elements (1 x fp32, or 2 x fp16/bf16).
template <typename T>
DINLINE uint64_t ll128_add_word(uint64_t a, uint64_t b)
{
    uint32_t a_lo = (uint32_t)a;
    uint32_t a_hi = (uint32_t)(a >> 32);
    uint32_t b_lo = (uint32_t)b;
    uint32_t b_hi = (uint32_t)(b >> 32);

    uint32_t r_lo, r_hi;
    if constexpr(std::is_same_v<T, opus::fp32_t>)
    {
        float fa, fb;
        __builtin_memcpy(&fa, &a_lo, 4);
        __builtin_memcpy(&fb, &b_lo, 4);
        float fr = fa + fb;
        __builtin_memcpy(&r_lo, &fr, 4);
        __builtin_memcpy(&fa, &a_hi, 4);
        __builtin_memcpy(&fb, &b_hi, 4);
        fr = fa + fb;
        __builtin_memcpy(&r_hi, &fr, 4);
    }
    else if constexpr(std::is_same_v<T, opus::fp16_t>)
    {
        const __half* xa = reinterpret_cast<const __half*>(&a_lo);
        const __half* xb = reinterpret_cast<const __half*>(&b_lo);
        __half2 pa = __halves2half2(xa[0], xa[1]);
        __half2 pb = __halves2half2(xb[0], xb[1]);
        __half2 pr = __hadd2(pa, pb);
        __builtin_memcpy(&r_lo, &pr, 4);
        xa = reinterpret_cast<const __half*>(&a_hi);
        xb = reinterpret_cast<const __half*>(&b_hi);
        pa = __halves2half2(xa[0], xa[1]);
        pb = __halves2half2(xb[0], xb[1]);
        pr = __hadd2(pa, pb);
        __builtin_memcpy(&r_hi, &pr, 4);
    }
    else if constexpr(std::is_same_v<T, opus::bf16_t>)
    {
        const opus::bf16_t* xa = reinterpret_cast<const opus::bf16_t*>(&a_lo);
        const opus::bf16_t* xb = reinterpret_cast<const opus::bf16_t*>(&b_lo);
        uint32_t tmp = 0;
        opus::bf16_t* z = reinterpret_cast<opus::bf16_t*>(&tmp);
        z[0] = xa[0] + xb[0];
        z[1] = xa[1] + xb[1];
        r_lo = tmp;
        xa = reinterpret_cast<const opus::bf16_t*>(&a_hi);
        xb = reinterpret_cast<const opus::bf16_t*>(&b_hi);
        tmp = 0;
        z = reinterpret_cast<opus::bf16_t*>(&tmp);
        z[0] = xa[0] + xb[0];
        z[1] = xa[1] + xb[1];
        r_hi = tmp;
    }

    return ((uint64_t)r_hi << 32) | (uint64_t)r_lo;
}

// ---- Graph-safe per-block epoch (shared by LL128 kernels) ----
DINLINE uint32_t ll128EpochBegin(const uint32_t* __restrict__ epochDev,
                                 int flatBlockId,
                                 uint32_t& s_flag)
{
    if(threadIdx.x == 0)
    {
        uint32_t f = epochDev[flatBlockId] + 1u;
        if(f == 0u)
            f = 2u; // skip 0 sentinel; preserve bank parity
        s_flag = f;
    }
    __syncthreads();
    return s_flag;
}

DINLINE void ll128EpochEnd(uint32_t* __restrict__ epochDev,
                           int flatBlockId,
                           int total,
                           int epochLen,
                           uint32_t flag)
{
    if(threadIdx.x == 0)
    {
        for(int e = flatBlockId; e < epochLen; e += total)
            epochDev[e] = flag;
    }
}

/*
DINLINE void ll_load_b128(
    const uint32_t* src, uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3)
{
    asm volatile("" ::: "memory");
#if AITER_GFX1250_HAVE_B128
    union
    {
        llx_v4u  v;
        uint32_t w[4];
    } u;
    u.v = __builtin_amdgcn_global_load_b128((llx_v4u_gptr)src, "");
    o0  = u.w[0];
    o1  = u.w[1];
    o2  = u.w[2];
    o3  = u.w[3];
#else
    o0 = __builtin_nontemporal_load(src + 0);
    o1 = __builtin_nontemporal_load(src + 1);
    o2 = __builtin_nontemporal_load(src + 2);
    o3 = __builtin_nontemporal_load(src + 3);
#endif
}
*/
template <typename T>
__device__ void loadDataFromHBMToReg(
    int group_index, int lane_index,
    int total_group, int last_group_pack_num, uint32_t flag,
    const T* hbm_buffer, opus::vector_t<T, 16 / sizeof(T)> (&dst_reg)[2]
)
{
  using P = opus::vector_t<T, 16 / sizeof(T)>;
  constexpr int pack_per_group = 15;
  if (group_index != total_group - 1)
  {
    // first load
    dst_reg[0] = *(reinterpret_cast<const P*>(hbm_buffer) + group_index * pack_per_group + lane_index);
    // second load
    if (lane_index < 7)
    {
      dst_reg[1] = *(reinterpret_cast<const P*>(hbm_buffer) + group_index * pack_per_group + 8 + lane_index);
    }
    else
    {
#pragma unroll
      for (int i = 0; i < 4; ++i)
      {
        *(reinterpret_cast<uint32_t*>(&dst_reg[1]) + i) = flag;
      }
    }
  }
  else // last group
  {
    // first load
    if (lane_index < last_group_pack_num)
    {
      dst_reg[0] = *(reinterpret_cast<const P*>(hbm_buffer) + group_index * pack_per_group + lane_index);
    }
    // second load
    if (lane_index < last_group_pack_num - 8)
    {
      dst_reg[1] = *(reinterpret_cast<const P*>(hbm_buffer) + group_index * pack_per_group + 8 + lane_index);
    }
    else if (lane_index == 7)
    {
#pragma unroll
      for (int i = 0; i < 4; ++i)
      {
        *(reinterpret_cast<uint32_t*>(&dst_reg[1]) + i) = flag;
      }
    }
    else
    {
#pragma unroll
      for (int i = 0; i < 4; ++i)
      {
        *(reinterpret_cast<uint32_t*>(&dst_reg[1]) + i) = 0;
      }
    }
  }
  if (lane_index == 7)
  {
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
      dst_reg[1][i] = dst_reg[0][4 + i];
      dst_reg[0][4 + i] = dst_reg[1][4 + i];
    }
  }
}

template<typename T>
__device__ void ll128_store_b128(opus::vector_t<T, 16 / sizeof(T)> data, uint32_t* dst)
{
  union
  {
    llx_v4u v;
    opus::vector_t<T, 16 / sizeof(T)> vec;
  } u;
  u.vec = data;
  __builtin_amdgcn_global_store_b128((llx_v4u_gptr)dst, u.v, "");
  asm volatile("" ::: "memory");
}

template <typename T>
__device__ void ll128_load_b128(opus::vector_t<T, 16 / sizeof(T)>& data, uint32_t* src)
{
  asm volatile("" ::: "memory");
  union
  {
    llx_v4u v;
    opus::vector_t<T, 16 / sizeof(T)> vec;
  } u;
  u.v = __builtin_amdgcn_global_load_b128((llx_v4u_gptr)src, "");
  data = u.vec;
}

DINLINE void ll128_check_flag(uint32_t& flag0, uint32_t& flag1, uint32_t* src)
{
  asm volatile("" ::: "memory");
  union
  {
    llx_v4u  v;
    uint32_t w[4];
  } u;
  u.v = __builtin_amdgcn_global_load_b128((llx_v4u_gptr)src, "");
  flag0 = u.w[2];
  flag1 = u.w[3];
}
/*
 * 16B per lane, 128B 8 lane
 * unroll2
 * fir loop: normal load locak HBM
 * sec loop: lane 0~6 load HBM, lane 7 skip
 * reg: bf16[2][8]
 * after 2 loop, lane 0~6 save normal data, lane 7 reg[0][8] save normal data, reg[1][8] null
 * lane 7 reg[1][0:3] = reg[0][4:7], exchange lane 7 reg[:][4:7] to fp32x2
 * lane 7 reg[0][4:7] save flagx2, reg[1][4:7] save flagx2
 * */
// ---------------------------------------------------------------------------
// LL128 unroll1: 8 lanes × 16B, 1 line (128B) per group, 120B payload.
// Lanes 0-6: 16B data. Lane 7: 8B data + 8B flag.
// Phase 2 does 1 flag check per peer (vs 2 in unroll2) → shorter latency chain.
// ---------------------------------------------------------------------------
#define LL128_MAX_BLOCK_NUM 192
template <typename T, int ngpus, int block_size>
__global__ void __launch_bounds__(block_size) ar_ll128_vec_unroll1(
    const T* __restrict__ input,
    T* __restrict__ output,
    T* const* __restrict__ peer_scratch,
    uint32_t* __restrict__ graph_safe_flag,
    int self_rank,
    int size
)
{
  static_assert(sizeof(T) == 2, "unroll1 POC supports 2-byte types only");
  constexpr int pack_size = 16 / sizeof(T); // 8 elems per 16B
  constexpr int half_pack = pack_size / 2;   // 4 elems = 8B
  using P = opus::vector_t<T, pack_size>;
  using A = opus::vector_t<opus::fp32_t, pack_size>;

  constexpr int group_per_block = block_size / 8;
  // 15 × 8B words = 120B payload per group
  constexpr int words_per_group = 15;

  const int total_words = size * (int)sizeof(T) / 8;
  const int total_group = (total_words + words_per_group - 1) / words_per_group;

  const int lane_id  = threadIdx.x % 8;
  const int group_id = threadIdx.x / 8;
  const int g_index  = blockIdx.x * group_per_block + group_id;
  const int stride   = gridDim.x * group_per_block;

  __shared__ uint32_t s_flag;
  const uint32_t flag = ll128EpochBegin(graph_safe_flag, blockIdx.x, s_flag);
  // scratch: bank × rank × group × 32 dwords (128B per group)
  const int rank_stride = total_group * 32; // uint32 units per rank
  const int bank_off    = (int)(flag & 1u) * ngpus * rank_stride;

  const uint64_t* in_w  = reinterpret_cast<const uint64_t*>(input);
  uint64_t*       out_w = reinterpret_cast<uint64_t*>(output);

  // ---- Phase 1: load HBM, store to peers ----
  for (int idx = g_index; idx < total_group; idx += stride)
  {
    const int bw = idx * words_per_group; // base word index
    P reg;

    if (lane_id < 7)
    {
      // 2 words (16B)
      const int w0 = bw + lane_id * 2;
      union { P vec; uint64_t w[2]; } u;
      u.w[0] = (w0     < total_words) ? in_w[w0]     : 0ull;
      u.w[1] = (w0 + 1 < total_words) ? in_w[w0 + 1] : 0ull;
      reg = u.vec;
    }
    else // lane 7: 1 word data (8B) + flag (8B)
    {
      const int w = bw + 14;
      uint32_t tmp[4];
      if (w < total_words)
      {
        uint64_t v = in_w[w];
        tmp[0] = (uint32_t)v;
        tmp[1] = (uint32_t)(v >> 32);
      }
      else
      {
        tmp[0] = 0; tmp[1] = 0;
      }
      tmp[2] = flag;
      tmp[3] = flag;
      union { P vec; uint32_t w[4]; } u;
      u.w[0] = tmp[0]; u.w[1] = tmp[1];
      u.w[2] = tmp[2]; u.w[3] = tmp[3];
      reg = u.vec;
    }

#pragma unroll
    for (int i = 1; i < ngpus; ++i)
    {
      int peer = (self_rank + i) % ngpus;
      uint32_t* dst = reinterpret_cast<uint32_t*>(peer_scratch[peer])
                     + bank_off
                     + self_rank * rank_stride
                     + idx * 32
                     + lane_id * 4;
      ll128_store_b128<T>(reg, dst);
    }
  }

  // ---- Phase 2: poll flag, reduce, write output ----
  uint32_t* my_base = reinterpret_cast<uint32_t*>(peer_scratch[self_rank])
                     + bank_off;

  for (int idx = g_index; idx < total_group; idx += stride)
  {
    const int bw = idx * words_per_group;

    // Self data → fp32 accumulator
    A acc;
    if (lane_id < 7)
    {
      const int w0 = bw + lane_id * 2;
      union { P vec; uint64_t w[2]; } u;
      u.w[0] = (w0     < total_words) ? in_w[w0]     : 0ull;
      u.w[1] = (w0 + 1 < total_words) ? in_w[w0 + 1] : 0ull;
#pragma unroll
      for (int j = 0; j < pack_size; ++j)
        acc[j] = upcast_s(u.vec[j]);
    }
    else
    {
      const int w = bw + 14;
#pragma unroll
      for (int j = 0; j < pack_size; ++j)
        acc[j] = opus::fp32_t(0.0f);
      if (w < total_words)
      {
        uint64_t v = in_w[w];
        uint32_t lo[2] = {(uint32_t)v, (uint32_t)(v >> 32)};
        const T* tp = reinterpret_cast<const T*>(lo);
        for (int j = 0; j < half_pack; ++j)
          acc[j] = upcast_s(tp[j]);
      }
    }

    // Reduce from each peer — ONE flag check per peer
#pragma unroll
    for (int i = 1; i < ngpus; ++i)
    {
      int peer = (self_rank + i) % ngpus;
      uint32_t* slot = my_base
                      + peer * rank_stride
                      + idx * 32;

      // Spin on lane 7's upper 8B (flag)
      uint32_t f0, f1;
      do {
        ll128_check_flag(f0, f1, slot + 7 * 4);
      } while (f0 != flag || f1 != flag);

      P peer_v;
      ll128_load_b128<T>(peer_v, slot + lane_id * 4);

      if (lane_id < 7)
      {
#pragma unroll
        for (int j = 0; j < pack_size; ++j)
          acc[j] += upcast_s(peer_v[j]);
      }
      else // lane 7: lower half is data, upper half is flag (ignore)
      {
        for (int j = 0; j < half_pack; ++j)
          acc[j] += upcast_s(peer_v[j]);
      }
    }

    // Write output
    if (lane_id < 7)
    {
      const int w0 = bw + lane_id * 2;
      P result;
#pragma unroll
      for (int j = 0; j < pack_size; ++j)
        result[j] = downcast_s<T>(acc[j]);
      union { P vec; uint64_t w[2]; } u;
      u.vec = result;
      if (w0     < total_words) out_w[w0]     = u.w[0];
      if (w0 + 1 < total_words) out_w[w0 + 1] = u.w[1];
    }
    else // lane 7: write lower 8B only
    {
      const int w = bw + 14;
      if (w < total_words)
      {
        P result;
        for (int j = 0; j < half_pack; ++j)
          result[j] = downcast_s<T>(acc[j]);
        union { P vec; uint64_t w[2]; } u;
        u.vec = result;
        out_w[w] = u.w[0];
      }
    }
  }

  ll128EpochEnd(graph_safe_flag, blockIdx.x, gridDim.x, LL128_MAX_BLOCK_NUM, flag);
}

template <typename T, int ngpus, int block_size>
__global__ void __launch_bounds__(block_size) ar_ll128_vec_unroll2(
    const T* __restrict__ input,
    T* __restrict__ output,
    T* const* __restrict__ peer_scratch,
    uint32_t* __restrict__ graph_safe_flag,
    int self_rank,
    int size
)
{
  /*
  constexpr int unroll = 2
  constexpr int msg_size = 128;
  constexpr int vec_size = 16;
  constexpr int flag_size = 8;
  constexpr int lane_per_group = msg_size / vec_size; // 8 lane per group
  constexpr int group_per_block = block_size / lane_per_group;
  constexpr int group_size = (msg_size - flag_size) * unroll; // 240B per group
  constexpr int group_per_block = block_size / lane_per_group;
  */
  constexpr int pack_size = 16 / sizeof(T);
  using P = opus::vector_t<T, pack_size>;
  using A = opus::vector_t<opus::fp32_t, pack_size>;

  constexpr int group_per_block = block_size / 8;
  constexpr int pack_per_group = 15;
  constexpr int bytes_per_group = 240;
  constexpr int bytes_per_block = 240 * group_per_block;

  int total_bytes = size * sizeof(T);
  int total_pack = total_bytes / 16;
  int total_group = (total_bytes + bytes_per_group - 1) / bytes_per_group;
  // assert(total_bytes % pack_size, 0);

  int lane_id = threadIdx.x % 8;
  int group_id = threadIdx.x / 8;
  int g_index = blockIdx.x * group_per_block + group_id;
  int stride = gridDim.x * group_per_block;

  int last_group_pack_num = total_pack % 15 == 0 ? 15 : total_pack % 15;

  __shared__ uint32_t s_flag;
  const uint32_t flag = ll128EpochBegin(graph_safe_flag, blockIdx.x, s_flag);
  int bank_offset = (flag & 1u) * 4 * (total_group * 128 * 2 / 4); // int32_t pointer offset

  for (int idx = g_index; idx < total_group; idx += stride)
  {
    P inp_reg[2];
    // load local rank HBM
    loadDataFromHBMToReg<T>(idx, lane_id, total_group, last_group_pack_num, flag, input, inp_reg);
    // cross device store to other 3 rank
#pragma unroll
    for (int i = 1; i < 4; ++i)
    {
      int peer = (self_rank + i) % 4;
      uint32_t* scratch_dst = reinterpret_cast<uint32_t*>(peer_scratch[peer])
                               + bank_offset
                               + self_rank * (total_group * 128 * 2 / 4)
                               + idx * 8 * 2 * 4
                               + lane_id * 4;
      ll128_store_b128<T>(inp_reg[0], scratch_dst);
      ll128_store_b128<T>(inp_reg[1], scratch_dst + 8 * 4);
    }
  }
  uint32_t* scratch_base = reinterpret_cast<uint32_t*>(peer_scratch[self_rank]) + bank_offset;
  for (int idx = g_index; idx < total_group; idx += stride)
  {
    P inp_reg[2];
    loadDataFromHBMToReg<T>(idx, lane_id, total_group, last_group_pack_num, flag, input, inp_reg);
    A reduce_rslt_f32[2];
#pragma unroll
    for (int i = 0; i < pack_size; ++i)
    {
      reduce_rslt_f32[0][i] = upcast_s(inp_reg[0][i]);
      reduce_rslt_f32[1][i] = upcast_s(inp_reg[1][i]);
    }

    // split for loop
    uint32_t* scratch_base1 = reinterpret_cast<uint32_t*>(peer_scratch[self_rank])
                            + bank_offset
                            + ((self_rank + 1) % 4) * (total_group * 128 * 2 / 4)
                            + idx * 8 * 2 * 4;
    uint32_t* scratch_base2 = reinterpret_cast<uint32_t*>(peer_scratch[self_rank])
                            + bank_offset
                            + ((self_rank + 2) % 4) * (total_group * 128 * 2 / 4)
                            + idx * 8 * 2 * 4;
    uint32_t* scratch_base3 = reinterpret_cast<uint32_t*>(peer_scratch[self_rank])
                            + bank_offset
                            + ((self_rank + 3) % 4) * (total_group * 128 * 2 / 4)
                            + idx * 8 * 2 * 4;
    uint32_t* scratch1_flag_addr0 = scratch_base1 + 7 * 4;
    uint32_t* scratch1_flag_addr1 = scratch1_flag_addr0 + 8 * 4;
    uint32_t* scratch2_flag_addr0 = scratch_base2 + 7 * 4;
    uint32_t* scratch2_flag_addr1 = scratch2_flag_addr0 + 8 * 4;
    uint32_t* scratch3_flag_addr0 = scratch_base3 + 7 * 4;
    uint32_t* scratch3_flag_addr1 = scratch3_flag_addr0 + 8 * 4;
    uint32_t s1_f0, s1_f1, s2_f0, s2_f1, s3_f0, s3_f1;
    do
    {
      ll128_check_flag(s1_f0, s1_f1, scratch1_flag_addr0);
      ll128_check_flag(s2_f0, s2_f1, scratch2_flag_addr0);
      ll128_check_flag(s3_f0, s3_f1, scratch3_flag_addr0);
    } while(s1_f0 != flag || s1_f1 != flag || s2_f0 != flag || s2_f1 != flag || s3_f0 != flag || s3_f1 != flag);
    P reduce_elem[3];
    ll128_load_b128<T>(reduce_elem[0], scratch_base1 + lane_id * 4);
    ll128_load_b128<T>(reduce_elem[1], scratch_base2 + lane_id * 4);
    ll128_load_b128<T>(reduce_elem[2], scratch_base3 + lane_id * 4);
#pragma unroll
    for (int i = 0; i < 3; ++i)
    {
#pragma unroll
      for (int j = 0; j < pack_size; ++j)
      {
        reduce_rslt_f32[0][j] += upcast_s(reduce_elem[i][j]);
      }
    }
    uint32_t s1_f2, s1_f3, s2_f2, s2_f3, s3_f2, s3_f3;
    do
    {
      ll128_check_flag(s1_f2, s1_f3, scratch1_flag_addr1);
      ll128_check_flag(s2_f2, s2_f3, scratch2_flag_addr1);
      ll128_check_flag(s3_f2, s3_f3, scratch3_flag_addr1);
    } while(s1_f2 != flag || s1_f3 != flag || s2_f2 != flag || s2_f3 != flag || s3_f2 != flag || s3_f3 != flag);
    ll128_load_b128<T>(reduce_elem[0], scratch_base1 + lane_id * 4 + 8 * 4);
    ll128_load_b128<T>(reduce_elem[1], scratch_base2 + lane_id * 4 + 8 * 4);
    ll128_load_b128<T>(reduce_elem[2], scratch_base3 + lane_id * 4 + 8 * 4);
#pragma unroll
    for (int i = 0; i < 3; ++i)
    {
#pragma unroll
      for (int j = 0; j < pack_size; ++j)
      {
        reduce_rslt_f32[1][j] += upcast_s(reduce_elem[i][j]);
      }
    }
    /*
    // wait-any
    uint32_t* scratch_base[3];
#pragma unroll
    for (int i = 0; i < 3; ++i)
    {
      int peer = (self_rank + i + 1) % 4;
      scratch_base[i] = reinterpret_cast<uint32_t*>(peer_scratch[self_rank]) + bank_offset + peer * (total_group * 128 * 2 / 4) + idx * 8 * 2 * 4;
    }
    uint32_t* scratch_flag_addr[6];
#pragma unroll
    for (int i = 0; i < 3; ++i)
    {
      scratch_flag_addr[2 * i] = scratch_base[i] + 7 * 4;
      scratch_flag_addr[2 * i + 1] = scratch_flag_addr[2 * i] + 8 * 4;
    }
    int remaining = 2 * (ngpus - 1); // 6
    bool done[6] = {false, false, false, false, false, false};
    while (remaining)
    {
#pragma unroll
      for (int i = 0; i < 3; ++i)
      {
        uint32_t f0, f1;
        if (done[2 * i]) continue;
        ll128_check_flag(f0, f1, scratch_flag_addr[2 * i]);
        if (f0 == flag && f1 == flag)
        {
          P reduce_elem;
          ll128_load_b128<T>(reduce_elem, scratch_base[i] + lane_id * 4);
#pragma unroll
          for (int j = 0; j < pack_size; ++j)
          {
            reduce_rslt_f32[0][j] += upcast_s(reduce_elem[j]);
          }
          done[2 * i] = true;
          --remaining;
        }
      }
#pragma unroll
      for(int i = 0; i < 3; ++i)
      {
        uint32_t f0, f1;
        if (done[2 * i + 1]) continue;
        ll128_check_flag(f0, f1, scratch_flag_addr[2 * i + 1]);
        if (f0 == flag && f1 == flag)
        {
          P reduce_elem;
          ll128_load_b128<T>(reduce_elem, scratch_base[i] + lane_id * 4 + 8 * 4);
#pragma unroll
          for (int j = 0; j < pack_size; ++j)
          {
            reduce_rslt_f32[1][j] += upcast_s(reduce_elem[j]);
          }
          done[2 * i + 1] = true;
          --remaining;
        }
      }
    }
    */
    /*
    // origin method
#pragma unroll
    for (int i = 1; i < 4; ++i)
    {
      int peer = (self_rank + i) % 4;
      uint32_t* scratch_base = reinterpret_cast<uint32_t*>(peer_scratch[self_rank])
                              + bank_offset
                              + peer * (total_group * 128 * 2 / 4)
                              + idx * 8 * 2 * 4;
      uint32_t* scratch_flag_addr0 = scratch_base + 7 * 4;
      uint32_t* scratch_flag_addr1 = scratch_flag_addr0 + 8 * 4;
      uint32_t flag0, flag1, flag2, flag3;
      do
      {
        ll128_check_flag(flag0, flag1, scratch_flag_addr0);
      } while(flag0 != flag || flag1 != flag);
      P reduce_elem;
      ll128_load_b128<T>(reduce_elem, scratch_base + lane_id * 4);
#pragma unroll
      for (int j = 0; j < pack_size; ++j)
      {
        reduce_rslt_f32[0][j] += upcast_s(reduce_elem[j]);
      }
      do
      {
        ll128_check_flag(flag2, flag3, scratch_flag_addr1);
      } while(flag2 != flag || flag3 != flag);
      ll128_load_b128<T>(reduce_elem, scratch_base + lane_id * 4 + 8 * 4);
#pragma unroll
      for (int j = 0; j < pack_size; ++j)
      {
        reduce_rslt_f32[1][j] += upcast_s(reduce_elem[j]);
      }
    }
    */

    P reduce_rslt[2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
    {
#pragma unroll
      for (int j = 0; j < pack_size; ++j)
      {
        reduce_rslt[i][j] = downcast_s<T>(reduce_rslt_f32[i][j]);
      }
    }
    if (lane_id == 7)
    {
#pragma unroll
      for (int i = 0; i < pack_size / 2; ++i)
      {
        reduce_rslt[0][pack_size / 2 + i] = reduce_rslt[1][i];
      }
    }
    bool is_last_group = (idx == total_group - 1);
    if (!is_last_group || lane_id < last_group_pack_num)
    {
      *(reinterpret_cast<P*>(output) + idx * pack_per_group + lane_id) = reduce_rslt[0];
    }
    if (lane_id != 7 && (!is_last_group || lane_id + 8 < last_group_pack_num))
    {
      *(reinterpret_cast<P*>(output) + idx * pack_per_group + lane_id + 8) = reduce_rslt[1];
    }
  }
  ll128EpochEnd(graph_safe_flag, blockIdx.x, gridDim.x, LL128_MAX_BLOCK_NUM, flag);
}

// ---------------------------------------------------------------------------
// LL128 unroll2 last-flag-only variant: identical to ar_ll128_vec_unroll2 but
// Phase 2 only polls line 1's flag (the last store). If gfx1250 system-scope
// stores across XGMI preserve per-lane program order, line 0's data is
// guaranteed visible once line 1's flag is seen. Experimental — run the bench
// and check the err column to validate.
// ---------------------------------------------------------------------------
template <typename T, int ngpus, int block_size>
__global__ void __launch_bounds__(block_size) ar_ll128_vec_unroll2_lastflag(
    const T* __restrict__ input,
    T* __restrict__ output,
    T* const* __restrict__ peer_scratch,
    uint32_t* __restrict__ graph_safe_flag,
    int self_rank,
    int size
)
{
  static_assert(sizeof(T) == 2, "unroll2 POC supports 2-byte types only");
  constexpr int pack_size = 16 / sizeof(T);
  using P = opus::vector_t<T, pack_size>;
  using A = opus::vector_t<opus::fp32_t, pack_size>;

  constexpr int group_per_block = block_size / 8;
  constexpr int pack_per_group = 15;
  constexpr int bytes_per_group = 240;

  int total_bytes = size * sizeof(T);
  int total_pack = total_bytes / 16;
  int total_group = (total_bytes + bytes_per_group - 1) / bytes_per_group;

  int lane_id = threadIdx.x % 8;
  int group_id = threadIdx.x / 8;
  int g_index = blockIdx.x * group_per_block + group_id;
  int stride = gridDim.x * group_per_block;

  int last_group_pack_num = total_pack % 15 == 0 ? 15 : total_pack % 15;

  __shared__ uint32_t s_flag;
  const uint32_t flag = ll128EpochBegin(graph_safe_flag, blockIdx.x, s_flag);
  int bank_offset = (flag & 1u) * 4 * (total_group * 128 * 2 / 4);

  // ---- Phase 1: identical to unroll2 ----
  for (int idx = g_index; idx < total_group; idx += stride)
  {
    P inp_reg[2];
    loadDataFromHBMToReg<T>(idx, lane_id, total_group, last_group_pack_num, flag, input, inp_reg);
#pragma unroll
    for (int i = 1; i < 4; ++i)
    {
      int peer = (self_rank + i) % 4;
      uint32_t* scratch_dst = reinterpret_cast<uint32_t*>(peer_scratch[peer])
                               + bank_offset
                               + self_rank * (total_group * 128 * 2 / 4)
                               + idx * 8 * 2 * 4
                               + lane_id * 4;
      ll128_store_b128<T>(inp_reg[0], scratch_dst);
      ll128_store_b128<T>(inp_reg[1], scratch_dst + 8 * 4);
    }
  }

  // ---- Phase 2: only poll line 1's flag, then load both lines ----
  for (int idx = g_index; idx < total_group; idx += stride)
  {
    P inp_reg[2];
    loadDataFromHBMToReg<T>(idx, lane_id, total_group, last_group_pack_num, flag, input, inp_reg);
    A reduce_rslt_f32[2];
#pragma unroll
    for (int i = 0; i < pack_size; ++i)
    {
      reduce_rslt_f32[0][i] = upcast_s(inp_reg[0][i]);
      reduce_rslt_f32[1][i] = upcast_s(inp_reg[1][i]);
    }
#pragma unroll
    for (int i = 1; i < 4; ++i)
    {
      int peer = (self_rank + i) % 4;
      uint32_t* peer_slot = reinterpret_cast<uint32_t*>(peer_scratch[self_rank])
                              + bank_offset
                              + peer * (total_group * 128 * 2 / 4)
                              + idx * 8 * 2 * 4;
      // Only poll line 1's flag (the last written line).
      uint32_t* scratch_flag_addr1 = peer_slot + 7 * 4 + 8 * 4;
      uint32_t flag2, flag3;
      do
      {
        ll128_check_flag(flag2, flag3, scratch_flag_addr1);
      } while(flag2 != flag || flag3 != flag);

      P reduce_elem;
      ll128_load_b128<T>(reduce_elem, peer_slot + lane_id * 4);
#pragma unroll
      for (int j = 0; j < pack_size; ++j)
        reduce_rslt_f32[0][j] += upcast_s(reduce_elem[j]);

      ll128_load_b128<T>(reduce_elem, peer_slot + lane_id * 4 + 8 * 4);
#pragma unroll
      for (int j = 0; j < pack_size; ++j)
        reduce_rslt_f32[1][j] += upcast_s(reduce_elem[j]);
    }
    P reduce_rslt[2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
    {
#pragma unroll
      for (int j = 0; j < pack_size; ++j)
        reduce_rslt[i][j] = downcast_s<T>(reduce_rslt_f32[i][j]);
    }
    if (lane_id == 7)
    {
#pragma unroll
      for (int i = 0; i < pack_size / 2; ++i)
        reduce_rslt[0][pack_size / 2 + i] = reduce_rslt[1][i];
    }
    bool is_last_group = (idx == total_group - 1);
    if (!is_last_group || lane_id < last_group_pack_num)
      *(reinterpret_cast<P*>(output) + idx * pack_per_group + lane_id) = reduce_rslt[0];
    if (lane_id != 7 && (!is_last_group || lane_id + 8 < last_group_pack_num))
      *(reinterpret_cast<P*>(output) + idx * pack_per_group + lane_id + 8) = reduce_rslt[1];
  }
  ll128EpochEnd(graph_safe_flag, blockIdx.x, gridDim.x, LL128_MAX_BLOCK_NUM, flag);
}

// ---------------------------------------------------------------------------
// LL128 unroll4: 8 lanes × 16B, 4 lines (512B) per group, 480B payload.
// Extends unroll2 to process 4 lines per group iteration. Lanes 0-6: 16B data
// in all 4 lines. Lane 7: lines 0,2 = 8B data + 8B flag; lines 1,3 = 8B data
// (overflow from lines 0,2 lane 7) + 8B flag.
// Phase 2 does 4 flag checks per peer. Data/flag swap pattern applied twice
// (pair 0-1 and pair 2-3).
// ---------------------------------------------------------------------------
template <typename T>
__device__ void loadDataFromHBMToReg4(
    int group_index, int lane_index,
    int total_group, int last_group_pack_num, uint32_t flag,
    const T* hbm_buffer, opus::vector_t<T, 16 / sizeof(T)> (&dst_reg)[4]
)
{
  using P = opus::vector_t<T, 16 / sizeof(T)>;
  constexpr int pack_per_group = 30;

  auto load_pack = [&](int pack_idx) -> P {
    return *(reinterpret_cast<const P*>(hbm_buffer) + pack_idx);
  };

  auto fill_flag = [&](P& r) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      *(reinterpret_cast<uint32_t*>(&r) + i) = flag;
  };

  auto fill_zero = [&](P& r) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      *(reinterpret_cast<uint32_t*>(&r) + i) = 0;
  };

  int base = group_index * pack_per_group;
  bool is_last = (group_index == total_group - 1);

  // Load 0: lanes 0-7 read [base + lane_id], 8 packs
  if (!is_last || lane_index < last_group_pack_num)
    dst_reg[0] = load_pack(base + lane_index);
  else
    fill_zero(dst_reg[0]);

  // Load 1: lanes 0-6 read [base + 8 + lane_id], lane 7 fills flag
  if (lane_index < 7)
  {
    int pk = 8 + lane_index;
    if (!is_last || pk < last_group_pack_num)
      dst_reg[1] = load_pack(base + pk);
    else
      fill_zero(dst_reg[1]);
  }
  else
  {
    fill_flag(dst_reg[1]);
  }

  // Load 2: lanes 0-7 read [base + 15 + lane_id], 8 packs
  {
    int pk = 15 + lane_index;
    if (!is_last || pk < last_group_pack_num)
      dst_reg[2] = load_pack(base + pk);
    else
      fill_zero(dst_reg[2]);
  }

  // Load 3: lanes 0-6 read [base + 23 + lane_id], lane 7 fills flag
  if (lane_index < 7)
  {
    int pk = 23 + lane_index;
    if (!is_last || pk < last_group_pack_num)
      dst_reg[3] = load_pack(base + pk);
    else
      fill_zero(dst_reg[3]);
  }
  else
  {
    fill_flag(dst_reg[3]);
  }

  // Lane 7 data/flag swap: pair (0,1) and pair (2,3)
  if (lane_index == 7)
  {
    // Pair 0-1: reg[1][0:3] = reg[0][4:7], reg[0][4:7] = reg[1][4:7] (flag)
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
      dst_reg[1][i] = dst_reg[0][4 + i];
      dst_reg[0][4 + i] = dst_reg[1][4 + i];
    }
    // Pair 2-3: reg[3][0:3] = reg[2][4:7], reg[2][4:7] = reg[3][4:7] (flag)
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
      dst_reg[3][i] = dst_reg[2][4 + i];
      dst_reg[2][4 + i] = dst_reg[3][4 + i];
    }
  }
}

template <typename T, int ngpus, int block_size>
__global__ void __launch_bounds__(block_size) ar_ll128_vec_unroll4(
    const T* __restrict__ input,
    T* __restrict__ output,
    T* const* __restrict__ peer_scratch,
    uint32_t* __restrict__ graph_safe_flag,
    int self_rank,
    int size
)
{
  static_assert(sizeof(T) == 2, "unroll4 POC supports 2-byte types only");
  constexpr int pack_size = 16 / sizeof(T); // 8 elems per 16B
  constexpr int half_pack = pack_size / 2;   // 4 elems = 8B
  using P = opus::vector_t<T, pack_size>;
  using A = opus::vector_t<opus::fp32_t, pack_size>;

  constexpr int group_per_block = block_size / 8;
  constexpr int pack_per_group = 30;
  constexpr int bytes_per_group = 480;

  int total_bytes = size * (int)sizeof(T);
  int total_pack = total_bytes / 16;
  int total_group = (total_bytes + bytes_per_group - 1) / bytes_per_group;

  int lane_id = threadIdx.x % 8;
  int group_id = threadIdx.x / 8;
  int g_index = blockIdx.x * group_per_block + group_id;
  int stride = gridDim.x * group_per_block;

  int last_group_pack_num = total_pack % pack_per_group == 0 ? pack_per_group : total_pack % pack_per_group;

  __shared__ uint32_t s_flag;
  const uint32_t flag = ll128EpochBegin(graph_safe_flag, blockIdx.x, s_flag);
  // Each group uses 4 lines × 128B = 512B = 128 uint32_t in scratch
  int bank_offset = (flag & 1u) * 4 * (total_group * 128 * 4 / 4); // int32_t pointer offset

  // ---- Phase 1: load HBM, store to peers ----
  for (int idx = g_index; idx < total_group; idx += stride)
  {
    P inp_reg[4];
    loadDataFromHBMToReg4<T>(idx, lane_id, total_group, last_group_pack_num, flag, input, inp_reg);

#pragma unroll
    for (int i = 1; i < 4; ++i)
    {
      int peer = (self_rank + i) % 4;
      uint32_t* scratch_dst = reinterpret_cast<uint32_t*>(peer_scratch[peer])
                               + bank_offset
                               + self_rank * (total_group * 128 * 4 / 4)
                               + idx * 8 * 4 * 4
                               + lane_id * 4;
      ll128_store_b128<T>(inp_reg[0], scratch_dst);
      ll128_store_b128<T>(inp_reg[1], scratch_dst + 8 * 4);
      ll128_store_b128<T>(inp_reg[2], scratch_dst + 16 * 4);
      ll128_store_b128<T>(inp_reg[3], scratch_dst + 24 * 4);
    }
  }

  // ---- Phase 2: poll flags, reduce, write output ----
  uint32_t* scratch_base = reinterpret_cast<uint32_t*>(peer_scratch[self_rank]) + bank_offset;
  for (int idx = g_index; idx < total_group; idx += stride)
  {
    P inp_reg[4];
    loadDataFromHBMToReg4<T>(idx, lane_id, total_group, last_group_pack_num, flag, input, inp_reg);
    A reduce_rslt_f32[4];
#pragma unroll
    for (int u = 0; u < 4; ++u)
    {
#pragma unroll
      for (int i = 0; i < pack_size; ++i)
      {
        reduce_rslt_f32[u][i] = upcast_s(inp_reg[u][i]);
      }
    }

#pragma unroll
    for (int i = 1; i < 4; ++i)
    {
      int peer = (self_rank + i) % 4;
      uint32_t* scratch_peer = reinterpret_cast<uint32_t*>(peer_scratch[self_rank])
                              + bank_offset
                              + peer * (total_group * 128 * 4 / 4)
                              + idx * 8 * 4 * 4;

      // Poll and reduce 4 lines
      // Line 0: flag at lane 7 of line 0
      uint32_t* flag_addr0 = scratch_peer + 7 * 4;
      uint32_t f0, f1;
      do {
        ll128_check_flag(f0, f1, flag_addr0);
      } while(f0 != flag || f1 != flag);
      P reduce_elem;
      ll128_load_b128<T>(reduce_elem, scratch_peer + lane_id * 4);
#pragma unroll
      for (int j = 0; j < pack_size; ++j)
        reduce_rslt_f32[0][j] += upcast_s(reduce_elem[j]);

      // Line 1: flag at lane 7 of line 1
      uint32_t* flag_addr1 = scratch_peer + 8 * 4 + 7 * 4;
      do {
        ll128_check_flag(f0, f1, flag_addr1);
      } while(f0 != flag || f1 != flag);
      ll128_load_b128<T>(reduce_elem, scratch_peer + 8 * 4 + lane_id * 4);
#pragma unroll
      for (int j = 0; j < pack_size; ++j)
        reduce_rslt_f32[1][j] += upcast_s(reduce_elem[j]);

      // Line 2: flag at lane 7 of line 2
      uint32_t* flag_addr2 = scratch_peer + 16 * 4 + 7 * 4;
      do {
        ll128_check_flag(f0, f1, flag_addr2);
      } while(f0 != flag || f1 != flag);
      ll128_load_b128<T>(reduce_elem, scratch_peer + 16 * 4 + lane_id * 4);
#pragma unroll
      for (int j = 0; j < pack_size; ++j)
        reduce_rslt_f32[2][j] += upcast_s(reduce_elem[j]);

      // Line 3: flag at lane 7 of line 3
      uint32_t* flag_addr3 = scratch_peer + 24 * 4 + 7 * 4;
      do {
        ll128_check_flag(f0, f1, flag_addr3);
      } while(f0 != flag || f1 != flag);
      ll128_load_b128<T>(reduce_elem, scratch_peer + 24 * 4 + lane_id * 4);
#pragma unroll
      for (int j = 0; j < pack_size; ++j)
        reduce_rslt_f32[3][j] += upcast_s(reduce_elem[j]);
    }

    // Downcast and write output
    P reduce_rslt[4];
#pragma unroll
    for (int u = 0; u < 4; ++u)
    {
#pragma unroll
      for (int j = 0; j < pack_size; ++j)
        reduce_rslt[u][j] = downcast_s<T>(reduce_rslt_f32[u][j]);
    }

    // Lane 7 reverse swap: pair (0,1) and pair (2,3)
    if (lane_id == 7)
    {
#pragma unroll
      for (int i = 0; i < half_pack; ++i)
        reduce_rslt[0][half_pack + i] = reduce_rslt[1][i];
#pragma unroll
      for (int i = 0; i < half_pack; ++i)
        reduce_rslt[2][half_pack + i] = reduce_rslt[3][i];
    }

    bool is_last_group = (idx == total_group - 1);
    // Write line 0 data (all lanes for normal groups, bounded for last)
    if (!is_last_group || lane_id < last_group_pack_num)
      *(reinterpret_cast<P*>(output) + idx * pack_per_group + lane_id) = reduce_rslt[0];

    // Write line 1 data (lanes 0-6 only, offset +8)
    if (lane_id != 7 && (!is_last_group || lane_id + 8 < last_group_pack_num))
      *(reinterpret_cast<P*>(output) + idx * pack_per_group + lane_id + 8) = reduce_rslt[1];

    // Write line 2 data (all lanes, offset +15)
    {
      int pk = 15 + lane_id;
      if (!is_last_group || pk < last_group_pack_num)
        *(reinterpret_cast<P*>(output) + idx * pack_per_group + pk) = reduce_rslt[2];
    }

    // Write line 3 data (lanes 0-6 only, offset +23)
    if (lane_id != 7)
    {
      int pk = 23 + lane_id;
      if (!is_last_group || pk < last_group_pack_num)
        *(reinterpret_cast<P*>(output) + idx * pack_per_group + pk) = reduce_rslt[3];
    }
  }
  ll128EpochEnd(graph_safe_flag, blockIdx.x, gridDim.x, LL128_MAX_BLOCK_NUM, flag);
}

// ---------------------------------------------------------------------------
// Separated-flag unroll4 allreduce (1-shot, per-thread, no group structure)
// ---------------------------------------------------------------------------
// Each thread independently loads 4 × 16B from HBM, writes 4 data stores +
// 1 flag store to each peer's scratch. Data and flag occupy separate regions
// in scratch. Block-coalesced access: within each unroll, blockDim consecutive
// threads access blockDim consecutive 16B packs.
//
// Phase 2 batch-polls all peers' flags in one spin loop (ILP), then loads
// and reduces all data. Relies on UC system-scope stores being delivered
// in program order (validated empirically on gfx1250 XGMI).
//
// Scratch layout per rank per bank:
//   [data: totalPacks × 16B][flag: totalPacks/4 × 16B]
//
// Payload efficiency: 512B data / 528B scratch = 96.97%
// Poll count: 1 spin loop checking ngpus-1 flags (vs 2×(ngpus-1) for unroll2)
//
// Requires: totalPacks % (blockDim × UNROLL) == 0 (launcher enforces).
// POC: 4 ranks, 2-byte dtypes only.

template <typename T, int ngpus, int block_size, int UNROLL = 4>
__global__ void __launch_bounds__(block_size) ar_flaglast(
    const T* __restrict__ input,
    T* __restrict__ output,
    T* const* __restrict__ peer_scratch,
    uint32_t* __restrict__ graph_safe_flag,
    int self_rank,
    int size
)
{
  static_assert(sizeof(T) == 2, "flaglast POC supports 2-byte types only");
  constexpr int unroll     = UNROLL;
  constexpr int pack_elems = 16 / sizeof(T); // 8 for bf16/fp16
  using P = opus::vector_t<T, pack_elems>;
  using A = opus::vector_t<opus::fp32_t, pack_elems>;

  const int total_packs = (size * (int)sizeof(T)) / 16;
  const int total_flags = total_packs / unroll;

  // Scratch addressing (uint32_t units): per rank = data + flag region
  const int rank_stride = (total_packs + total_flags) * 4;
  const int flag_off    = total_packs * 4;

  __shared__ uint32_t s_flag;
  const uint32_t flag = ll128EpochBegin(graph_safe_flag, blockIdx.x, s_flag);
  const int bank_off = (int)(flag & 1u) * ngpus * rank_stride;

  const P* inp = reinterpret_cast<const P*>(input);

  const int block_chunk = block_size * unroll;

  // Pre-compute peer scratch bases for phase 2 reads (from own scratch)
  uint32_t* peer_src[ngpus];
#pragma unroll
  for (int r = 1; r < ngpus; ++r)
  {
    int peer = (self_rank + r) % ngpus;
    peer_src[r] = reinterpret_cast<uint32_t*>(peer_scratch[self_rank])
                 + bank_off + peer * rank_stride;
  }

  // ---- Phase 1: store 4×data + 1×flag to each peer ----
  for (int base = blockIdx.x * block_chunk; base < total_packs;
       base += gridDim.x * block_chunk)
  {
    P dreg[unroll];
#pragma unroll
    for (int u = 0; u < unroll; ++u)
      dreg[u] = inp[base + u * block_size + threadIdx.x];

#pragma unroll
    for (int r = 1; r < ngpus; ++r)
    {
      int peer = (self_rank + r) % ngpus;
      uint32_t* dst = reinterpret_cast<uint32_t*>(peer_scratch[peer])
                     + bank_off + self_rank * rank_stride;

#pragma unroll
      for (int u = 0; u < unroll; ++u)
      {
        int pk = base + u * block_size + threadIdx.x;
        ll128_store_b128<T>(dreg[u], dst + pk * 4);
      }

      int fi = base / unroll + threadIdx.x;
      ll_store_b128(dst + flag_off + fi * 4, flag, flag, flag, flag);
    }
  }

  // ---- Phase 2: batch-poll all peers' flags, load data, reduce ----
  for (int base = blockIdx.x * block_chunk; base < total_packs;
       base += gridDim.x * block_chunk)
  {
    // Self data → fp32 accumulator
    A acc[unroll];
#pragma unroll
    for (int u = 0; u < unroll; ++u)
    {
      P self_data = inp[base + u * block_size + threadIdx.x];
#pragma unroll
      for (int j = 0; j < pack_elems; ++j)
        acc[u][j] = upcast_s(self_data[j]);
    }

    int fi = base / unroll + threadIdx.x;

    // Batch poll: spin until ALL peers' flags are ready.
    // Independent b128 loads → HW can issue in parallel (ILP).
    {
      bool not_ready;
      do {
        not_ready = false;
#pragma unroll
        for (int r = 1; r < ngpus; ++r)
        {
          uint32_t f0, f1, f2, f3;
          ll_load_b128(peer_src[r] + flag_off + fi * 4, f0, f1, f2, f3);
          not_ready |= (f0 != flag);
        }
      } while (not_ready);
    }

    // All peers ready — load data and reduce
#pragma unroll
    for (int r = 1; r < ngpus; ++r)
    {
#pragma unroll
      for (int u = 0; u < unroll; ++u)
      {
        int pk = base + u * block_size + threadIdx.x;
        P peer_data;
        ll128_load_b128<T>(peer_data, peer_src[r] + pk * 4);
#pragma unroll
        for (int j = 0; j < pack_elems; ++j)
          acc[u][j] += upcast_s(peer_data[j]);
      }
    }

    // Write output
    P* out = reinterpret_cast<P*>(output);
#pragma unroll
    for (int u = 0; u < unroll; ++u)
    {
      P result;
#pragma unroll
      for (int j = 0; j < pack_elems; ++j)
        result[j] = downcast_s<T>(acc[u][j]);
      out[base + u * block_size + threadIdx.x] = result;
    }
  }

  ll128EpochEnd(graph_safe_flag, blockIdx.x, gridDim.x, LL128_MAX_BLOCK_NUM, flag);
}

// ---------------------------------------------------------------------------
// Separated-flag 2-shot allreduce (fused reduce-scatter + allgather)
// ---------------------------------------------------------------------------
// Same per-thread separated-flag pattern as ar_flaglast, applied in two phases.
// Cross-GPU traffic = 2 × (N-1)/N × msg (half of 1-shot for 4 GPUs).
// Reuses the same scratch allocation as the 1-shot variant.
//
// Requires: totalPacks % (ngpus × blockDim × UNROLL) == 0 (launcher enforces).

template <typename T, int ngpus, int block_size, int UNROLL = 4>
__global__ void __launch_bounds__(block_size) ar_flaglast_2shot(
    const T* __restrict__ input,
    T* __restrict__ output,
    T* const* __restrict__ peer_scratch,
    uint32_t* __restrict__ graph_safe_flag,
    int self_rank,
    int size
)
{
  static_assert(sizeof(T) == 2, "flaglast POC supports 2-byte types only");
  constexpr int unroll     = UNROLL;
  constexpr int pack_elems = 16 / sizeof(T);
  using P = opus::vector_t<T, pack_elems>;
  using A = opus::vector_t<opus::fp32_t, pack_elems>;

  const int total_packs = (size * (int)sizeof(T)) / 16;
  const int chunk_packs = total_packs / ngpus;
  const int chunk_flags = chunk_packs / unroll;

  const int rank_stride = (chunk_packs + chunk_flags) * 4; // uint32 per rank
  const int flag_off    = chunk_packs * 4;

  const int block_chunk = block_size * unroll;

  const P* inp = reinterpret_cast<const P*>(input);

  // ======== Phase 1: Reduce-Scatter (epoch RS) ========
  __shared__ uint32_t s_flag_rs;
  const uint32_t flagRS = ll128EpochBegin(graph_safe_flag, blockIdx.x, s_flag_rs);
  const int bank_off_rs = (int)(flagRS & 1u) * ngpus * rank_stride;

  // RS publish: push each peer's chunk to that peer's scratch
#pragma unroll
  for (int r = 1; r < ngpus; ++r)
  {
    int peer = (self_rank + r) % ngpus;
    int peer_chunk_pk = peer * chunk_packs; // offset in input (pack units)
    uint32_t* dst = reinterpret_cast<uint32_t*>(peer_scratch[peer])
                   + bank_off_rs + self_rank * rank_stride;

    for (int base = blockIdx.x * block_chunk; base < chunk_packs;
         base += gridDim.x * block_chunk)
    {
      P dreg[unroll];
#pragma unroll
      for (int u = 0; u < unroll; ++u)
        dreg[u] = inp[peer_chunk_pk + base + u * block_size + threadIdx.x];

#pragma unroll
      for (int u = 0; u < unroll; ++u)
      {
        int pk = base + u * block_size + threadIdx.x;
        ll128_store_b128<T>(dreg[u], dst + pk * 4);
      }

      int fi = base / unroll + threadIdx.x;
      ll_store_b128(dst + flag_off + fi * 4, flagRS, flagRS, flagRS, flagRS);
    }
  }

  // RS reduce: poll own scratch, reduce with self, write to recvbuff
  int my_chunk_pk = self_rank * chunk_packs;

  // Pre-compute peer src pointers
  uint32_t* rs_src[ngpus];
#pragma unroll
  for (int r = 1; r < ngpus; ++r)
  {
    int peer = (self_rank + r) % ngpus;
    rs_src[r] = reinterpret_cast<uint32_t*>(peer_scratch[self_rank])
               + bank_off_rs + peer * rank_stride;
  }

  for (int base = blockIdx.x * block_chunk; base < chunk_packs;
       base += gridDim.x * block_chunk)
  {
    A acc[unroll];
#pragma unroll
    for (int u = 0; u < unroll; ++u)
    {
      P self_data = inp[my_chunk_pk + base + u * block_size + threadIdx.x];
#pragma unroll
      for (int j = 0; j < pack_elems; ++j)
        acc[u][j] = upcast_s(self_data[j]);
    }

    int fi = base / unroll + threadIdx.x;

    // Batch poll all peers' RS flags
    {
      bool not_ready;
      do {
        not_ready = false;
#pragma unroll
        for (int r = 1; r < ngpus; ++r)
        {
          uint32_t f0, f1, f2, f3;
          ll_load_b128(rs_src[r] + flag_off + fi * 4, f0, f1, f2, f3);
          not_ready |= (f0 != flagRS);
        }
      } while (not_ready);
    }

#pragma unroll
    for (int r = 1; r < ngpus; ++r)
    {
#pragma unroll
      for (int u = 0; u < unroll; ++u)
      {
        int pk = base + u * block_size + threadIdx.x;
        P peer_data;
        ll128_load_b128<T>(peer_data, rs_src[r] + pk * 4);
#pragma unroll
        for (int j = 0; j < pack_elems; ++j)
          acc[u][j] += upcast_s(peer_data[j]);
      }
    }

    P* out = reinterpret_cast<P*>(output);
#pragma unroll
    for (int u = 0; u < unroll; ++u)
    {
      P result;
#pragma unroll
      for (int j = 0; j < pack_elems; ++j)
        result[j] = downcast_s<T>(acc[u][j]);
      out[my_chunk_pk + base + u * block_size + threadIdx.x] = result;
    }
  }

  // Transition RS → AG
  if (threadIdx.x == 0)
    graph_safe_flag[blockIdx.x] = flagRS;
  __syncthreads();

  // ======== Phase 2: AllGather (epoch AG) ========
  __shared__ uint32_t s_flag_ag;
  const uint32_t flagAG = ll128EpochBegin(graph_safe_flag, blockIdx.x, s_flag_ag);
  const int bank_off_ag = (int)(flagAG & 1u) * ngpus * rank_stride;

  // AG publish: push my reduced chunk to each peer's scratch
  const P* my_reduced = reinterpret_cast<const P*>(output) + my_chunk_pk;

#pragma unroll
  for (int r = 1; r < ngpus; ++r)
  {
    int peer = (self_rank + r) % ngpus;
    uint32_t* dst = reinterpret_cast<uint32_t*>(peer_scratch[peer])
                   + bank_off_ag + self_rank * rank_stride;

    for (int base = blockIdx.x * block_chunk; base < chunk_packs;
         base += gridDim.x * block_chunk)
    {
      P dreg[unroll];
#pragma unroll
      for (int u = 0; u < unroll; ++u)
        dreg[u] = my_reduced[base + u * block_size + threadIdx.x];

#pragma unroll
      for (int u = 0; u < unroll; ++u)
      {
        int pk = base + u * block_size + threadIdx.x;
        ll128_store_b128<T>(dreg[u], dst + pk * 4);
      }

      int fi = base / unroll + threadIdx.x;
      ll_store_b128(dst + flag_off + fi * 4, flagAG, flagAG, flagAG, flagAG);
    }
  }

  // AG gather: poll own scratch, copy each peer's chunk to recvbuff
  uint32_t* ag_src[ngpus];
#pragma unroll
  for (int r = 1; r < ngpus; ++r)
  {
    int peer = (self_rank + r) % ngpus;
    ag_src[r] = reinterpret_cast<uint32_t*>(peer_scratch[self_rank])
               + bank_off_ag + peer * rank_stride;
  }

  for (int base = blockIdx.x * block_chunk; base < chunk_packs;
       base += gridDim.x * block_chunk)
  {
    int fi = base / unroll + threadIdx.x;

    // Batch poll all peers' AG flags
    {
      bool not_ready;
      do {
        not_ready = false;
#pragma unroll
        for (int r = 1; r < ngpus; ++r)
        {
          uint32_t f0, f1, f2, f3;
          ll_load_b128(ag_src[r] + flag_off + fi * 4, f0, f1, f2, f3);
          not_ready |= (f0 != flagAG);
        }
      } while (not_ready);
    }

    // Copy each peer's chunk to recvbuff
    P* out = reinterpret_cast<P*>(output);
#pragma unroll
    for (int r = 1; r < ngpus; ++r)
    {
      int peer = (self_rank + r) % ngpus;
      int peer_chunk_pk = peer * chunk_packs;
#pragma unroll
      for (int u = 0; u < unroll; ++u)
      {
        int pk = base + u * block_size + threadIdx.x;
        P peer_data;
        ll128_load_b128<T>(peer_data, ag_src[r] + pk * 4);
        out[peer_chunk_pk + base + u * block_size + threadIdx.x] = peer_data;
      }
    }
  }

  ll128EpochEnd(graph_safe_flag, blockIdx.x, gridDim.x, LL128_MAX_BLOCK_NUM, flagAG);
}

// ---- LL128 flat all-reduce kernel ----
// Exact algorithmic port of rccl ddaAllReduceFlatLL128: 16-lane groups over
// 128B lines, two-phase publish+reduce, flag-last unfenced ordering.
// Memory ops use aiter nontemporal global-AS load/store instead of atomics.
template <typename T, int ngpus>
__global__ void __launch_bounds__(1024) ar_ll128_gfx1250(
    T* const* __restrict__ peerScratch,
    T* __restrict__ recvbuff,
    const T* __restrict__ sendbuff,
    size_t count,
    int selfRank,
    uint32_t* __restrict__ epochDev,
    int epochLen,
    size_t slotStrideLines)
{
    const size_t bytes    = count * sizeof(T);
    const size_t nWords   = bytes >> 3;
    const size_t numLines = ll128NumLines(nWords);
    const size_t slot     = slotStrideLines;

    const int flatBlockId = blockIdx.x;
    const int total       = gridDim.x;
    __shared__ uint32_t s_flag;
    const uint32_t flag            = ll128EpochBegin(epochDev, flatBlockId, s_flag);
    const size_t   bankOffsetLines = (size_t)(flag & 1u) * (size_t)ngpus * slot;

    const int    group      = threadIdx.x / kLL128Lanes;
    const int    lane       = threadIdx.x % kLL128Lanes;
    const int    groups     = blockDim.x / kLL128Lanes;
    const size_t groupBase  = (size_t)blockIdx.x * (size_t)groups + (size_t)group;
    const size_t groupStride = (size_t)gridDim.x * (size_t)groups;

    const uint64_t* sw = reinterpret_cast<const uint64_t*>(sendbuff);

    // Phase 1: publish my payload into every peer's slot[selfRank], flag-last.
    for(size_t ln = groupBase; ln < numLines; ln += groupStride)
    {
        const size_t base = ln * (size_t)kLL128DataElems;
        uint64_t v = 0ull;
        if(lane < kLL128DataElems)
        {
            const size_t e = base + (size_t)lane;
            v = (e < nWords) ? sw[e] : 0ull;
        }
#pragma unroll
        for(int r = 1; r < ngpus; ++r)
        {
            const int peer = (selfRank + r) % ngpus;
            LLLine128* dst = reinterpret_cast<LLLine128*>(peerScratch[peer]) +
                             bankOffsetLines + (size_t)selfRank * slot;
            if(lane < kLL128DataElems)
            {
                ll128_store_word(&dst[ln].w[lane], v);
            }
            if(lane == kLL128FlagElem)
            {
                ll128_store_word(&dst[ln].w[kLL128FlagElem], (uint64_t)flag);
            }
        }
    }

    // Phase 2: poll my slots for the other ranks, fold with my own data.
    LLLine128* myBase = reinterpret_cast<LLLine128*>(peerScratch[selfRank]) +
                        bankOffsetLines;
    uint64_t* out = reinterpret_cast<uint64_t*>(recvbuff);
    for(size_t ln = groupBase; ln < numLines; ln += groupStride)
    {
        const size_t base = ln * (size_t)kLL128DataElems;
        const size_t e    = base + (size_t)lane;
        const bool hasWord = (lane < kLL128DataElems) && (e < nWords);
        uint64_t acc = hasWord ? sw[e] : 0ull;
        for(int r = 1; r < ngpus; ++r)
        {
            const int peer = (selfRank + r) % ngpus;
            LLLine128* src = myBase + (size_t)peer * slot;
            while(ll128_load_word(&src[ln].w[kLL128FlagElem]) != (uint64_t)flag)
            {
            }
            if(hasWord)
            {
                const uint64_t d = ll128_load_word(&src[ln].w[lane]);
                acc = ll128_add_word<T>(acc, d);
            }
        }
        if(hasWord)
        {
            out[e] = acc;
        }
    }

    ll128EpochEnd(epochDev, flatBlockId, total, epochLen, flag);
}

// ---------------------------------------------------------------------------
// LL128 b128-vectorised variant A: 8 lanes × 16B per lane
// ---------------------------------------------------------------------------
// Same 128B line size. Re-partitioned: 8 × 16B slots. Slots 0..6 are payload
// (112B), slot 7 is the flag (low dword = epoch, rest 0). Each lane issues
// one global_store/load_b128 per line → 8 b128 transactions instead of 16
// scalar-8B ops.  Payload efficiency 112/128 = 87.5%.

constexpr int    kLL128v_Lanes     = 8;
constexpr int    kLL128v_DataSlots = 7;
constexpr int    kLL128v_FlagSlot  = 7;

// 16B payload per slot = 4 × dword. For bf16/fp16 that's 8 elements; for
// fp32 it's 4 elements.
constexpr int    kLL128v_DwordsPerSlot = 4;

__host__ __device__ __forceinline__ size_t ll128v_NumLines(size_t bytes)
{
    constexpr size_t payloadPerLine = (size_t)kLL128v_DataSlots * kLL128v_DwordsPerSlot * 4;
    return (bytes + payloadPerLine - 1) / payloadPerLine;
}

template <typename T, int ngpus>
__global__ void __launch_bounds__(1024) ar_ll128v_8lane(
    T* const* __restrict__ peerScratch,
    T* __restrict__ recvbuff,
    const T* __restrict__ sendbuff,
    size_t count,
    int selfRank,
    uint32_t* __restrict__ epochDev,
    int epochLen,
    size_t slotStrideLines)
{
    constexpr size_t payloadPerLine = (size_t)kLL128v_DataSlots * kLL128v_DwordsPerSlot * 4;
    const size_t bytes    = count * sizeof(T);
    const size_t numLines = ll128v_NumLines(bytes);
    const size_t slot     = slotStrideLines;

    const int flatBlockId = blockIdx.x;
    const int total       = gridDim.x;
    __shared__ uint32_t s_flag;
    const uint32_t flag            = ll128EpochBegin(epochDev, flatBlockId, s_flag);
    const size_t   bankOffsetLines = (size_t)(flag & 1u) * (size_t)ngpus * slot;

    const int    lane       = threadIdx.x % kLL128v_Lanes;
    const int    group      = threadIdx.x / kLL128v_Lanes;
    const int    groups     = blockDim.x / kLL128v_Lanes;
    const size_t groupBase  = (size_t)blockIdx.x * (size_t)groups + (size_t)group;
    const size_t groupStride = (size_t)gridDim.x * (size_t)groups;

    constexpr int LP = 16 / sizeof(T);
    using PL = typename opus::vector_t<T, LP>;
    using AL = typename opus::vector_t<opus::fp32_t, LP>;

    const uint32_t* in32 = reinterpret_cast<const uint32_t*>(sendbuff);

    // Phase 1: publish payload into every peer's scratch, flag-last b128.
    for(size_t ln = groupBase; ln < numLines; ln += groupStride)
    {
        uint32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        if(lane < kLL128v_DataSlots)
        {
            const size_t byteOff = ln * payloadPerLine + (size_t)lane * 16;
            if(byteOff + 16 <= bytes)
            {
                const uint32_t* src = in32 + byteOff / 4;
                d0 = src[0]; d1 = src[1]; d2 = src[2]; d3 = src[3];
            }
            else if(byteOff < bytes)
            {
                const uint32_t* src = in32 + byteOff / 4;
                size_t rem = bytes - byteOff;
                if(rem > 0)  d0 = src[0];
                if(rem > 4)  d1 = src[1];
                if(rem > 8)  d2 = src[2];
                if(rem > 12) d3 = src[3];
            }
        }

#pragma unroll
        for(int r = 1; r < ngpus; ++r)
        {
            const int peer = (selfRank + r) % ngpus;
            uint32_t* dst = reinterpret_cast<uint32_t*>(
                reinterpret_cast<LLLine128*>(peerScratch[peer]) +
                bankOffsetLines + (size_t)selfRank * slot);
            uint32_t* slotPtr = dst + ln * 32 + lane * 4;
            if(lane < kLL128v_DataSlots)
            {
                ll_store_b128(slotPtr, d0, d1, d2, d3);
            }
            if(lane == kLL128v_FlagSlot)
            {
                ll_store_b128(slotPtr, flag, 0u, 0u, 0u);
            }
        }
    }

    // Phase 2: poll and reduce.
    for(size_t ln = groupBase; ln < numLines; ln += groupStride)
    {
        const size_t byteOff = ln * payloadPerLine + (size_t)lane * 16;
        const bool hasSlot = (lane < kLL128v_DataSlots) && (byteOff < bytes);

        AL acc;
        if(hasSlot)
        {
            PL selfv;
            if(byteOff + 16 <= bytes)
            {
                selfv = *reinterpret_cast<const PL*>(
                    reinterpret_cast<const char*>(sendbuff) + byteOff);
            }
            else
            {
                uint32_t tmp[4] = {0, 0, 0, 0};
                const uint32_t* src = in32 + byteOff / 4;
                size_t rem = bytes - byteOff;
                if(rem > 0)  tmp[0] = src[0];
                if(rem > 4)  tmp[1] = src[1];
                if(rem > 8)  tmp[2] = src[2];
                if(rem > 12) tmp[3] = src[3];
                selfv = *reinterpret_cast<const PL*>(tmp);
            }
#pragma unroll
            for(int j = 0; j < LP; ++j)
                acc[j] = upcast_s(selfv[j]);
        }

        for(int r = 1; r < ngpus; ++r)
        {
            const int peer = (selfRank + r) % ngpus;
            const uint32_t* src = reinterpret_cast<const uint32_t*>(
                reinterpret_cast<LLLine128*>(peerScratch[selfRank]) +
                bankOffsetLines + (size_t)peer * slot);
            const uint32_t* flagPtr = src + ln * 32 + kLL128v_FlagSlot * 4;

            uint32_t f0, f1, f2, f3;
            do {
                ll_load_b128(flagPtr, f0, f1, f2, f3);
            } while(f0 != flag);

            if(hasSlot)
            {
                const uint32_t* slotPtr = src + ln * 32 + lane * 4;
                uint32_t p0, p1, p2, p3;
                ll_load_b128(slotPtr, p0, p1, p2, p3);
                uint32_t w[4] = {p0, p1, p2, p3};
                PL pv = *reinterpret_cast<const PL*>(w);
#pragma unroll
                for(int j = 0; j < LP; ++j)
                    acc[j] += upcast_s(pv[j]);
            }
        }

        if(hasSlot)
        {
            PL ov;
#pragma unroll
            for(int j = 0; j < LP; ++j)
                ov[j] = downcast_s<T>(acc[j]);

            if(byteOff + 16 <= bytes)
            {
                *reinterpret_cast<PL*>(
                    reinterpret_cast<char*>(recvbuff) + byteOff) = ov;
            }
            else
            {
                uint32_t* dst = reinterpret_cast<uint32_t*>(recvbuff) + byteOff / 4;
                const uint32_t* ow = reinterpret_cast<const uint32_t*>(&ov);
                size_t rem = bytes - byteOff;
                if(rem > 0)  dst[0] = ow[0];
                if(rem > 4)  dst[1] = ow[1];
                if(rem > 8)  dst[2] = ow[2];
                if(rem > 12) dst[3] = ow[3];
            }
        }
    }

    ll128EpochEnd(epochDev, flatBlockId, total, epochLen, flag);
}

// ---------------------------------------------------------------------------
// LL128 b128-vectorised variant B: 16 lanes, even-lane paired b128
// ---------------------------------------------------------------------------
// Same 128B = 16 × 8B layout as original LL128. Even lanes (0,2,...,14) issue
// one b128 store/load covering two adjacent 8B words (own + odd neighbour).
// Odd lanes participate only in shfl exchange + local reduce. Halves
// transaction count while keeping 93.75% payload efficiency.
//
// Memory layout per 16B b128 word at slot pairBase:
//   dword0 = even_word_lo32, dword1 = even_word_hi32,
//   dword2 = odd_word_lo32,  dword3 = odd_word_hi32.

template <typename T, int ngpus, int BLOCK_SIZE = 1024>
__global__ void __launch_bounds__(BLOCK_SIZE) ar_ll128v_16lane_pair(
    T* const* __restrict__ peerScratch,
    T* __restrict__ recvbuff,
    const T* __restrict__ sendbuff,
    size_t count,
    int selfRank,
    uint32_t* __restrict__ epochDev,
    int epochLen,
    size_t slotStrideLines)
{
    const size_t bytes    = count * sizeof(T);
    const size_t nWords   = bytes >> 3;
    const size_t numLines = ll128NumLines(nWords);
    const size_t slot     = slotStrideLines;

    const int flatBlockId = blockIdx.x;
    const int total       = gridDim.x;
    __shared__ uint32_t s_flag;
    const uint32_t flag            = ll128EpochBegin(epochDev, flatBlockId, s_flag);
    const size_t   bankOffsetLines = (size_t)(flag & 1u) * (size_t)ngpus * slot;

    const int    lane       = threadIdx.x % kLL128Lanes;
    const int    group      = threadIdx.x / kLL128Lanes;
    const int    groups     = blockDim.x / kLL128Lanes;
    const size_t groupBase  = (size_t)blockIdx.x * (size_t)groups + (size_t)group;
    const size_t groupStride = (size_t)gridDim.x * (size_t)groups;

    const bool   isEven    = (lane & 1) == 0;
    const int    pairBase  = lane & ~1;

    const uint64_t* sw = reinterpret_cast<const uint64_t*>(sendbuff);

    // Phase 1: publish via paired b128.
    for(size_t ln = groupBase; ln < numLines; ln += groupStride)
    {
        const size_t base = ln * (size_t)kLL128DataElems;
        uint64_t myVal = 0ull;
        if(lane < kLL128DataElems)
        {
            const size_t e = base + (size_t)lane;
            myVal = (e < nWords) ? sw[e] : 0ull;
        }
        if(lane == kLL128FlagElem)
            myVal = (uint64_t)flag;

        // All lanes put their 8B value halves into registers, then shfl.
        uint32_t myLo = (uint32_t)myVal;
        uint32_t myHi = (uint32_t)(myVal >> 32);
        // Even lane collects odd neighbour's halves.
        uint32_t oddLo = __shfl(myLo, lane | 1, kLL128Lanes);
        uint32_t oddHi = __shfl(myHi, lane | 1, kLL128Lanes);

#pragma unroll
        for(int r = 1; r < ngpus; ++r)
        {
            const int peer = (selfRank + r) % ngpus;
            uint32_t* dst = reinterpret_cast<uint32_t*>(
                &(reinterpret_cast<LLLine128*>(peerScratch[peer]) +
                  bankOffsetLines + (size_t)selfRank * slot)[ln]);

            if(isEven)
            {
                ll_store_b128(dst + pairBase * 2, myLo, myHi, oddLo, oddHi);
            }
        }
    }

    // Phase 2: poll flag and reduce via paired b128.
    LLLine128* myBase = reinterpret_cast<LLLine128*>(peerScratch[selfRank]) +
                        bankOffsetLines;
    uint64_t* outW = reinterpret_cast<uint64_t*>(recvbuff);

    for(size_t ln = groupBase; ln < numLines; ln += groupStride)
    {
        const size_t base = ln * (size_t)kLL128DataElems;
        const size_t e    = base + (size_t)lane;
        const bool hasWord = (lane < kLL128DataElems) && (e < nWords);
        uint64_t acc = hasWord ? sw[e] : 0ull;

        for(int r = 1; r < ngpus; ++r)
        {
            const int peer = (selfRank + r) % ngpus;
            const uint32_t* src = reinterpret_cast<const uint32_t*>(
                &(myBase + (size_t)peer * slot)[ln]);

            // Lane 14 (even) polls word14+word15 pair. word15 = flag.
            // dword layout: [word14_lo, word14_hi, word15_lo, word15_hi]
            // word15_lo (dword2) holds the epoch flag.
            uint32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
            if(lane == 14)
            {
                do {
                    ll_load_b128(src + 14 * 2, p0, p1, p2, p3);
                } while(p2 != flag);
            }
            // Broadcast flag readiness from lane 14.
            uint32_t ready = __shfl((lane == 14) ? p2 : 0u, 14, kLL128Lanes);
            (void)ready;

            // Even lanes (except 14, already loaded) load their pair.
            if(isEven && pairBase != 14)
            {
                ll_load_b128(src + pairBase * 2, p0, p1, p2, p3);
            }
            // p0,p1 = even word; p2,p3 = odd word.
            // Distribute odd word to odd lane via shfl.
            uint32_t evenLo = isEven ? p0 : 0u;
            uint32_t evenHi = isEven ? p1 : 0u;
            uint32_t oddLo_v = isEven ? p2 : 0u;
            uint32_t oddHi_v = isEven ? p3 : 0u;
            // Odd lane receives from its even partner.
            uint32_t rxLo = __shfl(oddLo_v, pairBase, kLL128Lanes);
            uint32_t rxHi = __shfl(oddHi_v, pairBase, kLL128Lanes);

            uint64_t peerVal;
            if(isEven)
                peerVal = ((uint64_t)evenHi << 32) | (uint64_t)evenLo;
            else
                peerVal = ((uint64_t)rxHi << 32) | (uint64_t)rxLo;

            if(hasWord)
                acc = ll128_add_word<T>(acc, peerVal);
        }

        if(hasWord)
            outW[e] = acc;
    }

    ll128EpochEnd(epochDev, flatBlockId, total, epochLen, flag);
}

// ---------------------------------------------------------------------------
// LL128 16lane-pair unrolled allreduce (1-shot)
// ---------------------------------------------------------------------------
// Same algorithm as ar_ll128v_16lane_pair but each 16-lane group processes
// UNROLL consecutive lines per loop body, giving the compiler more ILP for
// the b128 loads/stores and reducing loop overhead.  Tail lines (numLines
// not divisible by UNROLL) are handled in a scalar cleanup loop.
template <typename T, int ngpus, int BLOCK_SIZE = 1024, int UNROLL = 2>
__global__ void __launch_bounds__(BLOCK_SIZE) ar_ll128v_16lane_pair_unroll(
    T* const* __restrict__ peerScratch,
    T* __restrict__ recvbuff,
    const T* __restrict__ sendbuff,
    size_t count,
    int selfRank,
    uint32_t* __restrict__ epochDev,
    int epochLen,
    size_t slotStrideLines)
{
    const size_t bytes    = count * sizeof(T);
    const size_t nWords   = bytes >> 3;
    const size_t numLines = ll128NumLines(nWords);
    const size_t slot     = slotStrideLines;

    const int flatBlockId = blockIdx.x;
    const int total       = gridDim.x;
    __shared__ uint32_t s_flag;
    const uint32_t flag            = ll128EpochBegin(epochDev, flatBlockId, s_flag);
    const size_t   bankOffsetLines = (size_t)(flag & 1u) * (size_t)ngpus * slot;

    const int    lane        = threadIdx.x % kLL128Lanes;
    const int    group       = threadIdx.x / kLL128Lanes;
    const int    groups      = blockDim.x / kLL128Lanes;
    const size_t groupBase   = (size_t)blockIdx.x * (size_t)groups + (size_t)group;
    const size_t groupStride = (size_t)gridDim.x * (size_t)groups;

    const bool   isEven   = (lane & 1) == 0;
    const int    pairBase = lane & ~1;

    const uint64_t* sw = reinterpret_cast<const uint64_t*>(sendbuff);

    const size_t numLinesAligned = numLines - (numLines % (groupStride * UNROLL));

    // Phase 1: publish — unrolled body.
    for(size_t lnBase = groupBase * UNROLL; lnBase < numLinesAligned;
        lnBase += groupStride * UNROLL)
    {
        uint32_t myLos[UNROLL], myHis[UNROLL], oddLos[UNROLL], oddHis[UNROLL];
#pragma unroll
        for(int u = 0; u < UNROLL; ++u)
        {
            const size_t ln   = lnBase + u;
            const size_t base = ln * (size_t)kLL128DataElems;
            uint64_t myVal = 0ull;
            if(lane < kLL128DataElems)
            {
                const size_t e = base + (size_t)lane;
                myVal = (e < nWords) ? sw[e] : 0ull;
            }
            if(lane == kLL128FlagElem)
                myVal = (uint64_t)flag;

            myLos[u] = (uint32_t)myVal;
            myHis[u] = (uint32_t)(myVal >> 32);
            oddLos[u] = __shfl(myLos[u], lane | 1, kLL128Lanes);
            oddHis[u] = __shfl(myHis[u], lane | 1, kLL128Lanes);
        }

#pragma unroll
        for(int r = 1; r < ngpus; ++r)
        {
            const int peer = (selfRank + r) % ngpus;
            LLLine128* peerSlot = reinterpret_cast<LLLine128*>(peerScratch[peer]) +
                                  bankOffsetLines + (size_t)selfRank * slot;
#pragma unroll
            for(int u = 0; u < UNROLL; ++u)
            {
                uint32_t* dst = reinterpret_cast<uint32_t*>(&peerSlot[lnBase + u]);
                if(isEven)
                    ll_store_b128(dst + pairBase * 2,
                                  myLos[u], myHis[u], oddLos[u], oddHis[u]);
            }
        }
    }
    // Phase 1: publish — tail.
    for(size_t ln = numLinesAligned + groupBase; ln < numLines; ln += groupStride)
    {
        const size_t base = ln * (size_t)kLL128DataElems;
        uint64_t myVal = 0ull;
        if(lane < kLL128DataElems)
        {
            const size_t e = base + (size_t)lane;
            myVal = (e < nWords) ? sw[e] : 0ull;
        }
        if(lane == kLL128FlagElem)
            myVal = (uint64_t)flag;

        uint32_t myLo = (uint32_t)myVal;
        uint32_t myHi = (uint32_t)(myVal >> 32);
        uint32_t oddLo = __shfl(myLo, lane | 1, kLL128Lanes);
        uint32_t oddHi = __shfl(myHi, lane | 1, kLL128Lanes);

#pragma unroll
        for(int r = 1; r < ngpus; ++r)
        {
            const int peer = (selfRank + r) % ngpus;
            uint32_t* dst = reinterpret_cast<uint32_t*>(
                &(reinterpret_cast<LLLine128*>(peerScratch[peer]) +
                  bankOffsetLines + (size_t)selfRank * slot)[ln]);
            if(isEven)
                ll_store_b128(dst + pairBase * 2, myLo, myHi, oddLo, oddHi);
        }
    }

    // Phase 2: reduce — unrolled body.
    LLLine128* myBase = reinterpret_cast<LLLine128*>(peerScratch[selfRank]) +
                        bankOffsetLines;
    uint64_t* outW = reinterpret_cast<uint64_t*>(recvbuff);

    for(size_t lnBase = groupBase * UNROLL; lnBase < numLinesAligned;
        lnBase += groupStride * UNROLL)
    {
        uint64_t accs[UNROLL];
        bool     hasWords[UNROLL];
        size_t   es[UNROLL];
#pragma unroll
        for(int u = 0; u < UNROLL; ++u)
        {
            const size_t ln   = lnBase + u;
            const size_t base = ln * (size_t)kLL128DataElems;
            es[u]       = base + (size_t)lane;
            hasWords[u] = (lane < kLL128DataElems) && (es[u] < nWords);
            accs[u]     = hasWords[u] ? sw[es[u]] : 0ull;
        }

        for(int r = 1; r < ngpus; ++r)
        {
            const int peer = (selfRank + r) % ngpus;

            // Batched flag spin: poll all UNROLL lines' flags together.
            if(lane == 14)
            {
                bool anyNotReady;
                do {
                    anyNotReady = false;
#pragma unroll
                    for(int u = 0; u < UNROLL; ++u)
                    {
                        const uint32_t* src = reinterpret_cast<const uint32_t*>(
                            &(myBase + (size_t)peer * slot)[lnBase + u]);
                        uint32_t f0, f1, f2, f3;
                        ll_load_b128(src + 14 * 2, f0, f1, f2, f3);
                        anyNotReady |= (f2 != flag);
                    }
                } while(anyNotReady);
            }
            // Broadcast readiness to all lanes.
            uint32_t ready = __shfl(1u, 14, kLL128Lanes);
            (void)ready;

            // All flags ready — load data and reduce.
#pragma unroll
            for(int u = 0; u < UNROLL; ++u)
            {
                const uint32_t* src = reinterpret_cast<const uint32_t*>(
                    &(myBase + (size_t)peer * slot)[lnBase + u]);

                uint32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
                if(isEven)
                    ll_load_b128(src + pairBase * 2, p0, p1, p2, p3);

                uint32_t evenLo  = isEven ? p0 : 0u;
                uint32_t evenHi  = isEven ? p1 : 0u;
                uint32_t oddLo_v = isEven ? p2 : 0u;
                uint32_t oddHi_v = isEven ? p3 : 0u;
                uint32_t rxLo = __shfl(oddLo_v, pairBase, kLL128Lanes);
                uint32_t rxHi = __shfl(oddHi_v, pairBase, kLL128Lanes);

                uint64_t peerVal;
                if(isEven)
                    peerVal = ((uint64_t)evenHi << 32) | (uint64_t)evenLo;
                else
                    peerVal = ((uint64_t)rxHi << 32) | (uint64_t)rxLo;

                if(hasWords[u])
                    accs[u] = ll128_add_word<T>(accs[u], peerVal);
            }
        }

#pragma unroll
        for(int u = 0; u < UNROLL; ++u)
        {
            if(hasWords[u])
                outW[es[u]] = accs[u];
        }
    }
    // Phase 2: reduce — tail.
    for(size_t ln = numLinesAligned + groupBase; ln < numLines; ln += groupStride)
    {
        const size_t base = ln * (size_t)kLL128DataElems;
        const size_t e    = base + (size_t)lane;
        const bool hasWord = (lane < kLL128DataElems) && (e < nWords);
        uint64_t acc = hasWord ? sw[e] : 0ull;

        for(int r = 1; r < ngpus; ++r)
        {
            const int peer = (selfRank + r) % ngpus;
            const uint32_t* src = reinterpret_cast<const uint32_t*>(
                &(myBase + (size_t)peer * slot)[ln]);

            uint32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
            if(lane == 14)
            {
                do {
                    ll_load_b128(src + 14 * 2, p0, p1, p2, p3);
                } while(p2 != flag);
            }
            uint32_t ready = __shfl((lane == 14) ? p2 : 0u, 14, kLL128Lanes);
            (void)ready;

            if(isEven && pairBase != 14)
                ll_load_b128(src + pairBase * 2, p0, p1, p2, p3);

            uint32_t evenLo  = isEven ? p0 : 0u;
            uint32_t evenHi  = isEven ? p1 : 0u;
            uint32_t oddLo_v = isEven ? p2 : 0u;
            uint32_t oddHi_v = isEven ? p3 : 0u;
            uint32_t rxLo = __shfl(oddLo_v, pairBase, kLL128Lanes);
            uint32_t rxHi = __shfl(oddHi_v, pairBase, kLL128Lanes);

            uint64_t peerVal;
            if(isEven)
                peerVal = ((uint64_t)evenHi << 32) | (uint64_t)evenLo;
            else
                peerVal = ((uint64_t)rxHi << 32) | (uint64_t)rxLo;

            if(hasWord)
                acc = ll128_add_word<T>(acc, peerVal);
        }

        if(hasWord)
            outW[e] = acc;
    }

    ll128EpochEnd(epochDev, flatBlockId, total, epochLen, flag);
}

// ---------------------------------------------------------------------------
// LL128 16lane-pair 2-shot allreduce (fused reduce-scatter + allgather)
// ---------------------------------------------------------------------------
// Single-kernel 2-shot: RS and AG phases run back-to-back in the same launch,
// each consuming one epoch. Every thread group processes the same chunk lines
// in both phases, so the RS writes to recvbuff are visible to the AG reads
// within the same thread (program order) — no grid barrier needed.
//
// Cross-GPU traffic: 2*(ngpus-1)/ngpus * msg_size — half of 1-shot at 4 GPUs.
// Uses the 16-lane paired b128 vectorisation from ar_ll128v_16lane_pair.

template <typename T, int ngpus, int BLOCK_SIZE = 1024>
__global__ void __launch_bounds__(BLOCK_SIZE) ar_ll128v_16lane_pair_2shot(
    T* const* __restrict__ peerScratch,
    T* __restrict__ recvbuff,
    const T* __restrict__ sendbuff,
    size_t count,
    int selfRank,
    uint32_t* __restrict__ epochDev,
    int epochLen,
    size_t slotStrideLines)
{
    const size_t chunkElems = count / (size_t)ngpus;
    const size_t chunkBytes = chunkElems * sizeof(T);
    const size_t chunkWords = chunkBytes >> 3;
    const size_t numLines   = ll128NumLines(chunkWords);
    const size_t slot       = slotStrideLines;

    const int flatBlockId = blockIdx.x;
    const int total       = gridDim.x;

    const int    lane        = threadIdx.x % kLL128Lanes;
    const int    group       = threadIdx.x / kLL128Lanes;
    const int    groups      = blockDim.x / kLL128Lanes;
    const size_t groupBase   = (size_t)blockIdx.x * (size_t)groups + (size_t)group;
    const size_t groupStride = (size_t)gridDim.x * (size_t)groups;

    const bool   isEven   = (lane & 1) == 0;
    const int    pairBase = lane & ~1;

    const size_t myChunkWordOff = (size_t)selfRank * chunkWords;
    const uint64_t* sw = reinterpret_cast<const uint64_t*>(sendbuff);

    // ======== Phase 1: Reduce-Scatter (epoch RS) ========
    __shared__ uint32_t s_flag_rs;
    const uint32_t flagRS            = ll128EpochBegin(epochDev, flatBlockId, s_flag_rs);
    const size_t   bankOffsetLinesRS = (size_t)(flagRS & 1u) * (size_t)ngpus * slot;

    // RS publish: for each peer, push *that peer's* chunk from our sendbuff.
    // Peer R reduces chunk R, so it needs sendbuff[R*chunkWords..(R+1)*chunkWords]
    // from every other rank.
#pragma unroll
    for(int r = 1; r < ngpus; ++r)
    {
        const int peer = (selfRank + r) % ngpus;
        const size_t peerChunkWordOff = (size_t)peer * chunkWords;

        for(size_t ln = groupBase; ln < numLines; ln += groupStride)
        {
            const size_t base = ln * (size_t)kLL128DataElems;
            uint64_t myVal = 0ull;
            if(lane < kLL128DataElems)
            {
                const size_t e = peerChunkWordOff + base + (size_t)lane;
                myVal = (base + (size_t)lane < chunkWords) ? sw[e] : 0ull;
            }
            if(lane == kLL128FlagElem)
                myVal = (uint64_t)flagRS;

            uint32_t myLo = (uint32_t)myVal;
            uint32_t myHi = (uint32_t)(myVal >> 32);
            uint32_t oddLo = __shfl(myLo, lane | 1, kLL128Lanes);
            uint32_t oddHi = __shfl(myHi, lane | 1, kLL128Lanes);

            uint32_t* dst = reinterpret_cast<uint32_t*>(
                &(reinterpret_cast<LLLine128*>(peerScratch[peer]) +
                  bankOffsetLinesRS + (size_t)selfRank * slot)[ln]);
            if(isEven)
                ll_store_b128(dst + pairBase * 2, myLo, myHi, oddLo, oddHi);
        }
    }

    // RS reduce: poll own scratch, reduce with sendbuff, write recvbuff chunk.
    LLLine128* myBaseRS = reinterpret_cast<LLLine128*>(peerScratch[selfRank]) +
                          bankOffsetLinesRS;
    uint64_t* rsOut = reinterpret_cast<uint64_t*>(recvbuff) + myChunkWordOff;

    for(size_t ln = groupBase; ln < numLines; ln += groupStride)
    {
        const size_t base = ln * (size_t)kLL128DataElems;
        const size_t e    = base + (size_t)lane;
        const bool hasWord = (lane < kLL128DataElems) && (e < chunkWords);
        uint64_t acc = hasWord ? sw[myChunkWordOff + e] : 0ull;

        for(int r = 1; r < ngpus; ++r)
        {
            const int peer = (selfRank + r) % ngpus;
            const uint32_t* src = reinterpret_cast<const uint32_t*>(
                &(myBaseRS + (size_t)peer * slot)[ln]);

            uint32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
            if(lane == 14)
            {
                do {
                    ll_load_b128(src + 14 * 2, p0, p1, p2, p3);
                } while(p2 != flagRS);
            }
            uint32_t ready = __shfl((lane == 14) ? p2 : 0u, 14, kLL128Lanes);
            (void)ready;

            if(isEven && pairBase != 14)
                ll_load_b128(src + pairBase * 2, p0, p1, p2, p3);

            uint32_t evenLo  = isEven ? p0 : 0u;
            uint32_t evenHi  = isEven ? p1 : 0u;
            uint32_t oddLo_v = isEven ? p2 : 0u;
            uint32_t oddHi_v = isEven ? p3 : 0u;
            uint32_t rxLo = __shfl(oddLo_v, pairBase, kLL128Lanes);
            uint32_t rxHi = __shfl(oddHi_v, pairBase, kLL128Lanes);

            uint64_t peerVal;
            if(isEven)
                peerVal = ((uint64_t)evenHi << 32) | (uint64_t)evenLo;
            else
                peerVal = ((uint64_t)rxHi << 32) | (uint64_t)rxLo;

            if(hasWord)
                acc = ll128_add_word<T>(acc, peerVal);
        }

        if(hasWord)
            rsOut[e] = acc;
    }

    // Transition RS → AG: only persist this block's own epoch slot.
    // The stride-loop in ll128EpochEnd would overwrite other blocks' slots,
    // racing with blocks still in the RS phase — use a local write instead.
    if(threadIdx.x == 0)
        epochDev[flatBlockId] = flagRS;
    __syncthreads();

    // ======== Phase 2: AllGather (epoch AG) ========
    __shared__ uint32_t s_flag_ag;
    const uint32_t flagAG            = ll128EpochBegin(epochDev, flatBlockId, s_flag_ag);
    const size_t   bankOffsetLinesAG = (size_t)(flagAG & 1u) * (size_t)ngpus * slot;

    const uint64_t* myReduced = reinterpret_cast<const uint64_t*>(recvbuff) +
                                myChunkWordOff;

    // AG publish: push my reduced chunk via paired b128.
    for(size_t ln = groupBase; ln < numLines; ln += groupStride)
    {
        const size_t base = ln * (size_t)kLL128DataElems;
        uint64_t myVal = 0ull;
        if(lane < kLL128DataElems)
        {
            const size_t e = base + (size_t)lane;
            myVal = (e < chunkWords) ? myReduced[e] : 0ull;
        }
        if(lane == kLL128FlagElem)
            myVal = (uint64_t)flagAG;

        uint32_t myLo = (uint32_t)myVal;
        uint32_t myHi = (uint32_t)(myVal >> 32);
        uint32_t oddLo = __shfl(myLo, lane | 1, kLL128Lanes);
        uint32_t oddHi = __shfl(myHi, lane | 1, kLL128Lanes);

#pragma unroll
        for(int r = 1; r < ngpus; ++r)
        {
            const int peer = (selfRank + r) % ngpus;
            uint32_t* dst = reinterpret_cast<uint32_t*>(
                &(reinterpret_cast<LLLine128*>(peerScratch[peer]) +
                  bankOffsetLinesAG + (size_t)selfRank * slot)[ln]);
            if(isEven)
                ll_store_b128(dst + pairBase * 2, myLo, myHi, oddLo, oddHi);
        }
    }

    // AG gather: poll own scratch for each peer's chunk, write recvbuff.
    LLLine128* myBaseAG = reinterpret_cast<LLLine128*>(peerScratch[selfRank]) +
                          bankOffsetLinesAG;

    for(int r = 1; r < ngpus; ++r)
    {
        const int peer = (selfRank + r) % ngpus;
        const size_t peerChunkWordOff = (size_t)peer * chunkWords;
        uint64_t* peerOut = reinterpret_cast<uint64_t*>(recvbuff) + peerChunkWordOff;

        for(size_t ln = groupBase; ln < numLines; ln += groupStride)
        {
            const size_t base = ln * (size_t)kLL128DataElems;
            const uint32_t* src = reinterpret_cast<const uint32_t*>(
                &(myBaseAG + (size_t)peer * slot)[ln]);

            uint32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
            if(lane == 14)
            {
                do {
                    ll_load_b128(src + 14 * 2, p0, p1, p2, p3);
                } while(p2 != flagAG);
            }
            uint32_t ready = __shfl((lane == 14) ? p2 : 0u, 14, kLL128Lanes);
            (void)ready;

            if(isEven && pairBase != 14)
                ll_load_b128(src + pairBase * 2, p0, p1, p2, p3);

            uint32_t evenLo  = isEven ? p0 : 0u;
            uint32_t evenHi  = isEven ? p1 : 0u;
            uint32_t oddLo_v = isEven ? p2 : 0u;
            uint32_t oddHi_v = isEven ? p3 : 0u;
            uint32_t rxLo = __shfl(oddLo_v, pairBase, kLL128Lanes);
            uint32_t rxHi = __shfl(oddHi_v, pairBase, kLL128Lanes);

            uint64_t peerVal;
            if(isEven)
                peerVal = ((uint64_t)evenHi << 32) | (uint64_t)evenLo;
            else
                peerVal = ((uint64_t)rxHi << 32) | (uint64_t)rxLo;

            if(lane < kLL128DataElems)
            {
                const size_t e = base + (size_t)lane;
                if(e < chunkWords)
                    peerOut[e] = peerVal;
            }
        }
    }

    ll128EpochEnd(epochDev, flatBlockId, total, epochLen, flagAG);
}

// ---------------------------------------------------------------------------
// LL128 16lane-pair 2-shot unrolled allreduce
// ---------------------------------------------------------------------------
// Same 2-shot (fused RS+AG) algorithm as ar_ll128v_16lane_pair_2shot but
// each 16-lane group processes UNROLL consecutive lines per loop body.
template <typename T, int ngpus, int BLOCK_SIZE = 1024, int UNROLL = 2>
__global__ void __launch_bounds__(BLOCK_SIZE) ar_ll128v_16lane_pair_2shot_unroll(
    T* const* __restrict__ peerScratch,
    T* __restrict__ recvbuff,
    const T* __restrict__ sendbuff,
    size_t count,
    int selfRank,
    uint32_t* __restrict__ epochDev,
    int epochLen,
    size_t slotStrideLines)
{
    const size_t chunkElems = count / (size_t)ngpus;
    const size_t chunkBytes = chunkElems * sizeof(T);
    const size_t chunkWords = chunkBytes >> 3;
    const size_t numLines   = ll128NumLines(chunkWords);
    const size_t slot       = slotStrideLines;

    const int flatBlockId = blockIdx.x;
    const int total       = gridDim.x;

    const int    lane        = threadIdx.x % kLL128Lanes;
    const int    group       = threadIdx.x / kLL128Lanes;
    const int    groups      = blockDim.x / kLL128Lanes;
    const size_t groupBase   = (size_t)blockIdx.x * (size_t)groups + (size_t)group;
    const size_t groupStride = (size_t)gridDim.x * (size_t)groups;

    const bool   isEven   = (lane & 1) == 0;
    const int    pairBase = lane & ~1;

    const size_t myChunkWordOff = (size_t)selfRank * chunkWords;
    const uint64_t* sw = reinterpret_cast<const uint64_t*>(sendbuff);

    const size_t numLinesAligned = numLines - (numLines % (groupStride * UNROLL));

    // ======== Phase 1: Reduce-Scatter (epoch RS) ========
    __shared__ uint32_t s_flag_rs;
    const uint32_t flagRS            = ll128EpochBegin(epochDev, flatBlockId, s_flag_rs);
    const size_t   bankOffsetLinesRS = (size_t)(flagRS & 1u) * (size_t)ngpus * slot;

    // RS publish — unrolled body.
#pragma unroll
    for(int r = 1; r < ngpus; ++r)
    {
        const int peer = (selfRank + r) % ngpus;
        const size_t peerChunkWordOff = (size_t)peer * chunkWords;
        LLLine128* peerSlot = reinterpret_cast<LLLine128*>(peerScratch[peer]) +
                              bankOffsetLinesRS + (size_t)selfRank * slot;

        for(size_t lnBase = groupBase * UNROLL; lnBase < numLinesAligned;
            lnBase += groupStride * UNROLL)
        {
#pragma unroll
            for(int u = 0; u < UNROLL; ++u)
            {
                const size_t ln   = lnBase + u;
                const size_t base = ln * (size_t)kLL128DataElems;
                uint64_t myVal = 0ull;
                if(lane < kLL128DataElems)
                {
                    const size_t e = peerChunkWordOff + base + (size_t)lane;
                    myVal = (base + (size_t)lane < chunkWords) ? sw[e] : 0ull;
                }
                if(lane == kLL128FlagElem)
                    myVal = (uint64_t)flagRS;

                uint32_t myLo = (uint32_t)myVal;
                uint32_t myHi = (uint32_t)(myVal >> 32);
                uint32_t oddLo = __shfl(myLo, lane | 1, kLL128Lanes);
                uint32_t oddHi = __shfl(myHi, lane | 1, kLL128Lanes);

                uint32_t* dst = reinterpret_cast<uint32_t*>(&peerSlot[ln]);
                if(isEven)
                    ll_store_b128(dst + pairBase * 2, myLo, myHi, oddLo, oddHi);
            }
        }
        // RS publish — tail.
        for(size_t ln = numLinesAligned + groupBase; ln < numLines; ln += groupStride)
        {
            const size_t base = ln * (size_t)kLL128DataElems;
            uint64_t myVal = 0ull;
            if(lane < kLL128DataElems)
            {
                const size_t e = peerChunkWordOff + base + (size_t)lane;
                myVal = (base + (size_t)lane < chunkWords) ? sw[e] : 0ull;
            }
            if(lane == kLL128FlagElem)
                myVal = (uint64_t)flagRS;

            uint32_t myLo = (uint32_t)myVal;
            uint32_t myHi = (uint32_t)(myVal >> 32);
            uint32_t oddLo = __shfl(myLo, lane | 1, kLL128Lanes);
            uint32_t oddHi = __shfl(myHi, lane | 1, kLL128Lanes);

            uint32_t* dst = reinterpret_cast<uint32_t*>(
                &(reinterpret_cast<LLLine128*>(peerScratch[peer]) +
                  bankOffsetLinesRS + (size_t)selfRank * slot)[ln]);
            if(isEven)
                ll_store_b128(dst + pairBase * 2, myLo, myHi, oddLo, oddHi);
        }
    }

    // RS reduce — unrolled body.
    LLLine128* myBaseRS = reinterpret_cast<LLLine128*>(peerScratch[selfRank]) +
                          bankOffsetLinesRS;
    uint64_t* rsOut = reinterpret_cast<uint64_t*>(recvbuff) + myChunkWordOff;

    for(size_t lnBase = groupBase * UNROLL; lnBase < numLinesAligned;
        lnBase += groupStride * UNROLL)
    {
        uint64_t accs[UNROLL];
        bool     hasWords[UNROLL];
        size_t   es[UNROLL];
#pragma unroll
        for(int u = 0; u < UNROLL; ++u)
        {
            const size_t ln   = lnBase + u;
            const size_t base = ln * (size_t)kLL128DataElems;
            es[u]       = base + (size_t)lane;
            hasWords[u] = (lane < kLL128DataElems) && (es[u] < chunkWords);
            accs[u]     = hasWords[u] ? sw[myChunkWordOff + es[u]] : 0ull;
        }

        for(int r = 1; r < ngpus; ++r)
        {
            const int peer = (selfRank + r) % ngpus;

            if(lane == 14)
            {
                bool anyNotReady;
                do {
                    anyNotReady = false;
#pragma unroll
                    for(int u = 0; u < UNROLL; ++u)
                    {
                        const uint32_t* src = reinterpret_cast<const uint32_t*>(
                            &(myBaseRS + (size_t)peer * slot)[lnBase + u]);
                        uint32_t f0, f1, f2, f3;
                        ll_load_b128(src + 14 * 2, f0, f1, f2, f3);
                        anyNotReady |= (f2 != flagRS);
                    }
                } while(anyNotReady);
            }
            uint32_t ready = __shfl(1u, 14, kLL128Lanes);
            (void)ready;

#pragma unroll
            for(int u = 0; u < UNROLL; ++u)
            {
                const uint32_t* src = reinterpret_cast<const uint32_t*>(
                    &(myBaseRS + (size_t)peer * slot)[lnBase + u]);

                uint32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
                if(isEven)
                    ll_load_b128(src + pairBase * 2, p0, p1, p2, p3);

                uint32_t evenLo  = isEven ? p0 : 0u;
                uint32_t evenHi  = isEven ? p1 : 0u;
                uint32_t oddLo_v = isEven ? p2 : 0u;
                uint32_t oddHi_v = isEven ? p3 : 0u;
                uint32_t rxLo = __shfl(oddLo_v, pairBase, kLL128Lanes);
                uint32_t rxHi = __shfl(oddHi_v, pairBase, kLL128Lanes);

                uint64_t peerVal;
                if(isEven)
                    peerVal = ((uint64_t)evenHi << 32) | (uint64_t)evenLo;
                else
                    peerVal = ((uint64_t)rxHi << 32) | (uint64_t)rxLo;

                if(hasWords[u])
                    accs[u] = ll128_add_word<T>(accs[u], peerVal);
            }
        }

#pragma unroll
        for(int u = 0; u < UNROLL; ++u)
        {
            if(hasWords[u])
                rsOut[es[u]] = accs[u];
        }
    }
    // RS reduce — tail.
    for(size_t ln = numLinesAligned + groupBase; ln < numLines; ln += groupStride)
    {
        const size_t base = ln * (size_t)kLL128DataElems;
        const size_t e    = base + (size_t)lane;
        const bool hasWord = (lane < kLL128DataElems) && (e < chunkWords);
        uint64_t acc = hasWord ? sw[myChunkWordOff + e] : 0ull;

        for(int r = 1; r < ngpus; ++r)
        {
            const int peer = (selfRank + r) % ngpus;
            const uint32_t* src = reinterpret_cast<const uint32_t*>(
                &(myBaseRS + (size_t)peer * slot)[ln]);

            uint32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
            if(lane == 14)
            {
                do {
                    ll_load_b128(src + 14 * 2, p0, p1, p2, p3);
                } while(p2 != flagRS);
            }
            uint32_t ready = __shfl((lane == 14) ? p2 : 0u, 14, kLL128Lanes);
            (void)ready;
            if(isEven && pairBase != 14)
                ll_load_b128(src + pairBase * 2, p0, p1, p2, p3);

            uint32_t evenLo  = isEven ? p0 : 0u;
            uint32_t evenHi  = isEven ? p1 : 0u;
            uint32_t oddLo_v = isEven ? p2 : 0u;
            uint32_t oddHi_v = isEven ? p3 : 0u;
            uint32_t rxLo = __shfl(oddLo_v, pairBase, kLL128Lanes);
            uint32_t rxHi = __shfl(oddHi_v, pairBase, kLL128Lanes);

            uint64_t peerVal;
            if(isEven)
                peerVal = ((uint64_t)evenHi << 32) | (uint64_t)evenLo;
            else
                peerVal = ((uint64_t)rxHi << 32) | (uint64_t)rxLo;

            if(hasWord)
                acc = ll128_add_word<T>(acc, peerVal);
        }
        if(hasWord)
            rsOut[e] = acc;
    }

    // Transition RS → AG.
    if(threadIdx.x == 0)
        epochDev[flatBlockId] = flagRS;
    __syncthreads();

    // ======== Phase 2: AllGather (epoch AG) ========
    __shared__ uint32_t s_flag_ag;
    const uint32_t flagAG            = ll128EpochBegin(epochDev, flatBlockId, s_flag_ag);
    const size_t   bankOffsetLinesAG = (size_t)(flagAG & 1u) * (size_t)ngpus * slot;

    const uint64_t* myReduced = reinterpret_cast<const uint64_t*>(recvbuff) +
                                myChunkWordOff;

    // AG publish — unrolled body.
    for(size_t lnBase = groupBase * UNROLL; lnBase < numLinesAligned;
        lnBase += groupStride * UNROLL)
    {
        uint32_t myLos[UNROLL], myHis[UNROLL], oddLos[UNROLL], oddHis[UNROLL];
#pragma unroll
        for(int u = 0; u < UNROLL; ++u)
        {
            const size_t ln   = lnBase + u;
            const size_t base = ln * (size_t)kLL128DataElems;
            uint64_t myVal = 0ull;
            if(lane < kLL128DataElems)
            {
                const size_t e = base + (size_t)lane;
                myVal = (e < chunkWords) ? myReduced[e] : 0ull;
            }
            if(lane == kLL128FlagElem)
                myVal = (uint64_t)flagAG;

            myLos[u] = (uint32_t)myVal;
            myHis[u] = (uint32_t)(myVal >> 32);
            oddLos[u] = __shfl(myLos[u], lane | 1, kLL128Lanes);
            oddHis[u] = __shfl(myHis[u], lane | 1, kLL128Lanes);
        }

#pragma unroll
        for(int r = 1; r < ngpus; ++r)
        {
            const int peer = (selfRank + r) % ngpus;
            LLLine128* peerSlot = reinterpret_cast<LLLine128*>(peerScratch[peer]) +
                                  bankOffsetLinesAG + (size_t)selfRank * slot;
#pragma unroll
            for(int u = 0; u < UNROLL; ++u)
            {
                uint32_t* dst = reinterpret_cast<uint32_t*>(&peerSlot[lnBase + u]);
                if(isEven)
                    ll_store_b128(dst + pairBase * 2,
                                  myLos[u], myHis[u], oddLos[u], oddHis[u]);
            }
        }
    }
    // AG publish — tail.
    for(size_t ln = numLinesAligned + groupBase; ln < numLines; ln += groupStride)
    {
        const size_t base = ln * (size_t)kLL128DataElems;
        uint64_t myVal = 0ull;
        if(lane < kLL128DataElems)
        {
            const size_t e = base + (size_t)lane;
            myVal = (e < chunkWords) ? myReduced[e] : 0ull;
        }
        if(lane == kLL128FlagElem)
            myVal = (uint64_t)flagAG;

        uint32_t myLo = (uint32_t)myVal;
        uint32_t myHi = (uint32_t)(myVal >> 32);
        uint32_t oddLo = __shfl(myLo, lane | 1, kLL128Lanes);
        uint32_t oddHi = __shfl(myHi, lane | 1, kLL128Lanes);

#pragma unroll
        for(int r = 1; r < ngpus; ++r)
        {
            const int peer = (selfRank + r) % ngpus;
            uint32_t* dst = reinterpret_cast<uint32_t*>(
                &(reinterpret_cast<LLLine128*>(peerScratch[peer]) +
                  bankOffsetLinesAG + (size_t)selfRank * slot)[ln]);
            if(isEven)
                ll_store_b128(dst + pairBase * 2, myLo, myHi, oddLo, oddHi);
        }
    }

    // AG gather — unrolled body.
    LLLine128* myBaseAG = reinterpret_cast<LLLine128*>(peerScratch[selfRank]) +
                          bankOffsetLinesAG;

    for(int r = 1; r < ngpus; ++r)
    {
        const int peer = (selfRank + r) % ngpus;
        const size_t peerChunkWordOff = (size_t)peer * chunkWords;
        uint64_t* peerOut = reinterpret_cast<uint64_t*>(recvbuff) + peerChunkWordOff;

        for(size_t lnBase = groupBase * UNROLL; lnBase < numLinesAligned;
            lnBase += groupStride * UNROLL)
        {
            if(lane == 14)
            {
                bool anyNotReady;
                do {
                    anyNotReady = false;
#pragma unroll
                    for(int u = 0; u < UNROLL; ++u)
                    {
                        const uint32_t* src = reinterpret_cast<const uint32_t*>(
                            &(myBaseAG + (size_t)peer * slot)[lnBase + u]);
                        uint32_t f0, f1, f2, f3;
                        ll_load_b128(src + 14 * 2, f0, f1, f2, f3);
                        anyNotReady |= (f2 != flagAG);
                    }
                } while(anyNotReady);
            }
            uint32_t ready = __shfl(1u, 14, kLL128Lanes);
            (void)ready;

#pragma unroll
            for(int u = 0; u < UNROLL; ++u)
            {
                const size_t ln   = lnBase + u;
                const size_t base = ln * (size_t)kLL128DataElems;
                const uint32_t* src = reinterpret_cast<const uint32_t*>(
                    &(myBaseAG + (size_t)peer * slot)[ln]);

                uint32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
                if(isEven)
                    ll_load_b128(src + pairBase * 2, p0, p1, p2, p3);

                uint32_t evenLo  = isEven ? p0 : 0u;
                uint32_t evenHi  = isEven ? p1 : 0u;
                uint32_t oddLo_v = isEven ? p2 : 0u;
                uint32_t oddHi_v = isEven ? p3 : 0u;
                uint32_t rxLo = __shfl(oddLo_v, pairBase, kLL128Lanes);
                uint32_t rxHi = __shfl(oddHi_v, pairBase, kLL128Lanes);

                uint64_t peerVal;
                if(isEven)
                    peerVal = ((uint64_t)evenHi << 32) | (uint64_t)evenLo;
                else
                    peerVal = ((uint64_t)rxHi << 32) | (uint64_t)rxLo;

                if(lane < kLL128DataElems)
                {
                    const size_t e = base + (size_t)lane;
                    if(e < chunkWords)
                        peerOut[e] = peerVal;
                }
            }
        }
        // AG gather — tail.
        for(size_t ln = numLinesAligned + groupBase; ln < numLines; ln += groupStride)
        {
            const size_t base = ln * (size_t)kLL128DataElems;
            const uint32_t* src = reinterpret_cast<const uint32_t*>(
                &(myBaseAG + (size_t)peer * slot)[ln]);

            uint32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
            if(lane == 14)
            {
                do {
                    ll_load_b128(src + 14 * 2, p0, p1, p2, p3);
                } while(p2 != flagAG);
            }
            uint32_t ready = __shfl((lane == 14) ? p2 : 0u, 14, kLL128Lanes);
            (void)ready;
            if(isEven && pairBase != 14)
                ll_load_b128(src + pairBase * 2, p0, p1, p2, p3);

            uint32_t evenLo  = isEven ? p0 : 0u;
            uint32_t evenHi  = isEven ? p1 : 0u;
            uint32_t oddLo_v = isEven ? p2 : 0u;
            uint32_t oddHi_v = isEven ? p3 : 0u;
            uint32_t rxLo = __shfl(oddLo_v, pairBase, kLL128Lanes);
            uint32_t rxHi = __shfl(oddHi_v, pairBase, kLL128Lanes);

            uint64_t peerVal;
            if(isEven)
                peerVal = ((uint64_t)evenHi << 32) | (uint64_t)evenLo;
            else
                peerVal = ((uint64_t)rxHi << 32) | (uint64_t)rxLo;

            if(lane < kLL128DataElems)
            {
                const size_t e = base + (size_t)lane;
                if(e < chunkWords)
                    peerOut[e] = peerVal;
            }
        }
    }

    ll128EpochEnd(epochDev, flatBlockId, total, epochLen, flagAG);
}

// ---------------------------------------------------------------------------
// Synchronisation primitives (ROCm path only)
// ---------------------------------------------------------------------------
template <int ngpus>
DINLINE void start_sync(const RankSignals& sg, Signal* self_sg, int rank)
{
    uint32_t flag = self_sg->_flag[blockIdx.x] + 1;
    if(threadIdx.x < ngpus)
    {
        __scoped_atomic_store_n(&sg.signals[threadIdx.x]->start[blockIdx.x][rank],
                                flag,
                                __ATOMIC_RELAXED,
                                __MEMORY_SCOPE_SYSTEM);
        while(__scoped_atomic_load_n(&self_sg->start[blockIdx.x][threadIdx.x],
                                     __ATOMIC_RELAXED,
                                     __MEMORY_SCOPE_DEVICE) < flag)
            ;
    }
    __syncthreads();
    if(threadIdx.x == 0)
        self_sg->_flag[blockIdx.x] = flag;
}

template <int ngpus, bool final_sync = false>
DINLINE void end_sync(const RankSignals& sg, Signal* self_sg, int rank)
{
    __syncthreads();
    uint32_t flag = self_sg->_flag[blockIdx.x] + 1;
    if(threadIdx.x < ngpus)
    {
        __scoped_atomic_store_n(&sg.signals[threadIdx.x]->end[blockIdx.x][rank],
                                flag,
                                final_sync ? __ATOMIC_RELAXED : __ATOMIC_RELEASE,
                                __MEMORY_SCOPE_SYSTEM);
        while(__scoped_atomic_load_n(&self_sg->end[blockIdx.x][threadIdx.x],
                                     final_sync ? __ATOMIC_RELAXED : __ATOMIC_ACQUIRE,
                                     __MEMORY_SCOPE_DEVICE) < flag)
            ;
    }
    __syncthreads();
    if(threadIdx.x == 0)
        self_sg->_flag[blockIdx.x] = flag;
}

// ---------------------------------------------------------------------------
// CAS-based synchronisation primitives (ported from RCCL ipc_gpu_barrier.h)
// ---------------------------------------------------------------------------
// putFlag/waitFlag use compare-and-swap (system-scope atomic RMW) instead of
// separate store+load. The flag toggles 0↔1, self-resetting: putFlag sets
// 0→1, waitFlag clears 1→0. No epoch counter needed.

constexpr int kCasMaxRanks  = 8;
constexpr int kCasFlagAlign = 128; // cache-line align each block's flags

template <int Sem>
DINLINE uint32_t cas_flag(uint32_t* addr, uint32_t compare, uint32_t val)
{
    __atomic_compare_exchange_n(addr, &compare, val, false, Sem, __ATOMIC_RELAXED);
    return compare;
}

template <int Sem>
DINLINE void putFlag(uint32_t* addr)
{
    while(cas_flag<Sem>(addr, 0u, 1u) != 0u)
        ;
}

template <int Sem>
DINLINE void waitFlag(uint32_t* addr)
{
    while(cas_flag<Sem>(addr, 1u, 0u) != 1u)
        ;
}

// Flag buffer layout: flags[block * kCasMaxRanks + senderRank].
// Each rank allocates its own flag buffer (IPC-shared); peerFlags[r] points
// to rank r's buffer.
DINLINE int casFlagIdx(int senderRank, int block)
{
    return block * kCasMaxRanks + senderRank;
}

// CAS grid barrier: all blocks synchronise across GPUs.
// hasPrev=true  → __syncthreads() before (flush preceding writes)
// hasNext=true  → __syncthreads() after  (ensure subsequent reads see data)
template <int ngpus, bool hasPrev, bool hasNext>
DINLINE void cas_sync(uint32_t* const* __restrict__ peerFlags, int selfRank)
{
    if constexpr(hasPrev)
        __syncthreads();

    if(threadIdx.x < ngpus)
    {
        int peerRank = threadIdx.x;
        // Signal: write into peer's flag buffer
        if constexpr(hasPrev)
            putFlag<__ATOMIC_RELEASE>(peerFlags[peerRank] + casFlagIdx(selfRank, blockIdx.x));
        else
            putFlag<__ATOMIC_RELAXED>(peerFlags[peerRank] + casFlagIdx(selfRank, blockIdx.x));

        // Wait: poll own flag buffer
        if constexpr(hasNext)
            waitFlag<__ATOMIC_ACQUIRE>(peerFlags[selfRank] + casFlagIdx(peerRank, blockIdx.x));
        else
            waitFlag<__ATOMIC_RELAXED>(peerFlags[selfRank] + casFlagIdx(peerRank, blockIdx.x));
    }

    if constexpr(hasNext)
        __syncthreads();
}

// ---------------------------------------------------------------------------
// CAS 2-shot allreduce (reduce-scatter + allgather, pull model)
// ---------------------------------------------------------------------------
// Uses CAS barriers between phases instead of flag-in-data. Each rank reads
// from all peers' registered IPC buffers (pull), no scratch needed. Three
// barriers: acquire → RS → release+acquire → AG → release.

// RS writes into the IPC-registered input buffer (in_ptrs[selfRank]) so that
// peers can read the reduced chunk via their view of the same IPC buffer in the
// AG phase. The final result is assembled into `result` during AG.
template <typename T, int ngpus, int BLOCK_SIZE = 256, int UNROLL = 4>
__global__ void __launch_bounds__(BLOCK_SIZE) ar_cas_2shot_gfx1250(
    RankData* __restrict__ _input_dp,
    uint32_t* const* __restrict__ peerFlags,
    T* __restrict__ result,
    int rank,
    int size)
{
    constexpr int pack_size = 16 / sizeof(T);
    constexpr int unroll    = UNROLL;
    using P                 = typename opus::vector_t<T, pack_size>;
    using A                 = typename opus::vector_t<opus::fp32_t, pack_size>;

    const int tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int nthds = blockDim.x * gridDim.x;

    const int chunkSize = size / ngpus;   // in pack units
    const int myChunkOff = rank * chunkSize;

    P* ipc_ptrs[ngpus];
#pragma unroll
    for(int i = 0; i < ngpus; ++i)
        ipc_ptrs[i] = (P*)_input_dp->ptrs[i];

    // Barrier 1: acquire — ensure all ranks' sendbuffs are visible
    cas_sync<ngpus, false, true>(peerFlags, rank);

    // ---- Reduce-Scatter: reduce my chunk, write to IPC buffer ----
    {
        P* myIpc = ipc_ptrs[rank];
        const int aligned = (chunkSize / unroll) * unroll;
        for(int base = tid * unroll; base < aligned; base += nthds * unroll)
        {
            P inp_reg[ngpus][unroll];
#pragma unroll
            for(int g = 0; g < ngpus; ++g)
            {
#pragma unroll
                for(int u = 0; u < unroll; ++u)
                    inp_reg[g][u] = ipc_ptrs[g][myChunkOff + base + u];
            }
#pragma unroll
            for(int u = 0; u < unroll; ++u)
            {
                A acc;
#pragma unroll
                for(int j = 0; j < pack_size; ++j)
                    acc[j] = upcast_s(inp_reg[0][u][j]);
#pragma unroll
                for(int g = 1; g < ngpus; ++g)
                {
#pragma unroll
                    for(int j = 0; j < pack_size; ++j)
                        acc[j] += upcast_s(inp_reg[g][u][j]);
                }
                P ov;
#pragma unroll
                for(int j = 0; j < pack_size; ++j)
                    ov[j] = downcast_s<T>(acc[j]);
                myIpc[myChunkOff + base + u] = ov;
            }
        }
        for(int idx = aligned + tid; idx < chunkSize; idx += nthds)
        {
            A acc;
#pragma unroll
            for(int j = 0; j < pack_size; ++j)
                acc[j] = upcast_s(ipc_ptrs[0][myChunkOff + idx][j]);
#pragma unroll
            for(int g = 1; g < ngpus; ++g)
            {
#pragma unroll
                for(int j = 0; j < pack_size; ++j)
                    acc[j] += upcast_s(ipc_ptrs[g][myChunkOff + idx][j]);
            }
            P ov;
#pragma unroll
            for(int j = 0; j < pack_size; ++j)
                ov[j] = downcast_s<T>(acc[j]);
            myIpc[myChunkOff + idx] = ov;
        }
    }

    // Barrier 2: release+acquire — RS writes in IPC buffer visible to all peers
    cas_sync<ngpus, true, true>(peerFlags, rank);

    // ---- AllGather: copy all chunks from IPC buffers to result ----
    {
        const int aligned = (chunkSize / unroll) * unroll;
#pragma unroll
        for(int g = 0; g < ngpus; ++g)
        {
            int peer = (rank + g) % ngpus;
            int peerOff = peer * chunkSize;
            for(int base = tid * unroll; base < aligned; base += nthds * unroll)
            {
#pragma unroll
                for(int u = 0; u < unroll; ++u)
                    reinterpret_cast<P*>(result)[peerOff + base + u] =
                        ipc_ptrs[peer][peerOff + base + u];
            }
            for(int idx = aligned + tid; idx < chunkSize; idx += nthds)
                reinterpret_cast<P*>(result)[peerOff + idx] =
                    ipc_ptrs[peer][peerOff + idx];
        }
    }

    // Barrier 3: release — AG writes complete
    cas_sync<ngpus, true, false>(peerFlags, rank);
}

// ---------------------------------------------------------------------------
// gfx1250 allreduce kernel
// ---------------------------------------------------------------------------
template <typename T, int ngpus, bool is_broadcast_reg_outptr = false>
__global__ void __launch_bounds__(256, 2) ar_gfx1250_naive_unroll4(
    RankData* _input_dp,
    RankData* _output_dp,
    RankSignals sg,
    Signal* self_sg,
    T* __restrict__ result,
    int rank,
    int size)
{
    constexpr int pack_size = 16 / sizeof(T);
    constexpr int unroll    = 4;
    using P                 = typename opus::vector_t<T, pack_size>;
    using A                 = typename opus::vector_t<opus::fp32_t, pack_size>;
    int tid    = blockIdx.x * blockDim.x + threadIdx.x;
    int nthds  = blockDim.x * gridDim.x;
    const P* ptrs[ngpus];
#pragma unroll
    for(int i = 0; i < ngpus; i++)
    {
        int target = (rank + i) % ngpus;
        ptrs[i]    = (const P*)_input_dp->ptrs[target];
    }
    start_sync<ngpus>(sg, self_sg, rank);
    int aligned_size = (size / unroll) * unroll;
    for(int base = tid * unroll; base < aligned_size; base += nthds * unroll)
    {
      P inp_reg[ngpus][unroll];
#pragma unroll
      for (int i = 0; i < ngpus; ++i)
      {
#pragma unroll
        for (int j = 0; j < unroll; ++j)
          inp_reg[i][j] = ptrs[i][base + j];
      }
      A rslt_tmp[unroll];
      P rslt_reg[unroll];
#pragma unroll
      for (int u = 0; u < unroll; ++u)
      {
#pragma unroll
        for (int j = 0; j < pack_size; ++j)
          rslt_tmp[u][j] = upcast_s(inp_reg[0][u][j]);
#pragma unroll
        for (int g = 1; g < ngpus; ++g)
        {
#pragma unroll
          for (int j = 0; j < pack_size; ++j)
            rslt_tmp[u][j] += upcast_s(inp_reg[g][u][j]);
        }
      }
#pragma unroll
      for (int u = 0; u < unroll; ++u)
      {
#pragma unroll
        for (int j = 0; j < pack_size; ++j)
          rslt_reg[u][j] = downcast_s<T>(rslt_tmp[u][j]);
        *(reinterpret_cast<P*>(result) + base + u) = rslt_reg[u];
      }
    }
    for(int idx = aligned_size + tid; idx < size; idx += nthds)
    {
      A acc;
#pragma unroll
      for (int j = 0; j < pack_size; ++j)
        acc[j] = upcast_s(ptrs[0][idx][j]);
#pragma unroll
      for (int i = 1; i < ngpus; ++i)
      {
#pragma unroll
        for (int j = 0; j < pack_size; ++j)
          acc[j] += upcast_s(ptrs[i][idx][j]);
      }
      P out_val;
#pragma unroll
      for (int j = 0; j < pack_size; ++j)
        out_val[j] = downcast_s<T>(acc[j]);
      *(reinterpret_cast<P*>(result) + idx) = out_val;
    }
    end_sync<ngpus, true>(sg, self_sg, rank);
}

// ---------------------------------------------------------------------------
// gfx1250 allgather kernel — scalar fallback (size not pack-aligned)
// ---------------------------------------------------------------------------
template <typename T, int ngpus>
__global__ void __launch_bounds__(512, 1) ag_gfx1250_scalar(
    RankData* _input_dp,
    RankSignals sg,
    Signal* self_sg,
    T* __restrict__ result,
    int rank,
    int size)
{
    int tid    = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    const T* ptrs[ngpus];
#pragma unroll
    for(int i = 0; i < ngpus; i++)
    {
        ptrs[i] = (const T*)_input_dp->ptrs[i];
    }
    start_sync<ngpus>(sg, self_sg, rank);
    for(int idx = tid; idx < size; idx += stride)
    {
#pragma unroll
        for(int i = 0; i < ngpus; ++i)
        {
            int gpu_idx = (rank + i) % ngpus;
            result[gpu_idx * size + idx] = ptrs[gpu_idx][idx];
        }
    }
    end_sync<ngpus, true>(sg, self_sg, rank);
}

template <typename T, int ngpus>
__global__ void __launch_bounds__(256, 2) ag_gfx1250_naive_vec(
    RankData* _input_dp,
    RankSignals sg,
    Signal* self_sg,
    T* __restrict__ result,
    int rank,
    int size)
{
    constexpr int pack_size = 16 / sizeof(T);
    using P                 = typename opus::vector_t<T, pack_size>;
    int index    = blockIdx.x * blockDim.x + threadIdx.x;
    int stride  = blockDim.x * gridDim.x;
    const P* ptrs[ngpus];
#pragma unroll
    for(int i = 0; i < ngpus; i++)
    {
        ptrs[i] = (const P*)_input_dp->ptrs[i];
    }
    start_sync<ngpus>(sg, self_sg, rank);
    for (int idx = index; idx < size; idx += stride)
    {
#pragma unroll
      for (int i = 0; i < ngpus; ++i)
      {
        int rank_idx = (rank + i) % ngpus;
        *(reinterpret_cast<P*>(result) + size * rank_idx + idx) = ptrs[rank_idx][idx];
      }
    }
    end_sync<ngpus, true>(sg, self_sg, rank);
}

// ---------------------------------------------------------------------------
// gfx1250 allgather kernel — vectorized unroll4
// ---------------------------------------------------------------------------
template <typename T, int ngpus>
__global__ void __launch_bounds__(256, 2) ag_gfx1250_naive_unroll4(
    RankData* _input_dp,
    RankSignals sg,
    Signal* self_sg,
    T* __restrict__ result,
    int rank,
    int size)
{
    constexpr int pack_size = 16 / sizeof(T);
    constexpr int unroll    = 4;
    using P                 = typename opus::vector_t<T, pack_size>;
    int index    = blockIdx.x * blockDim.x * unroll + threadIdx.x;
    int stride  = blockDim.x * gridDim.x * unroll;
    const P* ptrs[ngpus];
#pragma unroll
    for(int i = 0; i < ngpus; i++)
    {
        ptrs[i] = (const P*)_input_dp->ptrs[i];
    }
    start_sync<ngpus>(sg, self_sg, rank);
    for (int idx = index; idx + blockDim.x * (unroll - 1) < size; idx += stride)
    {
#pragma unroll
      for (int i = 0; i < ngpus; ++i)
      {
        int rank_idx = (rank + i) % ngpus;
#pragma unroll
        for (int j = 0; j < unroll; ++j)
        {
          *(reinterpret_cast<P*>(result) + size * rank_idx + idx + j * blockDim.x) = ptrs[rank_idx][idx + j * blockDim.x];
        }
      }
    }
    end_sync<ngpus, true>(sg, self_sg, rank);
}

template <typename T, int ngpus>
__global__ void __launch_bounds__(512, 1) ag_gfx1250_lastdim(RankData* _dp,
                                                            RankSignals sg,
                                                            Signal* self_sg,
                                                            T* __restrict__ result,
                                                            int rank,
                                                            int size,
                                                            int last_dim_size)
{
    constexpr int unroll    = 4;
    constexpr int pack_size = 16 / sizeof(T);
    using P                 = typename opus::vector_t<T, pack_size>;
    int tid                 = blockIdx.x * blockDim.x * unroll + threadIdx.x;
    int stride              = gridDim.x * blockDim.x * unroll;

    last_dim_size /= pack_size;
    const P* ptrs[ngpus];

#pragma unroll
    for(int i = 0; i < ngpus; ++i)
    {
        ptrs[i] = (const P*)_dp->ptrs[i];
    }
    start_sync<ngpus>(sg, self_sg, rank);

    for(int idx = tid; idx < size; idx += stride)
    {
#pragma unroll
      for (int i = 0; i < ngpus; ++i)
      {
        int rank_idx = (rank + i) % ngpus;
#pragma unroll
        for (int j = 0; j < unroll; ++j)
        {
          int read_idx = idx + j * blockDim.x;
          if (read_idx >= size) break;
          int y = read_idx / last_dim_size;
          int x = read_idx % last_dim_size;
          int write_idx = (ngpus * y + rank_idx) * last_dim_size + x;
          *(reinterpret_cast<P*>(result) + write_idx) = ptrs[rank_idx][read_idx];
        }
      }
    }
    end_sync<ngpus, true>(sg, self_sg, rank);
}


template <typename T, int ngpus>
__global__ void __launch_bounds__(256, 2) ag_gfx1250_warpsplit_unroll4(
    RankData* _input_dp,
    RankSignals sg,
    Signal* self_sg,
    T* __restrict__ result,
    int rank,
    int size)
{
    constexpr int pack_size = 16 / sizeof(T);
    constexpr int unroll    = 4;
    constexpr int tnum_gpu = 256 / ngpus;
    using P                 = typename opus::vector_t<T, pack_size>;
    int warp_id = threadIdx.x / tnum_gpu;
    int lane_id = threadIdx.x % tnum_gpu;
    int index    = blockIdx.x * tnum_gpu * unroll + lane_id;
    int stride  = blockDim.x * tnum_gpu * unroll;
    const P* ptrs[ngpus];
#pragma unroll
    for(int i = 0; i < ngpus; i++)
    {
        ptrs[i] = (const P*)_input_dp->ptrs[i];
    }
    start_sync<ngpus>(sg, self_sg, rank);
    for (int idx = index; idx + tnum_gpu * (unroll - 1) < size; idx += stride)
    {
#pragma unroll
      for (int i = 0; i < unroll; ++i)
      {
        P* rslt_addr = reinterpret_cast<P*>(result) + warp_id * size + idx + tnum_gpu * i;
        *rslt_addr = ptrs[warp_id][idx + i * tnum_gpu];
      }
    }
    end_sync<ngpus, true>(sg, self_sg, rank);
}

// ---------------------------------------------------------------------------
// gfx1250 bandwidth test kernel
// ---------------------------------------------------------------------------
template <typename T, int unroll>
__global__ void  p2p_bandwidth_test_kernel(
    RankData* _input_dp,
    RankSignals sg,
    Signal* self_sg,
    T* __restrict__ result,
    int rank,
    int size)
{
    constexpr int pack_size = 16 / sizeof(T);
    using P                 = typename opus::vector_t<T, pack_size>;
    int index    = blockIdx.x * blockDim.x * unroll + threadIdx.x;
    int stride  = blockDim.x * gridDim.x * unroll;
    const P* ptrs[2];
#pragma unroll
    for(int i = 0; i < 2; i++)
    {
        ptrs[i] = (const P*)_input_dp->ptrs[i];
    }
    start_sync<2>(sg, self_sg, rank);
    for (int idx = index; idx < size; idx += stride)
    {
      P reg[unroll];
#pragma unroll
      for (int i = 0; i < unroll; ++i)
      {
        reg[i] = ptrs[(rank + 1) % 2][idx + i * blockDim.x];
      }
#pragma unroll
      for (int i = 0; i < unroll; ++i)
      {
        *(reinterpret_cast<P*>(result) + idx + i * blockDim.x) = reg[i];
      }
    }
    // end_sync<2, true>(sg, self_sg, rank);
}

// ---------------------------------------------------------------------------
// gfx1250 reduce_scatter kernels
// ---------------------------------------------------------------------------
enum class ReduceScatterSplitDim : int { kFirst = 0, kLast = 1, kMid = 2 };

// reduce_scatter, scatter on first dim — vectorized.
// cond: numel % (ngpus * pack_size) == 0
// shape: input flat numel -> output flat numel / ngpus
template <typename T, int ngpus>
__global__ void __launch_bounds__(512, 1) rs_gfx1250_split_first_dim(
    RankData* _dp, RankSignals sg, Signal* self_sg,
    T* __restrict__ result, int rank, int range)
{
    int tid                 = blockIdx.x * blockDim.x + threadIdx.x;
    int stride              = blockDim.x * gridDim.x;
    constexpr int pack_size = 16 / sizeof(T);
    using P                 = typename opus::vector_t<T, pack_size>;
    using A                 = typename opus::vector_t<opus::fp32_t, pack_size>;
    const P* ptrs[ngpus];
#pragma unroll
    for(int i = 0; i < ngpus; i++)
    {
        int target = (rank + i) % ngpus;
        ptrs[i]    = (const P*)_dp->ptrs[target];
    }
    start_sync<ngpus>(sg, self_sg, rank);
    for(int idx = tid; idx < range; idx += stride)
    {
        int load_index = rank * range + idx;
        A acc;
#pragma unroll
        for(int j = 0; j < pack_size; ++j)
            acc[j] = upcast_s(ptrs[0][load_index][j]);
#pragma unroll
        for(int g = 1; g < ngpus; ++g)
        {
#pragma unroll
            for(int j = 0; j < pack_size; ++j)
                acc[j] += upcast_s(ptrs[g][load_index][j]);
        }
        P out_val;
#pragma unroll
        for(int j = 0; j < pack_size; ++j)
            out_val[j] = downcast_s<T>(acc[j]);
        *(reinterpret_cast<P*>(result) + idx) = out_val;
    }
    end_sync<ngpus, true>(sg, self_sg, rank);
}

// reduce_scatter, scatter on last dim — scalar fallback.
// cond: n % ngpus == 0
// shape: input (m, n) -> output (m, n / ngpus)
template <typename T, int ngpus>
__global__ void __launch_bounds__(256, 1) rs_gfx1250_split_lastdim_naive(
    RankData* _dp, RankSignals sg, Signal* self_sg,
    T* __restrict__ result, int rank, int m, int n)
{
    int size      = m * n / ngpus;
    int splited_n = n / ngpus;
    int index     = blockIdx.x * blockDim.x + threadIdx.x;
    const T* ptrs[ngpus];
#pragma unroll
    for(int i = 0; i < ngpus; ++i)
    {
        int target = (rank + i) % ngpus;
        ptrs[i]    = (const T*)_dp->ptrs[target];
    }
    start_sync<ngpus>(sg, self_sg, rank);
    for(int i = index; i < size; i += blockDim.x * gridDim.x)
    {
        int index_x    = i % splited_n;
        int index_y    = i / splited_n;
        int load_index = index_y * n + rank * splited_n + index_x;
        opus::fp32_t rslt_reg = 0.0f;
#pragma unroll
        for(int j = 0; j < ngpus; ++j)
            rslt_reg += upcast_s(ptrs[j][load_index]);
        result[i] = downcast_s<T>(rslt_reg);
    }
    end_sync<ngpus, true>(sg, self_sg, rank);
}

// reduce_scatter, scatter on last dim — vectorized.
// cond: n % (ngpus * pack_size) == 0
// shape: input (m, n) -> output (m, n / ngpus)
template <typename T, int ngpus>
__global__ void __launch_bounds__(256, 1) rs_gfx1250_split_lastdim(
    RankData* _dp, RankSignals sg, Signal* self_sg,
    T* __restrict__ result, int rank, int m, int n)
{
    constexpr int pack_size = 16 / sizeof(T);
    using P                 = typename opus::vector_t<T, pack_size>;
    using A                 = typename opus::vector_t<opus::fp32_t, pack_size>;
    int size        = m * n / (ngpus * pack_size);
    int splited_n   = n / (ngpus * pack_size);
    int packed_dim_n = n / pack_size;
    int index       = blockIdx.x * blockDim.x + threadIdx.x;
    const P* ptrs[ngpus];
#pragma unroll
    for(int i = 0; i < ngpus; ++i)
    {
        int target = (rank + i) % ngpus;
        ptrs[i]    = (const P*)_dp->ptrs[target];
    }
    start_sync<ngpus>(sg, self_sg, rank);
    for(int i = index; i < size; i += blockDim.x * gridDim.x)
    {
        int index_x    = i % splited_n;
        int index_y    = i / splited_n;
        int load_index = index_y * packed_dim_n + rank * splited_n + index_x;
        P inp_reg[ngpus];
#pragma unroll
        for(int g = 0; g < ngpus; ++g)
            inp_reg[g] = ptrs[g][load_index];
        A acc;
#pragma unroll
        for(int j = 0; j < pack_size; ++j)
            acc[j] = upcast_s(inp_reg[0][j]);
#pragma unroll
        for(int g = 1; g < ngpus; ++g)
        {
#pragma unroll
            for(int j = 0; j < pack_size; ++j)
                acc[j] += upcast_s(inp_reg[g][j]);
        }
        P out_val;
#pragma unroll
        for(int j = 0; j < pack_size; ++j)
            out_val[j] = downcast_s<T>(acc[j]);
        *(reinterpret_cast<P*>(result) + i) = out_val;
    }
    end_sync<ngpus, true>(sg, self_sg, rank);
}

// reduce_scatter, scatter on middle dim — scalar fallback.
// cond: n % ngpus == 0
// shape: input (m, n, k) -> output (m, n / ngpus, k)
template <typename T, int ngpus>
__global__ void __launch_bounds__(256, 1) rs_gfx1250_split_middim_naive(
    RankData* _dp, RankSignals sg, Signal* self_sg,
    T* __restrict__ result, int rank, int m, int n, int k)
{
    int size      = m * n * k / ngpus;
    int splited_n = n / ngpus;
    int index     = blockIdx.x * blockDim.x + threadIdx.x;
    const T* ptrs[ngpus];
#pragma unroll
    for(int i = 0; i < ngpus; ++i)
    {
        int target = (rank + i) % ngpus;
        ptrs[i]    = (const T*)_dp->ptrs[target];
    }
    start_sync<ngpus>(sg, self_sg, rank);
    for(int i = index; i < size; i += blockDim.x * gridDim.x)
    {
        int index_m    = i / (splited_n * k);
        int index_n    = (i % (splited_n * k)) / k;
        int index_k    = (i % (splited_n * k)) % k;
        int load_index = index_m * (n * k) + (rank * splited_n + index_n) * k + index_k;
        opus::fp32_t rslt_reg = 0.0f;
#pragma unroll
        for(int j = 0; j < ngpus; ++j)
            rslt_reg += upcast_s(ptrs[j][load_index]);
        result[i] = downcast_s<T>(rslt_reg);
    }
    end_sync<ngpus, true>(sg, self_sg, rank);
}

// reduce_scatter, scatter on middle dim — vectorized along k.
// cond: n % ngpus == 0 && k % pack_size == 0
// shape: input (m, n, k) -> output (m, n / ngpus, k)
template <typename T, int ngpus>
__global__ void __launch_bounds__(256, 1) rs_gfx1250_split_middim(
    RankData* _dp, RankSignals sg, Signal* self_sg,
    T* __restrict__ result, int rank, int m, int n, int k)
{
    constexpr int pack_size = 16 / sizeof(T);
    using P                 = typename opus::vector_t<T, pack_size>;
    using A                 = typename opus::vector_t<opus::fp32_t, pack_size>;
    int size         = m * n * k / (pack_size * ngpus);
    int splited_n    = n / ngpus;
    int packed_dim_k = k / pack_size;
    int index        = blockIdx.x * blockDim.x + threadIdx.x;
    const P* ptrs[ngpus];
#pragma unroll
    for(int i = 0; i < ngpus; ++i)
    {
        int target = (rank + i) % ngpus;
        ptrs[i]    = (const P*)_dp->ptrs[target];
    }
    start_sync<ngpus>(sg, self_sg, rank);
    for(int i = index; i < size; i += blockDim.x * gridDim.x)
    {
        int index_m    = i / (splited_n * packed_dim_k);
        int index_n    = (i % (splited_n * packed_dim_k)) / packed_dim_k;
        int index_k    = (i % (splited_n * packed_dim_k)) % packed_dim_k;
        int load_index = index_m * (n * packed_dim_k) + (rank * splited_n + index_n) * packed_dim_k + index_k;
        P inp_reg[ngpus];
#pragma unroll
        for(int g = 0; g < ngpus; ++g)
            inp_reg[g] = ptrs[g][load_index];
        A acc;
#pragma unroll
        for(int j = 0; j < pack_size; ++j)
            acc[j] = upcast_s(inp_reg[0][j]);
#pragma unroll
        for(int g = 1; g < ngpus; ++g)
        {
#pragma unroll
            for(int j = 0; j < pack_size; ++j)
                acc[j] += upcast_s(inp_reg[g][j]);
        }
        P out_val;
#pragma unroll
        for(int j = 0; j < pack_size; ++j)
            out_val[j] = downcast_s<T>(acc[j]);
        *(reinterpret_cast<P*>(result) + i) = out_val;
    }
    end_sync<ngpus, true>(sg, self_sg, rank);
}

// ---------------------------------------------------------------------------
// sync latency
// ---------------------------------------------------------------------------
template <int ngpus>
__global__ void start_sync_latency(RankSignals sg, Signal* self_sg, int rank)
{
  start_sync<ngpus>(sg, self_sg, rank);
}

template <int ngpus>
__global__ void end_sync_latency(RankSignals sg, Signal* self_sg, int rank)
{
  end_sync<ngpus>(sg, self_sg, rank);
}

template <int ngpus>
__global__ void two_sync_latency(RankSignals sg, Signal* self_sg, int rank)
{
  start_sync<ngpus>(sg, self_sg, rank);
  end_sync<ngpus>(sg, self_sg, rank);
}

// ---------------------------------------------------------------------------
// CustomAllreduce class (gfx1250-only, simplified)
// ---------------------------------------------------------------------------
// gfx1250: hipIpc is not available. Buffer sharing uses torch's
// cross-process CUDA tensor sharing; the C++ layer receives direct
// device pointers that torch already mapped into each process's VA.

class CustomAllreduce
{
public:
    int rank_;
    int world_size_;
    bool full_nvlink_;

    RankSignals sg_;
    std::unordered_map<void*, RankData*> input_buffer;
    std::unordered_map<void*, RankData*> output_buffers_;
    Signal* self_sg_;

    RankData *d_rank_data_base_, *d_rank_data_end_;
    std::vector<void*> graph_unreg_input_buffers_;
    std::vector<void*> graph_unreg_output_buffers_;

    // Opened hipIpc handles, kept so they can be closed at destruction. Only
    // populated on the IPC transport path (ROCm >= 7.15, where hipIpc works on
    // gfx1250). Empty on the VMM path — the destructor is then a no-op.
    using IPC_KEY = std::array<uint8_t, sizeof(hipIpcMemHandle_t)>;
    std::map<IPC_KEY, char*> ipc_handles_;

    // LL small-message fast path. Device table of per-rank scratch bases (each
    // = peer meta base + kLLScratchOffset, i.e. the region right after the peer
    // Signal in the shared meta buffer) and a persistent per-block epoch array.
    // Allocated lazily by ensure_ll_tables_() on the first LL launch.
    void**    d_ll_peers_       = nullptr;
    uint32_t* d_ll_block_flags_ = nullptr;

    // LL128 (128B-line) fast path. Independently hipMalloc'd scratch per rank
    // (not embedded in the meta buffer) for clean bench isolation.
    void*     d_ll128_scratch_    = nullptr; // this rank's scratch buffer
    void**    d_ll128_peers_      = nullptr; // device table of per-rank scratch bases
    uint32_t* d_ll128_epoch_dev_  = nullptr; // per-block epoch array[kMaxBlocks]

    // LL 1-shot POC: independently-allocated scratch for large-message bench.
    void*     d_ll_poc_scratch_      = nullptr;
    void**    d_ll_poc_peers_        = nullptr;
    uint32_t* d_ll_poc_block_flags_  = nullptr;

    // LL 2-shot POC: independently-allocated scratch (mirrors LL128 model).
    // Removes the 256 KiB meta-buffer cap for large-message benchmarking.
    void*     d_ll_2shot_scratch_      = nullptr;
    void**    d_ll_2shot_peers_        = nullptr;
    uint32_t* d_ll_2shot_block_flags_  = nullptr;

    // LL128 unroll2 POC (8-lane/16B, 1-shot, flag-in-data): independent scratch.
    void*     d_ll128_unroll2_scratch_     = nullptr;
    void**    d_ll128_unroll2_peers_       = nullptr;
    uint32_t* d_ll128_unroll2_block_flags_ = nullptr;

    // LL128 unroll4 POC (8-lane/16B, 1-shot, flag-in-data): independent scratch.
    void*     d_ll128_unroll4_scratch_     = nullptr;
    void**    d_ll128_unroll4_peers_       = nullptr;
    uint32_t* d_ll128_unroll4_block_flags_ = nullptr;

    // Separated-flag unroll4 (per-thread, no group, data/flag split): scratch.
    void*     d_flaglast_scratch_     = nullptr;
    void**    d_flaglast_peers_       = nullptr;
    uint32_t* d_flaglast_block_flags_ = nullptr;

    // CAS 2-shot: per-rank flag buffer for CAS-based putFlag/waitFlag sync.
    // Each rank allocates flags[kMaxBlocks * kCasMaxRanks], shared via IPC.
    void*     d_cas_flags_       = nullptr; // this rank's flag buffer
    void**    d_cas_peer_flags_  = nullptr; // device table of all ranks' flag ptrs

    // gfx1250: hipIpc is not available. Instead, each rank's Signal buffer
    // is a torch-shared tensor whose device pointer is exchanged via the
    // distributed store.  The constructor receives the remote pointers
    // directly (torch already mapped them into this process's VA space).
    CustomAllreduce(Signal* meta,
                    void* rank_data,
                    size_t rank_data_sz,
                    const std::vector<int64_t>& all_meta_ptrs,
                    int rank,
                    bool fully_connected = true)
        : rank_(rank),
          world_size_(all_meta_ptrs.size()),
          full_nvlink_(fully_connected),
          self_sg_(meta),
          d_rank_data_base_(reinterpret_cast<RankData*>(rank_data)),
          d_rank_data_end_(d_rank_data_base_ + rank_data_sz / sizeof(RankData))
    {
        for(int i = 0; i < world_size_; i++)
        {
            sg_.signals[i] = reinterpret_cast<Signal*>(all_meta_ptrs[i]);
        }
        // Build the LL scratch/epoch tables now, at construction, rather than
        // lazily on the first LL launch. The lazy path would run hipMalloc /
        // hipMemcpy / hipMemset the first time allreduce() routes to LL, and if
        // that first call happens inside a CUDA-graph capture (no eager warm-up
        // before capture) those runtime calls are illegal mid-capture and abort.
        // sg_.signals[] is populated above, so the peer scratch bases are ready.
        if(ll_enabled())
            ensure_ll_tables_();
    }

    // IPC transport overload (ROCm >= 7.15): hipIpc works on gfx1250, so peer
    // meta buffers are shared via IPC handles instead of VMM-exported fds. This
    // mirrors the old-arch path — resolve each remote handle to a local VA via
    // hipIpcOpenMemHandle and add its offset. The kernel is unchanged; only how
    // the peer pointers are obtained differs.
    CustomAllreduce(Signal* meta,
                    void* rank_data,
                    size_t rank_data_sz,
                    const hipIpcMemHandle_t* handles,
                    const std::vector<int64_t>& offsets,
                    int rank,
                    bool fully_connected = true)
        : rank_(rank),
          world_size_(offsets.size()),
          full_nvlink_(fully_connected),
          self_sg_(meta),
          d_rank_data_base_(reinterpret_cast<RankData*>(rank_data)),
          d_rank_data_end_(d_rank_data_base_ + rank_data_sz / sizeof(RankData))
    {
        for(int i = 0; i < world_size_; i++)
        {
            if(i != rank_)
            {
                char* handle = open_ipc_handle(&handles[i]);
                handle += offsets[i];
                sg_.signals[i] = reinterpret_cast<Signal*>(handle);
            }
            else
            {
                sg_.signals[i] = self_sg_;
            }
        }
        // Eager LL-table build (see the VMM-overload constructor above): keeps
        // hipMalloc/hipMemcpy/hipMemset out of the first LL allreduce, which may
        // land inside a CUDA-graph capture and abort. sg_.signals[] is ready.
        if(ll_enabled())
            ensure_ll_tables_();
    }

    char* open_ipc_handle(const void* ipc_handle)
    {
        auto [it, new_handle] = ipc_handles_.insert({*((IPC_KEY*)ipc_handle), nullptr});
        if(new_handle)
        {
            char* ipc_ptr;
            HIP_CALL(hipIpcOpenMemHandle((void**)&ipc_ptr,
                                         *((const hipIpcMemHandle_t*)ipc_handle),
                                         hipIpcMemLazyEnablePeerAccess));
            it->second = ipc_ptr;
        }
        return it->second;
    }

    ~CustomAllreduce()
    {
        // No-op on the VMM path (ipc_handles_ empty); closes opened peer
        // handles on the IPC path.
        for(auto [_, ptr] : ipc_handles_)
        {
            HIP_CALL(hipIpcCloseMemHandle(ptr));
        }
        if(d_ll_peers_)
            (void)hipFree(d_ll_peers_);
        if(d_ll_block_flags_)
            (void)hipFree(d_ll_block_flags_);
        if(d_ll128_scratch_)
            (void)hipFree(d_ll128_scratch_);
        if(d_ll128_peers_)
            (void)hipFree(d_ll128_peers_);
        if(d_ll128_epoch_dev_)
            (void)hipFree(d_ll128_epoch_dev_);
        if(d_ll_poc_scratch_)
            (void)hipFree(d_ll_poc_scratch_);
        if(d_ll_poc_peers_)
            (void)hipFree(d_ll_poc_peers_);
        if(d_ll_poc_block_flags_)
            (void)hipFree(d_ll_poc_block_flags_);
        if(d_ll_2shot_scratch_)
            (void)hipFree(d_ll_2shot_scratch_);
        if(d_ll_2shot_peers_)
            (void)hipFree(d_ll_2shot_peers_);
        if(d_ll_2shot_block_flags_)
            (void)hipFree(d_ll_2shot_block_flags_);
        if(d_ll128_unroll2_scratch_)
            (void)hipFree(d_ll128_unroll2_scratch_);
        if(d_ll128_unroll2_peers_)
            (void)hipFree(d_ll128_unroll2_peers_);
        if(d_ll128_unroll2_block_flags_)
            (void)hipFree(d_ll128_unroll2_block_flags_);
        if(d_ll128_unroll4_scratch_)
            (void)hipFree(d_ll128_unroll4_scratch_);
        if(d_ll128_unroll4_peers_)
            (void)hipFree(d_ll128_unroll4_peers_);
        if(d_ll128_unroll4_block_flags_)
            (void)hipFree(d_ll128_unroll4_block_flags_);
        if(d_flaglast_scratch_)
            (void)hipFree(d_flaglast_scratch_);
        if(d_flaglast_peers_)
            (void)hipFree(d_flaglast_peers_);
        if(d_flaglast_block_flags_)
            (void)hipFree(d_flaglast_block_flags_);
        if(d_cas_flags_)
            (void)hipFree(d_cas_flags_);
        if(d_cas_peer_flags_)
            (void)hipFree(d_cas_peer_flags_);
    }

    // Whether the LL small-message fast path is enabled. On by default; set
    // AITER_CUSTOM_AR_DISABLE_LL=1 to force the naive kernel for all sizes.
    static bool ll_enabled()
    {
        static const bool disabled = []() {
            const char* e = std::getenv("AITER_CUSTOM_AR_DISABLE_LL");
            if(!e)
                return false;
            std::string v(e);
            return v == "1" || v == "true" || v == "yes" || v == "on" ||
                   v == "TRUE" || v == "YES" || v == "ON";
        }();
        return !disabled;
    }

    // Lazily build the per-rank LL scratch pointer table and per-block epoch.
    // sg_.signals[i] is each rank's meta base (populated by both constructors);
    // the LL scratch sits at + kLLScratchOffset. The shared meta buffer is
    // zero-initialized by the caller, which resets the LL flags (0 == cleared).
    void ensure_ll_tables_()
    {
        if(d_ll_peers_)
            return;
        std::vector<void*> peers(world_size_);
        for(int i = 0; i < world_size_; ++i)
            peers[i] = reinterpret_cast<char*>(sg_.signals[i]) + kLLScratchOffset;
        HIP_CALL(hipMalloc(&d_ll_peers_, sizeof(void*) * world_size_));
        HIP_CALL(hipMemcpy(
            d_ll_peers_, peers.data(), sizeof(void*) * world_size_, hipMemcpyHostToDevice));
        HIP_CALL(hipMalloc(&d_ll_block_flags_, sizeof(uint32_t) * kMaxBlocks));
        HIP_CALL(hipMemset(d_ll_block_flags_, 0, sizeof(uint32_t) * kMaxBlocks));
    }

    // LL 1-shot POC: independent scratch alloc + peer table init.
    void* alloc_ll_poc_scratch_()
    {
        if(!d_ll_poc_scratch_)
        {
            size_t scratchSz = ll2shotScratchBytes(world_size_);
            HIP_CALL(hipExtMallocWithFlags(&d_ll_poc_scratch_, scratchSz,
                                           hipDeviceMallocUncached));
            HIP_CALL(hipMemset(d_ll_poc_scratch_, 0, scratchSz));

            HIP_CALL(hipExtMallocWithFlags((void**)&d_ll_poc_block_flags_,
                                           sizeof(uint32_t) * kMaxBlocks,
                                           hipDeviceMallocUncached));
            HIP_CALL(hipMemset(d_ll_poc_block_flags_, 0,
                               sizeof(uint32_t) * kMaxBlocks));
        }
        return d_ll_poc_scratch_;
    }

    void init_ll_poc_peers_ipc_(const hipIpcMemHandle_t* handles,
                                const int64_t* offsets)
    {
        if(d_ll_poc_peers_)
            return;
        alloc_ll_poc_scratch_();
        std::vector<void*> peers(world_size_);
        for(int i = 0; i < world_size_; ++i)
        {
            if(i != rank_)
            {
                char* handle = open_ipc_handle((void*)&handles[i]);
                handle += offsets[i];
                peers[i] = handle;
            }
            else
            {
                peers[i] = d_ll_poc_scratch_;
            }
        }
        HIP_CALL(hipMalloc(&d_ll_poc_peers_, sizeof(void*) * world_size_));
        HIP_CALL(hipMemcpy(d_ll_poc_peers_, peers.data(),
                           sizeof(void*) * world_size_, hipMemcpyHostToDevice));
    }

    // LL 2-shot POC: independent scratch alloc + peer table init.
    void* alloc_ll_2shot_scratch_()
    {
        if(!d_ll_2shot_scratch_)
        {
            size_t scratchSz = ll2shotScratchBytes(world_size_);
            HIP_CALL(hipExtMallocWithFlags(&d_ll_2shot_scratch_, scratchSz,
                                           hipDeviceMallocUncached));
            HIP_CALL(hipMemset(d_ll_2shot_scratch_, 0, scratchSz));

            HIP_CALL(hipExtMallocWithFlags((void**)&d_ll_2shot_block_flags_,
                                           sizeof(uint32_t) * kMaxBlocks,
                                           hipDeviceMallocUncached));
            HIP_CALL(hipMemset(d_ll_2shot_block_flags_, 0,
                               sizeof(uint32_t) * kMaxBlocks));
        }
        return d_ll_2shot_scratch_;
    }

    void init_ll_2shot_peers_(const std::vector<int64_t>& all_ptrs)
    {
        if(d_ll_2shot_peers_)
            return;
        alloc_ll_2shot_scratch_();
        std::vector<void*> peers(world_size_);
        for(int i = 0; i < world_size_; ++i)
            peers[i] = (i != rank_) ? (void*)all_ptrs[i] : d_ll_2shot_scratch_;
        HIP_CALL(hipMalloc(&d_ll_2shot_peers_, sizeof(void*) * world_size_));
        HIP_CALL(hipMemcpy(d_ll_2shot_peers_, peers.data(),
                           sizeof(void*) * world_size_, hipMemcpyHostToDevice));
    }

    void init_ll_2shot_peers_ipc_(const hipIpcMemHandle_t* handles,
                                  const int64_t* offsets)
    {
        if(d_ll_2shot_peers_)
            return;
        alloc_ll_2shot_scratch_();
        std::vector<void*> peers(world_size_);
        for(int i = 0; i < world_size_; ++i)
        {
            if(i != rank_)
            {
                char* handle = open_ipc_handle((void*)&handles[i]);
                handle += offsets[i];
                peers[i] = handle;
            }
            else
            {
                peers[i] = d_ll_2shot_scratch_;
            }
        }
        HIP_CALL(hipMalloc(&d_ll_2shot_peers_, sizeof(void*) * world_size_));
        HIP_CALL(hipMemcpy(d_ll_2shot_peers_, peers.data(),
                           sizeof(void*) * world_size_, hipMemcpyHostToDevice));
    }

    void* alloc_ll128_unroll2_scratch_()
    {
        if(!d_ll128_unroll2_scratch_)
        {
            size_t scratchSz = ll128Unroll2ScratchBytes(world_size_);
            HIP_CALL(hipExtMallocWithFlags(&d_ll128_unroll2_scratch_, scratchSz,
                                           hipDeviceMallocUncached));
            HIP_CALL(hipMemset(d_ll128_unroll2_scratch_, 0, scratchSz));

            HIP_CALL(hipExtMallocWithFlags((void**)&d_ll128_unroll2_block_flags_,
                                           sizeof(uint32_t) * kMaxBlocks,
                                           hipDeviceMallocUncached));
            HIP_CALL(hipMemset(d_ll128_unroll2_block_flags_, 0,
                               sizeof(uint32_t) * kMaxBlocks));
        }
        return d_ll128_unroll2_scratch_;
    }

    void init_ll128_unroll2_peers_(const std::vector<int64_t>& all_ptrs)
    {
        if(d_ll128_unroll2_peers_)
            return;
        alloc_ll128_unroll2_scratch_();
        std::vector<void*> peers(world_size_);
        for(int i = 0; i < world_size_; ++i)
            peers[i] = (i != rank_) ? (void*)all_ptrs[i] : d_ll128_unroll2_scratch_;
        HIP_CALL(hipMalloc(&d_ll128_unroll2_peers_, sizeof(void*) * world_size_));
        HIP_CALL(hipMemcpy(d_ll128_unroll2_peers_, peers.data(),
                           sizeof(void*) * world_size_, hipMemcpyHostToDevice));
    }

    void init_ll128_unroll2_peers_ipc_(const hipIpcMemHandle_t* handles,
                                       const int64_t* offsets)
    {
        if(d_ll128_unroll2_peers_)
            return;
        alloc_ll128_unroll2_scratch_();
        std::vector<void*> peers(world_size_);
        for(int i = 0; i < world_size_; ++i)
        {
            if(i != rank_)
            {
                char* handle = open_ipc_handle((void*)&handles[i]);
                handle += offsets[i];
                peers[i] = handle;
            }
            else
            {
                peers[i] = d_ll128_unroll2_scratch_;
            }
        }
        HIP_CALL(hipMalloc(&d_ll128_unroll2_peers_, sizeof(void*) * world_size_));
        HIP_CALL(hipMemcpy(d_ll128_unroll2_peers_, peers.data(),
                           sizeof(void*) * world_size_, hipMemcpyHostToDevice));
    }

    // ---- LL128 unroll4 POC scratch + peer table ----

    void* alloc_ll128_unroll4_scratch_()
    {
        if(!d_ll128_unroll4_scratch_)
        {
            size_t scratchSz = ll128Unroll4ScratchBytes(world_size_);
            HIP_CALL(hipExtMallocWithFlags(&d_ll128_unroll4_scratch_, scratchSz,
                                           hipDeviceMallocUncached));
            HIP_CALL(hipMemset(d_ll128_unroll4_scratch_, 0, scratchSz));

            HIP_CALL(hipExtMallocWithFlags((void**)&d_ll128_unroll4_block_flags_,
                                           sizeof(uint32_t) * kMaxBlocks,
                                           hipDeviceMallocUncached));
            HIP_CALL(hipMemset(d_ll128_unroll4_block_flags_, 0,
                               sizeof(uint32_t) * kMaxBlocks));
        }
        return d_ll128_unroll4_scratch_;
    }

    void init_ll128_unroll4_peers_(const std::vector<int64_t>& all_ptrs)
    {
        if(d_ll128_unroll4_peers_)
            return;
        alloc_ll128_unroll4_scratch_();
        std::vector<void*> peers(world_size_);
        for(int i = 0; i < world_size_; ++i)
            peers[i] = (i != rank_) ? (void*)all_ptrs[i] : d_ll128_unroll4_scratch_;
        HIP_CALL(hipMalloc(&d_ll128_unroll4_peers_, sizeof(void*) * world_size_));
        HIP_CALL(hipMemcpy(d_ll128_unroll4_peers_, peers.data(),
                           sizeof(void*) * world_size_, hipMemcpyHostToDevice));
    }

    void init_ll128_unroll4_peers_ipc_(const hipIpcMemHandle_t* handles,
                                       const int64_t* offsets)
    {
        if(d_ll128_unroll4_peers_)
            return;
        alloc_ll128_unroll4_scratch_();
        std::vector<void*> peers(world_size_);
        for(int i = 0; i < world_size_; ++i)
        {
            if(i != rank_)
            {
                char* handle = open_ipc_handle((void*)&handles[i]);
                handle += offsets[i];
                peers[i] = handle;
            }
            else
            {
                peers[i] = d_ll128_unroll4_scratch_;
            }
        }
        HIP_CALL(hipMalloc(&d_ll128_unroll4_peers_, sizeof(void*) * world_size_));
        HIP_CALL(hipMemcpy(d_ll128_unroll4_peers_, peers.data(),
                           sizeof(void*) * world_size_, hipMemcpyHostToDevice));
    }

    void* alloc_ll128_scratch_()
    {
        if(!d_ll128_scratch_)
        {
            size_t scratchSz = ll128ScratchBytes(world_size_);
            HIP_CALL(hipExtMallocWithFlags(&d_ll128_scratch_, scratchSz, hipDeviceMallocUncached));
            HIP_CALL(hipMemset(d_ll128_scratch_, 0, scratchSz));

            HIP_CALL(hipExtMallocWithFlags((void**)&d_ll128_epoch_dev_, sizeof(uint32_t) * kMaxBlocks, hipDeviceMallocUncached));
            HIP_CALL(hipMemset(d_ll128_epoch_dev_, 0, sizeof(uint32_t) * kMaxBlocks));
        }
        return d_ll128_scratch_;
    }

    void init_ll128_peers_(const std::vector<int64_t>& all_ptrs)
    {
        if(d_ll128_peers_)
            return;
        alloc_ll128_scratch_();
        std::vector<void*> peers(world_size_);
        for(int i = 0; i < world_size_; ++i)
            peers[i] = (i != rank_) ? (void*)all_ptrs[i] : d_ll128_scratch_;
        HIP_CALL(hipMalloc(&d_ll128_peers_, sizeof(void*) * world_size_));
        HIP_CALL(hipMemcpy(d_ll128_peers_, peers.data(),
                           sizeof(void*) * world_size_, hipMemcpyHostToDevice));
    }

    void init_ll128_peers_ipc_(const hipIpcMemHandle_t* handles,
                               const int64_t* offsets)
    {
        if(d_ll128_peers_)
            return;
        alloc_ll128_scratch_();
        std::vector<void*> peers(world_size_);
        for(int i = 0; i < world_size_; ++i)
        {
            if(i != rank_)
            {
                char* handle = open_ipc_handle((void*)&handles[i]);
                handle += offsets[i];
                peers[i] = handle;
            }
            else
            {
                peers[i] = d_ll128_scratch_;
            }
        }
        HIP_CALL(hipMalloc(&d_ll128_peers_, sizeof(void*) * world_size_));
        HIP_CALL(hipMemcpy(d_ll128_peers_, peers.data(),
                           sizeof(void*) * world_size_, hipMemcpyHostToDevice));
    }

    template <typename T>
    void allreduce_ll128(hipStream_t stream, const T* input, T* output,
                         size_t count)
    {
        if(!d_ll128_peers_)
            throw std::runtime_error(
                "all_reduce_ll128: LL128 peer table not initialised. "
                "Call alloc_ll128_scratch + init_ll128_peers before use.");

        const size_t bytes    = count * sizeof(T);
        if(bytes > ll128ScratchCapBytes())
            throw std::runtime_error(
                "all_reduce_ll128: message " + std::to_string(bytes) +
                "B exceeds scratch cap " + std::to_string(ll128ScratchCapBytes()) +
                "B (set AITER_LL128_SCRATCH_CAP_MB to increase)");
        const size_t nWords   = bytes >> 3;
        const size_t numLines = ll128NumLines(nWords);
        const size_t slotStrideLines = numLines; // compact per-call layout

        constexpr int threads = 1024;
        const int groups      = threads / kLL128Lanes;
        int blocks = std::min<int>(kLL128MaxBlocks,
                                   (int)((numLines + groups - 1) / groups));
        if(blocks < 1)
            blocks = 1;

        T* const* peers = reinterpret_cast<T* const*>(d_ll128_peers_);
        if(world_size_ == 2)
            ar_ll128_gfx1250<T, 2><<<blocks, threads, 0, stream>>>(
                peers, output, input, count, rank_,
                d_ll128_epoch_dev_, kLL128MaxBlocks, slotStrideLines);
        else
            ar_ll128_gfx1250<T, 4><<<blocks, threads, 0, stream>>>(
                peers, output, input, count, rank_,
                d_ll128_epoch_dev_, kLL128MaxBlocks, slotStrideLines);
    }

    template <typename T>
    void allreduce_ll128v_8lane(hipStream_t stream, const T* input, T* output,
                                size_t count)
    {
        if(!d_ll128_peers_)
            throw std::runtime_error(
                "all_reduce_ll128v_8lane: LL128 peer table not initialised.");

        const size_t bytes = count * sizeof(T);
        if(bytes > ll128ScratchCapBytes())
            throw std::runtime_error(
                "all_reduce_ll128v_8lane: message exceeds scratch cap");
        const size_t numLines = ll128v_NumLines(bytes);
        const size_t slotStrideLines = numLines;

        constexpr int threads = 1024;
        const int groups      = threads / kLL128v_Lanes;
        int blocks = std::min<int>(kLL128MaxBlocks,
                                   (int)((numLines + groups - 1) / groups));
        if(blocks < 1) blocks = 1;

        T* const* peers = reinterpret_cast<T* const*>(d_ll128_peers_);
        if(world_size_ == 2)
            ar_ll128v_8lane<T, 2><<<blocks, threads, 0, stream>>>(
                peers, output, input, count, rank_,
                d_ll128_epoch_dev_, kLL128MaxBlocks, slotStrideLines);
        else
            ar_ll128v_8lane<T, 4><<<blocks, threads, 0, stream>>>(
                peers, output, input, count, rank_,
                d_ll128_epoch_dev_, kLL128MaxBlocks, slotStrideLines);
    }

    template <typename T>
    void allreduce_ll128v_16lane_pair(hipStream_t stream, const T* input,
                                      T* output, size_t count,
                                      int threads_per_block = 1024)
    {
        if(!d_ll128_peers_)
            throw std::runtime_error(
                "all_reduce_ll128v_16lane_pair: LL128 peer table not initialised.");

        const size_t bytes = count * sizeof(T);
        if(bytes > ll128ScratchCapBytes())
            throw std::runtime_error(
                "all_reduce_ll128v_16lane_pair: message exceeds scratch cap");
        const size_t nWords   = bytes >> 3;
        const size_t numLines = ll128NumLines(nWords);
        const size_t slotStrideLines = numLines;

        const int groups = threads_per_block / kLL128Lanes;
        int blocks = std::min<int>(kLL128MaxBlocks,
                                   (int)((numLines + groups - 1) / groups));
        if(blocks < 1) blocks = 1;

        T* const* peers = reinterpret_cast<T* const*>(d_ll128_peers_);

#define LAUNCH_LL128_16LP(NGPUS, BS)                                         \
    ar_ll128v_16lane_pair<T, NGPUS, BS><<<blocks, BS, 0, stream>>>(          \
        peers, output, input, count, rank_,                                  \
        d_ll128_epoch_dev_, kLL128MaxBlocks, slotStrideLines)

#define DISPATCH_LL128_16LP(NGPUS)                                           \
    switch(threads_per_block) {                                              \
    case 256:  LAUNCH_LL128_16LP(NGPUS, 256);  break;                       \
    case 512:  LAUNCH_LL128_16LP(NGPUS, 512);  break;                       \
    case 1024: LAUNCH_LL128_16LP(NGPUS, 1024); break;                       \
    default:                                                                 \
        throw std::invalid_argument(                                         \
            "allreduce_ll128v_16lane_pair: threads_per_block must be 256, 512 or 1024"); \
    }

        if(world_size_ == 2)
            DISPATCH_LL128_16LP(2)
        else
            DISPATCH_LL128_16LP(4)

#undef DISPATCH_LL128_16LP
#undef LAUNCH_LL128_16LP
    }

    template <typename T>
    void allreduce_ll128v_16lane_pair_unroll(hipStream_t stream, const T* input,
                                             T* output, size_t count,
                                             int threads_per_block = 1024,
                                             int unroll_factor = 2)
    {
        if(!d_ll128_peers_)
            throw std::runtime_error(
                "all_reduce_ll128v_16lane_pair_unroll: LL128 peer table not initialised.");

        const size_t bytes = count * sizeof(T);
        if(bytes > ll128ScratchCapBytes())
            throw std::runtime_error(
                "all_reduce_ll128v_16lane_pair_unroll: message exceeds scratch cap");
        const size_t nWords   = bytes >> 3;
        const size_t numLines = ll128NumLines(nWords);
        const size_t slotStrideLines = numLines;

        const int groups = threads_per_block / kLL128Lanes;
        int blocks = std::min<int>(kLL128MaxBlocks,
                                   (int)((numLines + groups - 1) / groups));
        if(blocks < 1) blocks = 1;

        T* const* peers = reinterpret_cast<T* const*>(d_ll128_peers_);

#define LAUNCH_LL128_16LP_UNR(NGPUS, BS, UF)                                \
    ar_ll128v_16lane_pair_unroll<T, NGPUS, BS, UF><<<blocks, BS, 0, stream>>>( \
        peers, output, input, count, rank_,                                  \
        d_ll128_epoch_dev_, kLL128MaxBlocks, slotStrideLines)

#define DISPATCH_LL128_16LP_UNR_BS(NGPUS, UF)                               \
    switch(threads_per_block) {                                              \
    case 256:  LAUNCH_LL128_16LP_UNR(NGPUS, 256,  UF); break;              \
    case 512:  LAUNCH_LL128_16LP_UNR(NGPUS, 512,  UF); break;              \
    case 1024: LAUNCH_LL128_16LP_UNR(NGPUS, 1024, UF); break;              \
    default:                                                                 \
        throw std::invalid_argument(                                         \
            "allreduce_ll128v_16lane_pair_unroll: threads_per_block must be 256, 512 or 1024"); \
    }

#define DISPATCH_LL128_16LP_UNR(NGPUS)                                       \
    switch(unroll_factor) {                                                   \
    case 2:  DISPATCH_LL128_16LP_UNR_BS(NGPUS, 2);  break;                  \
    case 4:  DISPATCH_LL128_16LP_UNR_BS(NGPUS, 4);  break;                  \
    case 8:  DISPATCH_LL128_16LP_UNR_BS(NGPUS, 8);  break;                  \
    case 16: DISPATCH_LL128_16LP_UNR_BS(NGPUS, 16); break;                  \
    default:                                                                  \
        throw std::invalid_argument(                                          \
            "allreduce_ll128v_16lane_pair_unroll: unroll_factor must be 2, 4, 8 or 16"); \
    }

        if(world_size_ == 2)
            DISPATCH_LL128_16LP_UNR(2)
        else
            DISPATCH_LL128_16LP_UNR(4)

#undef DISPATCH_LL128_16LP_UNR
#undef DISPATCH_LL128_16LP_UNR_BS
#undef LAUNCH_LL128_16LP_UNR
    }

    // LL small-message all-reduce. Reads `input` locally, pushes to peer scratch,
    // reduces into `output`. numel is the element count; bytes must be a multiple
    // of 16 and <= kLLScratchCapBytes (guaranteed by the routing threshold).
    template <typename T>
    void allreduce_ll(hipStream_t stream, const T* input, T* output, int numel,
                      int threads_per_block = 256)
    {
        ensure_ll_tables_();
        const size_t bytes = (size_t)numel * sizeof(T);
        const size_t nPk   = bytes >> 3; // 8 payload bytes per packet

        const int threads = threads_per_block;
        int blocks = std::min<int>(kMaxBlocks, (int)((nPk + threads - 1) / threads));
        if(blocks < 1)
            blocks = 1;

        T* const* peers = reinterpret_cast<T* const*>(d_ll_peers_);

#define LAUNCH_LL(NGPUS, BS)                                                 \
    ar_ll_gfx1250<T, NGPUS, BS><<<blocks, BS, 0, stream>>>(                 \
        peers, output, input, nPk, rank_, d_ll_block_flags_)

#define DISPATCH_LL(NGPUS)                                                   \
    switch(threads_per_block) {                                              \
    case 256:  LAUNCH_LL(NGPUS, 256);  break;                               \
    case 512:  LAUNCH_LL(NGPUS, 512);  break;                               \
    case 1024: LAUNCH_LL(NGPUS, 1024); break;                               \
    default:                                                                 \
        throw std::invalid_argument(                                         \
            "allreduce_ll: threads_per_block must be 256, 512 or 1024");     \
    }

        if(world_size_ == 2)
            DISPATCH_LL(2)
        else
            DISPATCH_LL(4)

#undef DISPATCH_LL
#undef LAUNCH_LL
    }

    // LL 1-shot POC: uses independently-allocated scratch for large messages.
    template <typename T>
    void allreduce_ll_poc(hipStream_t stream, const T* input, T* output,
                          int numel, int threads_per_block = 256)
    {
        if(!d_ll_poc_peers_)
            throw std::runtime_error(
                "allreduce_ll_poc: LL POC peer table not initialised. "
                "Call alloc_ll_poc_scratch + init_ll_poc_peers_ipc before use.");

        const size_t bytes = (size_t)numel * sizeof(T);
        const size_t nPk   = bytes >> 3;
        const size_t slotCap = ll2shotSlotCapPk();

        if(nPk > slotCap)
            throw std::runtime_error(
                "allreduce_ll_poc: packet count exceeds scratch slot capacity");

        int blocks = std::min<int>(kMaxBlocks,
                                   (int)((nPk + threads_per_block - 1) / threads_per_block));
        if(blocks < 1)
            blocks = 1;

        T* const* peers = reinterpret_cast<T* const*>(d_ll_poc_peers_);

#define LAUNCH_LL_POC(NGPUS, BS)                                             \
    ar_ll_gfx1250<T, NGPUS, BS><<<blocks, BS, 0, stream>>>(                 \
        peers, output, input, nPk, rank_, d_ll_poc_block_flags_, slotCap)

#define DISPATCH_LL_POC(NGPUS)                                               \
    switch(threads_per_block) {                                              \
    case 256:  LAUNCH_LL_POC(NGPUS, 256);  break;                           \
    case 512:  LAUNCH_LL_POC(NGPUS, 512);  break;                           \
    case 1024: LAUNCH_LL_POC(NGPUS, 1024); break;                           \
    default:                                                                 \
        throw std::invalid_argument(                                         \
            "allreduce_ll_poc: threads_per_block must be 256, 512 or 1024"); \
    }

        if(world_size_ == 2)
            DISPATCH_LL_POC(2)
        else
            DISPATCH_LL_POC(4)

#undef DISPATCH_LL_POC
#undef LAUNCH_LL_POC
    }

    // LL regcache: register-cached 1-shot (reuses LL POC scratch).
    template <typename T>
    void allreduce_ll_regcache(hipStream_t stream, const T* input, T* output,
                               int numel, int threads_per_block = 256)
    {
        if(!d_ll_poc_peers_)
            throw std::runtime_error(
                "allreduce_ll_regcache: LL POC peer table not initialised. "
                "Call alloc_ll_poc_scratch + init_ll_poc_peers_ipc before use.");

        const size_t bytes = (size_t)numel * sizeof(T);
        const size_t nPk   = bytes >> 3;
        const size_t slotCap = ll2shotSlotCapPk();

        if(nPk > slotCap)
            throw std::runtime_error(
                "allreduce_ll_regcache: packet count exceeds scratch slot capacity");

        int blocks = std::min<int>(kMaxBlocks,
                                   (int)((nPk + threads_per_block - 1) / threads_per_block));
        if(blocks < 1)
            blocks = 1;

        T* const* peers = reinterpret_cast<T* const*>(d_ll_poc_peers_);

#define LAUNCH_LL_RC(NGPUS, BS)                                              \
    ar_ll_regcache_gfx1250<T, NGPUS, BS><<<blocks, BS, 0, stream>>>(        \
        peers, output, input, nPk, rank_, d_ll_poc_block_flags_, slotCap)

#define DISPATCH_LL_RC(NGPUS)                                                \
    switch(threads_per_block) {                                              \
    case 256:  LAUNCH_LL_RC(NGPUS, 256);  break;                            \
    case 512:  LAUNCH_LL_RC(NGPUS, 512);  break;                            \
    case 1024: LAUNCH_LL_RC(NGPUS, 1024); break;                            \
    default:                                                                 \
        throw std::invalid_argument(                                         \
            "allreduce_ll_regcache: threads_per_block must be 256, 512 or 1024"); \
    }

        if(world_size_ == 2)
            DISPATCH_LL_RC(2)
        else
            DISPATCH_LL_RC(4)

#undef DISPATCH_LL_RC
#undef LAUNCH_LL_RC
    }

    // LL dwordx4: 16B-read 1-shot (reuses LL POC scratch).
    template <typename T>
    void allreduce_ll_dwordx4(hipStream_t stream, const T* input, T* output,
                              int numel, int threads_per_block = 256)
    {
        if(!d_ll_poc_peers_)
            throw std::runtime_error(
                "allreduce_ll_dwordx4: LL POC peer table not initialised. "
                "Call alloc_ll_poc_scratch + init_ll_poc_peers_ipc before use.");

        const size_t bytes = (size_t)numel * sizeof(T);
        const size_t nPk   = bytes >> 3;
        const size_t slotCap = ll2shotSlotCapPk();

        if(nPk > slotCap)
            throw std::runtime_error(
                "allreduce_ll_dwordx4: packet count exceeds scratch slot capacity");
        if(nPk & 1)
            throw std::runtime_error(
                "allreduce_ll_dwordx4: packet count must be even");

        const size_t nPkPairs = nPk >> 1;
        int blocks = std::min<int>(kMaxBlocks,
                                   (int)((nPkPairs + threads_per_block - 1) / threads_per_block));
        if(blocks < 1)
            blocks = 1;

        T* const* peers = reinterpret_cast<T* const*>(d_ll_poc_peers_);

#define LAUNCH_LL_DX4(NGPUS, BS)                                             \
    ar_ll_dwordx4_gfx1250<T, NGPUS, BS><<<blocks, BS, 0, stream>>>(         \
        peers, output, input, nPk, rank_, d_ll_poc_block_flags_, slotCap)

#define DISPATCH_LL_DX4(NGPUS)                                               \
    switch(threads_per_block) {                                              \
    case 256:  LAUNCH_LL_DX4(NGPUS, 256);  break;                           \
    case 512:  LAUNCH_LL_DX4(NGPUS, 512);  break;                           \
    case 1024: LAUNCH_LL_DX4(NGPUS, 1024); break;                           \
    default:                                                                 \
        throw std::invalid_argument(                                         \
            "allreduce_ll_dwordx4: threads_per_block must be 256, 512 or 1024"); \
    }

        if(world_size_ == 2)
            DISPATCH_LL_DX4(2)
        else
            DISPATCH_LL_DX4(4)

#undef DISPATCH_LL_DX4
#undef LAUNCH_LL_DX4
    }

    // LL 2-shot allreduce (fused RS+AG, single kernel launch).
    // Uses independently-allocated scratch (not meta buffer) for large messages.
    template <typename T>
    void allreduce_ll_2shot(hipStream_t stream, const T* input, T* output,
                            int numel, int threads_per_block = 256)
    {
        if(!d_ll_2shot_peers_)
            throw std::runtime_error(
                "all_reduce_ll_2shot: LL 2-shot peer table not initialised. "
                "Call alloc_ll_2shot_scratch + init_ll_2shot_peers before use.");

        const size_t bytes = (size_t)numel * sizeof(T);
        const size_t nPk   = bytes >> 3;

        if(nPk % (size_t)world_size_ != 0)
            throw std::runtime_error(
                "all_reduce_ll_2shot: packet count must be divisible by world_size");

        const size_t chunkPk = nPk / (size_t)world_size_;
        // Each bank now holds two stages (RS input + reduced result), so a
        // single call needs 2 banks * 2 stages * nRanks * chunkPk packets, i.e.
        // the physical scratch (2 * nRanks * slotCap) fits only chunkPk<=cap/2.
        if(chunkPk > ll2shotSlotCapPk() / 2)
            throw std::runtime_error(
                "all_reduce_ll_2shot: per-rank chunk exceeds scratch cap/2 "
                "(set AITER_LL_2SHOT_SCRATCH_CAP_MB to increase)");

        const size_t slotStridePk = chunkPk;

        int blocks = std::min<int>(kMaxBlocks,
                                   (int)((chunkPk + threads_per_block - 1) / threads_per_block));
        if(blocks < 1)
            blocks = 1;

        T* const* peers = reinterpret_cast<T* const*>(d_ll_2shot_peers_);

#define LAUNCH_LL_2SHOT(NGPUS, BS)                                           \
    ar_ll_2shot_gfx1250<T, NGPUS, BS><<<blocks, BS, 0, stream>>>(           \
        peers, output, input, nPk, rank_,                                    \
        d_ll_2shot_block_flags_, slotStridePk)

#define DISPATCH_LL_2SHOT(NGPUS)                                             \
    switch(threads_per_block) {                                              \
    case 256:  LAUNCH_LL_2SHOT(NGPUS, 256);  break;                         \
    case 512:  LAUNCH_LL_2SHOT(NGPUS, 512);  break;                         \
    case 1024: LAUNCH_LL_2SHOT(NGPUS, 1024); break;                         \
    default:                                                                 \
        throw std::invalid_argument(                                         \
            "allreduce_ll_2shot: threads_per_block must be 256, 512 or 1024"); \
    }

        if(world_size_ == 2)
            DISPATCH_LL_2SHOT(2)
        else
            DISPATCH_LL_2SHOT(4)

#undef DISPATCH_LL_2SHOT
#undef LAUNCH_LL_2SHOT
    }

    // LL128 unroll2 1-shot allreduce (8-lane group, 16B per lane, flag-in-data).
    // POC: world_size == 4 and 2-byte dtypes only. Each rank pushes its input to
    // every peer's uncached scratch, then polls its own scratch (spinning on the
    // in-line flag) and reduces in fp32 into output.
    template <typename T>
    void allreduce_ll128_unroll2(hipStream_t stream, const T* input, T* output,
                                 int numel, int threads_per_block = 256)
    {
        if(world_size_ != 4)
            throw std::runtime_error(
                "allreduce_ll128_unroll2: POC supports world_size == 4 only");
        if(!d_ll128_unroll2_peers_)
            throw std::runtime_error(
                "allreduce_ll128_unroll2: peer table not initialised. Call "
                "alloc_ll128_unroll2_scratch + init_ll128_unroll2_peers[_ipc] first.");

        const size_t bytes = (size_t)numel * sizeof(T);
        if(bytes % 16 != 0)
            throw std::runtime_error(
                "allreduce_ll128_unroll2: byte count must be a multiple of 16");

        // 240B payload per 8-lane group (unroll2: 2 x 128B lines = 256B scratch).
        const size_t total_group = (bytes + 239) / 240;
        const size_t capGroups   = (ll128ScratchCapBytes() + 239) / 240;
        if(total_group > capGroups)
            throw std::runtime_error(
                "allreduce_ll128_unroll2: message exceeds scratch cap "
                "(set AITER_LL128_SCRATCH_CAP_MB to increase)");

        T* const* peers = reinterpret_cast<T* const*>(d_ll128_unroll2_peers_);

#define LAUNCH_LL128_UNROLL2(BS)                                              \
    do {                                                                      \
        constexpr int gpb = (BS) / 8;                                         \
        int blocks = std::min<int>(LL128_MAX_BLOCK_NUM,                        \
                                   (int)((total_group + gpb - 1) / gpb));     \
        if(blocks < 1) blocks = 1;                                            \
        ar_ll128_vec_unroll2<T, 4, BS><<<blocks, (BS), 0, stream>>>(          \
            input, output, peers, d_ll128_unroll2_block_flags_,              \
            rank_, numel);                                                    \
    } while(0)

        switch(threads_per_block)
        {
        case 256:  LAUNCH_LL128_UNROLL2(256);  break;
        case 512:  LAUNCH_LL128_UNROLL2(512);  break;
        case 1024: LAUNCH_LL128_UNROLL2(1024); break;
        default:
            throw std::invalid_argument(
                "allreduce_ll128_unroll2: threads_per_block must be 256, 512 or 1024");
        }
#undef LAUNCH_LL128_UNROLL2
    }

    // LL128 unroll2 last-flag-only variant. Reuses unroll2 scratch/peers.
    template <typename T>
    void allreduce_ll128_unroll2_lastflag(hipStream_t stream, const T* input,
                                          T* output, int numel,
                                          int threads_per_block = 256)
    {
        if(world_size_ != 4)
            throw std::runtime_error(
                "allreduce_ll128_unroll2_lastflag: POC supports world_size == 4 only");
        if(!d_ll128_unroll2_peers_)
            throw std::runtime_error(
                "allreduce_ll128_unroll2_lastflag: peer table not initialised. Call "
                "alloc_ll128_unroll2_scratch + init_ll128_unroll2_peers[_ipc] first.");

        const size_t bytes = (size_t)numel * sizeof(T);
        if(bytes % 16 != 0)
            throw std::runtime_error(
                "allreduce_ll128_unroll2_lastflag: byte count must be a multiple of 16");

        const size_t nWords      = bytes / 8;
        const size_t total_group = (nWords + 14) / 15;
        const size_t capGroups   = (ll128ScratchCapBytes() + 119) / 120;
        if(total_group > capGroups)
            throw std::runtime_error(
                "allreduce_ll128_unroll2_lastflag: message exceeds scratch cap");

        T* const* peers = reinterpret_cast<T* const*>(d_ll128_unroll2_peers_);

#define LAUNCH_LL128_UNROLL2_LF(BS)                                           \
    do {                                                                      \
        constexpr int gpb = (BS) / 8;                                         \
        int blocks = std::min<int>(LL128_MAX_BLOCK_NUM,                        \
                                   (int)((total_group + gpb - 1) / gpb));     \
        if(blocks < 1) blocks = 1;                                            \
        ar_ll128_vec_unroll2_lastflag<T, 4, BS><<<blocks, (BS), 0, stream>>>( \
            input, output, peers, d_ll128_unroll2_block_flags_,              \
            rank_, numel);                                                    \
    } while(0)

        switch(threads_per_block)
        {
        case 256:  LAUNCH_LL128_UNROLL2_LF(256);  break;
        case 512:  LAUNCH_LL128_UNROLL2_LF(512);  break;
        case 1024: LAUNCH_LL128_UNROLL2_LF(1024); break;
        default:
            throw std::invalid_argument(
                "allreduce_ll128_unroll2_lastflag: threads_per_block must be 256, 512 or 1024");
        }
#undef LAUNCH_LL128_UNROLL2_LF
    }

    // LL128 unroll4 1-shot allreduce (8-lane group, 16B per lane, flag-in-data).
    // POC: world_size == 4 and 2-byte dtypes only.
    template <typename T>
    void allreduce_ll128_unroll4(hipStream_t stream, const T* input, T* output,
                                 int numel, int threads_per_block = 256)
    {
        if(world_size_ != 4)
            throw std::runtime_error(
                "allreduce_ll128_unroll4: POC supports world_size == 4 only");
        if(!d_ll128_unroll4_peers_)
            throw std::runtime_error(
                "allreduce_ll128_unroll4: peer table not initialised. Call "
                "alloc_ll128_unroll4_scratch + init_ll128_unroll4_peers[_ipc] first.");

        const size_t bytes = (size_t)numel * sizeof(T);
        if(bytes % 16 != 0)
            throw std::runtime_error(
                "allreduce_ll128_unroll4: byte count must be a multiple of 16");

        const size_t total_pack  = bytes / 16;
        const size_t total_group = (total_pack + 29) / 30;
        const size_t capGroups   = (ll128ScratchCapBytes() + 479) / 480;
        if(total_group > capGroups)
            throw std::runtime_error(
                "allreduce_ll128_unroll4: message exceeds scratch cap "
                "(set AITER_LL128_SCRATCH_CAP_MB to increase)");

        T* const* peers = reinterpret_cast<T* const*>(d_ll128_unroll4_peers_);

#define LAUNCH_LL128_UNROLL4(BS)                                              \
    do {                                                                      \
        constexpr int gpb = (BS) / 8;                                         \
        int blocks = std::min<int>(LL128_MAX_BLOCK_NUM,                        \
                                   (int)((total_group + gpb - 1) / gpb));     \
        if(blocks < 1) blocks = 1;                                            \
        ar_ll128_vec_unroll4<T, 4, BS><<<blocks, (BS), 0, stream>>>(          \
            input, output, peers, d_ll128_unroll4_block_flags_,              \
            rank_, numel);                                                    \
    } while(0)

        switch(threads_per_block)
        {
        case 256:  LAUNCH_LL128_UNROLL4(256);  break;
        case 512:  LAUNCH_LL128_UNROLL4(512);  break;
        case 1024: LAUNCH_LL128_UNROLL4(1024); break;
        default:
            throw std::invalid_argument(
                "allreduce_ll128_unroll4: threads_per_block must be 256, 512 or 1024");
        }
#undef LAUNCH_LL128_UNROLL4
    }

    // ---- Separated-flag unroll4 scratch + peer table ----

    void* alloc_flaglast_scratch_()
    {
        if(!d_flaglast_scratch_)
        {
            size_t scratchSz = sepFlagScratchBytes(world_size_);
            HIP_CALL(hipExtMallocWithFlags(&d_flaglast_scratch_, scratchSz,
                                           hipDeviceMallocUncached));
            HIP_CALL(hipMemset(d_flaglast_scratch_, 0, scratchSz));

            HIP_CALL(hipExtMallocWithFlags((void**)&d_flaglast_block_flags_,
                                           sizeof(uint32_t) * kMaxBlocks,
                                           hipDeviceMallocUncached));
            HIP_CALL(hipMemset(d_flaglast_block_flags_, 0,
                               sizeof(uint32_t) * kMaxBlocks));
        }
        return d_flaglast_scratch_;
    }

    void init_flaglast_peers_(const std::vector<int64_t>& all_ptrs)
    {
        if(d_flaglast_peers_)
            return;
        alloc_flaglast_scratch_();
        std::vector<void*> peers(world_size_);
        for(int i = 0; i < world_size_; ++i)
            peers[i] = (i != rank_) ? (void*)all_ptrs[i] : d_flaglast_scratch_;
        HIP_CALL(hipMalloc(&d_flaglast_peers_, sizeof(void*) * world_size_));
        HIP_CALL(hipMemcpy(d_flaglast_peers_, peers.data(),
                           sizeof(void*) * world_size_, hipMemcpyHostToDevice));
    }

    void init_flaglast_peers_ipc_(const hipIpcMemHandle_t* handles,
                                   const int64_t* offsets)
    {
        if(d_flaglast_peers_)
            return;
        alloc_flaglast_scratch_();
        std::vector<void*> peers(world_size_);
        for(int i = 0; i < world_size_; ++i)
        {
            if(i != rank_)
            {
                char* handle = open_ipc_handle((void*)&handles[i]);
                handle += offsets[i];
                peers[i] = handle;
            }
            else
            {
                peers[i] = d_flaglast_scratch_;
            }
        }
        HIP_CALL(hipMalloc(&d_flaglast_peers_, sizeof(void*) * world_size_));
        HIP_CALL(hipMemcpy(d_flaglast_peers_, peers.data(),
                           sizeof(void*) * world_size_, hipMemcpyHostToDevice));
    }

    // Separated-flag allreduce launcher (configurable unroll).
    template <typename T>
    void allreduce_flaglast(hipStream_t stream, const T* input,
                            T* output, int numel,
                            int threads_per_block = 256,
                            int unroll_factor = 4)
    {
        if(world_size_ != 4)
            throw std::runtime_error(
                "allreduce_flaglast: POC supports world_size == 4 only");
        if(!d_flaglast_peers_)
            throw std::runtime_error(
                "allreduce_flaglast: peer table not initialised. Call "
                "alloc_flaglast_scratch + init_flaglast_peers[_ipc] first.");

        const size_t bytes = (size_t)numel * sizeof(T);
        if(bytes % 16 != 0)
            throw std::runtime_error(
                "allreduce_flaglast: byte count must be a multiple of 16");

        const int total_packs = bytes / 16;
        const int block_chunk = threads_per_block * unroll_factor;
        if(total_packs % block_chunk != 0)
            throw std::runtime_error(
                "allreduce_flaglast: total_packs (" + std::to_string(total_packs) +
                ") must be a multiple of threads_per_block * unroll ("
                + std::to_string(block_chunk) + ")");

        if(bytes > ll128ScratchCapBytes())
            throw std::runtime_error(
                "allreduce_flaglast: message exceeds scratch cap");

        T* const* peers = reinterpret_cast<T* const*>(d_flaglast_peers_);

#define LAUNCH_SEP_FLAG(BS, UF)                                               \
    do {                                                                      \
        int blocks = std::min<int>(LL128_MAX_BLOCK_NUM,                        \
                        total_packs / ((BS) * (UF)));                         \
        if(blocks < 1) blocks = 1;                                            \
        ar_flaglast<T, 4, BS, UF><<<blocks, (BS), 0, stream>>>(              \
            input, output, peers, d_flaglast_block_flags_,                   \
            rank_, numel);                                                    \
    } while(0)

#define DISPATCH_UNROLL(BS)                                                   \
    switch(unroll_factor) {                                                   \
    case 1:  LAUNCH_SEP_FLAG(BS, 1);  break;                                 \
    case 2:  LAUNCH_SEP_FLAG(BS, 2);  break;                                 \
    case 4:  LAUNCH_SEP_FLAG(BS, 4);  break;                                 \
    case 8:  LAUNCH_SEP_FLAG(BS, 8);  break;                                 \
    case 16: LAUNCH_SEP_FLAG(BS, 16); break;                                 \
    default:                                                                  \
        throw std::invalid_argument(                                          \
            "allreduce_flaglast: unroll_factor must be 1, 2, 4, 8 or 16");   \
    }

        switch(threads_per_block)
        {
        case 256:  DISPATCH_UNROLL(256);  break;
        case 512:  DISPATCH_UNROLL(512);  break;
        case 1024: DISPATCH_UNROLL(1024); break;
        default:
            throw std::invalid_argument(
                "allreduce_flaglast: threads_per_block must be 256, 512 or 1024");
        }
#undef DISPATCH_UNROLL
#undef LAUNCH_SEP_FLAG
    }

    // Separated-flag 2-shot allreduce launcher (configurable unroll).
    // Reuses flaglast scratch/peers. Requires total_packs % (ngpus * tpb * uf) == 0.
    template <typename T>
    void allreduce_flaglast_2shot(hipStream_t stream, const T* input,
                                  T* output, int numel,
                                  int threads_per_block = 256,
                                  int unroll_factor = 4)
    {
        if(world_size_ != 4)
            throw std::runtime_error(
                "allreduce_flaglast_2shot: POC supports world_size == 4 only");
        if(!d_flaglast_peers_)
            throw std::runtime_error(
                "allreduce_flaglast_2shot: peer table not initialised.");

        const size_t bytes = (size_t)numel * sizeof(T);
        if(bytes % 16 != 0)
            throw std::runtime_error(
                "allreduce_flaglast_2shot: byte count must be a multiple of 16");

        const int total_packs = bytes / 16;
        const int chunk_packs = total_packs / world_size_;
        const int block_chunk = threads_per_block * unroll_factor;
        if(total_packs % world_size_ != 0 || chunk_packs % block_chunk != 0)
            throw std::runtime_error(
                "allreduce_flaglast_2shot: total_packs must be divisible by "
                "world_size * threads_per_block * unroll ("
                + std::to_string(world_size_ * block_chunk) + ")");

        if(bytes > ll128ScratchCapBytes())
            throw std::runtime_error(
                "allreduce_flaglast_2shot: message exceeds scratch cap");

        T* const* peers = reinterpret_cast<T* const*>(d_flaglast_peers_);

#define LAUNCH_SEP_2SHOT(BS, UF)                                              \
    do {                                                                      \
        int blocks = std::min<int>(LL128_MAX_BLOCK_NUM,                        \
                        chunk_packs / ((BS) * (UF)));                         \
        if(blocks < 1) blocks = 1;                                            \
        ar_flaglast_2shot<T, 4, BS, UF><<<blocks, (BS), 0, stream>>>(        \
            input, output, peers, d_flaglast_block_flags_,                   \
            rank_, numel);                                                    \
    } while(0)

#define DISPATCH_2SHOT_UNROLL(BS)                                             \
    switch(unroll_factor) {                                                   \
    case 1:  LAUNCH_SEP_2SHOT(BS, 1);  break;                               \
    case 2:  LAUNCH_SEP_2SHOT(BS, 2);  break;                               \
    case 4:  LAUNCH_SEP_2SHOT(BS, 4);  break;                               \
    case 8:  LAUNCH_SEP_2SHOT(BS, 8);  break;                               \
    case 16: LAUNCH_SEP_2SHOT(BS, 16); break;                               \
    default:                                                                  \
        throw std::invalid_argument(                                          \
            "allreduce_flaglast_2shot: unroll_factor must be 1, 2, 4, 8 or 16"); \
    }

        switch(threads_per_block)
        {
        case 256:  DISPATCH_2SHOT_UNROLL(256);  break;
        case 512:  DISPATCH_2SHOT_UNROLL(512);  break;
        case 1024: DISPATCH_2SHOT_UNROLL(1024); break;
        default:
            throw std::invalid_argument(
                "allreduce_flaglast_2shot: threads_per_block must be 256, 512 or 1024");
        }
#undef DISPATCH_2SHOT_UNROLL
#undef LAUNCH_SEP_2SHOT
    }

    // LL128 16lane-pair 2-shot allreduce (fused RS+AG, single kernel launch).
    template <typename T>
    void allreduce_ll128v_16lane_pair_2shot(hipStream_t stream,
                                            const T* input, T* output,
                                            size_t count,
                                            int threads_per_block = 1024)
    {
        if(!d_ll128_peers_)
            throw std::runtime_error(
                "all_reduce_ll128v_16lane_pair_2shot: LL128 peer table not initialised.");

        if(count % (size_t)world_size_ != 0)
            throw std::runtime_error(
                "all_reduce_ll128v_16lane_pair_2shot: count must be divisible by world_size");

        const size_t chunkElems = count / (size_t)world_size_;
        const size_t chunkBytes = chunkElems * sizeof(T);
        if(chunkBytes > ll128ScratchCapBytes())
            throw std::runtime_error(
                "all_reduce_ll128v_16lane_pair_2shot: per-rank chunk " +
                std::to_string(chunkBytes) +
                "B exceeds scratch cap " +
                std::to_string(ll128ScratchCapBytes()) + "B");

        const size_t chunkWords = chunkBytes >> 3;
        const size_t numLines   = ll128NumLines(chunkWords);
        const size_t slotStrideLines = numLines;

        const int groups = threads_per_block / kLL128Lanes;
        int blocks = std::min<int>(kLL128MaxBlocks,
                                   (int)((numLines + groups - 1) / groups));
        if(blocks < 1)
            blocks = 1;

        T* const* peers = reinterpret_cast<T* const*>(d_ll128_peers_);

#define LAUNCH_LL128_16LP_2SHOT(NGPUS, BS)                                   \
    ar_ll128v_16lane_pair_2shot<T, NGPUS, BS><<<blocks, BS, 0, stream>>>(    \
        peers, output, input, count, rank_,                                  \
        d_ll128_epoch_dev_, kLL128MaxBlocks, slotStrideLines)

#define DISPATCH_LL128_16LP_2SHOT(NGPUS)                                     \
    switch(threads_per_block) {                                              \
    case 256:  LAUNCH_LL128_16LP_2SHOT(NGPUS, 256);  break;                 \
    case 512:  LAUNCH_LL128_16LP_2SHOT(NGPUS, 512);  break;                 \
    case 1024: LAUNCH_LL128_16LP_2SHOT(NGPUS, 1024); break;                 \
    default:                                                                 \
        throw std::invalid_argument(                                         \
            "allreduce_ll128v_16lane_pair_2shot: threads_per_block must be 256, 512 or 1024"); \
    }

        if(world_size_ == 2)
            DISPATCH_LL128_16LP_2SHOT(2)
        else
            DISPATCH_LL128_16LP_2SHOT(4)

#undef DISPATCH_LL128_16LP_2SHOT
#undef LAUNCH_LL128_16LP_2SHOT
    }

    template <typename T>
    void allreduce_ll128v_16lane_pair_2shot_unroll(hipStream_t stream,
                                                    const T* input, T* output,
                                                    size_t count,
                                                    int threads_per_block = 1024,
                                                    int unroll_factor = 2)
    {
        if(!d_ll128_peers_)
            throw std::runtime_error(
                "all_reduce_ll128v_16lane_pair_2shot_unroll: LL128 peer table not initialised.");

        if(count % (size_t)world_size_ != 0)
            throw std::runtime_error(
                "all_reduce_ll128v_16lane_pair_2shot_unroll: count must be divisible by world_size");

        const size_t chunkElems = count / (size_t)world_size_;
        const size_t chunkBytes = chunkElems * sizeof(T);
        if(chunkBytes > ll128ScratchCapBytes())
            throw std::runtime_error(
                "all_reduce_ll128v_16lane_pair_2shot_unroll: per-rank chunk exceeds scratch cap");

        const size_t chunkWords = chunkBytes >> 3;
        const size_t numLines   = ll128NumLines(chunkWords);
        const size_t slotStrideLines = numLines;

        const int groups = threads_per_block / kLL128Lanes;
        int blocks = std::min<int>(kLL128MaxBlocks,
                                   (int)((numLines + groups - 1) / groups));
        if(blocks < 1)
            blocks = 1;

        T* const* peers = reinterpret_cast<T* const*>(d_ll128_peers_);

#define LAUNCH_LL128_16LP_2SHOT_UNR(NGPUS, BS, UF)                              \
    ar_ll128v_16lane_pair_2shot_unroll<T, NGPUS, BS, UF><<<blocks, BS, 0, stream>>>( \
        peers, output, input, count, rank_,                                      \
        d_ll128_epoch_dev_, kLL128MaxBlocks, slotStrideLines)

#define DISPATCH_LL128_16LP_2SHOT_UNR_BS(NGPUS, UF)                             \
    switch(threads_per_block) {                                                  \
    case 256:  LAUNCH_LL128_16LP_2SHOT_UNR(NGPUS, 256,  UF); break;            \
    case 512:  LAUNCH_LL128_16LP_2SHOT_UNR(NGPUS, 512,  UF); break;            \
    case 1024: LAUNCH_LL128_16LP_2SHOT_UNR(NGPUS, 1024, UF); break;            \
    default:                                                                     \
        throw std::invalid_argument(                                             \
            "allreduce_ll128v_16lane_pair_2shot_unroll: threads_per_block must be 256, 512 or 1024"); \
    }

#define DISPATCH_LL128_16LP_2SHOT_UNR(NGPUS)                                     \
    switch(unroll_factor) {                                                       \
    case 2:  DISPATCH_LL128_16LP_2SHOT_UNR_BS(NGPUS, 2);  break;               \
    case 4:  DISPATCH_LL128_16LP_2SHOT_UNR_BS(NGPUS, 4);  break;               \
    case 8:  DISPATCH_LL128_16LP_2SHOT_UNR_BS(NGPUS, 8);  break;               \
    case 16: DISPATCH_LL128_16LP_2SHOT_UNR_BS(NGPUS, 16); break;               \
    default:                                                                      \
        throw std::invalid_argument(                                              \
            "allreduce_ll128v_16lane_pair_2shot_unroll: unroll_factor must be 2, 4, 8 or 16"); \
    }

        if(world_size_ == 2)
            DISPATCH_LL128_16LP_2SHOT_UNR(2)
        else
            DISPATCH_LL128_16LP_2SHOT_UNR(4)

#undef DISPATCH_LL128_16LP_2SHOT_UNR
#undef DISPATCH_LL128_16LP_2SHOT_UNR_BS
#undef LAUNCH_LL128_16LP_2SHOT_UNR
    }

    // CAS 2-shot flag buffer allocation and peer table init.
    void* alloc_cas_flags_()
    {
        if(!d_cas_flags_)
        {
            size_t flagSz = (size_t)kMaxBlocks * kCasMaxRanks * sizeof(uint32_t);
            HIP_CALL(hipExtMallocWithFlags(&d_cas_flags_, flagSz,
                                           hipDeviceMallocUncached));
            HIP_CALL(hipMemset(d_cas_flags_, 0, flagSz));
        }
        return d_cas_flags_;
    }

    void init_cas_peers_(const std::vector<int64_t>& all_ptrs)
    {
        if(d_cas_peer_flags_)
            return;
        alloc_cas_flags_();
        std::vector<void*> peers(world_size_);
        for(int i = 0; i < world_size_; ++i)
            peers[i] = (i != rank_) ? (void*)all_ptrs[i] : d_cas_flags_;
        HIP_CALL(hipMalloc(&d_cas_peer_flags_, sizeof(void*) * world_size_));
        HIP_CALL(hipMemcpy(d_cas_peer_flags_, peers.data(),
                           sizeof(void*) * world_size_, hipMemcpyHostToDevice));
    }

    void init_cas_peers_ipc_(const hipIpcMemHandle_t* handles,
                             const int64_t* offsets)
    {
        if(d_cas_peer_flags_)
            return;
        alloc_cas_flags_();
        std::vector<void*> peers(world_size_);
        for(int i = 0; i < world_size_; ++i)
        {
            if(i != rank_)
            {
                char* handle = open_ipc_handle((void*)&handles[i]);
                handle += offsets[i];
                peers[i] = handle;
            }
            else
            {
                peers[i] = d_cas_flags_;
            }
        }
        HIP_CALL(hipMalloc(&d_cas_peer_flags_, sizeof(void*) * world_size_));
        HIP_CALL(hipMemcpy(d_cas_peer_flags_, peers.data(),
                           sizeof(void*) * world_size_, hipMemcpyHostToDevice));
    }

    // CAS 2-shot allreduce (pull model, barrier-based RS+AG).
    // RS writes reduced chunk into the IPC-registered input buffer; AG reads
    // from peers' IPC buffers and assembles the full result in `output`.
    template <typename T>
    void allreduce_cas_2shot(hipStream_t stream, T* input, T* output, int size,
                             int threads_per_block = 256, int unroll_factor = 4)
    {
        if(!d_cas_peer_flags_)
            throw std::runtime_error(
                "allreduce_cas_2shot: CAS flag table not initialised. "
                "Call alloc_cas_flags + init_cas_peers before use.");

        auto d = 16 / sizeof(T);
        if(size % d != 0)
            throw std::runtime_error(
                "allreduce_cas_2shot: size must be multiple of " + std::to_string(d));

        RankData* input_ptrs = get_buffer_RD(stream, input);
        size /= d;

        if(size % world_size_ != 0)
            throw std::runtime_error(
                "allreduce_cas_2shot: packed size must be divisible by world_size");

        int blocks = std::min(kMaxBlocks,
                              (size + threads_per_block * unroll_factor - 1) /
                              (threads_per_block * unroll_factor));
        if(blocks < 1) blocks = 1;

        uint32_t* const* flags = reinterpret_cast<uint32_t* const*>(d_cas_peer_flags_);

#define LAUNCH_CAS_2SHOT(NGPUS, BS, UF)                                      \
    ar_cas_2shot_gfx1250<T, NGPUS, BS, UF><<<blocks, BS, 0, stream>>>(       \
        input_ptrs, flags, output, rank_, size)

#define DISPATCH_CAS_2SHOT_BS(NGPUS, UF)                                     \
    switch(threads_per_block) {                                              \
    case 256:  LAUNCH_CAS_2SHOT(NGPUS, 256,  UF); break;                   \
    case 512:  LAUNCH_CAS_2SHOT(NGPUS, 512,  UF); break;                   \
    case 1024: LAUNCH_CAS_2SHOT(NGPUS, 1024, UF); break;                   \
    default:                                                                 \
        throw std::invalid_argument(                                         \
            "allreduce_cas_2shot: threads_per_block must be 256, 512 or 1024"); \
    }

#define DISPATCH_CAS_2SHOT(NGPUS)                                            \
    switch(unroll_factor) {                                                   \
    case 1:  DISPATCH_CAS_2SHOT_BS(NGPUS, 1);  break;                      \
    case 2:  DISPATCH_CAS_2SHOT_BS(NGPUS, 2);  break;                      \
    case 4:  DISPATCH_CAS_2SHOT_BS(NGPUS, 4);  break;                      \
    case 8:  DISPATCH_CAS_2SHOT_BS(NGPUS, 8);  break;                      \
    case 16: DISPATCH_CAS_2SHOT_BS(NGPUS, 16); break;                      \
    default:                                                                  \
        throw std::invalid_argument(                                          \
            "allreduce_cas_2shot: unroll_factor must be 1, 2, 4, 8 or 16");  \
    }

        if(world_size_ == 2)
            DISPATCH_CAS_2SHOT(2)
        else
            DISPATCH_CAS_2SHOT(4)

#undef DISPATCH_CAS_2SHOT
#undef DISPATCH_CAS_2SHOT_BS
#undef LAUNCH_CAS_2SHOT
    }

    // gfx1250: return raw device pointers (no hipIpc handles).
    std::vector<int64_t> get_graph_buffer_ptrs()
    {
        auto num_input_buffers  = graph_unreg_input_buffers_.size();
        auto num_output_buffers = graph_unreg_output_buffers_.size();
        auto num_buffers        = num_input_buffers + num_output_buffers;
        std::vector<int64_t> ptrs(num_buffers);
        for(size_t i = 0; i < num_input_buffers; i++)
            ptrs[i] = (int64_t)graph_unreg_input_buffers_[i];
        for(size_t i = 0; i < num_output_buffers; i++)
            ptrs[num_input_buffers + i] = (int64_t)graph_unreg_output_buffers_[i];
        return ptrs;
    }

    void check_rank_data_capacity(size_t num = 1)
    {
        if(d_rank_data_base_ + num > d_rank_data_end_)
            throw std::runtime_error("Rank data buffer is overflowed by " +
                                     std::to_string(d_rank_data_base_ + num - d_rank_data_end_));
    }

    // gfx1250: receive direct device pointers instead of IPC handles.
    void register_input_buffer(const std::vector<int64_t>& all_ptrs, void* self)
    {
        check_rank_data_capacity();
        RankData data;
        for(int i = 0; i < world_size_; i++)
            data.ptrs[i] = (i != rank_) ? (void*)all_ptrs[i] : self;
        auto d_data = d_rank_data_base_++;
        HIP_CALL(hipMemcpy(d_data, &data, sizeof(RankData), hipMemcpyHostToDevice));
        input_buffer[self] = d_data;
    }

    void register_output_buffer(const std::vector<int64_t>& all_ptrs, void* self)
    {
        check_rank_data_capacity();
        RankData data;
        for(int i = 0; i < world_size_; i++)
            data.ptrs[i] = (i != rank_) ? (void*)all_ptrs[i] : self;
        auto d_data = d_rank_data_base_++;
        HIP_CALL(hipMemcpy(d_data, &data, sizeof(RankData), hipMemcpyHostToDevice));
        output_buffers_[self] = d_data;
    }

    // IPC transport overloads (ROCm >= 7.15): resolve peer handles to VAs.
    void register_input_buffer(const hipIpcMemHandle_t* handles,
                               const int64_t* offsets,
                               void* self)
    {
        check_rank_data_capacity();
        RankData data;
        for(int i = 0; i < world_size_; i++)
        {
            if(i != rank_)
            {
                char* handle = open_ipc_handle((void*)&handles[i]);
                handle += offsets[i];
                data.ptrs[i] = handle;
            }
            else
            {
                data.ptrs[i] = self;
            }
        }
        auto d_data = d_rank_data_base_++;
        HIP_CALL(hipMemcpy(d_data, &data, sizeof(RankData), hipMemcpyHostToDevice));
        input_buffer[self] = d_data;
    }

    void register_output_buffer(const hipIpcMemHandle_t* handles,
                                const int64_t* offsets,
                                void* self)
    {
        check_rank_data_capacity();
        RankData data;
        for(int i = 0; i < world_size_; i++)
        {
            if(i != rank_)
            {
                char* handle = open_ipc_handle((void*)&handles[i]);
                handle += offsets[i];
                data.ptrs[i] = handle;
            }
            else
            {
                data.ptrs[i] = self;
            }
        }
        auto d_data = d_rank_data_base_++;
        HIP_CALL(hipMemcpy(d_data, &data, sizeof(RankData), hipMemcpyHostToDevice));
        output_buffers_[self] = d_data;
    }

    RankData* get_buffer_RD(hipStream_t stream, void* input)
    {
        auto it = input_buffer.find(input);
        if(it != input_buffer.end())
            return it->second;
        hipStreamCaptureStatus status;
        HIP_CALL(hipStreamIsCapturing(stream, &status));
        if(status == hipStreamCaptureStatusActive)
        {
            auto ptrs = d_rank_data_base_ + graph_unreg_input_buffers_.size();
            graph_unreg_input_buffers_.push_back(input);
            return ptrs;
        }
        throw std::runtime_error("buffer address " +
                                 std::to_string(reinterpret_cast<uint64_t>(input)) +
                                 " is not registered!");
    }

    RankData* get_output_buffer_RD(hipStream_t stream, void* output)
    {
        auto it = output_buffers_.find(output);
        if(it != output_buffers_.end())
            return it->second;
        hipStreamCaptureStatus status;
        HIP_CALL(hipStreamIsCapturing(stream, &status));
        if(status == hipStreamCaptureStatusActive)
        {
            auto ptrs = d_rank_data_base_ + graph_unreg_input_buffers_.size() +
                        graph_unreg_output_buffers_.size();
            graph_unreg_output_buffers_.push_back(output);
            return ptrs;
        }
        throw std::runtime_error("output buffer address " +
                                 std::to_string(reinterpret_cast<uint64_t>(output)) +
                                 " is not registered!");
    }

    // gfx1250: receive direct device pointers per rank per buffer.
    // ptrs_per_rank[rank_j] points to a flat array of int64_t device pointers,
    // one per buffer (inputs first, then outputs), in the same order as
    // graph_unreg_input_buffers_ + graph_unreg_output_buffers_.
    void register_graph_buffers(const int64_t* const* ptrs_per_rank)
    {
        auto num_input_buffers  = graph_unreg_input_buffers_.size();
        auto num_output_buffers = graph_unreg_output_buffers_.size();
        auto total_buffers      = num_input_buffers + num_output_buffers;
        check_rank_data_capacity(total_buffers);
        std::vector<RankData> rank_data(total_buffers);
        for(size_t i = 0; i < num_input_buffers; i++)
        {
            auto self_ptr = graph_unreg_input_buffers_[i];
            auto& rd      = rank_data[i];
            for(int j = 0; j < world_size_; j++)
                rd.ptrs[j] = (j != rank_) ? (void*)ptrs_per_rank[j][i] : self_ptr;
        }
        for(size_t i = 0; i < num_output_buffers; i++)
        {
            auto self_ptr = graph_unreg_output_buffers_[i];
            auto& rd      = rank_data[num_input_buffers + i];
            for(int j = 0; j < world_size_; j++)
                rd.ptrs[j] = (j != rank_) ? (void*)ptrs_per_rank[j][num_input_buffers + i]
                                          : self_ptr;
            output_buffers_[self_ptr] = d_rank_data_base_ + num_input_buffers + i;
        }
        HIP_CALL(hipMemcpy(d_rank_data_base_,
                           rank_data.data(),
                           sizeof(RankData) * total_buffers,
                           hipMemcpyHostToDevice));
        d_rank_data_base_ += total_buffers;
        graph_unreg_input_buffers_.clear();
        graph_unreg_output_buffers_.clear();
    }

    template <typename T>
    void allgather_scalar(hipStream_t stream,
                          T* input,
                          T* output,
                          int size)
    {
        RankData* input_ptrs = get_buffer_RD(stream, input);

        constexpr int threads = 512;
        int blocks = std::min(kMaxBlocks,
                              (size + threads - 1) / threads);
        if(world_size_ == 2)
            ag_gfx1250_scalar<T, 2><<<blocks, threads, 0, stream>>>(
                input_ptrs, sg_, self_sg_, output, rank_, size);
        else
            ag_gfx1250_scalar<T, 4><<<blocks, threads, 0, stream>>>(
                input_ptrs, sg_, self_sg_, output, rank_, size);
    }

    template <typename T>
    void allgather_vec(hipStream_t stream,
                       T* input,
                       T* output,
                       int size)
    {
        auto d = 16 / sizeof(T);
        if(size % d != 0)
            throw std::runtime_error(
                "allgather_vec requires input length to be multiple of " + std::to_string(d));

        RankData* input_ptrs = get_buffer_RD(stream, input);
        size /= d;

        constexpr int threads = 256;
        int blocks = std::min(kMaxBlocks,
                              (size + threads - 1) / threads);
        if(world_size_ == 2)
            ag_gfx1250_naive_vec<T, 2><<<blocks, threads, 0, stream>>>(
                input_ptrs, sg_, self_sg_, output, rank_, size);
        else
            ag_gfx1250_naive_vec<T, 4><<<blocks, threads, 0, stream>>>(
                input_ptrs, sg_, self_sg_, output, rank_, size);
    }

    template <typename T>
    void allgather_naive(hipStream_t stream,
                         T* input,
                         T* output,
                         int size)
    {
        auto d = 16 / sizeof(T);
        if(size % d != 0)
            throw std::runtime_error(
                "allgather requires input length to be multiple of " + std::to_string(d));

        RankData* input_ptrs = get_buffer_RD(stream, input);
        size /= d;

        constexpr int threads = 256;
        int blocks = std::min(kMaxBlocks,
                              (size + threads * 4 - 1) / (threads * 4));
        if(world_size_ == 2)
            ag_gfx1250_naive_unroll4<T, 2><<<blocks, threads, 0, stream>>>(
                input_ptrs, sg_, self_sg_, output, rank_, size);
        else
            ag_gfx1250_naive_unroll4<T, 4><<<blocks, threads, 0, stream>>>(
                input_ptrs, sg_, self_sg_, output, rank_, size);
    }

    template <typename T>
    void allgather_warpsplit(hipStream_t stream,
                             T* input,
                             T* output,
                             int size)
    {
        auto d = 16 / sizeof(T);
        if(size % d != 0)
            throw std::runtime_error(
                "allgather requires input length to be multiple of " + std::to_string(d));

        RankData* input_ptrs = get_buffer_RD(stream, input);
        size /= d;

        constexpr int threads = 256;
        int blocks = std::min(kMaxBlocks,
                              (size + threads * 4 - 1) / (threads * 4));
        if(world_size_ == 2)
            ag_gfx1250_warpsplit_unroll4<T, 2><<<blocks, threads, 0, stream>>>(
                input_ptrs, sg_, self_sg_, output, rank_, size);
        else
            ag_gfx1250_warpsplit_unroll4<T, 4><<<blocks, threads, 0, stream>>>(
                input_ptrs, sg_, self_sg_, output, rank_, size);
    }

    template <typename T>
    void allgather_lastdim(hipStream_t stream,
                           T* input,
                           T* output,
                           int size,
                           int last_dim_size)
    {
        auto d = 16 / sizeof(T);
        if(size % d != 0 || last_dim_size % d != 0)
            throw std::runtime_error(
                "allgather_lastdim requires input length and last_dim_size "
                "to be multiples of " + std::to_string(d));

        RankData* input_ptrs = get_buffer_RD(stream, input);
        size /= d;

        constexpr int threads = 512;
        constexpr int unroll  = 4;
        int blocks = std::min(kMaxBlocks,
                              (size + threads * unroll - 1) / (threads * unroll));
        if(world_size_ == 2)
            ag_gfx1250_lastdim<T, 2><<<blocks, threads, 0, stream>>>(
                input_ptrs, sg_, self_sg_, output, rank_, size, last_dim_size);
        else
            ag_gfx1250_lastdim<T, 4><<<blocks, threads, 0, stream>>>(
                input_ptrs, sg_, self_sg_, output, rank_, size, last_dim_size);
    }

    template <typename T, int unroll>
    void p2p_bw_test(hipStream_t stream,
                     T* input,
                     T* output,
                     int size,
                     int threads,
                     int blocks)
    {
        auto d = 16 / sizeof(T);
        if(size % d != 0)
            throw std::runtime_error(
                "p2p_bw_test requires input length to be multiple of " + std::to_string(d));

        RankData* input_ptrs = get_buffer_RD(stream, input);
        size /= d;

        p2p_bandwidth_test_kernel<T, unroll><<<blocks, threads, 0, stream>>>(
            input_ptrs, sg_, self_sg_, output, rank_, size);
    }

    template <typename T>
    void allreduce(hipStream_t stream,
                   T* input,
                   T* output,
                   int size,
                   bool use_new                 = true,
                   bool is_broadcast_reg_outptr = false)
    {
        auto d = 16 / sizeof(T);
        if(size % d != 0)
            throw std::runtime_error(
                "custom allreduce requires input length to be multiple of " + std::to_string(d));

        // LL small-message fast lane: bytes <= kLLArMaxBytes (128 KiB) route to
        // the flag-in-data kernel, which reads input locally and pushes to the
        // shared peer scratch — no registered peer-input table (_input_dp) is
        // needed, so branch before get_buffer_RD.
        const size_t bytes = (size_t)size * sizeof(T);
        if(ll_enabled() && bytes <= kLLArMaxBytes &&
           (world_size_ == 2 || world_size_ == 4))
        {
            allreduce_ll<T>(stream, input, output, size);
            return;
        }

        RankData* input_ptrs = get_buffer_RD(stream, input);
        RankData* output_ptrs = nullptr;
        if(is_broadcast_reg_outptr)
            output_ptrs = get_output_buffer_RD(stream, output);

        size /= d;

        if(world_size_ > 4)
            throw std::runtime_error(
                "gfx1250 custom allreduce only supports world_size <= 4, got " +
                std::to_string(world_size_));

        constexpr int threads = 256;
        int blocks = std::min(kMaxBlocks,
                              (size + threads * 4 - 1) / (threads * 4));
        if(world_size_ == 2)
        {
            ar_gfx1250_naive_unroll4<T, 2><<<blocks, threads, 0, stream>>>(
                input_ptrs, output_ptrs, sg_, self_sg_, output, rank_, size);
        }
        else
        {
            ar_gfx1250_naive_unroll4<T, 4><<<blocks, threads, 0, stream>>>(
                input_ptrs, output_ptrs, sg_, self_sg_, output, rank_, size);
        }
    }

    template <typename T>
    void dispatchReduceScatter(hipStream_t stream, T* input, T* output,
                               int m, int n, int k,
                               ReduceScatterSplitDim split_dim)
    {
        RankData* ptrs          = get_buffer_RD(stream, input);
        constexpr int pack_size = 16 / sizeof(T);
        constexpr int kGridCap  = kMaxBlocks;

        switch(split_dim)
        {
        case ReduceScatterSplitDim::kFirst: {
            int range = k / (world_size_ * pack_size);
            dim3 block(512);
            dim3 grid(std::min(kGridCap, (range + 511) / 512));
            if(world_size_ == 2)
                rs_gfx1250_split_first_dim<T, 2>
                    <<<grid, block, 0, stream>>>(ptrs, sg_, self_sg_, output, rank_, range);
            else
                rs_gfx1250_split_first_dim<T, 4>
                    <<<grid, block, 0, stream>>>(ptrs, sg_, self_sg_, output, rank_, range);
            break;
        }
        case ReduceScatterSplitDim::kLast: {
            bool vec  = (k % (world_size_ * pack_size) == 0);
            int size  = vec ? (n * k) / (world_size_ * pack_size)
                            : (n * k) / world_size_;
            dim3 block(256);
            dim3 grid(std::min(kGridCap, (size + 255) / 256));
#define LAUNCH_LAST_1250(NG)                                                    \
    do {                                                                        \
        if(vec)                                                                 \
            rs_gfx1250_split_lastdim<T, NG>                                     \
                <<<grid, block, 0, stream>>>(ptrs, sg_, self_sg_, output,       \
                                             rank_, n, k);                      \
        else                                                                    \
            rs_gfx1250_split_lastdim_naive<T, NG>                               \
                <<<grid, block, 0, stream>>>(ptrs, sg_, self_sg_, output,       \
                                             rank_, n, k);                      \
    } while(0)
            if(world_size_ == 2) { LAUNCH_LAST_1250(2); }
            else                 { LAUNCH_LAST_1250(4); }
#undef LAUNCH_LAST_1250
            break;
        }
        case ReduceScatterSplitDim::kMid: {
            bool vec  = (k % pack_size == 0);
            int size  = vec ? (m * n * k) / (world_size_ * pack_size)
                            : (m * n * k) / world_size_;
            dim3 block(256);
            dim3 grid(std::min(kGridCap, (size + 255) / 256));
#define LAUNCH_MID_1250(NG)                                                     \
    do {                                                                        \
        if(vec)                                                                 \
            rs_gfx1250_split_middim<T, NG>                                      \
                <<<grid, block, 0, stream>>>(ptrs, sg_, self_sg_, output,       \
                                             rank_, m, n, k);                   \
        else                                                                    \
            rs_gfx1250_split_middim_naive<T, NG>                                \
                <<<grid, block, 0, stream>>>(ptrs, sg_, self_sg_, output,       \
                                             rank_, m, n, k);                   \
    } while(0)
            if(world_size_ == 2) { LAUNCH_MID_1250(2); }
            else                 { LAUNCH_MID_1250(4); }
#undef LAUNCH_MID_1250
            break;
        }
        default: printf("reduce_scatter split_dim error!\n");
        }
    }
};

} // namespace aiter
