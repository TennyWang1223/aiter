// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#include "aiter_stream.h"
#include "custom_all_reduce_gfx1250.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("_set_current_hip_stream",
          [](int64_t stream_ptr) { aiter::setCurrentHIPStream((hipStream_t)stream_ptr); },
          py::arg("stream_ptr"));
    m.def("init_custom_ar", &aiter::init_custom_ar,
          py::arg("meta_ptr"), py::arg("rank_data_ptr"), py::arg("rank_data_sz"),
          py::arg("all_meta_ptrs"), py::arg("rank"),
          py::arg("fully_connected"));
    m.def("init_custom_ar_ipc", &aiter::init_custom_ar_ipc,
          py::arg("meta_ptr"), py::arg("rank_data_ptr"), py::arg("rank_data_sz"),
          py::arg("ipc_handle_ptrs"), py::arg("offsets"), py::arg("rank"),
          py::arg("fully_connected"));
    m.def("all_reduce", &aiter::all_reduce,
          py::arg("_fa"), py::arg("inp"), py::arg("out"),
          py::arg("use_new"), py::arg("open_fp8_quant"),
          py::arg("reg_inp_ptr"), py::arg("reg_inp_bytes"));
    m.def("alloc_ll128_scratch", &aiter::alloc_ll128_scratch,
          py::arg("_fa"));
    m.def("init_ll128_peers", &aiter::init_ll128_peers,
          py::arg("_fa"), py::arg("all_ptrs"));
    m.def("init_ll128_peers_ipc", &aiter::init_ll128_peers_ipc,
          py::arg("_fa"), py::arg("ipc_handle_ptrs"), py::arg("offsets"));
    m.def("all_reduce_ll128", &aiter::all_reduce_ll128,
          py::arg("_fa"), py::arg("inp"), py::arg("out"));
    m.def("all_reduce_ll128v_8lane", &aiter::all_reduce_ll128v_8lane,
          py::arg("_fa"), py::arg("inp"), py::arg("out"));
    m.def("all_reduce_ll128v_16lane_pair", &aiter::all_reduce_ll128v_16lane_pair,
          py::arg("_fa"), py::arg("inp"), py::arg("out"),
          py::arg("threads_per_block") = 1024);
    m.def("all_reduce_ll128v_16lane_pair_unroll",
          &aiter::all_reduce_ll128v_16lane_pair_unroll,
          py::arg("_fa"), py::arg("inp"), py::arg("out"),
          py::arg("threads_per_block") = 1024,
          py::arg("unroll_factor") = 2);
    m.def("alloc_cas_flags", &aiter::alloc_cas_flags,
          py::arg("_fa"));
    m.def("init_cas_peers", &aiter::init_cas_peers,
          py::arg("_fa"), py::arg("all_ptrs"));
    m.def("init_cas_peers_ipc", &aiter::init_cas_peers_ipc,
          py::arg("_fa"), py::arg("ipc_handle_ptrs"), py::arg("offsets"));
    m.def("all_reduce_cas_2shot", &aiter::all_reduce_cas_2shot,
          py::arg("_fa"), py::arg("inp"), py::arg("out"),
          py::arg("reg_inp_ptr"), py::arg("reg_inp_bytes"),
          py::arg("threads_per_block") = 256,
          py::arg("unroll_factor") = 4);
    m.def("alloc_ll_2shot_scratch", &aiter::alloc_ll_2shot_scratch,
          py::arg("_fa"));
    m.def("init_ll_2shot_peers", &aiter::init_ll_2shot_peers,
          py::arg("_fa"), py::arg("all_ptrs"));
    m.def("init_ll_2shot_peers_ipc", &aiter::init_ll_2shot_peers_ipc,
          py::arg("_fa"), py::arg("ipc_handle_ptrs"), py::arg("offsets"));
    m.def("alloc_ll_poc_scratch", &aiter::alloc_ll_poc_scratch,
          py::arg("_fa"));
    m.def("init_ll_poc_peers_ipc", &aiter::init_ll_poc_peers_ipc,
          py::arg("_fa"), py::arg("ipc_handle_ptrs"), py::arg("offsets"));
    m.def("all_reduce_ll", &aiter::all_reduce_ll,
          py::arg("_fa"), py::arg("inp"), py::arg("out"),
          py::arg("threads_per_block") = 256);
    m.def("all_reduce_ll_regcache", &aiter::all_reduce_ll_regcache,
          py::arg("_fa"), py::arg("inp"), py::arg("out"),
          py::arg("threads_per_block") = 256);
    m.def("all_reduce_ll_dwordx4", &aiter::all_reduce_ll_dwordx4,
          py::arg("_fa"), py::arg("inp"), py::arg("out"),
          py::arg("threads_per_block") = 256);
    m.def("all_reduce_ll_2shot", &aiter::all_reduce_ll_2shot,
          py::arg("_fa"), py::arg("inp"), py::arg("out"),
          py::arg("threads_per_block") = 256);
    m.def("alloc_ll128_unroll2_scratch", &aiter::alloc_ll128_unroll2_scratch,
          py::arg("_fa"));
    m.def("init_ll128_unroll2_peers", &aiter::init_ll128_unroll2_peers,
          py::arg("_fa"), py::arg("all_ptrs"));
    m.def("init_ll128_unroll2_peers_ipc", &aiter::init_ll128_unroll2_peers_ipc,
          py::arg("_fa"), py::arg("ipc_handle_ptrs"), py::arg("offsets"));
    m.def("all_reduce_ll128_unroll2", &aiter::all_reduce_ll128_unroll2,
          py::arg("_fa"), py::arg("inp"), py::arg("out"),
          py::arg("threads_per_block") = 256);
    m.def("all_reduce_ll128_unroll2_lastflag",
          &aiter::all_reduce_ll128_unroll2_lastflag,
          py::arg("_fa"), py::arg("inp"), py::arg("out"),
          py::arg("threads_per_block") = 256);
    m.def("alloc_flaglast_scratch", &aiter::alloc_flaglast_scratch,
          py::arg("_fa"));
    m.def("init_flaglast_peers", &aiter::init_flaglast_peers,
          py::arg("_fa"), py::arg("all_ptrs"));
    m.def("init_flaglast_peers_ipc", &aiter::init_flaglast_peers_ipc,
          py::arg("_fa"), py::arg("ipc_handle_ptrs"), py::arg("offsets"));
    m.def("all_reduce_flaglast", &aiter::all_reduce_flaglast,
          py::arg("_fa"), py::arg("inp"), py::arg("out"),
          py::arg("threads_per_block") = 256,
          py::arg("unroll_factor") = 4);
    m.def("all_reduce_flaglast_2shot", &aiter::all_reduce_flaglast_2shot,
          py::arg("_fa"), py::arg("inp"), py::arg("out"),
          py::arg("threads_per_block") = 256,
          py::arg("unroll_factor") = 4);
    m.def("alloc_ll128_unroll4_scratch", &aiter::alloc_ll128_unroll4_scratch,
          py::arg("_fa"));
    m.def("init_ll128_unroll4_peers", &aiter::init_ll128_unroll4_peers,
          py::arg("_fa"), py::arg("all_ptrs"));
    m.def("init_ll128_unroll4_peers_ipc", &aiter::init_ll128_unroll4_peers_ipc,
          py::arg("_fa"), py::arg("ipc_handle_ptrs"), py::arg("offsets"));
    m.def("all_reduce_ll128_unroll4", &aiter::all_reduce_ll128_unroll4,
          py::arg("_fa"), py::arg("inp"), py::arg("out"),
          py::arg("threads_per_block") = 256);
    m.def("all_reduce_ll128v_16lane_pair_2shot",
          &aiter::all_reduce_ll128v_16lane_pair_2shot,
          py::arg("_fa"), py::arg("inp"), py::arg("out"),
          py::arg("threads_per_block") = 1024);
    m.def("all_reduce_ll128v_16lane_pair_2shot_unroll",
          &aiter::all_reduce_ll128v_16lane_pair_2shot_unroll,
          py::arg("_fa"), py::arg("inp"), py::arg("out"),
          py::arg("threads_per_block") = 1024,
          py::arg("unroll_factor") = 2);
    m.def("reduce_scatter", &aiter::reduce_scatter,
          py::arg("_fa"), py::arg("inp"), py::arg("out"),
          py::arg("m"), py::arg("n"), py::arg("k"),
          py::arg("split_dim"),
          py::arg("reg_ptr"), py::arg("reg_bytes"));
    m.def("all_gather", &aiter::all_gather,
          py::arg("_fa"), py::arg("inp"), py::arg("out"),
          py::arg("dim"), py::arg("reg_inp_ptr"), py::arg("reg_inp_bytes"));
    m.def("p2p_bw_test", &aiter::p2p_bw_test,
          py::arg("_fa"), py::arg("inp"), py::arg("out"),
          py::arg("unroll"), py::arg("threads"), py::arg("blocks"),
          py::arg("reg_inp_ptr"), py::arg("reg_inp_bytes"));
    m.def("dispose", &aiter::dispose, py::arg("_fa"));
    m.def("meta_size", &aiter::meta_size);
    m.def("register_input_buffer", &aiter::register_input_buffer,
          py::arg("_fa"), py::arg("self_ptr"), py::arg("all_ptrs"));
    m.def("register_output_buffer", &aiter::register_output_buffer,
          py::arg("_fa"), py::arg("self_ptr"), py::arg("all_ptrs"));
    m.def("register_input_buffer_ipc", &aiter::register_input_buffer_ipc,
          py::arg("_fa"), py::arg("self_ptr"), py::arg("ipc_handle_ptrs"),
          py::arg("offsets"));
    m.def("register_output_buffer_ipc", &aiter::register_output_buffer_ipc,
          py::arg("_fa"), py::arg("self_ptr"), py::arg("ipc_handle_ptrs"),
          py::arg("offsets"));
    m.def("get_graph_buffer_count", &aiter::get_graph_buffer_count, py::arg("_fa"));
    m.def("get_graph_buffer_ptrs", &aiter::get_graph_buffer_ptrs,
          py::arg("_fa"), py::arg("ptrs_out"));
    m.def("register_graph_buffers", &aiter::register_graph_buffers,
          py::arg("_fa"), py::arg("ptrs_per_rank"));
    m.def("start_sync_latency", &aiter::start_sync_latency,
          py::arg("_fa"), py::arg("blocks"));
    m.def("end_sync_latency", &aiter::end_sync_latency,
          py::arg("_fa"), py::arg("blocks"));
    m.def("two_sync_latency", &aiter::two_sync_latency,
          py::arg("_fa"), py::arg("blocks"));
}
