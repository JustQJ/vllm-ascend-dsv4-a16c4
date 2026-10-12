# SPDX-License-Identifier: Apache-2.0
"""T/B specialization regressions for the installed Triton-Ascend runtime.

Offline (no NPU allocation/launch): pytest -q THIS_FILE -k 'binder or compile'
Full numerical/cache/graph checks on an idle card: pytest -q THIS_FILE
The offline compiler target can be supplied with DSA_TEST_COMPILE_ARCH.
"""

import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, make_backend
from triton.runtime.jit import create_function_from_signature


def load_kernel():
    path = Path(__file__).resolve().parents[4] / "vllm_ascend/attention/kv_quant_sparse_attn_triton_optimize.py"
    spec = importlib.util.spec_from_file_location("dsa_dynamic_kernel", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


OPT = load_kernel()
TARGET = GPUTarget("npu", os.getenv("DSA_TEST_COMPILE_ARCH", "Ascend950DT_9574"), 0)
OPTIONS = dict(
    multibuffer=False,
    compile_mode="simd",
    enable_dynamic_cv_pipeline=False,
    enable_mixed_cv=True,
    disable_auto_inject_block_sync=True,
)


class FakePointer:
    """Only dtype and alignment are consumed by the JIT argument binder."""

    def __init__(self, dtype):
        self.dtype = dtype

    def data_ptr(self):
        return 4096


def kernel_arguments(ratio=4, prefill=True, hif8=True):
    pointers = dict(
        Q=torch.bfloat16, ON=torch.float8_e4m3fn, OR=torch.bfloat16,
        CN=torch.float8_e4m3fn, CR=torch.bfloat16, OBT=torch.int32,
        CBT=torch.int32, IDX=torch.int32, LENS=torch.int32, CU=torch.int32,
        SINK=torch.float32, OUT=torch.bfloat16, PARTIAL=torch.float32,
    )
    args = {name: FakePointer(dtype) for name, dtype in pointers.items()}
    args.update(
        T=1, H=64, B=1, TPS=1, PREFILL=prefill,
        N=128 if ratio == 1 else 640 if ratio == 4 else 192,
        RATIO=ratio, TOPK=512 if ratio == 4 else 0, OBT_S=4, CBT_S=1,
        NS=640, RS=320, KV_HIF8=hif8, SW_SCALE=8.0, CMP_SCALE=1.0,
        SM=512**-0.5, P_HIF8=hif8, P_SCALE=1.0, SPLITS=1, BM=8, BN=64,
    )
    return args


def specialization(kernel, args):
    # Follow runtime/jit.py's binder/cache-key construction, without run(),
    # which would obtain a device and stream even for warmup=True.
    backend = make_backend(TARGET)
    binder = create_function_from_signature(kernel.signature, kernel.params, backend)
    bound, sig_spec, constexprs, _, extra = binder(**args)
    key = "".join(sig_spec) + str((constexprs, extra))
    attrs = backend.get_attrs_descriptor(kernel.params, tuple(bound.values()))
    constant_indices = attrs.get_constants()
    constants = {
        p.name: bound[p.name]
        for p in kernel.params
        if p.is_constexpr or p.num in constant_indices
    }
    names = [p.name for p in kernel.params if not p.is_constexpr]
    signature = dict(zip(names, sig_spec[:len(names)]))
    return key, signature, constants, attrs


@pytest.mark.parametrize("prefill", [False, True])
def test_binder_reuses_t_b(prefill):
    args = kernel_arguments(prefill=prefill)
    reference = None
    for t, b in [(1, 1), (2, 2), (17, 3), (16, 16), (4096, 7), (8192, 11)]:
        args.update(T=t, B=b)
        key, signature, constants, attrs = specialization(OPT._dsa_decode_kernel, args)
        assert "T" not in constants and "B" not in constants
        assert signature["T"] == signature["B"] == "i32"
        value = (key, signature, constants, attrs.to_dict())
        if reference is None:
            reference = value
        assert value == reference
    # A real tiling change must still select a different compiled variant.
    args["BM"] = 16
    assert specialization(OPT._dsa_decode_kernel, args)[0] != reference[0]


def test_merge_binder_reuses_t():
    args = dict(PARTIAL=FakePointer(torch.float32), OUT=FakePointer(torch.bfloat16), T=1, H=64, SPLITS=2, BS=2)
    reference = specialization(OPT._merge, args)[0]
    for t in [2, 3, 16, 4096, 8192]:
        args["T"] = t
        key, signature, constants, _ = specialization(OPT._merge, args)
        assert key == reference and "T" not in constants and signature["T"] == "i32"


@pytest.mark.parametrize("ratio", [1, 4, 128])
@pytest.mark.parametrize("prefill", [False, True])
@pytest.mark.parametrize("hif8", [False, True])
def test_offline_compile(ratio, prefill, hif8):
    _, signature, constants, attrs = specialization(
        OPT._dsa_decode_kernel, kernel_arguments(ratio, prefill, hif8)
    )
    compiled = triton.compile(
        ASTSource(OPT._dsa_decode_kernel, signature, constants, attrs), target=TARGET, options=OPTIONS
    )
    assert compiled.asm["npubin"]


@pytest.mark.parametrize("ratio,bm,bn", [(4, 64, 64), (128, 64, 64), (4, 32, 128), (128, 32, 128)])
def test_offline_compile_service_tiles(ratio, bm, bn):
    args = kernel_arguments(ratio, prefill=True, hif8=True)
    args.update(BM=bm, BN=bn)
    if ratio == 128:
        args["N"] = 128 + triton.cdiv(1054, bn) * bn
    _, signature, constants, attrs = specialization(OPT._dsa_decode_kernel, args)
    assert triton.compile(
        ASTSource(OPT._dsa_decode_kernel, signature, constants, attrs), target=TARGET, options=OPTIONS
    ).asm["npubin"]


def test_offline_compile_split_and_merge():
    args = kernel_arguments()
    args["SPLITS"] = 2
    _, signature, constants, attrs = specialization(OPT._dsa_decode_kernel, args)
    assert triton.compile(
        ASTSource(OPT._dsa_decode_kernel, signature, constants, attrs), target=TARGET, options=OPTIONS
    ).asm["npubin"]
    args = dict(PARTIAL=FakePointer(torch.float32), OUT=FakePointer(torch.bfloat16), T=1, H=64, SPLITS=2, BS=2)
    _, signature, constants, attrs = specialization(OPT._merge, args)
    assert triton.compile(ASTSource(OPT._merge, signature, constants, attrs), target=TARGET).asm["npubin"]


@pytest.mark.parametrize("ratio", [1, 4, 128])
@pytest.mark.parametrize("mode", ["decode", "mtp2", "prefill"])
@pytest.mark.parametrize("hif8", [False, True])
@pytest.mark.parametrize("splits", [1, 2])
def test_npu_dynamic_shapes(ratio, mode, hif8, splits):
    from tests.e2e.pull_request.one_card.bench_dsa_hif8_optimize import make_ragged_case, opt
    from tests.e2e.pull_request.one_card.test_dsa_mxfp8_matrix import compare_chunks, reference_chunks

    # Fixed tiling and table strides isolate T/B as the only varying JIT inputs.
    device = torch.npu.current_device()
    opt._dsa_decode_kernel.cache[device].clear()
    opt._merge.cache[device].clear()
    key_sets = None
    for batch in [1, 2, 3, 4, 7, 8, 11, 16]:
        counts = [1 + i % 3 for i in range(batch)] if mode == "prefill" else [2 if mode == "mtp2" else 1] * batch
        data, cu = make_ragged_case(
            ratio, [4096] * batch, counts, 1700 + batch,
            pseudo_quant=hif8, prefill=mode == "prefill",
        )
        launch = dict(data, enable_hif8=hif8, block_n=64, heads_per_program=8, split_kv=splits)
        output = opt.kv_quant_sparse_attn_triton_decode(**launch)
        torch.npu.synchronize()
        current_keys = (set(opt._dsa_decode_kernel.cache[device]), set(opt._merge.cache[device]))
        if key_sets is None:
            key_sets = current_keys
            assert len(key_sets[0]) == 1
            assert len(key_sets[1]) == (1 if splits > 1 else 0)
        assert current_keys == key_sets, f"Unexpected specialization at T={sum(counts)}, B={batch}"
        compare_chunks(output, reference_chunks(data, cu, hif8, 64, splits), hif8=hif8)

    # Graph replay has fixed T/B; mutate Q to verify replay reads current inputs.
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        replay_output = opt.kv_quant_sparse_attn_triton_decode(**launch)
    data["q"].neg_()
    graph.replay()
    torch.npu.synchronize()
    compare_chunks(replay_output, reference_chunks(data, cu, hif8, 64, splits), hif8=hif8)
