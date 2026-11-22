"""CPU latency, parameter and FLOP measurement (batch size 1, the edge-device setting)."""
import time

import numpy as np
import torch


def count_params(module):
    return sum(p.numel() for p in module.parameters()) / 1e6


@torch.no_grad()
def gflops(fn, x):
    """Forward GFLOPs counted by PyTorch's FlopCounterMode (matmuls, convs, attention)."""
    from torch.utils.flop_counter import FlopCounterMode
    mha = getattr(torch.backends, "mha", None)
    fast = mha.get_fastpath_enabled() if mha and hasattr(mha, "get_fastpath_enabled") else None
    if fast is not None:  # the fused MultiheadAttention fast path is invisible to the counter
        mha.set_fastpath_enabled(False)
    try:
        fc = FlopCounterMode(display=False)
        with fc:
            fn(x)
    finally:
        if fast is not None:
            mha.set_fastpath_enabled(fast)
    return fc.get_total_flops() / 1e9 / 2  # report multiply-accumulates as GFLOPs, the ReID convention


@torch.no_grad()
def cpu_latency(fn, x, threads=4, warmup=10, runs=50):
    """Median wall-clock ms per call on CPU with a fixed thread count."""
    old = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        for _ in range(warmup):
            fn(x)
        ts = []
        for _ in range(runs):
            t0 = time.perf_counter()
            fn(x)
            ts.append((time.perf_counter() - t0) * 1000)
    finally:
        torch.set_num_threads(old)
    return float(np.median(ts)), float(np.percentile(ts, 90))


def onnx_latency(onnx_path, x_np, threads=4, warmup=10, runs=50):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    for _ in range(warmup):
        sess.run(None, {name: x_np})
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {name: x_np})
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts)), float(np.percentile(ts, 90))


def export_onnx(module, path, opset=17):
    module = module.eval().cpu()
    x = torch.rand(1, 3, 256, 128)
    kw = dict(input_names=["image"], output_names=["feature", "scores"], opset_version=opset)
    import warnings
    warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)  # keep ratio is fixed per exported graph
    try:
        torch.onnx.export(module, x, path, dynamo=False, **kw)
    except TypeError as e:  # older PyTorch has no `dynamo` argument
        if "dynamo" not in str(e):
            raise
        torch.onnx.export(module, x, path, **kw)
    return path
