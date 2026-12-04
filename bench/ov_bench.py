"""OpenVINO FP32 benchmark of inswapper_128 vs ONNX Runtime FP32.

Same fixed dummy inputs as profile_ops.py. For threads 1/2/4: convert the
ONNX model with ov.convert_model, compile for CPU with
inference_num_threads set (no model cache), report median of 10 runs after
3 warmups as [ov] lines. Then a numerical-equivalence check of OV vs ORT
outputs on identical inputs (max abs diff + cosine similarity); cosine
< 0.999 prints a QUALITY WARNING.
"""
import os, statistics, sys, time

import numpy as np

MODELS = os.path.expanduser("~/.ffmodels")
MODEL = os.path.join(MODELS, "inswapper_128.onnx")

try:
    import openvino as ov
except ImportError:
    print("[ov] openvino is NOT installed in this environment.")
    print("[ov] install with: pip install openvino   (into a dedicated venv, "
          "e.g. .venv-ov; do not install into the facefusion venv)")
    sys.exit(2)


def make_inputs():
    rng = np.random.default_rng(0)
    target = rng.random((1, 3, 128, 128), dtype=np.float32)
    lat = rng.standard_normal((1, 512), dtype=np.float32)
    lat /= np.linalg.norm(lat)
    return target, lat


def ov_run(compiled, target, lat):
    req = compiled.create_infer_request()
    req.set_input_tensor(0, ov.Tensor(target))
    req.set_input_tensor(1, ov.Tensor(lat))
    req.infer()
    return req.get_output_tensor(0).data


def main():
    print(f"[ov] openvino version: {ov.__version__}")
    target, lat = make_inputs()
    core = ov.Core()
    model = ov.convert_model(MODEL)
    outs = {}
    for t in (1, 2, 4):
        try:
            cfg = {ov.properties.inference_num_threads: t}
            compiled = core.compile_model(model, "CPU", cfg)
        except Exception:
            compiled = core.compile_model(model, "CPU", {"INFERENCE_NUM_THREADS": t})
        for _ in range(3):
            ov_run(compiled, target, lat)
        times = []
        for _ in range(10):
            t0 = time.perf_counter()
            out = ov_run(compiled, target, lat)
            times.append(time.perf_counter() - t0)
        outs[t] = out
        print(f"[ov] threads={t}: median {statistics.median(times) * 1000:.1f} ms/run "
              f"(min {min(times) * 1000:.1f}, max {max(times) * 1000:.1f}) over 10 runs")

    # --- numerical equivalence vs ORT ---
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = 2
    o.inter_op_num_threads = 1
    s = ort.InferenceSession(MODEL, sess_options=o, providers=["CPUExecutionProvider"])
    ref = s.run(None, {"target": target, "source": lat})[0]
    got = outs[2]
    diff = np.abs(ref.astype(np.float64) - got.astype(np.float64))
    cos = float(np.dot(ref.ravel(), got.ravel()) /
                (np.linalg.norm(ref) * np.linalg.norm(got)))
    print(f"[ov] equivalence vs ORT (threads=2): max abs diff = {diff.max():.6f}, "
          f"mean abs diff = {diff.mean():.6f}, cosine = {cos:.6f}")
    if cos < 0.999:
        print("[ov] QUALITY WARNING: OpenVINO output cosine vs ORT < 0.999 - "
              "do NOT treat OV as a drop-in replacement without visual QA")


if __name__ == "__main__":
    main()
