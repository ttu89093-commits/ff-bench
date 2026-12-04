"""ONNX Runtime provider / OpenVINO / instruction-set compatibility check for inswapper_128."""
import os, subprocess, sys
import numpy as np
print("[compat] lscpu flags:")
out = subprocess.run(["bash", "-c", "lscpu | grep -E 'Model name|^CPU\\(s\\)' ; grep -m1 flags /proc/cpuinfo | tr ' ' '\\n' | grep -E '^(avx|avx2|avx512f|avx512_vnni|avx512_bf16|amx_bf16|f16c|fma)$' | sort -u | tr '\\n' ' '"], capture_output=True, text=True)
print(out.stdout.strip())
print("[compat] cgroup cpu.max:", open("/sys/fs/cgroup/cpu.max").read().strip() if os.path.exists("/sys/fs/cgroup/cpu.max") else "n/a")
import onnxruntime as ort
print("[compat] onnxruntime:", ort.__version__, "available providers:", ort.get_available_providers())
blob = np.random.default_rng(0).random((1, 3, 128, 128), dtype=np.float32)
lat = np.random.default_rng(1).random((1, 512), dtype=np.float32)
path = os.path.expanduser("~/.ffmodels/inswapper_128.onnx")
ref = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, {"target": blob, "source": lat})[0]
try:
    import openvino as ov
    print("[compat] openvino:", ov.__version__)
    core = ov.Core(); model = core.read_model(path)
    devs = core.available_devices; print("[compat] openvino devices:", devs)
    comp = core.compile_model(model, "CPU")
    res = comp.create_infer_request().infer({"target": blob, "source": lat})
    arr = list(res.values())[0]
    cos = float(np.dot(arr.ravel(), ref.ravel()) / (np.linalg.norm(arr) * np.linalg.norm(ref)))
    print(f"[compat] openvino vs ort-cpu: max_abs_err={np.abs(arr-ref).max():.5f} cosine={cos:.5f}")
except Exception as e:
    print("[compat] openvino check failed:", type(e).__name__, str(e)[:200])
print("COMPAT DONE")
