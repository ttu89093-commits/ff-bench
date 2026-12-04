"""Lightning AI benchmark: CPU stage first (thread sweep + synthetic e2e), GPU stage when CUDA present.
Usage: python bench_all.py cpu   |   python bench_all.py gpu
"""
import os, sys, time, subprocess
mode = sys.argv[1] if len(sys.argv) > 1 else "cpu"
if mode == "cpu": os.environ["FF_REQUIRE_CUDA"] = "0"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

def disk():
    r = subprocess.run(["du", "-sh", "."], capture_output=True, text=True)
    print("[disk] workspace usage:", r.stdout.strip())

import ff_pipeline_v3 as F
eng = F.Engine()
disk()
import onnxruntime as ort
blob = np.random.default_rng(0).random((1,3,128,128), dtype=np.float32)
lat = np.random.default_rng(1).random((1,512), dtype=np.float32)
if mode == "gpu":
    provs = eng.verify_gpu_profile(); print("[gpu] profiling providers:", provs)
for th in ((1,2,4) if mode == "cpu" else (4,)):
    o = ort.SessionOptions(); o.intra_op_num_threads = th; o.inter_op_num_threads = 1
    prov = ["CUDAExecutionProvider","CPUExecutionProvider"] if mode == "gpu" else ["CPUExecutionProvider"]
    s = ort.InferenceSession(os.path.expanduser("~/.ffmodels/inswapper_128.onnx"), sess_options=o, providers=prov)
    for _ in range(5): s.run(None, {"target": blob, "source": lat})
    t0 = time.perf_counter()
    for _ in range(30): s.run(None, {"target": blob, "source": lat})
    print(f"[bench:{mode}] inswapper threads={th}: {(time.perf_counter()-t0)/30:.4f}s/run")
# synthetic end-to-end (90 frames, two synthetic people, person selection on)
import cv2
if not os.path.exists("synth_target.mp4"):
    W = H = 640; faceA = cv2.resize(cv2.imread("synth_a.jpg"), (150,150)); faceB = cv2.imread("synth_b.jpg")
    vw = cv2.VideoWriter("synth_target.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (W,H))
    for i in range(90):
        f = np.zeros((H,W,3), np.uint8); f[:] = (40+i, 60, 90)
        x = 130 + int(20*np.sin(i/9.0)); f[120:500, x:x+380] = cv2.resize(faceB, (380,380)); f[10:160, 480:630] = faceA
        vw.write(f)
    vw.release()
T = F.process("synth_target.mp4", "synth_a.jpg", f"synth_output_{mode}.mp4", f"synth_cache_{mode}",
              synthetic=True, ref_time=1.0, match_threshold=0.35, chunks=3, eng=eng)
print(f"[e2e:{mode}] timings:", {k: round(v,1) for k,v in T.items()})
disk()
print("BENCH DONE", mode)
