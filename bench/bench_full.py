"""Full-length (33.2s, 996 frames, 720x1280) SYNTHETIC end-to-end test. No real-person material."""
import os, sys, time
os.environ.setdefault("FF_REQUIRE_CUDA", "0")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2, numpy as np
import ff_pipeline_v3 as F

if not os.path.exists("synth_full.mp4"):
    W, H = 1280, 720
    faceB = cv2.imread("synth_b.jpg")
    vw = cv2.VideoWriter("synth_full.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
    for i in range(996):
        f = np.zeros((H, W, 3), np.uint8); f[:] = (40 + i % 60, 60, 90)
        x = 350 + int(60 * np.sin(i / 25.0)); y = 120 + int(20 * np.cos(i / 31.0))
        f[y:y+440, x:x+440] = cv2.resize(faceB, (440, 440))
        vw.write(f)
    vw.release()
    print("[full] generated synth_full.mp4 (996 frames, synthetic)")
eng = F.Engine()
T = F.process("synth_full.mp4", "synth_a.jpg", "synth_full_output.mp4", "synth_full_cache",
              synthetic=True, ref_time=1.0, match_threshold=0.35, chunks=6, eng=eng)
print("[full] timings:", {k: round(v, 1) for k, v in T.items()})
print("BENCH FULL DONE")
