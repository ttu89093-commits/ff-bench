"""Quality comparison: parallel output vs sequential reference output.

Given the two output videos and the source face image, prints:
  (a) identity cosine similarity - ArcFace embedding of the (largest) swapped
      face in sampled frames (every --step-th frame) vs the source embedding,
      mean/min, for BOTH outputs;
  (b) SSIM and PSNR between corresponding decoded frames of the two outputs
      (SSIM implemented with numpy + cv2 Gaussian blur - no scikit-image);
  (c) temporal stability - mean absolute frame-to-frame pixel difference
      within each output, and the difference between the two outputs' values;
  plus 4 side-by-side comparison stills (parallel | sequential) as JPGs for
  human visual check.

PASS guidance printed at the end:
  |identity_mean(parallel) - identity_mean(sequential)| <= 0.02
  mean SSIM >= 0.98 ; mean PSNR >= 35 dB
Exit code 0 = PASS, 1 = FAIL (all metrics are printed either way).

Usage:
  FF_REQUIRE_CUDA=0 python compare_quality.py PARALLEL.mp4 SEQUENTIAL.mp4 SOURCE.jpg
Synthetic / authorized material only. Research use only (InsightFace
Non-Commercial models, same as the pipeline).
"""
import argparse, os, sys

os.environ.setdefault("FF_REQUIRE_CUDA", "0")  # CPU analysis tool (cf. bench_full.py)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np

import ff_pipeline_v3 as F


def ssim_frame(a, b):
    """Mean SSIM over channels, standard Gaussian-window formulation."""
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    vals = []
    for c in range(a.shape[2]):
        x, y = a[:, :, c], b[:, :, c]
        mx = cv2.GaussianBlur(x, (11, 11), 1.5)
        my = cv2.GaussianBlur(y, (11, 11), 1.5)
        sx2 = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mx * mx
        sy2 = cv2.GaussianBlur(y * y, (11, 11), 1.5) - my * my
        sxy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mx * my
        m = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx * mx + my * my + C1) * (sx2 + sy2 + C2))
        vals.append(float(m.mean()))
    return float(np.mean(vals))


def psnr_frame(a, b):
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    if mse == 0:
        return float("inf")
    return 10.0 * np.log10(255.0 ** 2 / mse)


def largest_face_embedding(eng, frame):
    faces = eng.detect(frame)
    if not faces:
        return None
    faces.sort(key=lambda x: -(x[0][2] * x[0][3]))
    emb = eng.embedding(frame, faces[0][1])
    return emb / (np.linalg.norm(emb) + 1e-9)


def main():
    ap = argparse.ArgumentParser(description="parallel vs sequential output quality comparison")
    ap.add_argument("parallel")
    ap.add_argument("sequential")
    ap.add_argument("source")
    ap.add_argument("--step", type=int, default=15, help="identity sampling stride (frames)")
    ap.add_argument("--stills-dir", default="quality_stills")
    args = ap.parse_args()

    eng = F.Engine()
    src_img = cv2.imread(args.source)
    if src_img is None:
        raise RuntimeError(f"source image unreadable: {args.source}")
    src_emb = largest_face_embedding(eng, src_img)
    if src_emb is None:
        raise RuntimeError("no face detected in source image")

    cap_p, cap_s = cv2.VideoCapture(args.parallel), cv2.VideoCapture(args.sequential)
    if not cap_p.isOpened() or not cap_s.isOpened():
        raise RuntimeError("cannot open one of the output videos")
    n = int(min(cap_p.get(cv2.CAP_PROP_FRAME_COUNT), cap_s.get(cv2.CAP_PROP_FRAME_COUNT)))
    if n <= 0:
        raise RuntimeError("empty video")
    still_idx = sorted({0, n // 3, (2 * n) // 3, n - 1})
    stills = {}

    id_p, id_s = [], []
    ssim_sum = psnr_sum = 0.0
    temp_p = temp_s = 0.0
    prev_p = prev_s = None
    frames_done = 0
    for i in range(n):
        ok_p, fp_ = cap_p.read()
        ok_s, fs_ = cap_s.read()
        if not ok_p or not ok_s:
            print(f"[quality] decode stopped at frame {i} (par_ok={ok_p} seq_ok={ok_s})")
            break
        if fp_.shape != fs_.shape:
            raise RuntimeError(f"frame shape mismatch at {i}: {fp_.shape} vs {fs_.shape}")
        frames_done += 1
        ssim_sum += ssim_frame(fp_, fs_)
        psnr_sum += psnr_frame(fp_, fs_)
        if prev_p is not None:
            temp_p += float(np.abs(fp_.astype(np.float32) - prev_p.astype(np.float32)).mean())
            temp_s += float(np.abs(fs_.astype(np.float32) - prev_s.astype(np.float32)).mean())
        prev_p, prev_s = fp_, fs_
        if i % args.step == 0:
            e = largest_face_embedding(eng, fp_)
            if e is not None:
                id_p.append(float(e @ src_emb))
            e = largest_face_embedding(eng, fs_)
            if e is not None:
                id_s.append(float(e @ src_emb))
        if i in still_idx:
            stills[i] = (fp_.copy(), fs_.copy())
    cap_p.release()
    cap_s.release()
    if frames_done == 0:
        raise RuntimeError("no frames decoded")

    os.makedirs(args.stills_dir, exist_ok=True)
    for k, idx in enumerate(sorted(stills)):
        fp_, fs_ = stills[idx]
        combo = np.hstack([fp_, fs_])
        p = os.path.join(args.stills_dir, f"still_{k}_f{idx:04d}.jpg")
        cv2.imwrite(p, combo)
        print(f"[quality] still {k}: frame {idx} (parallel | sequential) -> {p}")

    def stats(v):
        return (float(np.mean(v)), float(np.min(v))) if v else (float("nan"), float("nan"))

    ip_mean, ip_min = stats(id_p)
    is_mean, is_min = stats(id_s)
    ssim_mean = ssim_sum / frames_done
    psnr_mean = psnr_sum / frames_done
    tp = temp_p / max(1, frames_done - 1)
    ts = temp_s / max(1, frames_done - 1)
    d_id = abs(ip_mean - is_mean)

    print(f"[quality] frames compared: {frames_done}")
    print(f"[quality] identity cosine parallel:   mean={ip_mean:.4f} min={ip_min:.4f} (n={len(id_p)})")
    print(f"[quality] identity cosine sequential: mean={is_mean:.4f} min={is_min:.4f} (n={len(id_s)})")
    print(f"[quality] identity mean delta: {d_id:.4f} (PASS if <= 0.02)")
    print(f"[quality] SSIM mean={ssim_mean:.4f} (PASS if >= 0.98) | PSNR mean={psnr_mean:.2f} dB (PASS if >= 35)")
    print(f"[quality] temporal stability: parallel={tp:.4f} sequential={ts:.4f} |diff|={abs(tp - ts):.4f}")
    ok = (d_id <= 0.02) and (ssim_mean >= 0.98) and (psnr_mean >= 35.0)
    print(f"[quality] VERDICT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
