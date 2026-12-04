"""Parallel-runner benchmark matrix on the synthetic 90-frame set.

Mirrors bench_all.py's synthetic assets (synth_target.mp4 built from
synth_a.jpg / synth_b.jpg, two synthetic people, person selection on), then
runs ff_parallel.py as a subprocess for (workers, threads) in
[(1,4), (2,2), (4,1)] with --spin 0, and re-runs the best of those with
--spin 1 --affinity 1. The (1,4) spin=0 run is the sequential baseline.

Cold vs warm: for EVERY config the template cache dir is cleared first and
the config is run twice - the first run is the COLD run (template precompute
happens; its precompute time is reported separately from the frames/worker
phase), the second is the WARM run (cache HIT). Timings are parsed from
ff_parallel's own output: "[cache] precomputed N frames in Xs" and the
[par] line (wall_s / worker_phase_s / mux_s); the residual
wall - precompute - worker_phase - mux is reported as setup+identity
(parent Engine build + source latent + reference embedding + state write).

After the matrix, the best config by warm-run s/frame is run a SECOND
independent time (fresh output, stability check) and both runs are reported.

Per config (warm run) this also prints:
  cores_used            = min(workers*threads, nproc)
  core_hours_per_video  = cores_used * wall_hours
  videos_per_core_hour  = 1 / core_hours_per_video
Winner selection metric: highest videos-per core-hour at passing quality
(quality gate = compare_quality.py PASS against the sequential output).

Results are appended as [matrix] lines to bench_parallel_results.txt.

Usage (CPU, e.g. 4-core Codespace):
    FF_REQUIRE_CUDA=0 python bench_parallel.py
"""
import glob, os, re, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)

RESULTS = os.path.join(HERE, "bench_parallel_results.txt")
CACHE_DIR = "synth_cache_par"
FRAMES = 90


def nproc():
    try:
        return int(subprocess.run(["nproc"], capture_output=True, text=True).stdout.strip())
    except Exception:
        return os.cpu_count() or 1


def ensure_synth_target():
    """Same synthetic target generation as bench_all.py."""
    if os.path.exists("synth_target.mp4"):
        return
    import cv2
    import numpy as np
    W = H = 640
    faceA = cv2.resize(cv2.imread("synth_a.jpg"), (150, 150))
    faceB = cv2.imread("synth_b.jpg")
    vw = cv2.VideoWriter("synth_target.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
    for i in range(FRAMES):
        f = np.zeros((H, W, 3), np.uint8)
        f[:] = (40 + i, 60, 90)
        x = 130 + int(20 * np.sin(i / 9.0))
        f[120:500, x:x + 380] = cv2.resize(faceB, (380, 380))
        f[10:160, 480:630] = faceA
        vw.write(f)
    vw.release()


def parse_run(stdout):
    """Extract staged timings from one ff_parallel run's stdout."""
    d = {}
    m = re.search(r"\[cache\] precomputed \d+ frames in ([\d.]+)s", stdout)
    d["precompute_s"] = float(m.group(1)) if m else 0.0
    d["cache_hit"] = "[cache] HIT" in stdout
    for key in ("wall_s", "worker_phase_s", "mux_s"):
        m = re.search(rf"{key}=([\d.]+)", stdout)
        d[key] = float(m.group(1)) if m else float("nan")
    d["setup_identity_s"] = d["wall_s"] - d["precompute_s"] - d["worker_phase_s"] - d["mux_s"]
    return d


def run_config(workers, threads, spin, affinity, tag):
    out = f"synth_par_{workers}w{threads}t_s{spin}_a{affinity}_{tag}.mp4"
    env = dict(os.environ)
    env.setdefault("FF_REQUIRE_CUDA", "0")
    cmd = [sys.executable, os.path.join(HERE, "ff_parallel.py"),
           "--video", "synth_target.mp4", "--source", "synth_a.jpg",
           "--out", out, "--cache-dir", CACHE_DIR,
           "--workers", str(workers), "--threads", str(threads),
           "--chunk", "30", "--spin", str(spin), "--affinity", str(affinity),
           "--confirm-synthetic"]
    print(f"[matrix] RUN {tag} workers={workers} threads={threads} spin={spin} "
          f"affinity={affinity} -> {out}", flush=True)
    # Anti-contamination: part files are named after the output, so a previous
    # (interrupted) attempt with the same tag would make this run resume-skip
    # every chunk and report a bogus near-zero wall time. Delete them first.
    for stale in glob.glob(out.replace(".mp4", "_part*.mp4*")):
        os.remove(stale)
    t0 = time.perf_counter()
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    sys.stdout.write(r.stdout[-3000:])
    if r.returncode != 0:
        sys.stderr.write(r.stderr[-3000:])
        line = (f"[matrix] workers={workers} threads={threads} spin={spin} "
                f"affinity={affinity} run={tag} FAILED rc={r.returncode}")
        print(line, flush=True)
        with open(RESULTS, "a") as f:
            f.write(line + "\n")
        return None
    d = parse_run(r.stdout)
    if "swapped=0" in r.stdout and "frames=90" in r.stdout:
        line = (f"[matrix] workers={workers} threads={threads} spin={spin} affinity={affinity} "
                f"run={tag} INVALID_NO_FRAMES_PROCESSED out={out}")
        print(line, flush=True)
        with open(RESULTS, "a") as f:
            f.write(line + "\n")
        return None
    line = (f"[matrix] workers={workers} threads={threads} spin={spin} affinity={affinity} "
            f"run={tag} wall_s={wall:.1f} s_per_frame={wall / FRAMES:.3f} "
            f"precompute_s={d['precompute_s']:.1f} cache_hit={d['cache_hit']} "
            f"frames_phase_s={d['worker_phase_s']:.1f} mux_s={d['mux_s']:.1f} "
            f"setup_identity_s={d['setup_identity_s']:.1f} out={out}")
    print(line, flush=True)
    with open(RESULTS, "a") as f:
        f.write(line + "\n")
    return {"wall": wall, "out": out, "stages": d}


def main():
    ensure_synth_target()
    cores_machine = nproc()
    print(f"[matrix] machine nproc={cores_machine}")
    configs = [(1, 4, 0, 0), (2, 2, 0, 0), (4, 1, 0, 0)]
    warm = {}  # (w,t,spin,aff) -> warm run record
    for (w, t, s, a) in configs:
        shutil.rmtree(CACHE_DIR, ignore_errors=True)  # next run is genuinely cold
        run_config(w, t, s, a, "cold")
        warm[(w, t, s, a)] = run_config(w, t, s, a, "warm")
    base = [v for k, v in warm.items() if k[2] == 0 and v]
    if not base:
        print("[matrix] all spin=0 configs failed - aborting")
        return
    best0 = min((k for k, v in warm.items() if k[2] == 0 and v),
                key=lambda k: warm[k]["wall"])
    w, t = best0[0], best0[1]
    print(f"[matrix] best spin=0 config: workers={w} threads={t} "
          f"warm wall_s={warm[best0]['wall']:.1f} - running spin=1 affinity=1 variant")
    shutil.rmtree(CACHE_DIR, ignore_errors=True)
    run_config(w, t, 1, 1, "cold")
    warm[(w, t, 1, 1)] = run_config(w, t, 1, 1, "warm")

    # per-config efficiency (warm runs): core-hours per video, videos per core-hour
    print("[matrix] --- efficiency (warm runs) ---")
    for k, v in warm.items():
        if not v:
            continue
        w, t, s, a = k
        cores_used = min(w * t, cores_machine)
        core_hours = cores_used * v["wall"] / 3600.0
        vids = 1.0 / core_hours if core_hours > 0 else float("inf")
        v["cores_used"], v["core_hours"], v["vids_per_core_hour"] = cores_used, core_hours, vids
        line = (f"[matrix] summary workers={w} threads={t} spin={s} affinity={a} "
                f"cores_used={cores_used} core_hours_per_video={core_hours:.4f} "
                f"videos_per_core_hour={vids:.2f} warm_wall_s={v['wall']:.1f}")
        print(line, flush=True)
        with open(RESULTS, "a") as f:
            f.write(line + "\n")

    # stability: best config by warm s/frame, second independent run
    best_all = min((k for k, v in warm.items() if v), key=lambda k: warm[k]["wall"])
    w, t, s, a = best_all
    rep = run_config(w, t, s, a, "rep2")
    if rep:
        line = (f"[matrix] stability best workers={w} threads={t} spin={s} affinity={a}: "
                f"run1_warm_wall_s={warm[best_all]['wall']:.1f} "
                f"run2_wall_s={rep['wall']:.1f} "
                f"delta_s={rep['wall'] - warm[best_all]['wall']:+.1f}")
        print(line, flush=True)
        with open(RESULTS, "a") as f:
            f.write(line + "\n")
    eff_best = max((k for k, v in warm.items() if v),
                   key=lambda k: warm[k]["vids_per_core_hour"])
    print(f"[matrix] winner by videos-per-core-hour (subject to compare_quality PASS): "
          f"workers={eff_best[0]} threads={eff_best[1]} spin={eff_best[2]} "
          f"affinity={eff_best[3]} videos_per_core_hour={warm[eff_best]['vids_per_core_hour']:.2f}")
    print("[matrix] DONE - results in", RESULTS)


if __name__ == "__main__":
    main()
