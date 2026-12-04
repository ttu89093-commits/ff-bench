"""V3 multi-process parallel face-swap runner.

Wraps ff_pipeline_v3.py (single-process pipeline, NOT modified) with an
OS-process worker pool so several chunks are swapped concurrently.

Design:
- Parent process: authorization gate, builds ONE Engine, computes the source
  latent + reference-person embedding, runs template precompute ONCE (or loads
  the fingerprint-validated cache) and writes a small shared-state npz
  (latent / ref_emb / fps / geometry) into the cache dir. Workers only READ
  the shared template cache + state; they never precompute.
- Workers (multiprocessing, spawn): each sets BLAS/OpenMP thread env vars and
  optional CPU affinity BEFORE importing onnxruntime, then monkeypatches
  ff_pipeline_v3._sess *inside the worker only* so sessions use
  intra_op_num_threads=T, inter_op_num_threads=1 and configurable ORT thread
  spinning. Each worker builds its Engine exactly once.
- Work distribution: chunk indices (of --chunk frames each) are pushed through
  a bounded task queue (maxsize = 2*N); workers pull the next chunk when free
  (dynamic load balancing). A failed chunk is requeued once; a second failure
  fails the run. Chunks with an existing .done marker + part file are skipped
  (same resume convention as the sequential pipeline, same part-file names).
- Frame loop: ff_pipeline_v3.process() cannot be reused at chunk granularity
  (it owns the whole video lifecycle), so _process_chunk() below replicates
  its per-frame loop faithfully using Engine methods + load_cache data:
  embedding is computed on the evolving frame copy, faces are matched against
  the reference embedding, only matches are swapped and blended back through
  the precomputed BiSeNet region mask warped by the inverse affine.
- Parent finishes with the pipeline's own concat + audio-mux ffmpeg call and
  validate_output(), then prints a [par] summary line including per-worker
  accounting reported by each worker just before exit: queue-wait vs compute
  time, chunks processed (load balance) and peak RSS (VmHWM); the parent also
  reports the sum of worker peak RSS values.

Synthetic / explicitly authorized material only (authorization gate below).
Research use only: inswapper_128 + arcface are InsightFace Non-Commercial.
"""
import argparse, json, os, resource, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

STATE_FILE = "parallel_state.npz"


def _patched_sess_factory(F, ort, threads, spin):
    """Return a replacement for F._sess with per-worker thread/spin control.
    Mirrors the provider logic of the original (incl. the REQUIRE_CUDA guard).
    """
    def _sess(path, profile=False):
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        o.inter_op_num_threads = 1
        o.add_session_config_entry("session.intra_op.allow_spinning", str(spin))
        o.add_session_config_entry("session.inter_op.allow_spinning", str(spin))
        if profile:
            o.enable_profiling = True
            o.profile_file_prefix = os.path.join(F.MODELS, "ort_profile")
        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                     if "CUDAExecutionProvider" in ort.get_available_providers()
                     else ["CPUExecutionProvider"])
        if F.REQUIRE_CUDA and providers[0] != "CUDAExecutionProvider":
            raise RuntimeError("CUDAExecutionProvider unavailable - refusing silent CPU fallback")
        s = ort.InferenceSession(path, sess_options=o, providers=providers)
        active = s.get_providers()
        print(f"[session] {os.path.basename(path)} active: {active}", flush=True)
        if F.REQUIRE_CUDA and active[0] != "CUDAExecutionProvider":
            raise RuntimeError(f"{os.path.basename(path)} NOT on CUDA: {active}")
        return s
    return _sess


def _process_chunk(F, eng, data, latent, ref_emb, video, out_path, ci, a, b, fps,
                   match_threshold):
    """Replicates the per-frame loop of ff_pipeline_v3.process() for frames [a, b).
    Returns (swapped, skipped). Writes part file + .done flag on success."""
    part = out_path.replace(".mp4", f"_part{ci}.mp4")
    flag = part + ".done"
    cap = F.cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"worker cannot open video {video}")
    cap.set(F.cv2.CAP_PROP_POS_FRAMES, a)
    frames = []
    for _ in range(a, b):
        ok, f = cap.read()
        if not ok:
            cap.release()
            raise RuntimeError(f"worker failed reading frame in chunk {ci}")
        frames.append(f)
    cap.release()
    h, w = frames[0].shape[:2]
    swapped = skipped = 0
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
         "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-crf", "16",
         "-pix_fmt", "yuv420p", part],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        for i in range(a, b):
            frame = frames[i - a].copy()
            for j in range(int(data["counts"][i])):
                lm = data["lms"][i, j]
                emb = eng.embedding(frame, lm)
                emb /= (np.linalg.norm(emb) + 1e-9)
                if float(emb @ ref_emb) < match_threshold:
                    skipped += 1
                    continue
                M = data["Ms"][i, j]
                mask = data["masks"][i, j].astype(np.float32) / 255.0
                crop, _ = eng.align(frame, lm, F.TPL_128, 128)
                sw = eng.swap_crop(crop, latent)
                Minv = F.cv2.invertAffineTransform(M)
                wm = F.cv2.warpAffine(mask, Minv, (frame.shape[1], frame.shape[0]))
                ws = F.cv2.warpAffine(sw, Minv, (frame.shape[1], frame.shape[0]))
                frame = (frame * (1 - wm[..., None]) + ws * wm[..., None]).astype(np.uint8)
                swapped += 1
            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()
    err = proc.stderr.read().decode()[-500:] if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg chunk {ci} failed: {err}")
    open(flag, "w").write("ok")
    return swapped, skipped


def _worker_main(wid, cfg, task_q, result_q):
    """Worker entry (spawn). Thread env + affinity are set BEFORE the pipeline
    (and therefore onnxruntime / OpenMP) is imported in this process."""
    t = cfg["threads"]
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
        os.environ[k] = str(t)
    if cfg["affinity"]:
        try:
            cores = sorted(os.sched_getaffinity(0))
            n = cfg["n_workers"]
            per = max(1, len(cores) // n)
            end = len(cores) if wid == n - 1 else min(len(cores), (wid + 1) * per)
            mine = cores[wid * per:end] or cores[wid::n]
            if mine:
                os.sched_setaffinity(0, set(mine))
        except Exception as e:
            print(f"[worker {wid}] affinity not applied: {e}", flush=True)
    try:
        import numpy as _np  # noqa: F401  (needed by _process_chunk via global np)
        import ff_pipeline_v3 as F
        import onnxruntime as ort
        globals()["np"] = _np
        F._sess = _patched_sess_factory(F, ort, t, cfg["spin"])
        F.cv2.setNumThreads(t)
        eng = F.Engine()  # built ONCE per worker
        z = _np.load(os.path.join(cfg["cache_dir"], "template_cache.npz"))
        data = {"lms": z["lms"], "Ms": z["Ms"], "masks": z["masks"], "counts": z["counts"]}
        st = _np.load(os.path.join(cfg["cache_dir"], STATE_FILE))
        latent, ref_emb = st["latent"], st["ref_emb"]
        fps, total = float(st["fps"]), int(st["total"])
    except Exception as e:
        result_q.put({"worker": wid, "fatal": f"init failed: {e!r}"})
        return
    wait_s = 0.0     # time blocked on task_q.get() (incl. final sentinel wait)
    compute_s = 0.0  # time inside _process_chunk (incl. failed attempts)
    n_done = 0       # chunk results reported (incl. resume skips)
    while True:
        t_get = time.perf_counter()
        ci = task_q.get()
        wait_s += time.perf_counter() - t_get
        if ci is None:
            break
        a = ci * cfg["chunk"]
        b = min(a + cfg["chunk"], total)
        part = cfg["out"].replace(".mp4", f"_part{ci}.mp4")
        if os.path.exists(part + ".done") and os.path.exists(part):
            result_q.put({"worker": wid, "chunk": ci, "ok": True, "resumed": True,
                          "swapped": 0, "skipped": 0, "seconds": 0.0})
            n_done += 1
            continue
        t0 = time.perf_counter()
        try:
            sw, sk = _process_chunk(F, eng, data, latent, ref_emb, cfg["video"],
                                    cfg["out"], ci, a, b, fps, cfg["match_threshold"])
            dt = time.perf_counter() - t0
            compute_s += dt
            n_done += 1
            result_q.put({"worker": wid, "chunk": ci, "ok": True, "resumed": False,
                          "swapped": sw, "skipped": sk, "seconds": dt})
        except Exception as e:
            dt = time.perf_counter() - t0
            compute_s += dt
            result_q.put({"worker": wid, "chunk": ci, "ok": False,
                          "error": repr(e), "seconds": dt})
    # final accounting back to the parent (peak RSS = VmHWM high-water mark)
    peak_mb = 0.0
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmHWM:"):
                peak_mb = int(line.split()[1]) / 1024.0
                break
    except Exception:
        pass
    result_q.put({"worker": wid, "stats": True, "wait_s": wait_s,
                  "compute_s": compute_s, "chunks": n_done, "peak_rss_mb": peak_mb})


def main():
    ap = argparse.ArgumentParser(description="V3 multi-process parallel face-swap runner")
    ap.add_argument("--video", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=30, help="frames per chunk")
    ap.add_argument("--spin", type=int, choices=(0, 1), default=0)
    ap.add_argument("--affinity", type=int, choices=(0, 1), default=0)
    ap.add_argument("--ref-time", type=float, default=1.0)
    ap.add_argument("--match-threshold", type=float, default=0.35)
    ap.add_argument("--confirm-synthetic", action="store_true",
                    help="confirm the material is synthetic / fully authorized")
    args = ap.parse_args()

    import numpy as np
    globals()["np"] = np
    import ff_pipeline_v3 as F
    import onnxruntime as ort

    t_all = time.perf_counter()
    # --- authorization gate (pipeline semantics) ---
    if args.confirm_synthetic:
        F.assert_authorization(None, synthetic=True)
    else:
        F.assert_authorization(None, synthetic=False)  # raises: CLI collects no confirmations

    # --- parent: identity, reference person, shared template cache (once) ---
    F._sess = _patched_sess_factory(F, ort, args.threads, args.spin)
    eng = F.Engine()
    if not os.path.exists(args.source):
        raise RuntimeError(f"input check failed: source not found {args.source}")
    src_img = F.cv2.imread(args.source)
    if src_img is None:
        raise RuntimeError("input check failed: source image unreadable")
    latent = eng.latent(src_img)
    frames, fps = F._read_frames(args.video)
    total = len(frames)
    ref_idx = min(int(args.ref_time * fps), total - 1)
    ref_faces = eng.detect(frames[ref_idx])
    if not ref_faces:
        raise RuntimeError("input check failed: no face at reference time - adjust --ref-time")
    ref_faces.sort(key=lambda x: -(x[0][2] * x[0][3]))
    ref_emb = eng.embedding(frames[ref_idx], ref_faces[0][1])
    ref_emb /= np.linalg.norm(ref_emb)
    fp = F.fingerprint(args.video, args.ref_time)
    data = F.load_cache(args.cache_dir, fp)
    if data is None:
        data, _ = F.precompute(eng, frames, args.cache_dir, fp)
    del frames  # workers re-read their own ranges from the video file
    np.savez(os.path.join(args.cache_dir, STATE_FILE),
             latent=latent, ref_emb=ref_emb, fps=np.float64(fps),
             total=np.int64(total))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    n_chunks = (total + args.chunk - 1) // args.chunk
    pending = []
    for ci in range(n_chunks):
        part = args.out.replace(".mp4", f"_part{ci}.mp4")
        if os.path.exists(part + ".done") and os.path.exists(part):
            print(f"[chunk {ci}] done previously - resume skip", flush=True)
        else:
            pending.append(ci)

    # --- worker pool over a bounded queue ---
    swapped = skipped = 0
    chunk_times = {}
    wall_workers = 0.0
    worker_stats = {}
    if pending:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        task_q = ctx.Queue(maxsize=2 * args.workers)
        result_q = ctx.Queue()
        cfg = {"threads": args.threads, "spin": args.spin, "affinity": args.affinity,
               "n_workers": args.workers, "cache_dir": args.cache_dir,
               "video": args.video, "out": args.out, "chunk": args.chunk,
               "match_threshold": args.match_threshold}
        procs = [ctx.Process(target=_worker_main, args=(w, cfg, task_q, result_q),
                             name=f"ffpar-{w}") for w in range(args.workers)]
        t_pool = time.perf_counter()
        for p in procs:
            p.start()
        for ci in pending:
            task_q.put(ci)
        remaining = set(pending)
        attempts = {ci: 1 for ci in pending}
        failed = None
        while remaining:
            r = result_q.get()
            if "fatal" in r:
                failed = r["fatal"]
                break
            ci = r["chunk"]
            if r["ok"]:
                remaining.discard(ci)
                swapped += r["swapped"]
                skipped += r["skipped"]
                chunk_times[ci] = r["seconds"]
                print(f"[chunk {ci}] done by worker {r['worker']} in {r['seconds']:.1f}s "
                      f"(swapped={r['swapped']} skipped={r['skipped']})", flush=True)
            elif attempts[ci] < 2:
                attempts[ci] += 1
                print(f"[chunk {ci}] failed ({r['error']}) - requeued (attempt {attempts[ci]})",
                      flush=True)
                task_q.put(ci)
            else:
                failed = f"chunk {ci} failed twice: {r['error']}"
                break
        for _ in procs:
            try:
                task_q.put(None, timeout=5)
            except Exception:
                pass
        # drain per-worker accounting (sent just before each worker exits)
        worker_stats = {}
        drain_s = 15 if failed else 120
        deadline = time.perf_counter() + drain_s
        while len(worker_stats) < args.workers and time.perf_counter() < deadline:
            try:
                r = result_q.get(timeout=max(1.0, deadline - time.perf_counter()))
            except Exception:
                break
            if r.get("stats"):
                worker_stats[r["worker"]] = {
                    "chunks": r["chunks"], "wait_s": round(r["wait_s"], 1),
                    "compute_s": round(r["compute_s"], 1),
                    "peak_rss_mb": round(r["peak_rss_mb"])}
        for p in procs:
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()
        wall_workers = time.perf_counter() - t_pool
        if failed:
            raise RuntimeError(f"parallel run failed: {failed}")

    # --- concat + mux (identical to ff_pipeline_v3.process) ---
    t0 = time.perf_counter()
    parts = [args.out.replace(".mp4", f"_part{ci}.mp4") for ci in range(n_chunks)]
    for p in parts:
        if not os.path.exists(p):
            raise RuntimeError(f"missing part file after worker phase: {p}")
    listf = args.out + ".list"
    open(listf, "w").write("".join(f"file '{os.path.abspath(p)}'\n" for p in parts))
    F._run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", listf, "-i",
            os.path.abspath(args.video), "-map", "0:v", "-map", "1:a?", "-c:v", "copy",
            "-c:a", "copy", "-shortest", "-movflags", "+faststart", args.out])
    mux_s = time.perf_counter() - t0
    F.validate_output(args.out, args.video, total)

    wall = time.perf_counter() - t_all
    peak_child_mb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
    peak_self_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    sum_worker_peak_mb = sum(s["peak_rss_mb"] for s in worker_stats.values())
    print(f"[par] workers={args.workers} threads={args.threads} spin={args.spin} "
          f"affinity={args.affinity} chunk={args.chunk} | frames={total} "
          f"swapped={swapped} skipped={skipped} | wall_s={wall:.1f} "
          f"worker_phase_s={wall_workers:.1f} mux_s={mux_s:.1f} "
          f"s_per_frame={wall / total:.3f} | chunk_times={json.dumps(chunk_times)} "
          f"| worker_stats={json.dumps(worker_stats)} "
          f"sum_worker_peak_rss_mb={sum_worker_peak_mb:.0f} "
          f"| peak_rss_child_mb={peak_child_mb:.0f} peak_rss_parent_mb={peak_self_mb:.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
