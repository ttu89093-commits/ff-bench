"""V3 root-cause diagnostics: environment, throttling, steal, bandwidth scaling,
ORT thread reality, cache counters, IPC/copy overhead, video decode cost.

Prints [diag] lines and writes diag_report.txt next to this script.
No pipeline files are touched; dummy/synthetic data only.

Sections that cannot be measured on the host are reported as UNKNOWN,
never estimated.
"""
import json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.expanduser("~/.ffmodels")
LINES = []


def emit(msg):
    line = f"[diag] {msg}"
    print(line, flush=True)
    LINES.append(line)


# ---------------------------------------------------------------- child modes
def bw_child():
    """Memory-bandwidth proxy, run as a subprocess with thread env forced to 1.
    Triad: d = a + b*c over 200MB float32 arrays (nominal traffic 800MB/pass:
    3 reads + 1 write). Memcpy: e = a.copy() (nominal 400MB/pass)."""
    import numpy as np
    n = 50_000_000  # 200 MB per float32 array
    rng = np.random.default_rng(0)
    a = rng.standard_normal(n, dtype=np.float32)
    b = rng.standard_normal(n, dtype=np.float32)
    c = rng.standard_normal(n, dtype=np.float32)
    d = np.empty_like(a)
    np.add(a, b, out=d)  # warm / fault pages in
    best_triad = None
    for _ in range(5):
        t0 = time.perf_counter()
        np.multiply(b, c, out=d)
        np.add(a, d, out=d)
        dt = time.perf_counter() - t0
        best_triad = dt if best_triad is None else min(best_triad, dt)
    triad_gbs = 0.800 / best_triad
    best_cp = None
    for _ in range(5):
        t0 = time.perf_counter()
        e = a.copy()
        dt = time.perf_counter() - t0
        best_cp = dt if best_cp is None else min(best_cp, dt)
    del e
    memcpy_gbs = 0.400 / best_cp
    print(f"BW_RESULT triad={triad_gbs:.2f} memcpy={memcpy_gbs:.2f}", flush=True)


def load_child(seconds):
    """All-core load worker: numpy matmul loop; reports own ctxt switches."""
    import numpy as np
    def ctxt():
        v = {}
        for ln in open("/proc/self/status"):
            if "ctxt_switches" in ln:
                k, val = ln.split(":")
                v[k.strip()] = int(val.strip())
        return v
    c0 = ctxt()
    rng = np.random.default_rng(1)
    x = rng.standard_normal((1024, 1024), dtype=np.float32)
    y = rng.standard_normal((1024, 1024), dtype=np.float32)
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        x = x @ y
    c1 = ctxt()
    print(f"LOAD_RESULT vol={c1.get('voluntary_ctxt_switches', 0) - c0.get('voluntary_ctxt_switches', 0)} "
          f"invol={c1.get('nonvoluntary_ctxt_switches', 0) - c0.get('nonvoluntary_ctxt_switches', 0)}", flush=True)


def ort_child(threads):
    """Create an inswapper ORT session with the given intra threads, run one
    inference, report the process OS thread count."""
    import numpy as np
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = threads
    o.inter_op_num_threads = 1
    s = ort.InferenceSession(os.path.join(MODELS, "inswapper_128.onnx"),
                             sess_options=o, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    target = rng.random((1, 3, 128, 128), dtype=np.float32)
    lat = rng.standard_normal((1, 512), dtype=np.float32)
    lat /= np.linalg.norm(lat)
    s.run(None, {"target": target, "source": lat})
    n = None
    for ln in open("/proc/self/status"):
        if ln.startswith("Threads:"):
            n = int(ln.split(":")[1])
    print(f"ORT_RESULT intra={threads} os_threads={n}", flush=True)


# ------------------------------------------------------------------- helpers
def read_cpu_stat():
    parts = open("/proc/stat").readline().split()
    # cpu user nice system idle iowait irq softirq steal guest guest_nice
    vals = [int(x) for x in parts[1:]]
    return vals  # index 7 == steal


def read_cgroup():
    out = {}
    try:
        out["cpu.max"] = open("/sys/fs/cgroup/cpu.max").read().strip()
    except OSError:
        out["cpu.max"] = None
    try:
        for ln in open("/sys/fs/cgroup/cpu.stat"):
            k, v = ln.split()
            if k in ("nr_periods", "nr_throttled", "throttled_usec"):
                out[k] = int(v)
    except OSError:
        pass
    return out


def run_children(args_list, env_extra=None):
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    procs = [subprocess.Popen([sys.executable, os.path.abspath(__file__)] + a,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              text=True, env=env) for a in args_list]
    return [p.communicate()[0] for p in procs]


# ---------------------------------------------------------------------- main
def main():
    emit(f"host: {os.uname().nodename} python={sys.version.split()[0]}")
    # --- lscpu ---
    try:
        txt = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=15).stdout
        kv = {}
        for ln in txt.splitlines():
            if ":" in ln:
                k, v = ln.split(":", 1)
                kv[k.strip()] = v.strip()
        emit(f"cpu model: {kv.get('Model name', 'UNKNOWN')}")
        emit(f"cpus: online={kv.get('CPU(s)', '?')} threads/core={kv.get('Thread(s) per core', '?')} "
             f"cores/socket={kv.get('Core(s) per socket', '?')} sockets={kv.get('Socket(s)', '?')}")
        emit(f"caches: L1d={kv.get('L1d cache', '?')} L1i={kv.get('L1i cache', '?')} "
             f"L2={kv.get('L2 cache', '?')} L3={kv.get('L3 cache', '?')}")
        numa = [k for k in kv if k.startswith("NUMA node(s)")]
        emit(f"numa nodes: {kv.get('NUMA node(s)', 'UNKNOWN')}")
    except Exception as e:
        emit(f"lscpu: UNKNOWN ({e})")

    ncpu = os.cpu_count() or 1
    # --- cgroup + steal + ctxt around a 20 s all-core load ---
    cg0 = read_cgroup()
    emit(f"cgroup cpu.max: {cg0.get('cpu.max') if cg0.get('cpu.max') else 'UNKNOWN (not cgroup v2 / not readable)'}")
    st0 = read_cpu_stat()
    ctxt0 = None
    for ln in open("/proc/stat"):
        if ln.startswith("ctxt"):
            ctxt0 = int(ln.split()[1])
    t0 = time.perf_counter()
    outs = run_children([["--load-child", "20"]] * ncpu)
    wall = time.perf_counter() - t0
    cg1 = read_cgroup()
    st1 = read_cpu_stat()
    ctxt1 = None
    for ln in open("/proc/stat"):
        if ln.startswith("ctxt"):
            ctxt1 = int(ln.split()[1])
    if all(k in cg0 and k in cg1 for k in ("nr_periods", "nr_throttled", "throttled_usec")):
        emit(f"throttle during {wall:.1f}s load: nr_periods +{cg1['nr_periods'] - cg0['nr_periods']}, "
             f"nr_throttled +{cg1['nr_throttled'] - cg0['nr_throttled']}, "
             f"throttled_usec +{cg1['throttled_usec'] - cg0['throttled_usec']}")
    else:
        emit("throttle during load: UNKNOWN (cpu.stat counters unreadable)")
    dtot = sum(st1) - sum(st0)
    dsteal = st1[7] - st0[7]
    emit(f"steal during load: {100.0 * dsteal / dtot:.2f}% of total cpu time" if dtot else "steal: UNKNOWN")
    if ctxt0 is not None and ctxt1 is not None:
        emit(f"context switches during load: +{ctxt1 - ctxt0} ({(ctxt1 - ctxt0) / wall:.0f}/s across all cpus)")
    vol = invol = 0
    for o in outs:
        for tok in o.split():
            if tok.startswith("vol="):
                vol += int(tok[4:])
            if tok.startswith("invol="):
                invol += int(tok[6:])
    emit(f"load workers ctxt switches: voluntary +{vol}, involuntary +{invol} (summed over {ncpu} workers)")

    # --- memory bandwidth scaling ---
    env1 = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1"}
    for conc in (1, 4):
        outs = run_children([["--bw-child"]] * conc, env_extra=env1)
        triads, mems = [], []
        for o in outs:
            for tok in o.split():
                if tok.startswith("triad="):
                    triads.append(float(tok[6:]))
                if tok.startswith("memcpy="):
                    mems.append(float(tok[7:]))
        if triads:
            emit(f"bandwidth x{conc} proc: triad per-proc {sum(triads)/len(triads):.2f} GB/s, "
                 f"aggregate {sum(triads):.2f} GB/s | memcpy per-proc {sum(mems)/len(mems):.2f} GB/s, "
                 f"aggregate {sum(mems):.2f} GB/s")
        else:
            emit(f"bandwidth x{conc} proc: UNKNOWN (child produced no result)")

    # --- ORT thread reality check ---
    for t in (1, 2, 4):
        outs = run_children([["--ort-child", str(t)]])
        got = [tok for o in outs for tok in o.split() if tok.startswith("os_threads=")]
        emit(f"ort threads: intra_op={t} -> {got[0] if got else 'UNKNOWN (child failed)'}")

    # --- perf cache counters ---
    try:
        r = subprocess.run(["perf", "stat", "-e", "cache-misses,cache-references", "true"],
                           capture_output=True, text=True, timeout=20)
        if r.returncode == 0 and "cache-misses" in r.stderr:
            emit("cache counters: perf available (see perf stat output in raw log)")
            for ln in r.stderr.splitlines():
                if "cache" in ln:
                    emit(f"perf: {ln.strip()}")
        else:
            emit("cache counters: UNKNOWN (perf unavailable)")
    except Exception:
        emit("cache counters: UNKNOWN (perf unavailable)")

    # --- IPC / copy overhead ---
    import multiprocessing as mp
    import numpy as np

    def echo(q_in, q_out):
        while True:
            m = q_in.get()
            if m is None:
                break
            q_out.put(1)  # ack only: measures payload delivery + queue overhead

    ctx = mp.get_context("fork")
    for label, payload in (("indices", list(range(30))),
                           ("frames30", np.zeros((30, 720, 1280, 3), dtype=np.uint8))):
        q_in, q_out = ctx.Queue(), ctx.Queue()
        p = ctx.Process(target=echo, args=(q_in, q_out))
        p.start()
        reps = 10
        t0 = time.perf_counter()
        for _ in range(reps):
            q_in.put(payload)
            q_out.get()
        dt = time.perf_counter() - t0
        q_in.put(None)
        p.join()
        mb = payload.nbytes / 1e6 if hasattr(payload, "nbytes") else 0.0
        extra = f", {mb:.1f} MB per delivery, {mb * reps / dt:.0f} MB/s effective" if mb else ""
        emit(f"ipc queue {label}: {reps} deliveries in {dt:.3f}s ({dt / reps * 1000:.1f} ms each{extra})")

    # --- video decode cost (the alternative the design avoids per chunk) ---
    target_video = os.path.join(HERE, "synth_target.mp4")
    if os.path.exists(target_video):
        import cv2
        cap = cv2.VideoCapture(target_video)
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = 0
        t0 = time.perf_counter()
        while n < 90:
            ok, _ = cap.read()
            if not ok:
                break
            n += 1
        dt = time.perf_counter() - t0
        cap.release()
        emit(f"decode cost: {n} frames of synth_target.mp4 (fps={fps:.0f}) decoded in {dt:.3f}s "
             f"({dt / max(n, 1) * 1000:.1f} ms/frame, no processing)")
    else:
        emit("decode cost: UNKNOWN (synth_target.mp4 not present)")

    with open(os.path.join(HERE, "diag_report.txt"), "w") as f:
        f.write("\n".join(LINES) + "\n")
    emit(f"report written: {os.path.join(HERE, 'diag_report.txt')}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--bw-child":
        bw_child()
    elif len(sys.argv) > 1 and sys.argv[1] == "--load-child":
        load_child(float(sys.argv[2]))
    elif len(sys.argv) > 1 and sys.argv[1] == "--ort-child":
        ort_child(int(sys.argv[2]))
    else:
        main()
