"""Operator-level profiling of inswapper_128 with ONNX Runtime.

Usage: python profile_ops.py [intra_threads] [runs]
Builds a profiling session, runs warm inferences on fixed dummy inputs that
mirror the real pipeline (target = RGB/255 crop (1,3,128,128); source =
L2-normalized latent (1,512), cf. Engine.swap_crop / Engine.latent in
ff_pipeline_v3.py), then aggregates the chrome-trace by op_name and by node
name and prints the top 10 of each as [ops] lines.
"""
import json, os, sys, tempfile, time
from collections import defaultdict

import numpy as np
import onnxruntime as ort

MODELS = os.path.expanduser("~/.ffmodels")
THREADS = int(sys.argv[1]) if len(sys.argv) > 1 else 2
RUNS = int(sys.argv[2]) if len(sys.argv) > 2 else 10


def main():
    tmp = tempfile.mkdtemp(prefix="ortprof_")
    o = ort.SessionOptions()
    o.intra_op_num_threads = THREADS
    o.inter_op_num_threads = 1
    o.enable_profiling = True
    o.profile_file_prefix = os.path.join(tmp, "prof")
    s = ort.InferenceSession(os.path.join(MODELS, "inswapper_128.onnx"),
                             sess_options=o, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    target = rng.random((1, 3, 128, 128), dtype=np.float32)  # pipeline feeds RGB/255 in [0,1]
    lat = rng.standard_normal((1, 512), dtype=np.float32)
    lat /= np.linalg.norm(lat)  # real latent is norm-scaled the same way
    feeds = {"target": target, "source": lat}

    for _ in range(3):  # warmup, unprofiled timing excluded below by re-timing
        s.run(None, feeds)
    t0 = time.perf_counter()
    for _ in range(RUNS):
        s.run(None, feeds)
    wall = time.perf_counter() - t0
    prof_path = s.end_profiling()
    print(f"[ops] intra_threads={THREADS} runs={RUNS} wall_per_run={wall / RUNS * 1000:.1f} ms "
          f"(total inference cross-check)")

    events = json.load(open(prof_path))
    by_op, by_node = defaultdict(float), defaultdict(float)
    node_total = 0.0
    for e in events:
        if e.get("cat") != "Node":
            continue
        dur_ms = e.get("dur", 0) / 1000.0
        node_total += dur_ms
        by_op[e.get("args", {}).get("op_name", "?")] += dur_ms
        by_node[e.get("name", "?")] += dur_ms
    per_run_node = node_total / RUNS
    print(f"[ops] summed node time per run: {per_run_node:.1f} ms over {RUNS} runs")
    print(f"[ops] top 10 by op_name (aggregated over {RUNS} runs):")
    for op, ms in sorted(by_op.items(), key=lambda kv: -kv[1])[:10]:
        print(f"[ops]   {op:<24} {ms:9.1f} ms total  {ms / RUNS:8.1f} ms/run  {100.0 * ms / node_total:5.1f}% of node time")
    print(f"[ops] top 10 by node name (aggregated over {RUNS} runs):")
    for name, ms in sorted(by_node.items(), key=lambda kv: -kv[1])[:10]:
        short = name if len(name) <= 44 else name[:41] + "..."
        print(f"[ops]   {short:<44} {ms:9.1f} ms total  {ms / RUNS:8.1f} ms/run  {100.0 * ms / node_total:5.1f}% of node time")


if __name__ == "__main__":
    main()
