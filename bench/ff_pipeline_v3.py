"""V3 cloud GPU face-swap pipeline (Kaggle). Ported from local V2 (pipeline_v2.py):
template cache + fingerprint invalidation, chunked resume, reference-person selection,
provider assertions (no silent CPU fallback), staged timing, output validation.
Research use only: inswapper_128 + arcface are InsightFace Non-Commercial models.
"""
import hashlib, json, os, subprocess, time
import cv2, numpy as np, onnx, onnxruntime as ort

PIPELINE_VERSION = "v3.0"
MODELS = os.path.expanduser("~/.ffmodels")
REQUIRE_CUDA = os.environ.get("FF_REQUIRE_CUDA", "1") == "1"
ASSETS = "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0"
MODEL_FILES = {
    # name: (url, sha256 of the known-good artifact validated in the local V2 pipeline)
    "arcface_w600k_r50.onnx": (f"{ASSETS}/arcface_w600k_r50.onnx", "f1f79dc3b0b79a69f94799af1fffebff09fbd78fd96a275fd8f0cbbea23270d1"),
    "inswapper_128.onnx": (f"{ASSETS}/inswapper_128.onnx", "a290273ed497312095dac48cdef20feec9d5208298223dd01288ab202b54bea7"),
    "bisenet_resnet_34.onnx": (f"{ASSETS}/bisenet_resnet_34.onnx", "4a0b8c958a3c938913bd06a8365dbb3c8761afba6ecbf0d14b3b1f77eb230c96"),
    "face_detection_yunet_2023mar.onnx": ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx", "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
}
TPL_112 = np.array([[0.34191607,0.46157411],[0.65653393,0.45983393],[0.50022500,0.64050536],[0.37097589,0.82469196],[0.63151696,0.82325089]])
TPL_128 = np.array([[0.36167656,0.40387734],[0.63696719,0.40235469],[0.50019687,0.56044219],[0.38710391,0.72160547],[0.61507734,0.72034453]])
REGIONS = [1,2,3,4,5,6,10,11,12,13]

def _run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(map(str,cmd))}\n{(r.stderr or '')[-800:]}")
    return r

def _hash_ok(path, expect):
    return os.path.exists(path) and sha256(path) == expect

def download_models():
    os.makedirs(MODELS, exist_ok=True)
    for name, (url, expect_sha) in MODEL_FILES.items():
        p = os.path.join(MODELS, name)
        if _hash_ok(p, expect_sha):
            onnx.load(p); print(f"[models] {name} ok (cached, sha256 verified)"); continue
        if os.path.exists(p): print(f"[models] {name} hash mismatch - redownloading")
        ok = False
        for attempt in range(3):
            # -f: fail on HTTP errors instead of saving an error page as a "model"
            r = subprocess.run(["curl", "-sfL", "--retry", "2", "-o", p, url], capture_output=True, text=True)
            if r.returncode != 0:
                print(f"[models] {name} HTTP/download failed attempt {attempt}: rc={r.returncode}"); continue
            if not _hash_ok(p, expect_sha):
                print(f"[models] {name} sha256 mismatch attempt {attempt}"); continue
            try: onnx.load(p); ok = True; break
            except Exception as e: print(f"[models] {name} parse failed attempt {attempt}: {e}")
        if not ok: raise RuntimeError(f"model download failed or corrupt: {name}")
        print(f"[models] {name} downloaded, sha256 + parse verified")

def _sess(path, profile=False):
    o = ort.SessionOptions(); o.intra_op_num_threads = 4
    if profile: o.enable_profiling = True; o.profile_file_prefix = os.path.join(MODELS, "ort_profile")
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in ort.get_available_providers() else ["CPUExecutionProvider"]
    if REQUIRE_CUDA and providers[0] != "CUDAExecutionProvider":
        raise RuntimeError("CUDAExecutionProvider unavailable - refusing silent CPU fallback")
    s = ort.InferenceSession(path, sess_options=o, providers=providers)
    active = s.get_providers()
    print(f"[session] {os.path.basename(path)} active: {active}")
    if REQUIRE_CUDA and active[0] != "CUDAExecutionProvider":
        raise RuntimeError(f"{os.path.basename(path)} NOT on CUDA: {active}")
    return s

class Engine:
    def __init__(self):
        download_models()
        self.arc = _sess(f"{MODELS}/arcface_w600k_r50.onnx")
        self.swapper = _sess(f"{MODELS}/inswapper_128.onnx")
        self.bisenet = _sess(f"{MODELS}/bisenet_resnet_34.onnx")
        m = onnx.load(f"{MODELS}/inswapper_128.onnx")
        self.emap = onnx.numpy_helper.to_array(m.graph.initializer[-1]).astype(np.float32)
        self.detector = cv2.FaceDetectorYN_create(f"{MODELS}/face_detection_yunet_2023mar.onnx", "", (720, 1280), 0.6, 0.3, 50)
    def verify_gpu_profile(self, runs=3):
        """Prove with ORT profiling that swapper nodes execute on CUDA (not just configured)."""
        s = _sess(f"{MODELS}/inswapper_128.onnx", profile=True)
        blob = np.random.default_rng(0).random((1,3,128,128), dtype=np.float32)
        lat = np.random.default_rng(1).random((1,512), dtype=np.float32)
        for _ in range(runs): s.run(None, {"target": blob, "source": lat})
        prof = s.end_profiling()
        events = json.load(open(prof))
        provs = {e.get("args", {}).get("provider") for e in events if e.get("cat") == "Node"}
        print(f"[profile] swapper node providers seen: {provs}")
        if REQUIRE_CUDA and "CUDAExecutionProvider" not in provs:
            raise RuntimeError(f"profiling shows swapper not executing on CUDA: {provs}")
        return provs
    def detect(self, img):
        h, w = img.shape[:2]; self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(img)
        if faces is None: return []
        return [(f[0:4], f[4:14].reshape(5,2).astype(np.float64)) for f in faces]
    @staticmethod
    def align(img, lm, tpl, size):
        M, _ = cv2.estimateAffinePartial2D(lm, tpl*size, method=cv2.LMEDS)
        return cv2.warpAffine(img, M, (size, size), borderValue=(0,0,0)), M
    def embedding(self, img, lm):
        crop, _ = self.align(img, lm, TPL_112, 112)
        rgb = (cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) - 127.5) / 127.5
        return self.arc.run(None, {"input": rgb.transpose(2,0,1)[None]})[0][0]
    def latent(self, source_img):
        faces = self.detect(source_img)
        if not faces: raise RuntimeError("input check failed: no face detected in source image")
        faces.sort(key=lambda x: -(x[0][2]*x[0][3]))
        emb = self.embedding(source_img, faces[0][1])
        return (np.dot(emb.reshape(1,-1), self.emap) / np.linalg.norm(emb)).astype(np.float32)
    def region_mask(self, crop_bgr):
        x = cv2.resize(crop_bgr, (512,512))[:, :, ::-1].astype(np.float32)/255.0
        x = (x - np.array([0.485,0.456,0.406], np.float32)) / np.array([0.229,0.224,0.225], np.float32)
        out = self.bisenet.run(None, {"input": x.transpose(2,0,1)[None].astype(np.float32)})[0][0]
        m = np.isin(out.argmax(0), REGIONS).astype(np.float32)
        m = cv2.resize(m, (crop_bgr.shape[1], crop_bgr.shape[0]))
        return ((cv2.GaussianBlur(m.clip(0,1),(0,0),5).clip(0.5,1)-0.5)*2 * 255).astype(np.uint8)
    def swap_crop(self, crop_bgr, latent):
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        out = self.swapper.run(None, {"target": rgb.transpose(2,0,1)[None], "source": latent})[0][0]
        return cv2.cvtColor((np.clip(out.transpose(1,2,0),0,1)*255).astype(np.uint8), cv2.COLOR_RGB2BGR)

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1<<20), b""): h.update(b)
    return h.hexdigest()

def fingerprint(video, ref_time):
    return {"video_sha256": sha256(video), "pipeline": PIPELINE_VERSION, "swapper": "inswapper_128",
            "recognizer": "arcface_w600k_r50", "detector": "yunet_2023mar", "parser": "bisenet_resnet_34",
            "regions": REGIONS, "template": "arcface_128", "ref_time": ref_time}

def assert_authorization(confirm, synthetic=False):
    if synthetic:
        print("[gate] synthetic assets only - no real-person material involved"); return
    need = {"portrait_rights": "人物肖像授权", "video_copyright": "视频素材版权",
            "noncommercial_research": "个人非商业研究用途", "platform_policy_checked": "已确认平台当前政策允许本次用途"}
    missing = [label for k, label in need.items() if not confirm or not confirm.get(k)]
    if missing: raise PermissionError(f"authorization gate blocked - unconfirmed: {missing}")

def _read_frames(video):
    cap = cv2.VideoCapture(video)
    if not cap.isOpened(): raise RuntimeError(f"input check failed: cannot open video {video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS) or 0
    if total <= 0 or not (1 <= fps <= 120): raise RuntimeError(f"input check failed: frames={total} fps={fps}")
    frames = []
    while True:
        ok, f = cap.read()
        if not ok: break
        frames.append(f)
    cap.release()
    return frames, fps

def precompute(eng, frames, cache_dir, fp):
    os.makedirs(cache_dir, exist_ok=True)
    total = len(frames); MAXF = 4
    lms = np.zeros((total, MAXF, 5, 2)); Ms = np.zeros((total, MAXF, 2, 3))
    masks = np.zeros((total, MAXF, 128, 128), np.uint8); counts = np.zeros(total, np.int32)
    t0 = time.perf_counter()
    for i, frame in enumerate(frames):
        for j, (_, lm) in enumerate(eng.detect(frame)[:MAXF]):
            crop, M = eng.align(frame, lm, TPL_128, 128)
            lms[i, j] = lm; Ms[i, j] = M; masks[i, j] = eng.region_mask(crop); counts[i] += 1
    np.savez_compressed(os.path.join(cache_dir, "template_cache.npz"), lms=lms, Ms=Ms, masks=masks, counts=counts)
    json.dump(fp, open(os.path.join(cache_dir, "manifest.json"), "w"), indent=1)
    print(f"[cache] precomputed {total} frames in {time.perf_counter()-t0:.0f}s")
    return {"lms": lms, "Ms": Ms, "masks": masks, "counts": counts}, time.perf_counter()-t0

def load_cache(cache_dir, fp):
    mp = os.path.join(cache_dir, "manifest.json")
    if not os.path.exists(mp): return None
    if json.load(open(mp)) != fp: print("[cache] fingerprint mismatch - invalidated"); return None
    z = np.load(os.path.join(cache_dir, "template_cache.npz"))
    print("[cache] HIT - template cache valid")
    return {"lms": z["lms"], "Ms": z["Ms"], "masks": z["masks"], "counts": z["counts"]}

def validate_output(out_path, src_video, expect_frames):
    r = _run(["ffprobe", "-v", "error", "-count_frames", "-show_entries",
              "stream=codec_type,codec_name,nb_read_frames", "-show_entries", "format=duration",
              "-of", "json", out_path])
    info = json.loads(r.stdout)
    kinds = {s["codec_type"] for s in info["streams"]}
    vframes = next(int(s["nb_read_frames"]) for s in info["streams"] if s["codec_type"] == "video")
    if "video" not in kinds or abs(vframes - expect_frames) > 2:
        raise RuntimeError(f"output validation failed: streams={kinds} frames={vframes} expected={expect_frames}")
    print(f"[validate] output ok: {vframes} frames, streams={sorted(kinds)}, duration={float(info['format']['duration']):.1f}s")
    return info

def process(video, source, out_path, cache_dir, confirm=None, synthetic=False,
            ref_time=1.0, match_threshold=0.35, chunks=6, eng=None):
    """Full run with staged timing. Returns timing dict. Raises on any failed check."""
    T = {}
    t_all = time.perf_counter()
    assert_authorization(confirm, synthetic=synthetic)
    eng = eng or Engine()
    if not os.path.exists(source): raise RuntimeError(f"input check failed: source not found {source}")
    src_img = cv2.imread(source)
    if src_img is None: raise RuntimeError("input check failed: source image unreadable")
    t0 = time.perf_counter(); latent = eng.latent(src_img); T["identity_s"] = time.perf_counter()-t0
    frames, fps = _read_frames(video); total = len(frames)
    # reference person: embedding of the largest face at ref_time
    ref_idx = min(int(ref_time * fps), total - 1)
    ref_faces = eng.detect(frames[ref_idx])
    if not ref_faces: raise RuntimeError("input check failed: no face at reference time - adjust ref_time")
    ref_faces.sort(key=lambda x: -(x[0][2]*x[0][3]))
    ref_emb = eng.embedding(frames[ref_idx], ref_faces[0][1]); ref_emb /= np.linalg.norm(ref_emb)
    fp = fingerprint(video, ref_time)
    data = load_cache(cache_dir, fp)
    if data is None: data, T["precompute_s"] = precompute(eng, frames, cache_dir, fp)
    else: T["precompute_s"] = 0.0
    step = (total + chunks - 1)//chunks
    ranges = [(i, min(i+step, total)) for i in range(0, total, step)]
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    swapped = skipped = 0; t_loop = time.perf_counter()
    for ci, (a, b) in enumerate(ranges):
        part = out_path.replace(".mp4", f"_part{ci}.mp4"); flag = part + ".done"
        if os.path.exists(flag): print(f"[chunk {ci}] done previously - resume skip"); continue
        proc = subprocess.Popen(["ffmpeg","-y","-f","rawvideo","-pix_fmt","bgr24","-s",f"{frames[0].shape[1]}x{frames[0].shape[0]}",
                                 "-r",str(fps),"-i","-","-an","-c:v","libx264","-crf","16","-pix_fmt","yuv420p", part],
                                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        for i in range(a, b):
            frame = frames[i].copy()
            for j in range(int(data["counts"][i])):
                lm = data["lms"][i, j]
                emb = eng.embedding(frame, lm); emb /= (np.linalg.norm(emb) + 1e-9)
                if float(emb @ ref_emb) < match_threshold: skipped += 1; continue
                M = data["Ms"][i, j]; mask = data["masks"][i, j].astype(np.float32)/255.0
                crop, _ = eng.align(frame, lm, TPL_128, 128)
                sw = eng.swap_crop(crop, latent)
                Minv = cv2.invertAffineTransform(M)
                wm = cv2.warpAffine(mask, Minv, (frame.shape[1], frame.shape[0]))
                ws = cv2.warpAffine(sw, Minv, (frame.shape[1], frame.shape[0]))
                frame = (frame*(1-wm[...,None]) + ws*wm[...,None]).astype(np.uint8)
                swapped += 1
            proc.stdin.write(frame.tobytes())
        proc.stdin.close(); err = proc.stderr.read().decode()[-500:] if proc.stderr else ""
        if proc.wait() != 0: raise RuntimeError(f"ffmpeg chunk {ci} failed: {err}")
        open(flag, "w").write("ok")
        print(f"[chunk {ci}] frames {a}-{b} done", flush=True)
    T["frames_loop_s"] = time.perf_counter()-t_loop
    t0 = time.perf_counter()
    parts = [out_path.replace(".mp4", f"_part{ci}.mp4") for ci in range(len(ranges))]
    listf = out_path + ".list"
    open(listf, "w").write("".join(f"file '{os.path.abspath(p)}'\n" for p in parts))
    _run(["ffmpeg","-y","-f","concat","-safe","0","-i",listf,"-i",os.path.abspath(video),
          "-map","0:v","-map","1:a?","-c:v","copy","-c:a","copy","-shortest","-movflags","+faststart", out_path])
    T["mux_s"] = time.perf_counter()-t0
    validate_output(out_path, video, total)
    T["total_s"] = time.perf_counter()-t_all
    print(f"[timing] identity={T['identity_s']:.1f}s precompute={T['precompute_s']:.0f}s frames={T['frames_loop_s']:.0f}s mux={T['mux_s']:.1f}s TOTAL={T['total_s']:.0f}s | faces swapped={swapped} skipped(non-target)={skipped}")
    return T
