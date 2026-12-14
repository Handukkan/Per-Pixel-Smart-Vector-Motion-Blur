"""Scores the real engine (through the desktop harness) on the layered benchmark.

 flow   : end-point error vs exact ground truth, split by distance to a motion boundary / occlusion
 blur   : the app's real shaders fed with the engine's vectors, vs a brute-force sub-frame blur (PSNR)

usage: evalq.py <harness> <tag> "<overlay fine large sens fast>" [scene,scene,..] [--blur] [--json out.json] [--keep]
"""
import numpy as np, cv2, sys, os, json, time, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_layers as G

SC = os.environ.get("OVB_SCENES", "scenes")      # where gen_layers.py wrote the scenes
BANDS = [(0, 4), (4, 10), (10, 24), (24, 1e9)]
BLUR_K = (2, 3)
AMOUNTS = (0.5, 1.0)

def load(path):
    a = np.fromfile(path, np.float32).reshape(G.H, G.W, 4); return a[..., :2], a[..., 2:]

def bad(err, mag): return err > np.maximum(2.0, 0.2 * mag)

def flow_scores(out, gt, valid, ed):
    err = np.linalg.norm(out - gt, axis=-1); mag = np.linalg.norm(gt, axis=-1); omag = np.linalg.norm(out, axis=-1)
    r = {}
    r["epe_vis"] = float(err[valid].mean()) if valid.any() else np.nan
    r["epe_occ"] = float(err[~valid].mean()) if (~valid).any() else np.nan
    r["bad_all"] = float(bad(err, mag).mean())
    for lo, hi in BANDS:
        m = (ed >= lo) & (ed < hi)
        r[f"bad_{lo}_{int(hi) if hi < 1e8 else 'inf'}"] = float(bad(err, mag)[m].mean()) if m.any() else np.nan
        r[f"epe_{lo}_{int(hi) if hi < 1e8 else 'inf'}"] = float(err[m].mean()) if m.any() else np.nan
    st = mag < 0.3
    r["static_leak"] = float((omag[st] > 1.0).mean()) if st.any() else np.nan     # false blur on still pixels
    r["miss"] = float((omag[mag > 5] < 0.3 * mag[mag > 5]).mean()) if (mag > 5).any() else np.nan   # fast pixels with ~no vector
    return r

def psnr(a, b, mask=None):
    d = (a.astype(np.float64) - b.astype(np.float64)) ** 2
    if mask is not None: d = d[mask]
    mse = d.mean() if d.size else np.nan
    return 99.0 if mse < 1e-9 else float(10 * np.log10(255.0 ** 2 / mse))

def gt_blur_cached(sc, name, k, amount):
    p = f"{SC}/{name}/gtblur_{k}_{amount}.png"
    if os.path.exists(p): return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
    img = sc.gt_blur(k, amount); cv2.imwrite(p, cv2.cvtColor(img, cv2.COLOR_RGB2BGR)); return img

def main():
    harness, tag, flags = sys.argv[1], sys.argv[2], sys.argv[3].split()
    scenes = [s for s in (sys.argv[4].split(",") if len(sys.argv) > 4 and not sys.argv[4].startswith("--") else list(G.SCENES))]
    want_blur = "--blur" in sys.argv
    jpath = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    if want_blur:
        import shader_render as SR
    res = {}
    for name in scenes:
        d = f"{SC}/{name}"; meta = json.load(open(f"{d}/meta.json")); nf = meta["nframes"]
        outp = f"{d}/out_{tag}"; t0 = time.time()
        subprocess.run([harness, d, "1", str(nf - 2), outp] + flags, check=True)
        dt = (time.time() - t0) / (nf - 2)
        agg = {}
        for k in range(1, nf - 1):
            fwd, bwd = load(f"{outp}_{k:03d}.bin"); ed = np.load(f"{d}/edist_{k:03d}.npy").astype(np.float32)
            for nm, o in (("fwd", fwd), ("bwd", bwd)):
                gt = np.load(f"{d}/gt_{nm}_{k:03d}.npy"); va = np.load(f"{d}/valid_{nm}_{k:03d}.npy")
                if meta["cut"] is not None and ((nm == "fwd" and k == meta["cut"]) or (nm == "bwd" and k == meta["cut"] + 1)):
                    agg.setdefault("cut_leak", []).append(float(np.linalg.norm(o, axis=-1).mean())); continue
                for key, v in flow_scores(o, gt, va, ed).items(): agg.setdefault(key, []).append(v)
        row = {k: float(np.nanmean(v)) for k, v in agg.items()}; row["sec_per_frame"] = dt
        if want_blur and meta["cut"] is None:
            sc = G.SCENES[name]()
            for amount in AMOUNTS:
                ps = {"engine": [], "oracle": [], "sharp": [], "engine_edge": [], "oracle_edge": []}
                for k in BLUR_K:
                    rgb = cv2.cvtColor(cv2.imread(f"{d}/f{k:03d}.png"), cv2.COLOR_BGR2RGB)
                    gtb = gt_blur_cached(sc, name, k, amount)
                    fwd, bwd = load(f"{outp}_{k:03d}.bin")
                    eng = SR.blur(rgb, np.dstack([fwd, bwd]), amount, 16)
                    orc = SR.blur(rgb, np.dstack([np.load(f"{d}/gt_fwd_{k:03d}.npy"), np.load(f"{d}/gt_bwd_{k:03d}.npy")]), amount, 16)
                    ed = np.load(f"{d}/edist_{k:03d}.npy").astype(np.float32); band = ed < 14
                    ps["engine"].append(psnr(eng, gtb)); ps["oracle"].append(psnr(orc, gtb)); ps["sharp"].append(psnr(rgb, gtb))
                    ps["engine_edge"].append(psnr(eng, gtb, band)); ps["oracle_edge"].append(psnr(orc, gtb, band))
                    if os.environ.get("OVB_SAVE"):
                        cv2.imwrite(f"{d}/img_{tag}_{k}_{amount}.png", cv2.cvtColor(np.hstack([eng, gtb]), cv2.COLOR_RGB2BGR))
                for key, v in ps.items(): row[f"psnr_{key}@{amount}"] = float(np.mean(v))
        res[name] = row
        if "--keep" not in sys.argv:                      # each output is ~15 MB per frame
            for fn in os.listdir(d):
                if fn.startswith(f"out_{tag}_"): os.remove(os.path.join(d, fn))
        print(f"[{tag}] {name:<9} " + "  ".join(f"{k}={v:.3f}" for k, v in row.items() if k in
              ("epe_vis", "epe_occ", "bad_all", "bad_0_4", "bad_4_10", "bad_24_inf", "static_leak", "miss", "cut_leak", "sec_per_frame")), flush=True)
        if want_blur and meta["cut"] is None:
            print(f"           psnr@0.5 engine={row['psnr_engine@0.5']:.2f} oracle={row['psnr_oracle@0.5']:.2f} sharp={row['psnr_sharp@0.5']:.2f} | edge band engine={row['psnr_engine_edge@0.5']:.2f} oracle={row['psnr_oracle_edge@0.5']:.2f}"
                  f"   @1.0 engine={row['psnr_engine@1.0']:.2f} oracle={row['psnr_oracle@1.0']:.2f}", flush=True)
    if jpath: json.dump(res, open(jpath, "w"), indent=1)

main()
