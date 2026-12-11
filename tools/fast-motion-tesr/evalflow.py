import numpy as np, sys, json, subprocess, time, cv2
import gen_scene as G

BUCKETS = [(2,10),(10,30),(30,80),(80,200),(200,1e9)]
YAWRATE = {"pan": np.deg2rad(4.0)}

def load(binpath):
    a = np.fromfile(binpath, np.float32).reshape(G.H_IMG, G.W, 4)
    return a[..., :2], a[..., 2:]

def hud_mask():
    m = np.zeros((G.H_IMG, G.W), bool)
    m[G.H_IMG-80:, int(G.W*0.28):int(G.W*0.72)] = True
    m[G.H_IMG//2-14:G.H_IMG//2+14, G.W//2-14:G.W//2+14] = True
    return cv2.dilate(m.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)   # keep the margin around the HUD out too

def scene_gt(name, meta, k):
    """(gt_fwd, valid_fwd, gt_bwd, valid_bwd) for the frame k, as numpy arrays (H,W,2)/(H,W)."""
    sp = meta["speed"]; mode = meta["mode"]
    if mode == "obj":
        f = np.load(f"{name}/gt{k:03d}.npy"); fv = np.load(f"{name}/gtvalid{k:03d}.npy")
        return f, fv, None, None
    z = 20.0 + k * (sp if mode == "fwd" else 0.0)
    yr = YAWRATE.get(name.replace("scene_", ""), 0.0) if mode == "pan" else 0.0
    yw = k * yr; fs = sp if mode == "fwd" else 0.0
    gf, vf = G.gt_flow(z, fs, yw, yr)
    gb, vb = G.gt_flow(z, -fs, yw, -yr)
    return gf, vf, gb, vb

def score(out, gt, valid):
    mag = np.linalg.norm(gt, axis=-1); err = np.linalg.norm(out - gt, axis=-1); omag = np.linalg.norm(out, axis=-1)
    base = valid & ~hud_mask(); rows = {}
    for lo, hi in BUCKETS:
        m = base & (mag >= lo) & (mag < hi); n = int(m.sum())
        if n < 500: continue
        rows[(lo, hi)] = (n, (err[m] <= np.maximum(2.0, 0.2*mag[m])).mean(), (omag[m] < 0.3*mag[m]).mean(),
                          (omag[m] > 1.8*mag[m]).mean(), np.median(err[m]))
    return rows

def main():
    harness, tag, flags = sys.argv[1], sys.argv[2], sys.argv[3].split()
    scenes = sys.argv[4].split(",")
    for sc in scenes:
        name = f"scene_{sc}"; meta = json.load(open(f"{name}/meta.json"))
        outp = f"{name}/out_{tag}"; t0 = time.time()
        subprocess.run([harness, name, "1", "3", outp] + flags, check=True)
        dt = (time.time()-t0)/3
        agg = {}; leak = []; skyleak = []; hudleak = []
        for k in (1, 2, 3):
            fwd, bwd = load(f"{outp}_{k:03d}.bin")
            gf, vf, gb, vb = scene_gt(name, meta, k)
            pairs = [("fwd", fwd, gf, vf)] + ([("bwd", bwd, gb, vb)] if gb is not None else [])
            for nm, o, g, v in pairs:
                for key, r in score(o, g, v).items(): agg.setdefault((nm, key), []).append(r)
            if meta["mode"] == "obj":      # background must stay (almost) still
                nxt = scene_gt(name, meta, min(k+1, 4))[1]; prv = scene_gt(name, meta, max(k-1, 0))[1]
                near = cv2.dilate((vf | nxt | prv).astype(np.uint8), np.ones((61, 61), np.uint8)).astype(bool)
                bgm = ~near & ~hud_mask()
                leak.append((np.linalg.norm(fwd, axis=-1)[bgm] > 1.0).mean())
            if meta["mode"] in ("fwd", "pan"):
                hm = np.zeros((G.H_IMG, G.W), bool); hm[G.H_IMG-64:G.H_IMG-20, int(G.W*0.30)+8:int(G.W*0.70)-8] = True
                hudleak.append(np.linalg.norm(fwd, axis=-1)[hm].mean())
            if meta["mode"] == "fwd":
                sky = ~vf & ~hud_mask(); sky[int(G.H_IMG*0.55):] = False
                skyleak.append((np.linalg.norm(fwd, axis=-1)[sky] > 1.0).mean())
        print(f"\n=== {sc:<5} [{tag}] {dt:.2f}s/frame ===   dir  GT|flow|px        n  good%  missing%  over%  medErr")
        for (nm, key) in sorted(agg):
            a = np.array(agg[(nm, key)]).mean(0)
            hi = 'inf' if key[1] > 1e8 else '%.0f' % key[1]
            print(f"                                  {nm}  {key[0]:>4.0f}-{hi:<5} {a[0]:>9.0f}  {100*a[1]:5.1f}  {100*a[2]:7.1f}  {100*a[3]:5.1f}  {a[4]:6.1f}")
        if leak: print(f"                  static-background leakage (|vec|>1px): {100*np.mean(leak):.2f}% of pixels")
        if hudleak: print(f"                  HUD interior mean |vec|: {np.mean(hudleak):.2f} px (truth 0)")
        if skyleak: print(f"                  sky leakage (|vec|>1px): {100*np.mean(skyleak):.2f}% of pixels")
main()
