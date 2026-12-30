import numpy as np, cv2, sys
import gen_scene as G
BUCKETS = [(2,10),(10,30),(30,80),(80,200),(200,1e9)]
def dis(prev, nxt, scale, grad=None, var=None, preset=cv2.DISOPTICAL_FLOW_PRESET_MEDIUM, init=None, finest=None):
    d = cv2.DISOpticalFlow_create(preset)
    if grad: d.setGradientDescentIterations(grad)
    if var: d.setVariationalRefinementIterations(var)
    if finest is not None: d.setFinestScale(finest)
    h, w = prev.shape
    sw, sh = int(round(w*scale)), int(round(h*scale))
    a = cv2.resize(prev, (sw, sh), interpolation=cv2.INTER_AREA); b = cv2.resize(nxt, (sw, sh), interpolation=cv2.INTER_AREA)
    f = d.calc(a, b, None if init is None else cv2.resize(init, (sw, sh))*scale)
    f = cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR) / scale
    return f
def report(name, f, gt, valid, dest_in):
    mag = np.linalg.norm(gt, axis=-1); err = np.linalg.norm(f-gt, axis=-1)
    line = f"{name:<34}"
    for lo, hi in BUCKETS[2:]:
        for lab, sel in (("in", dest_in), ("OUT", ~dest_in)):
            m = valid & (mag>=lo) & (mag<hi) & sel
            if m.sum() < 2000: line += f" {'--':>8}"; continue
            good = (err[m] <= np.maximum(2.0, 0.2*mag[m])).mean()
            line += f" {100*good:7.0f}%"
    print(line)
if __name__ == "__main__":
    s = sys.argv[1]; sp = float(s); k = 2
    z = 20.0 + k*sp
    gt, valid = G.gt_flow(z, sp)
    u, v = G.u, G.v
    dest_in = (u+gt[...,0] >= 0) & (u+gt[...,0] < G.W) & (v+gt[...,1] >= 0) & (v+gt[...,1] < G.H_IMG)
    c = cv2.imread(f"scene_{s}/f{k:03d}.png", 0); n = cv2.imread(f"scene_{s}/f{k+1:03d}.png", 0)
    print(f"--- speed {s}: columns = fwd bucket 80-200 [dest in-frame | dest OFF-frame], 200+ [in | OFF]  (% correct)")
    for name, kw in [("DIS medium @0.5 (app default)", dict(scale=0.5)),
                     ("DIS medium @0.5 +iters 24/8", dict(scale=0.5, grad=24, var=8)),
                     ("DIS medium @0.35", dict(scale=0.35)),
                     ("DIS medium @0.25", dict(scale=0.25)),
                     ("DIS medium @0.25 +iters 24/8", dict(scale=0.25, grad=24, var=8)),
                     ("DIS medium @1.0", dict(scale=1.0)),
                     ("DIS fine(finest0) @0.75", dict(scale=0.75, finest=0))]:
        f = dis(c, n, **kw); report(name, f, gt, valid, dest_in)
    print("  [pixels with destination inside frame: share of 80+px bucket = %.0f%%]" % (100*dest_in[valid & (np.linalg.norm(gt,axis=-1)>=80)].mean()))
