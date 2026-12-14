"""Layered synthetic scenes with exact ground-truth optical flow and a brute-force
(sub-frame average) ground-truth motion blur.

Every layer is a textured canvas with an alpha mask and an affine motion (translation,
acceleration, rotation, scale). A frame is the back-to-front composite at time t, so
  * GT flow  = analytic motion of whichever layer is visible at a pixel,
  * occlusion = the scene point is hidden / leaves the frame in the other frame,
  * GT blur  = average of many sub-frame renders over the shutter interval.
Textures come from scikit-image's bundled natural images (grass, gravel, brick, astronaut...).
"""
import numpy as np, cv2, json, os, sys
from skimage import data

W, H = 1280, 720
CANVAS_W, CANVAS_H = 2200, 1300      # background canvases are larger than the frame
CAN_OFF = (-460, -290)               # canvas origin (frame coords) at t = 0


# ----------------------------------------------------------------------------- textures
def _rgb(a):
    a = np.asarray(a)
    return np.stack([a] * 3, -1) if a.ndim == 2 else a[..., :3]

def tiled(img, cw, ch, scale=1.0, tint=None):
    """Mirror-tiled canvas (no visible seams) of size cw x ch, float32 0..255, RGB."""
    img = _rgb(img).astype(np.float32)
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    ih, iw = img.shape[:2]
    big = np.concatenate([img, img[:, ::-1]], 1)
    big = np.concatenate([big, big[::-1]], 0)
    reps_y, reps_x = -(-ch // (2 * ih)) + 1, -(-cw // (2 * iw)) + 1
    big = np.tile(big, (reps_y, reps_x, 1))[:ch, :cw]
    if tint is not None:
        big = np.clip(big * np.array(tint, np.float32)[None, None], 0, 255)
    return np.ascontiguousarray(big)

def fit(img, w, h):
    img = _rgb(img).astype(np.float32)
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if img.shape[1] > w else cv2.INTER_CUBIC)

def aa_mask(draw, w, h, ss=4):
    """Anti-aliased alpha: draw(canvas_ss) draws 255 shapes at ss x scale."""
    m = np.zeros((h * ss, w * ss), np.uint8); draw(m, ss)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

def ellipse_alpha(w, h):
    return aa_mask(lambda m, s: cv2.ellipse(m, (w * s // 2, h * s // 2), (w * s // 2 - 2 * s, h * s // 2 - 2 * s), 0, 0, 360, 255, -1), w, h)

def rrect_alpha(w, h, r=24):
    def d(m, s):
        cv2.rectangle(m, (r * s, 2 * s), (w * s - r * s, h * s - 2 * s), 255, -1)
        cv2.rectangle(m, (2 * s, r * s), (w * s - 2 * s, h * s - r * s), 255, -1)
        for cx, cy in [(r, r), (w - r, r), (r, h - r), (w - r, h - r)]:
            cv2.circle(m, (cx * s, cy * s), (r - 2) * s, 255, -1)
    return aa_mask(d, w, h)

def blob_alpha(w, h, seed, thresh=0.0, sigma=40):
    rng = np.random.default_rng(seed)
    n = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigma)
    n /= n.std() + 1e-6
    a = np.clip((n - thresh) * 2.5 + 0.5, 0, 1)
    edge = np.minimum(np.minimum(np.arange(w)[None], np.arange(w)[::-1][None]),
                      np.minimum(np.arange(h)[:, None], np.arange(h)[::-1][:, None])).astype(np.float32)
    return a * np.clip(edge / 30.0, 0, 1)

def disc_alpha(d):
    return ellipse_alpha(d, d)


# ----------------------------------------------------------------------------- layers
class Layer:
    def __init__(self, name, tex, alpha, pos, vel=(0, 0), acc=(0, 0), rot=0.0, scale=1.0, center=None):
        self.name, self.tex, self.alpha = name, tex, alpha
        self.pre = (tex * alpha[..., None]).astype(np.float32)          # premultiplied
        h, w = alpha.shape
        self.m = dict(pos=pos, vel=vel, acc=acc, rot=rot, scale=scale,
                      center=center if center is not None else (w / 2.0, h / 2.0))

    def A(self, t):
        m = self.m
        th = np.deg2rad(m['rot']) * t
        s = m['scale'] ** t
        L = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) * s
        c0 = np.array(m['center'], float)
        p = np.array(m['pos'], float) + np.array(m['vel'], float) * t + 0.5 * np.array(m['acc'], float) * t * t
        return np.hstack([L, (c0 + p - L @ c0)[:, None]])

    def warp(self, t):
        M = self.A(t)
        pre = cv2.warpAffine(self.pre, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        a = cv2.warpAffine(self.alpha, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return pre, a


class Scene:
    def __init__(self, name, layers, nframes=6, noise=0.0, flicker=0.0, cut=None):
        self.name, self.layers, self.nframes, self.noise, self.flicker, self.cut = name, layers, nframes, noise, flicker, cut
        self._ids = {}

    def render(self, t, with_id=False):
        out = np.zeros((H, W, 3), np.float32); ids = np.zeros((H, W), np.int16)
        for i, L in enumerate(self.layers):
            pre, a = L.warp(t)
            out = out * (1 - a[..., None]) + pre
            ids[a > 0.5] = i
        return (out, ids) if with_id else out

    def frame(self, k, rng=None):
        img = self.render(float(k))
        if self.flicker: img = img * (1.0 + self.flicker * np.sin(1.7 * k + 0.3))
        if self.noise:
            rng = rng or np.random.default_rng(1000 + k)
            img = img + rng.normal(0, self.noise, img.shape).astype(np.float32)
        return np.clip(img + 0.5, 0, 255).astype(np.uint8)

    def ids(self, k):
        if k not in self._ids: self._ids[k] = self.render(float(k), True)[1]
        return self._ids[k]

    def gt_flow(self, k, other):
        """Flow of frame k towards frame `other` (k+1 or k-1): (flow HxWx2, valid HxW bool)."""
        ids_k, ids_o = self.ids(k), self.ids(other)
        flow = np.zeros((H, W, 2), np.float32); valid = np.zeros((H, W), bool)
        ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
        for i, L in enumerate(self.layers):
            sel = ids_k == i
            if not sel.any(): continue
            Ak, Ao = np.vstack([L.A(k), [0, 0, 1]]), np.vstack([L.A(other), [0, 0, 1]])
            R = Ao @ np.linalg.inv(Ak)
            nx = R[0, 0] * xs + R[0, 1] * ys + R[0, 2]
            ny = R[1, 0] * xs + R[1, 1] * ys + R[1, 2]
            flow[sel, 0] = (nx - xs)[sel]; flow[sel, 1] = (ny - ys)[sel]
            ix, iy = np.rint(nx).astype(int), np.rint(ny).astype(int)
            inb = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
            same = np.zeros((H, W), bool)
            same[inb] = ids_o[iy[inb], ix[inb]] == i
            valid[sel] = same[sel]
        # pixels right at an occlusion boundary are ambiguous at +-1 px: drop them from "valid"
        valid = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        return flow, valid

    def edge_dist(self, k):
        ids = self.ids(k)
        e = np.zeros((H, W), np.uint8)
        e[:, 1:] |= (ids[:, 1:] != ids[:, :-1]); e[1:, :] |= (ids[1:, :] != ids[:-1, :])
        return cv2.distanceTransform((e == 0).astype(np.uint8), cv2.DIST_L2, 3).astype(np.float32)

    def gt_blur(self, k, amount, nsub=40):
        """Brute-force motion blur: mean of sub-frames over the shutter interval k +- amount/2."""
        acc = np.zeros((H, W, 3), np.float64)
        for j in range(nsub):
            t = k + amount * ((j + 0.5) / nsub - 0.5)
            img = self.render(t)
            if self.flicker: img = img * (1.0 + self.flicker * np.sin(1.7 * k + 0.3))
            acc += img
        return np.clip(acc / nsub + 0.5, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------- scenes
def _bg(seed_img, scale, tint, vel=(0, 0), acc=(0, 0), rot=0.0, scale_pf=1.0, center=None, name="bg"):
    tex = tiled(seed_img, CANVAS_W, CANVAS_H, scale, tint)
    return Layer(name, tex, np.ones((CANVAS_H, CANVAS_W), np.float32), CAN_OFF, vel, acc, rot, scale_pf,
                 center=center if center is not None else (CANVAS_W / 2, CANVAS_H / 2))

def _obj(name, img, alpha, w, h, pos, **kw):
    return Layer(name, fit(img, w, h), alpha, pos, **kw)

def scene_obj():
    return Scene("obj", [
        _bg(data.grass(), 1.3, (0.75, 1.0, 0.7)),
        _obj("astro", data.astronaut(), ellipse_alpha(300, 300), 300, 300, (230, 160), vel=(28, 6), rot=2.0),
        _obj("cat", data.chelsea(), rrect_alpha(240, 170), 240, 170, (860, 380), vel=(-18, -4), acc=(-3, 0)),
    ])

def scene_pan():
    hud = np.full((90, 520, 3), 30, np.float32); hud[..., 2] = 60
    txt = fit(np.stack([data.text()] * 3, -1)[:, :, :], 500, 70)
    hud[10:80, 10:510] = np.clip(255 - txt, 0, 255)
    return Scene("pan", [
        _bg(data.gravel(), 1.4, (1.0, 0.95, 0.85), vel=(-34, 2)),
        Layer("hud", hud, rrect_alpha(520, 90, 10) * 1.0, (380, 600)),
    ])

def scene_follow():
    return Scene("follow", [
        _bg(data.brick(), 1.2, (1.0, 0.85, 0.75), vel=(-45, 3)),
        _obj("astro", data.astronaut(), ellipse_alpha(340, 340), 340, 340, (470, 190), vel=(0, 0), rot=1.2),
    ])

def scene_parallax():
    return Scene("parallax", [
        _bg(data.gravel(), 1.0, (0.7, 0.8, 1.0), vel=(-6, 0)),
        Layer("mid", tiled(data.brick(), 1000, 600, 1.0, (1.0, 0.9, 0.8)), blob_alpha(1000, 600, 3, 0.1), (-60, 120), vel=(-16, 1)),
        Layer("near", tiled(data.grass(), 1100, 640, 1.6, (0.8, 1.0, 0.7)), blob_alpha(1100, 640, 11, 0.55, 30), (500, 60), vel=(-40, 2)),
        Layer("fg", fit(data.coffee(), 330, 250), rrect_alpha(330, 250, 40), (150, 400), vel=(-70, -3)),
    ])

def scene_zoom():
    return Scene("zoom", [
        _bg(data.camera(), 2.0, (1.0, 1.0, 1.0), scale_pf=1.035, center=(CANVAS_W / 2 + 40, CANVAS_H / 2 + 20)),
        _obj("rocket", data.rocket(), ellipse_alpha(260, 200), 260, 200, (700, 120), vel=(-25, 14)),
    ])

def scene_rot():
    return Scene("rot", [
        _bg(data.gravel(), 1.2, (0.9, 1.0, 0.95), vel=(3, 1)),
        _obj("wheel", data.coffee(), ellipse_alpha(520, 520), 520, 520, (380, 100), rot=5.0),
    ])

def scene_small():
    rng = np.random.default_rng(5)
    layers = [_bg(data.grass(), 1.0, (0.8, 0.9, 0.8))]
    srcs = [data.astronaut(), data.chelsea(), data.coffee(), data.rocket(), data.retina()]
    specs = [(40, (60, 8)), (56, (-45, 20)), (36, (30, -50)), (64, (-28, -30)), (48, (50, 40))]
    for i, (d, v) in enumerate(specs):
        pos = (180 + 210 * i, 140 + 90 * ((i * 2) % 5))
        layers.append(_obj(f"ball{i}", srcs[i], disc_alpha(d), d, d, pos, vel=v))
    return Scene("small", layers)


def scene_parallax2():
    return Scene("parallax2", [
        _bg(data.brick(), 1.3, (0.9, 0.8, 1.0), vel=(-9, 1)),
        Layer("mid", tiled(data.grass(), 1100, 640, 1.4, (0.9, 1.0, 0.8)), blob_alpha(1100, 640, 21, 0.2, 35), (-100, 20), vel=(-22, -2)),
        Layer("near", tiled(data.gravel(), 1000, 600, 1.2, (1.0, 0.9, 0.8)), blob_alpha(1000, 600, 7, 0.5, 28), (420, 200), vel=(-55, 3)),
        Layer("fg", fit(data.astronaut(), 260, 320), rrect_alpha(260, 320, 60), (900, 300), vel=(-35, -22), rot=1.5),
    ])

def scene_multi():
    specs = [(data.astronaut(), 190, 190, (120, 120), (22, 5), 3.0), (data.chelsea(), 220, 150, (700, 90), (-30, 10), 0.0),
             (data.coffee(), 200, 200, (400, 420), (15, -25), -2.0), (data.rocket(), 240, 160, (950, 460), (-45, -8), 0.0),
             (data.retina(), 150, 150, (60, 480), (35, -12), 4.0), (data.coins(), 170, 130, (560, 280), (-12, 18), 0.0)]
    layers = [_bg(data.grass(), 1.1, (0.85, 1.0, 0.85), vel=(-4, 0))]
    for i, (img, w, h, pos, vel, rot) in enumerate(specs):
        al = ellipse_alpha(w, h) if i % 2 == 0 else rrect_alpha(w, h, 20)
        layers.append(_obj(f"o{i}", img, al, w, h, pos, vel=vel, rot=rot))
    return Scene("multi", layers)

def scene_noise():
    s = scene_obj(); s.name, s.noise, s.flicker = "noise", 4.0, 0.03
    return s

def scene_cut():
    a, b = scene_obj(), scene_pan()
    class Cut(Scene):
        def __init__(self):
            super().__init__("cut", a.layers, 6, cut=2)
        def frame(self, k, rng=None):
            return a.frame(k) if k <= 2 else b.frame(k)
        def render(self, t, with_id=False):
            return a.render(t, with_id) if t <= 2.5 else b.render(t, with_id)
    return Cut()

SCENES = dict(parallax2=scene_parallax2, multi=scene_multi, obj=scene_obj, pan=scene_pan, follow=scene_follow, parallax=scene_parallax, zoom=scene_zoom,
              rot=scene_rot, small=scene_small, noise=scene_noise, cut=scene_cut)

def generate(name, outdir):
    sc = SCENES[name]()
    d = os.path.join(outdir, name); os.makedirs(d, exist_ok=True)
    for k in range(sc.nframes):
        cv2.imwrite(os.path.join(d, f"f{k:03d}.png"), cv2.cvtColor(sc.frame(k), cv2.COLOR_RGB2BGR))
    for k in range(1, sc.nframes - 1):
        for tag, o in (("fwd", k + 1), ("bwd", k - 1)):
            if sc.cut is not None and ((tag == "fwd" and k == sc.cut) or (tag == "bwd" and k == sc.cut + 1)):
                flow = np.zeros((H, W, 2), np.float32); valid = np.zeros((H, W), bool)   # nothing to track across a cut
            else:
                flow, valid = sc.gt_flow(k, o)
            np.save(os.path.join(d, f"gt_{tag}_{k:03d}.npy"), flow)
            np.save(os.path.join(d, f"valid_{tag}_{k:03d}.npy"), valid)
        np.save(os.path.join(d, f"edist_{k:03d}.npy"), sc.edge_dist(k).astype(np.float16))
    json.dump(dict(name=name, nframes=sc.nframes, cut=sc.cut, noise=sc.noise), open(os.path.join(d, "meta.json"), "w"))
    return sc

if __name__ == "__main__":
    out = sys.argv[1]
    for n in (sys.argv[2:] or SCENES):
        generate(n, out); print("generated", n, flush=True)
