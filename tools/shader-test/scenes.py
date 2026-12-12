import numpy as np
W, H = 800, 450

def background(seed=1, pan=(0, 0)):
    """textured background (GL space: row 0 = bottom)"""
    yy, xx = np.mgrid[0:H, 0:W].astype('f4')
    def make(shift):
        x = xx - shift[0]; y = yy - shift[1]
        chk = (((x // 40).astype(int) + (y // 40).astype(int)) % 2).astype('f4')
        stripes = 0.5 + 0.5 * np.sin((x + y) * 0.35)
        r = 60 + 120 * chk + 40 * stripes
        g = 90 + 80 * (1 - chk) + 60 * stripes
        b = 140 + 60 * chk - 30 * stripes
        return np.stack([r, g, b], -1)
    return make

def sprite(x0, y0, w, h, shift, base, img):
    """paint a textured block with a bright border"""
    x0 += shift[0]; y0 += shift[1]
    xs, xe = int(round(x0)), int(round(x0 + w)); ys, ye = int(round(y0)), int(round(y0 + h))
    xs2, xe2, ys2, ye2 = max(xs, 0), min(xe, W), max(ys, 0), min(ye, H)
    if xs2 >= xe2 or ys2 >= ye2: return
    yy, xx = np.mgrid[ys2:ye2, xs2:xe2]
    tex = 0.5 + 0.5 * np.sin((xx - xs) * 0.5) * np.sin((yy - ys) * 0.5)
    col = np.array(base, 'f4')[None, None, :] * (0.6 + 0.4 * tex[..., None])
    border = ((xx - xs) < 4) | ((xe - xx) <= 4) | ((yy - ys) < 4) | ((ye - yy) <= 4)
    col[border] = (245, 245, 245)
    img[ys2:ye2, xs2:xe2] = col

def to_u8(img):
    a = np.clip(img, 0, 255).astype('u1')
    return np.concatenate([a, np.full(a.shape[:2] + (1,), 255, 'u1')], -1)

def vec_field():
    return np.zeros((H, W, 4), 'f4')

def sub(img, t):  # helper
    return img

# Scene A: fast block over a still background
def scene_A(amount, nsub=129):
    v = np.array([60.0, 0.0]); k = amount * 0.5
    bg = background()(  (0, 0))
    def frame(t):
        img = bg.copy(); sprite(300, 150, 160, 120, v * t, (40, 120, 230), img); return img
    f0 = to_u8(frame(0))
    vec = vec_field()
    mask = np.zeros((H, W), bool); mask[150:270, 300:460] = True
    vec[mask, 0:2] = v; vec[mask, 2:4] = -v
    ref = np.mean([frame(t) for t in np.linspace(-k, k, nsub)], 0)
    return f0, vec, to_u8(ref), mask

# Scene B: whole-frame pan (camera motion)
def scene_B(amount, nsub=129):
    v = np.array([36.0, 14.0]); k = amount * 0.5
    mk = background()
    f0 = to_u8(mk((0, 0)))
    vec = vec_field(); vec[..., 0:2] = v; vec[..., 2:4] = -v
    ref = np.mean([mk(tuple(v * t)) for t in np.linspace(-k, k, nsub)], 0)
    return f0, vec, to_u8(ref), np.ones((H, W), bool)

# Scene C: static GUI box over a panning background
def scene_C(amount, nsub=129):
    v = np.array([40.0, 0.0]); k = amount * 0.5
    mk = background()
    def frame(t):
        img = mk(tuple(v * t)); sprite(250, 120, 300, 90, (0, 0), (250, 200, 40), img); return img
    f0 = to_u8(frame(0))
    vec = vec_field(); vec[..., 0:2] = v; vec[..., 2:4] = -v
    gui = np.zeros((H, W), bool); gui[120:210, 250:550] = True
    vec[gui] = 0
    ref = np.mean([frame(t) for t in np.linspace(-k, k, nsub)], 0)
    return f0, vec, to_u8(ref), np.ones((H, W), bool)

# Scene D: parallax - fast near block + slower bg
def scene_D(amount, nsub=129):
    vb = np.array([14.0, 0.0]); vf = np.array([70.0, 0.0]); k = amount * 0.5
    mk = background()
    def frame(t):
        img = mk(tuple(vb * t)); sprite(260, 140, 130, 150, vf * t, (230, 60, 50), img); return img
    f0 = to_u8(frame(0))
    vec = vec_field(); vec[..., 0:2] = vb; vec[..., 2:4] = -vb
    m = np.zeros((H, W), bool); m[140:290, 260:390] = True
    vec[m, 0:2] = vf; vec[m, 2:4] = -vf
    ref = np.mean([frame(t) for t in np.linspace(-k, k, nsub)], 0)
    return f0, vec, to_u8(ref), np.ones((H, W), bool)

SCENES = {'A_fast_block': scene_A, 'B_pan': scene_B, 'C_gui_over_pan': scene_C, 'D_parallax': scene_D}

# Scene E: follow-cam - character static in the frame, background rushing past
def scene_E(amount, nsub=129):
    v = np.array([64.0, 0.0]); k = amount * 0.5
    mk = background()
    def frame(t):
        img = mk(tuple(v * t)); sprite(300, 120, 170, 200, (0, 0), (40, 120, 230), img); return img
    f0 = to_u8(frame(0))
    vec = vec_field(); vec[..., 0:2] = v; vec[..., 2:4] = -v
    m = np.zeros((H, W), bool); m[120:320, 300:470] = True
    vec[m] = 0
    ref = np.mean([frame(t) for t in np.linspace(-k, k, nsub)], 0)
    return f0, vec, to_u8(ref), np.ones((H, W), bool)

# Scene F: radial zoom (camera moving forward)
def scene_F(amount, nsub=129):
    z = 0.22; k = amount * 0.5
    yy, xx = np.mgrid[0:H, 0:W].astype('f4'); cx, cy = W / 2, H / 2
    def bg_at(x, y):
        chk = (((x // 40).astype(int) + (y // 40).astype(int)) % 2).astype('f4')
        stripes = 0.5 + 0.5 * np.sin((x + y) * 0.35)
        return np.stack([60 + 120 * chk + 40 * stripes, 90 + 80 * (1 - chk) + 60 * stripes, 140 + 60 * chk - 30 * stripes], -1)
    def frame(s):
        sc = 1 + z * s
        return bg_at(cx + (xx - cx) / sc, cy + (yy - cy) / sc)
    f0 = to_u8(frame(0))
    vec = vec_field(); fx = (xx - cx) * z; fy = (yy - cy) * z
    vec[..., 0] = fx; vec[..., 1] = fy; vec[..., 2] = -fx; vec[..., 3] = -fy
    ref = np.mean([frame(s) for s in np.linspace(-k, k, nsub)], 0)
    return f0, vec, to_u8(ref), np.ones((H, W), bool)

SCENES.update({'E_follow_cam': scene_E, 'F_zoom': scene_F})
