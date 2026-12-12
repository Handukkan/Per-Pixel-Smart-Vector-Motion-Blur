import numpy as np, moderngl, sys, re
from PIL import Image

import os
ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app", "src", "main", "assets") + os.sep
# Optional: path to another version of the blur shader to compare against (old shaders take no uTileMax).
def _committed_shader():
    """The git HEAD version of the blur shader (the previous one until the new one is committed)."""
    import subprocess, tempfile
    try:
        src = subprocess.check_output(
            ["git", "show", "HEAD:app/src/main/assets/rsmb_vector_blur.frag"],
            cwd=os.path.dirname(os.path.abspath(__file__)), stderr=subprocess.DEVNULL)
    except Exception:
        return ASSETS + "rsmb_vector_blur.frag"
    f = tempfile.NamedTemporaryFile("wb", suffix=".frag", delete=False); f.write(src); f.close()
    return f.name
OLD = os.environ.get("OLD_SHADER") or _committed_shader()

def desktop(src):
    return src.replace("#version 320 es", "#version 330 core")

ctx = moderngl.create_standalone_context(backend='egl')
VERT = desktop(open(ASSETS + "fullscreen.vert").read())
quad = np.array([-1,-1,0,0, 1,-1,1,0, -1,1,0,1, 1,1,1,1], dtype='f4')
vbo = ctx.buffer(quad.tobytes())

def prog(frag_path):
    return ctx.program(vertex_shader=VERT, fragment_shader=desktop(open(frag_path).read()))

p_old  = prog(OLD)
p_new  = prog(ASSETS + "rsmb_vector_blur.frag")
p_tile = prog(ASSETS + "rsmb_tilemax.frag")

def vao(p):
    return ctx.vertex_array(p, [(vbo, '2f 2f', 'aPosition', 'aTexCoord')])

def render_old(frame, vec, amount, samples):
    h, w = frame.shape[:2]
    ft = ctx.texture((w, h), 4, frame.tobytes()); ft.filter = (moderngl.LINEAR, moderngl.LINEAR)
    ft.repeat_x = ft.repeat_y = False
    vt = ctx.texture((w, h), 4, vec.astype('f2').tobytes(), dtype='f2'); vt.filter = (moderngl.NEAREST, moderngl.NEAREST)
    vt.repeat_x = vt.repeat_y = False
    out = ctx.texture((w, h), 4); fbo = ctx.framebuffer([out]); fbo.use()
    ft.use(0); vt.use(1)
    p_old['uCurrentFrame'] = 0; p_old['uMotionVectors'] = 1
    p_old['uBlurAmount'] = amount; p_old['uSamples'] = samples
    vao(p_old).render(moderngl.TRIANGLE_STRIP)
    res = np.frombuffer(fbo.read(components=4), dtype='u1').reshape(h, w, 4).copy()
    for o in (ft, vt, out, fbo): o.release()
    return res

def render_new(frame, vec, amount, samples, tile=None):
    h, w = frame.shape[:2]
    T = tile or int(np.clip(round(max(w, h) / 48), 16, 64))
    tw, th = -(-w // T), -(-h // T)
    ft = ctx.texture((w, h), 4, frame.tobytes()); ft.filter = (moderngl.LINEAR, moderngl.LINEAR)
    ft.repeat_x = ft.repeat_y = False
    vt = ctx.texture((w, h), 4, vec.astype('f2').tobytes(), dtype='f2'); vt.filter = (moderngl.NEAREST, moderngl.NEAREST)
    vt.repeat_x = vt.repeat_y = False
    th_tex = ctx.texture((tw, h), 4, dtype='f2'); th_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
    tt_tex = ctx.texture((tw, th), 4, dtype='f2'); tt_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
    fh = ctx.framebuffer([th_tex]); ft2 = ctx.framebuffer([tt_tex])
    # tile pass H then V
    p_tile['uTile'] = T
    vt.use(1); p_tile['uSrc'] = 1; p_tile['uAxis'] = (1, 0)
    fh.use(); ctx.viewport = (0, 0, tw, h); vao(p_tile).render(moderngl.TRIANGLE_STRIP)
    th_tex.use(3); p_tile['uSrc'] = 3; p_tile['uAxis'] = (0, 1)
    ft2.use(); ctx.viewport = (0, 0, tw, th); vao(p_tile).render(moderngl.TRIANGLE_STRIP)
    # main
    out = ctx.texture((w, h), 4); fbo = ctx.framebuffer([out]); fbo.use(); ctx.viewport = (0, 0, w, h)
    ft.use(0); vt.use(1); tt_tex.use(2)
    p_new['uCurrentFrame'] = 0; p_new['uMotionVectors'] = 1; p_new['uTileMax'] = 2
    p_new['uBlurAmount'] = amount; p_new['uSamples'] = samples; p_new['uTileSize'] = T
    if 'uDominant' in p_new:
        p_new['uDominant'] = tuple(float(np.median(vec[::4, ::4, c])) for c in range(4))
    vao(p_new).render(moderngl.TRIANGLE_STRIP)
    res = np.frombuffer(fbo.read(components=4), dtype='u1').reshape(h, w, 4).copy()
    for o in (ft, vt, th_tex, tt_tex, fh, ft2, out, fbo): o.release()
    return res

def psnr(a, b, mask=None):
    a = a[..., :3].astype('f4'); b = b[..., :3].astype('f4')
    d = (a - b) ** 2
    if mask is not None: d = d[mask]
    mse = d.mean()
    return 99.0 if mse < 1e-9 else 10 * np.log10(255 ** 2 / mse)

def save(img, path):
    Image.fromarray(np.flipud(img[..., :3])).save(path)   # GL rows are bottom-up
