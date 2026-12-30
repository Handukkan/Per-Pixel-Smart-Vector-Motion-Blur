"""Runs the app's REAL blur shaders (rsmb_tilemax.frag + rsmb_vector_blur.frag) headless on software GL.
Same two-pass setup as VideoBlurProcessor.BlurRenderer / tools/shader-test/harness.py."""
import numpy as np, moderngl, os

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.environ.get("OVB_ASSETS", os.path.join(HERE, "..", "..", "app", "src", "main", "assets")) + os.sep
desk = lambda s: s.replace("#version 320 es", "#version 330 core")
ctx = moderngl.create_standalone_context(backend="egl")
VERT = desk(open(ASSETS + "fullscreen.vert").read())
vbo = ctx.buffer(np.array([-1, -1, 0, 0, 1, -1, 1, 0, -1, 1, 0, 1, 1, 1, 1, 1], dtype="f4").tobytes())
P_TILE = ctx.program(vertex_shader=VERT, fragment_shader=desk(open(ASSETS + "rsmb_tilemax.frag").read()))
P_BLUR = ctx.program(vertex_shader=VERT, fragment_shader=desk(open(ASSETS + "rsmb_vector_blur.frag").read()))
vao = lambda p: ctx.vertex_array(p, [(vbo, "2f 2f", "aPosition", "aTexCoord")])

def blur(rgb, vec, amount=0.5, samples=16, smooth=False):
    """rgb: HxWx3 uint8, vec: hxwx4 float (fwd.xy, back.xy in px OF THE VECTOR GRID), h x w may be
    smaller than the frame (the shader scales by frameSize / flowSize). Returns HxWx3 uint8."""
    h, w = rgb.shape[:2]
    fh, fw = vec.shape[:2]
    frame = np.dstack([rgb, np.full((h, w), 255, np.uint8)])
    T = int(np.clip(round(max(fw, fh) / 48), 16, 64)); tw, th = -(-fw // T), -(-fh // T)
    ft = ctx.texture((w, h), 4, frame.tobytes()); ft.filter = (moderngl.LINEAR, moderngl.LINEAR); ft.repeat_x = ft.repeat_y = False
    vt = ctx.texture((fw, fh), 4, vec.astype("f2").tobytes(), dtype="f2"); vt.filter = (moderngl.NEAREST, moderngl.NEAREST); vt.repeat_x = vt.repeat_y = False
    t1 = ctx.texture((tw, fh), 4, dtype="f2"); t1.filter = (moderngl.NEAREST, moderngl.NEAREST)
    t2 = ctx.texture((tw, th), 4, dtype="f2"); t2.filter = (moderngl.NEAREST, moderngl.NEAREST)
    f1, f2 = ctx.framebuffer([t1]), ctx.framebuffer([t2])
    P_TILE["uTile"] = T
    vt.use(1); P_TILE["uSrc"] = 1; P_TILE["uAxis"] = (1, 0); f1.use(); ctx.viewport = (0, 0, tw, fh); vao(P_TILE).render(moderngl.TRIANGLE_STRIP)
    t1.use(3); P_TILE["uSrc"] = 3; P_TILE["uAxis"] = (0, 1); f2.use(); ctx.viewport = (0, 0, tw, th); vao(P_TILE).render(moderngl.TRIANGLE_STRIP)
    out = ctx.texture((w, h), 4); fbo = ctx.framebuffer([out]); fbo.use(); ctx.viewport = (0, 0, w, h)
    ft.use(0); vt.use(1); t2.use(2)
    P_BLUR["uCurrentFrame"] = 0; P_BLUR["uMotionVectors"] = 1; P_BLUR["uTileMax"] = 2
    P_BLUR["uBlurAmount"] = amount; P_BLUR["uSamples"] = samples; P_BLUR["uTileSize"] = T
    if "uSmoothLook" in P_BLUR:
        P_BLUR["uSmoothLook"] = int(smooth)
    if "uDominant" in P_BLUR:
        P_BLUR["uDominant"] = tuple(float(np.median(vec[::4, ::4, c])) for c in range(4))
    vao(P_BLUR).render(moderngl.TRIANGLE_STRIP)
    res = np.frombuffer(fbo.read(components=4), dtype="u1").reshape(h, w, 4)[..., :3].copy()
    for o in (ft, vt, t1, t2, f1, f2, out, fbo): o.release()
    return res
