"""Synthetic 'forward camera motion over tiled ground' scene with exact ground-truth flow.

Ground plane y=0, camera height H above it, pitched down. Texture is blocky, pixelated and
repetitive (a handful of 16x16 tile variants), like voxel-game terrain. Optional static HUD.
"""
import numpy as np, cv2, sys, os, json

W, H_IMG = 1280, 720
FOV_DEG = 70.0
CAM_H = 1.6
PITCH = np.deg2rad(12.0)      # looking down
F = 0.5 * W / np.tan(np.deg2rad(FOV_DEG) / 2)
CX, CY = W / 2.0, H_IMG / 2.0

rng = np.random.default_rng(7)
TILE_PX = 16
N_VARIANTS = 5
base_cols = np.array([[70, 140, 60], [80, 150, 65], [60, 125, 55], [95, 120, 60], [110, 90, 60]], np.float32)
tiles = []
for v in range(N_VARIANTS):
    t = base_cols[v][None, None, :] + rng.normal(0, 14, (TILE_PX, TILE_PX, 3))
    tiles.append(np.clip(t, 0, 255))
tiles = np.stack(tiles).astype(np.uint8)
GRID = 256
block_id = rng.integers(0, N_VARIANTS, (GRID, GRID))
# build a big texture: 1 block = 1 metre = TILE_PX texels
tex = np.zeros((GRID * TILE_PX, GRID * TILE_PX, 3), np.uint8)
for i in range(GRID):
    for j in range(GRID):
        tex[i*TILE_PX:(i+1)*TILE_PX, j*TILE_PX:(j+1)*TILE_PX] = tiles[block_id[i, j]]

# per-pixel camera rays (camera looks along +z, y down in camera coords)
u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H_IMG) + 0.5)
rx = (u - CX) / F
ry = (v - CY) / F
rz = np.ones_like(rx)
# pitch about x axis (positive pitch = looking down): rotate ray into world (y up)
cp, sp = np.cos(PITCH), np.sin(PITCH)
wx = rx
wy_down = ry * cp + rz * sp      # downward component
wz = -ry * sp + rz * cp          # forward component

def _rays(yaw):
    cy_, sy_ = np.cos(yaw), np.sin(yaw)
    return wx * cy_ + wz * sy_, wy_down, -wx * sy_ + wz * cy_

def render(cam_z, with_hud=True, yaw=0.0):
    """Returns RGB frame and ground-truth mask/depth for camera at forward position cam_z."""
    img = np.zeros((H_IMG, W, 3), np.uint8)
    rwx, rwd, rwz = _rays(yaw)
    ground = rwd > 1e-3
    t = np.where(ground, CAM_H / np.maximum(rwd, 1e-6), 0)
    X = t * rwx
    Z = t * rwz + cam_z
    # sky
    sky_t = np.clip(v / CY, 0, 1)[..., None]
    sky = (np.array([140, 190, 235]) * (1 - sky_t) + np.array([190, 220, 245]) * sky_t).astype(np.uint8)
    img[:] = sky
    tx = ((X + GRID / 2) * TILE_PX).astype(np.int64)
    tz = ((Z) * TILE_PX).astype(np.int64)
    ok = ground & (tx >= 0) & (tx < GRID * TILE_PX) & (tz >= 0) & (tz < GRID * TILE_PX)
    img[ok] = tex[tz[ok], tx[ok]]
    # distance fog (like games) to avoid aliasing at horizon
    fog = np.clip(t / 60.0, 0, 1)[..., None]
    fogged = (img * (1 - fog) + sky * fog).astype(np.uint8)
    img = np.where(ground[..., None], fogged, img)
    if with_hud:
        # static opaque hotbar + crosshair
        x0, x1 = int(W*0.30), int(W*0.70)
        cv2.rectangle(img, (x0, H_IMG-70), (x1, H_IMG-14), (40, 40, 40), -1)
        for k in range(9):
            xs = x0 + 6 + k * (x1 - x0 - 12) // 9
            cv2.rectangle(img, (xs, H_IMG-64), (xs + 40, H_IMG-20), (120, 120, 120), 2)
        cv2.line(img, (W//2-10, H_IMG//2), (W//2+10, H_IMG//2), (255, 255, 255), 2)
        cv2.line(img, (W//2, H_IMG//2-10), (W//2, H_IMG//2+10), (255, 255, 255), 2)
    return img, ground, t

def gt_flow(cam_z, dz, yaw=0.0, dyaw=0.0):
    """Exact flow of the ground point seen at each pixel (pose cam_z,yaw) -> pose (cam_z+dz, yaw+dyaw)."""
    rwx, rwd, rwz = _rays(yaw)
    ground = rwd > 1e-3
    t = np.where(ground, CAM_H / np.maximum(rwd, 1e-6), 1.0)
    Xw = t * rwx; Zrel = t * rwz + cam_z - (cam_z + dz)
    y2 = yaw + dyaw
    c2, s2 = np.cos(y2), np.sin(y2)
    cx_ = Xw * c2 - Zrel * s2
    czp = Xw * s2 + Zrel * c2
    cy_ = CAM_H * cp - czp * sp
    cz_ = CAM_H * sp + czp * cp
    with np.errstate(divide='ignore', invalid='ignore'):
        u2 = F * cx_ / cz_ + CX
        v2 = F * cy_ / cz_ + CY
    okk = ground & (cz_ > 0.05)
    fx = np.where(okk, u2 - u, 0.0)
    fy = np.where(okk, v2 - v, 0.0)
    return np.stack([fx, fy], -1).astype(np.float32), okk

def hud_overlay_only(img):
    return img

if __name__ == "__main__":
    out = sys.argv[1]; speed = float(sys.argv[2]); n = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    hud = (sys.argv[4] != "nohud") if len(sys.argv) > 4 else True
    mode = sys.argv[5] if len(sys.argv) > 5 else "fwd"      # fwd | pan | obj
    os.makedirs(out, exist_ok=True)
    start = 20.0
    if mode == "obj":
        # static camera; a textured block slides right at `speed` px/frame and leaves the frame
        base, _, _ = render(start, hud)
        patch = cv2.cvtColor(tex[3000:3000+140, 3000:3000+200].copy(), cv2.COLOR_RGB2BGR)
        patch = cv2.resize(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB), (200, 140), interpolation=cv2.INTER_NEAREST)
        rng2 = np.random.default_rng(3)
        noise = rng2.integers(20, 235, (35, 50, 3)).astype(np.uint8)       # blocky + fine detail, trackable
        patch = cv2.resize(noise, (200, 140), interpolation=cv2.INTER_NEAREST)
        patch = np.clip(patch.astype(np.int16) + rng2.integers(-25, 25, (140, 200, 1)), 0, 255).astype(np.uint8)
        x0 = 700.0
        masks = []
        for k in range(n):
            img = base.copy(); xs = int(round(x0 + k*speed)); y0 = 230
            xa, xb = max(xs, 0), min(xs+200, W)
            if xb > xa: img[y0:y0+140, xa:xb] = patch[:, xa-xs:xb-xs]
            cv2.imwrite(f"{out}/f{k:03d}.png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            gt = np.zeros((H_IMG, W, 2), np.float32); gt[..., 0] = speed
            valid = np.zeros((H_IMG, W), bool)
            if xb > xa: valid[y0:y0+140, xa:xb] = True
            np.save(f"{out}/gt{k:03d}.npy", gt); np.save(f"{out}/gtvalid{k:03d}.npy", valid)
    else:
        yawrate = np.deg2rad(float(sys.argv[6])) if len(sys.argv) > 6 else 0.0
        fwdspeed = speed if mode == "fwd" else 0.0
        for k in range(n):
            z = start + k * fwdspeed; yw = k * yawrate
            img, _, _ = render(z, hud, yw)
            cv2.imwrite(f"{out}/f{k:03d}.png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            fl, valid = gt_flow(z, fwdspeed, yw, yawrate)
            np.save(f"{out}/gt{k:03d}.npy", fl); np.save(f"{out}/gtvalid{k:03d}.npy", valid)
    json.dump({"speed": speed, "n": n, "mode": mode}, open(f"{out}/meta.json", "w"))
    print("ok", out)
