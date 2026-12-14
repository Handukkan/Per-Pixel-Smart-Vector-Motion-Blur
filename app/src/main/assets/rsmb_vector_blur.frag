#version 320 es
precision highp float;

in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uCurrentFrame;
uniform sampler2D uMotionVectors;   // fwd.xy, back.xy in flow texels
uniform sampler2D uTileMax;         // per-tile longest vectors (see rsmb_tilemax.frag)
uniform float uBlurAmount;
uniform int   uSamples;             // taps per side
uniform int   uTileSize;            // tile edge in flow texels
uniform vec4  uDominant;            // median fwd.xy / back.xy of the whole frame (flow texels)
uniform int   uSmoothLook;          // 1: plain average along the pixel's own vectors (soft look)

// Sign for the backward trace.
//  +1.0 : .ba is a conventional backward flow (current -> previous frame),
//         so the previous position is uv + vBack.
//  -1.0 : .ba points in the direction of motion, so use uv - vBack.
// If forward-only and backward-only smears go the SAME way, flip this.
const float BACK_SIGN = 1.0;

// ---------------------------------------------------------------------------
// Reconstruction-filter motion blur (idea after McGuire et al., "A Reconstruction
// Filter for Plausible Motion Blur"), adapted to forward + backward vectors.
//
// Every pixel Y leaves a trail: the positions Y + back*s .. Y + fwd*s over the
// shutter. A pixel spends 1 / (trail length) of the shutter on each point of its
// trail, and that is exactly the weight it gets when it is picked up as a tap:
//   * taps on the neighbourhood-maximum line  : pixels whose trail covers X
//     (a fast object smearing over the still background beside it)
//   * taps on X's own line                    : the layers X's own trail lets
//     through (background showing through a moving object's soft edge, and
//     plain blur for pixels of the same layer)
// The part of the shutter nothing else covers is X's own colour, so a pixel that
// no trail reaches stays exactly as it is.
// ---------------------------------------------------------------------------

// Without depth, motion relative to the dominant (camera) motion is the stand-in:
// whatever moves differently from the picture as a whole is in front of it. That is
// right for a moving object in front of a still background, for a still HUD over a
// panning background and for a character the camera follows. The soft compare range
// grows with the difference, so similar motion counts as one layer.
const float DEPTH_SOFT_REL = 0.25;
const float DEPTH_SOFT_ABS = 1.0;

// A tap must lie on the other pixel's trail: allowed distance from the trail
// line is TRAIL_TOL_ABS + TRAIL_TOL_REL * distance (about 11 degrees).
const float TRAIL_TOL_ABS = 1.0;
const float TRAIL_TOL_REL = 0.2;

float cylinder(float dist, float len) {
    return len > 1e-4 ? 1.0 - smoothstep(0.95 * len, 1.05 * len, dist) : 0.0;
}

// How far a pixel with trails (tf, tb) smears toward the point at offset e from
// it. Returns (length of the trail that points there, direction weight 0..1,
// total path length of the pixel). Only the trail pointing toward e counts, and
// only if e is close to that trail's line.
vec3 trailToward(vec2 e, vec2 tf, vec2 tb) {
    float dist = length(e);
    float lf = length(tf);
    float lb = length(tb);
    float af = (lf > 0.05 && dist > 1e-3) ? dot(e, tf) / (dist * lf) : -1.0;
    float ab = (lb > 0.05 && dist > 1e-3) ? dot(e, tb) / (dist * lb) : -1.0;
    float a   = af >= ab ? af : ab;
    float len = af >= ab ? lf : lb;
    if (a <= 0.0) return vec3(0.0);
    float perp = dist * sqrt(max(1.0 - a * a, 0.0));
    float tol  = TRAIL_TOL_ABS + TRAIL_TOL_REL * dist;
    return vec3(len, 1.0 - smoothstep(0.5 * tol, tol, perp), lf + lb);
}

// Unfiltered vector fetch: LINEAR filtering would blend foreground and
// background vectors at edges and invent in-between motions.
vec4 fetchVec(vec2 framePx, vec2 flowScale, vec2 flowSize) {
    ivec2 p = clamp(ivec2(framePx / flowScale), ivec2(0), ivec2(flowSize) - ivec2(1));
    return texelFetch(uMotionVectors, p, 0);
}

// Second gather direction: the neighbourhood vector sticking out furthest
// sideways from the longest one (a rotating limb next to a running body).
// Returns zero if everything nearby moves along the same line, or opposite to it
// (the other shutter side already covers that).
vec2 crossDirection(ivec2 tile, ivec2 tileSz, vec2 first, bool back) {
    float len = length(first);
    if (len < 1e-3) return vec2(0.0);
    vec2 dir = first / len;
    vec2 best = vec2(0.0);
    float bestPerp = 0.0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            ivec2 t = clamp(tile + ivec2(dx, dy), ivec2(0), tileSz - ivec2(1));
            vec4 v = texelFetch(uTileMax, t, 0);
            vec2 c = back ? v.ba : v.rg;
            float perp = abs(dir.x * c.y - dir.y * c.x);
            if (perp > bestPerp && perp > 0.35 * length(c)) { bestPerp = perp; best = c; }
        }
    }
    return best;
}

void main() {
    vec4 centerColor = texture(uCurrentFrame, vUv);

    vec2 frameSize = vec2(textureSize(uCurrentFrame, 0));
    vec2 flowSize  = vec2(textureSize(uMotionVectors, 0));
    vec2 flowScale = frameSize / flowSize;     // flow may be smaller than the frame
    vec2 xPx       = vUv * frameSize;          // this pixel, in frame pixels

    // Shutter: 0.5 * amount per side (amount 1.0 = 360 degrees, 0.5 = 180).
    float k = uBlurAmount * 0.5;

    if (uSmoothLook == 1) {
        // The engine has already low-pass filtered the vectors for this mode.
        vec4 v = fetchVec(xPx, flowScale, flowSize);
        vec2 f = v.rg * flowScale * k;
        vec2 b = v.ba * flowScale * k * BACK_SIGN;
        if (max(length(f), length(b)) < 0.25 || uSamples <= 0) {
            fragColor = centerColor;
            return;
        }
        float jit = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
        vec4 sum = vec4(0.0);
        for (int i = 0; i < uSamples; i++) {
            float t = (float(i) + jit) / float(uSamples);
            sum += texture(uCurrentFrame, (xPx + f * t) / frameSize);
            sum += texture(uCurrentFrame, (xPx + b * t) / frameSize);
        }
        fragColor = sum / float(2 * uSamples);
        return;
    }

    // Longest vectors in the 3x3 tile neighbourhood.
    ivec2 tile   = ivec2(vUv * flowSize) / uTileSize;
    ivec2 tileSz = textureSize(uTileMax, 0);
    vec2 nmF = vec2(0.0);
    vec2 nmB = vec2(0.0);
    float nmF2 = 0.0;
    float nmB2 = 0.0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            ivec2 t = clamp(tile + ivec2(dx, dy), ivec2(0), tileSz - ivec2(1));
            vec4 v = texelFetch(uTileMax, t, 0);
            float f2 = dot(v.rg, v.rg);
            float b2 = dot(v.ba, v.ba);
            if (f2 > nmF2) { nmF2 = f2; nmF = v.rg; }
            if (b2 > nmB2) { nmB2 = b2; nmB = v.ba; }
        }
    }
    vec2 nmF2nd = crossDirection(tile, tileSz, nmF, false) * flowScale;
    vec2 nmB2nd = crossDirection(tile, tileSz, nmB, true) * flowScale * BACK_SIGN;
    nmF *= flowScale;
    nmB *= flowScale * BACK_SIGN;

    float reach = max(length(nmF), length(nmB)) * k;   // longest trail near here
    float fade  = smoothstep(0.25, 1.0, reach);
    if (fade <= 0.0 || uSamples <= 0) {
        fragColor = centerColor;
        return;
    }

    // This pixel's own motion (frame px per frame, unscaled).
    vec4 own = fetchVec(xPx, flowScale, flowSize);
    vec2 xF = own.rg * flowScale;
    vec2 xB = own.ba * flowScale * BACK_SIGN;
    vec2 domF = uDominant.xy * flowScale;
    vec2 domB = uDominant.zw * flowScale * BACK_SIGN;
    float devX = max(length(xF - domF), length(xB - domB));

    // Sample lines (frame px). Taps on the neighbourhood-maximum line find what
    // smears over this pixel; taps on this pixel's own line find what its own
    // blur lets through. A side where the pixel itself barely moves puts all of
    // its taps on the neighbourhood line.
    vec2 lineNF = nmF * k;
    vec2 lineNB = nmB * k;
    vec2 lineOF = xF * k;
    vec2 lineOB = xB * k;
    bool ownF = length(lineOF) > 0.5;
    bool ownB = length(lineOB) > 0.5;

    vec2 line2F = nmF2nd * k;
    vec2 line2B = nmB2nd * k;
    bool twoF = length(line2F) > 1.0;
    bool twoB = length(line2B) > 1.0;

    // Per-pixel jitter (interleaved gradient noise): turns visible ghost
    // copies into fine noise, which reads as real motion blur.
    float jitter = fract(52.9829189 * fract(dot(gl_FragCoord.xy,
                         vec2(0.06711056, 0.00583715))));

    float invN = 1.0 / float(uSamples);
    vec4  accum = vec4(0.0);
    float sumW  = 0.0;
    float lost  = 0.0;   // own-trail weight that fell on pixels in front of X

    for (int i = 0; i < 2 * uSamples; i++) {
        bool  fwdSide = i < uSamples;
        int   j       = fwdSide ? i : i - uSamples;
        float t       = (float(j) + jitter) * invN;
        bool  sideOwn = fwdSide ? ownF : ownB;
        bool  isOwn   = sideOwn && ((j & 1) == 1);

        // Neighbourhood taps alternate between the two directions, if there are two.
        bool two   = fwdSide ? twoF : twoB;
        int  nbr   = sideOwn ? j / 2 : j;
        bool isSecond = two && !isOwn && ((nbr & 1) == 1);

        vec2 line = isOwn ? (fwdSide ? lineOF : lineOB)
                  : isSecond ? (fwdSide ? line2F : line2B)
                             : (fwdSide ? lineNF : lineNB);
        vec2 d = line * t;
        float dist = length(d);
        if (dist < 0.25) continue;

        // Distance one tap stands for along its line: the taps of this side are
        // shared by the own line and one or two neighbourhood lines.
        float delta = length(line) * (sideOwn ? 2.0 : 1.0) * (!isOwn && two ? 2.0 : 1.0) * invN;

        vec2 yPx = xPx + d;
        vec2 uvY = yPx / frameSize;
        if (uvY.x < 0.0 || uvY.x > 1.0 || uvY.y < 0.0 || uvY.y > 1.0) {
            // Nothing there: the weight this tap would have had is spread over
            // the taps that remain (same as for pixels in front, see below).
            if (isOwn) {
                vec3 tx = trailToward(d, xF * k, xB * k);
                lost += delta * tx.y * cylinder(dist, tx.x) / max(tx.z, 1.0);
            }
            continue;
        }

        vec4 yv = fetchVec(yPx, flowScale, flowSize);
        vec2 yF = yv.rg * flowScale;
        vec2 yB = yv.ba * flowScale * BACK_SIGN;
        float devY = max(length(yF - domF), length(yB - domB));

        // Pixels that move alike are one layer (each side of the split gets half).
        float ext    = DEPTH_SOFT_REL * max(devX, devY) + DEPTH_SOFT_ABS;
        float yFront = 0.5 + 0.5 * clamp((devY - devX) / ext, -1.0, 1.0);

        float w;
        if (isOwn) {
            // X's own trail lets Y show through: Y is behind (or the same layer).
            vec3 tx = trailToward(d, xF * k, xB * k);
            float pot = delta * tx.y * cylinder(dist, tx.x) / max(tx.z, 1.0);
            w     = pot * (1.0 - yFront);
            lost += pot * yFront;
        } else {
            // Y's trail reaches back to X: Y smears over X.
            vec3 ty = trailToward(-d, yF * k, yB * k);
            w = delta * yFront * ty.y * cylinder(dist, ty.x) / max(ty.z, 1.0);
        }

        accum += texture(uCurrentFrame, uvY) * w;
        sumW  += w;
    }

    // Whatever part of the shutter no trail covers is this pixel's own colour.
    // Weight that X's own trail lost to pixels in front of it (it would pass
    // behind them) is not "uncovered": it is spread over the taps that remain.
    float wCenter = max(1.0 - sumW - lost, 0.0);
    vec4 blurred  = (accum + centerColor * wCenter) / (sumW + wCenter);
    fragColor = mix(centerColor, blurred, fade);
}
