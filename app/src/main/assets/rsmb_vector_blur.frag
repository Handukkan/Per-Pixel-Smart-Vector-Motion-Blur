#version 320 es
precision highp float;

in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uCurrentFrame;
uniform sampler2D uMotionVectors;
uniform float uBlurAmount;
uniform int uSamples;

// Sign for the backward trace.
//  +1.0 : .ba is a conventional backward flow (current -> previous frame),
//         so the previous position is uv + vBack.
//  -1.0 : .ba points in the direction of motion, so use uv - vBack.
// If forward-only and backward-only smears go the SAME way, flip this.
const float BACK_SIGN = 1.0;

// How strictly a tap must move like the center pixel to contribute.
// 1.0 = lenient (old behaviour). Higher values keep static objects and
// differently-moving neighbours from bleeding into fast pixels.
const float SPEED_SELECTIVITY = 2.5;

// A tap that is (almost) static while the center pixel is clearly moving is most
// likely a sharp GUI / overlay pixel. Letting it in smears the GUI colour into
// the background (halo), so such taps are strongly down-weighted.
const float STATIC_TAP_PX      = 0.75;   // tap speed below this = "static"
const float MOVING_CENTER_PX   = 3.0;    // center speed above this = "moving"
const float STATIC_TAP_PENALTY = 0.15;   // weight multiplier for those taps

float staticTapFactor(float tapSpeed, float centerSpeed) {
    float tapStatic  = 1.0 - smoothstep(0.5 * STATIC_TAP_PX, STATIC_TAP_PX, tapSpeed);
    float ctrMoving  = smoothstep(0.5 * MOVING_CENTER_PX, MOVING_CENTER_PX, centerSpeed);
    return mix(1.0, STATIC_TAP_PENALTY, tapStatic * ctrMoving);
}

// Unfiltered vector fetch: LINEAR filtering would blend foreground and
// background vectors at edges and invent in-between motions.
vec4 fetchVec(vec2 uv, vec2 flowSize) {
    ivec2 p = clamp(ivec2(uv * flowSize), ivec2(0), ivec2(flowSize) - ivec2(1));
    return texelFetch(uMotionVectors, p, 0);
}

void main() {
    vec4 centerColor = texture(uCurrentFrame, vUv);

    vec2 frameSize = vec2(textureSize(uCurrentFrame, 0));
    vec2 flowSize  = vec2(textureSize(uMotionVectors, 0));

    // Flow may be computed at a lower resolution than the frame.
    // Displacements are in flow pixels, so rescale to frame pixels.
    vec2 flowScale = frameSize / flowSize;
    vec2 pxToUv    = 1.0 / frameSize;

    vec4 vecData = fetchVec(vUv, flowSize);

    vec2 centerFwdPx  = vecData.rg * flowScale;   // frame pixels
    vec2 centerBackPx = vecData.ba * flowScale;

    vec2 vFwd  = centerFwdPx  * pxToUv * uBlurAmount * 0.5;  // UV
    vec2 vBack = centerBackPx * pxToUv * uBlurAmount * 0.5;

    // Soft fade instead of a hard on/off cutoff, so there is no visible
    // boundary between blurred and unblurred regions.
    float blurPx = max(length(centerFwdPx), length(centerBackPx)) * uBlurAmount * 0.5;
    float fade   = smoothstep(0.25, 1.0, blurPx);

    if (fade <= 0.0 || uSamples <= 0) {
        fragColor = centerColor;
        return;
    }

    float centerSpeedF = length(centerFwdPx);
    float centerSpeedB = length(centerBackPx);

    // Per-pixel jitter (interleaved gradient noise): turns visible ghost
    // copies into fine noise, which reads as real motion blur.
    float jitter = fract(52.9829189 * fract(dot(gl_FragCoord.xy,
                         vec2(0.06711056, 0.00583715))));

    vec4 accum = centerColor;
    float totalWeight = 1.0;
    float invSamples = 1.0 / float(uSamples);

    for (int i = 0; i < uSamples; i++) {
        float t = (float(i) + jitter) * invSamples;

        // Forward
        vec2 uvF = vUv + vFwd * t;
        if (uvF.x >= 0.0 && uvF.x <= 1.0 && uvF.y >= 0.0 && uvF.y <= 1.0) {
            vec2 sPx = fetchVec(uvF, flowSize).rg * flowScale;
            // Speed similarity, normalized by the center speed so it behaves
            // the same for a 2px move and a 60px move.
            float w = exp(-SPEED_SELECTIVITY * abs(length(sPx) - centerSpeedF) / (centerSpeedF + 1.0));
            w *= staticTapFactor(length(sPx), centerSpeedF);
            accum += texture(uCurrentFrame, uvF) * w;
            totalWeight += w;
        }

        // Backward
        vec2 uvB = vUv + BACK_SIGN * vBack * t;
        if (uvB.x >= 0.0 && uvB.x <= 1.0 && uvB.y >= 0.0 && uvB.y <= 1.0) {
            vec2 sPx = fetchVec(uvB, flowSize).ba * flowScale;
            float w = exp(-SPEED_SELECTIVITY * abs(length(sPx) - centerSpeedB) / (centerSpeedB + 1.0));
            w *= staticTapFactor(length(sPx), centerSpeedB);
            accum += texture(uCurrentFrame, uvB) * w;
            totalWeight += w;
        }
    }

    vec4 blurred = accum / totalWeight;
    fragColor = mix(centerColor, blurred, fade);
}
