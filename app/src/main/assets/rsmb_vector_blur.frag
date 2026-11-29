#version 320 es
precision highp float;

in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uCurrentFrame;
uniform sampler2D uMotionVectors;
uniform float uBlurAmount;
uniform int uSamples;

void main() {
    vec4 centerColor = texture(uCurrentFrame, vUv);
    vec4 vecData = texture(uMotionVectors, vUv);

    vec2 pxToUv = 1.0 / vec2(textureSize(uCurrentFrame, 0));

    // NativeFlow returns displacement in pixels.
    // Convert it to UV coordinates before tracing.
    vec2 vFwd = vecData.rg * pxToUv * uBlurAmount * 0.5;
    vec2 vBack = vecData.ba * pxToUv * uBlurAmount * 0.5;

    if (dot(vFwd, vFwd) + dot(vBack, vBack) < 1e-7 ||
        uSamples <= 0) {
        fragColor = centerColor;
        return;
    }

    vec2 centerFwd = vecData.rg;
    vec2 centerBack = vecData.ba;

    vec4 accum = centerColor;
    float totalWeight = 1.0;
    float invSamples = 1.0 / float(uSamples);

    for (int i = 1; i <= uSamples; i++) {
        float t = float(i) * invSamples;

        vec2 uvF = vUv + vFwd * t;

        if (uvF.x >= 0.0 && uvF.x <= 1.0 &&
            uvF.y >= 0.0 && uvF.y <= 1.0) {
            vec2 sampleFwd =
                texture(uMotionVectors, uvF).rg;

            float difference =
                length(sampleFwd - centerFwd);

            float wF = exp(-difference * 0.25);

            accum += texture(uCurrentFrame, uvF) * wF;
            totalWeight += wF;
        }

        vec2 uvB = vUv - vBack * t;

        if (uvB.x >= 0.0 && uvB.x <= 1.0 &&
            uvB.y >= 0.0 && uvB.y <= 1.0) {
            vec2 sampleBack =
                texture(uMotionVectors, uvB).ba;

            float difference =
                length(sampleBack - centerBack);

            float wB = exp(-difference * 0.25);

            accum += texture(uCurrentFrame, uvB) * wB;
            totalWeight += wB;
        }
    }

    fragColor = accum / totalWeight;
}
