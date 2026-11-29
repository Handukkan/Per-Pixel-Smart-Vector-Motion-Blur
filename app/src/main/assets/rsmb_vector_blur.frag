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

    vec2 invResolution = 1.0 / vec2(textureSize(uCurrentFrame, 0));
    vec2 vFwd = vecData.rg * invResolution * uBlurAmount * 0.5;
    vec2 vBack = vecData.ba * invResolution * uBlurAmount * 0.5;

    if (dot(vFwd, vFwd) + dot(vBack, vBack) < 1e-7 || uSamples <= 0) {
        fragColor = texture(uCurrentFrame, vUv);
        return;
    }

    vec2 centerFwd = vecData.rg;
    vec2 centerBack = vecData.ba;

    vec4 accum = centerColor;
    float totalWeight = 1.0;

    float invSamples = 1.0 / float(uSamples);

    for (int i = 1; i <= uSamples; i++) {
        float t = float(i) * invSamples;

        // Forward trace along uCurrentFrame only
        vec2 uvF = clamp(vUv + vFwd * t, vec2(0.0), vec2(1.0));
        vec2 sampleFwd = texture(uMotionVectors, uvF).rg;
        float wF = exp(-length(sampleFwd - centerFwd) * 30.0);
        accum += texture(uCurrentFrame, uvF) * wF;
        totalWeight += wF;

        // Backward trace along uCurrentFrame only
        vec2 uvB = clamp(vUv + vBack * t, vec2(0.0), vec2(1.0));
        vec2 sampleBack = texture(uMotionVectors, uvB).ba;
        float wB = exp(-length(sampleBack - centerBack) * 30.0);
        accum += texture(uCurrentFrame, uvB) * wB;
        totalWeight += wB;
    }

    fragColor = accum / totalWeight;
}