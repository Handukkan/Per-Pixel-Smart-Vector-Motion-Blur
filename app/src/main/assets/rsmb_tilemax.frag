#version 320 es
precision highp float;
precision highp int;

out vec4 fragColor;

// Reduces a motion-vector texture by a factor of uTile along ONE axis, keeping the
// longest forward vector (.rg) and the longest backward vector (.ba) of every
// run of uTile texels. Run it twice (x, then y) to get per-tile maxima.
// The blur shader then looks at the 3x3 tile neighbourhood, so a pixel next to a
// fast object knows that something fast may smear over it.
uniform sampler2D uSrc;
uniform int   uTile;
uniform ivec2 uAxis;   // (1,0): reduce along x   (0,1): reduce along y

void main() {
    ivec2 dst     = ivec2(gl_FragCoord.xy);
    ivec2 srcSize = textureSize(uSrc, 0);
    ivec2 base    = ivec2(dst.x * (uAxis.x == 1 ? uTile : 1),
                          dst.y * (uAxis.y == 1 ? uTile : 1));

    vec2  bestF = vec2(0.0);
    vec2  bestB = vec2(0.0);
    float bestF2 = 0.0;
    float bestB2 = 0.0;

    for (int i = 0; i < uTile; i++) {
        ivec2 p = base + uAxis * i;
        if (p.x >= srcSize.x || p.y >= srcSize.y) break;
        vec4 v = texelFetch(uSrc, p, 0);
        float f2 = dot(v.rg, v.rg);
        float b2 = dot(v.ba, v.ba);
        if (f2 > bestF2) { bestF2 = f2; bestF = v.rg; }
        if (b2 > bestB2) { bestB2 = b2; bestB = v.ba; }
    }
    fragColor = vec4(bestF, bestB);
}
