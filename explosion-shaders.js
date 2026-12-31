/**
 * Pure WebGL2 (#version 300 es) GLSL shader suite for a realistic ~2.6s 3D high-explosive detonation.
 *
 * Exports:
 *  - VOLUMETRIC_VERT / VOLUMETRIC_FRAG : Raymarched 3D volumetric fireball & billowing soot plume
 *  - SHOCKWAVE_VERT  / SHOCKWAVE_FRAG  : Supersonic Mach condensation dome / pressure wavefront
 *  - FLASH_VERT      / FLASH_FRAG      : Camera-facing blinding initial blast glare & lens bloom
 *  - GROUND_VERT     / GROUND_FRAG     : Procedural concrete/asphalt with scorch crater, embers & GGX firelight
 *  - POST_VERT       / POST_FRAG       : Refractive shockwave distortion, 13-tap HDR bloom, ACES filmic & gamma
 *
 * Recommended Render States & Coordinate Conventions:
 *  1. GROUND     : Opaque (blending disabled, depth test + depth write enabled). Plane at world y = 0.
 *  2. VOLUMETRIC : Premultiplied alpha — gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA),
 *                  gl.depthMask(false), depth test enabled. Render BACK faces (gl.cullFace(gl.FRONT))
 *                  on a unit cube [-1, 1]^3 so the camera can safely fly inside the explosion volume.
 *                  - Ground blast (uAirBurst = 0.0): place cube bottom (y_obj = -1) at world y = 0
 *                    (e.g., cube center at (blastX, scale, blastZ), uniform scale = scale).
 *                  - Mid-air burst (uAirBurst = 1.0): center cube on detonation point (blastX, blastY, blastZ).
 *  3. SHOCKWAVE  : Additive — gl.blendFunc(gl.SRC_ALPHA, gl.ONE), gl.depthMask(false).
 *  4. FLASH      : Additive — gl.blendFunc(gl.SRC_ALPHA, gl.ONE) (or gl.ONE, gl.ONE), gl.depthMask(false).
 *                  Quad attribute aPosition in [-1, 1]^2 (vec2).
 *  5. POST       : Fullscreen procedural triangle (gl.drawArrays(gl.TRIANGLES, 0, 3), no VBO required),
 *                  blending & depth test disabled. Reads HDR scene color buffer (RGBA16F recommended).
 */

// ============================================================================
// 1. VOLUMETRIC FIREBALL & BILLOWING SMOKE PLUME
//    Blend mode: Premultiplied alpha -> gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA)
// ============================================================================

export const VOLUMETRIC_VERT = `#version 300 es
precision highp float;

layout(location = 0) in vec3 aPosition;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProj;

out vec3 vWorldPos;

void main() {
    vec4 worldPos = uModel * vec4(aPosition, 1.0);
    vWorldPos = worldPos.xyz;
    gl_Position = uProj * uView * worldPos;
}
`;

export const VOLUMETRIC_FRAG = `#version 300 es
precision highp float;
precision highp int;
precision mediump sampler3D;

in vec3 vWorldPos;

uniform mat4 uModel;
uniform mat4 uInvModel;
uniform mat4 uView;
uniform mat4 uProj;
uniform vec3 uCamPos;
uniform float uTime;
uniform float uDuration;
uniform float uSeed;
uniform float uScale;
uniform float uAirBurst;
uniform float uQuality;
uniform sampler3D uNoiseTex;

out vec4 fragColor;

// Orthonormal 3x3 rotation matrix between FBM octaves to eliminate axis-aligned grid artifacts
const mat3 OCTAVE_ROT = mat3(
     0.00,  0.80,  0.60,
    -0.80,  0.36, -0.48,
    -0.60, -0.48,  0.64
);

const vec3 WORLD_SUN_DIR = vec3(0.4454354, 0.8413779, 0.2969569); // normalize(vec3(0.45, 0.85, 0.30))
const float INV_NOISE_RES = 1.0 / 32.0;

// Interleaved Gradient Noise (Jimenez) for banding-free ray jitter
float ign(vec2 p) {
    vec3 magic = vec3(0.06711056, 0.00583715, 52.9829189);
    return fract(magic.z * fract(dot(p, magic.xy)));
}

// Hardware trilinear 3D value noise lookup with crisp contrast curve for bold cauliflower billows
float noise3D(vec3 p) {
    float raw = textureLod(uNoiseTex, p * INV_NOISE_RES, 0.0).r;
    return smoothstep(0.22, 0.78, raw);
}

// 3-channel decorrelated 3D noise lookup in a single hardware fetch for domain warping
vec3 noise3DVec(vec3 p) {
    vec3 raw = textureLod(uNoiseTex, p * INV_NOISE_RES, 0.0).rgb;
    return smoothstep(vec3(0.22), vec3(0.78), raw);
}

// Quality-scaled FBM returning vec2(smoothFbm, cauliflowerBillowFbm)
// 3 octaves on Tablet/Balanced, 4 octaves on High
vec2 fbmBillow(vec3 p, int octaves) {
    float smoothSum = 0.0;
    float billowSum = 0.0;
    float amp = 0.54;
    float norm = 0.0;

    for (int i = 0; i < 4; ++i) {
        if (i >= octaves) break;
        float n = noise3D(p);
        // Sharp V-creases at n = 0.5 with chunky, convex billowing domes on both sides
        float crease = abs(n * 2.0 - 1.0);
        float dome = crease * (2.0 - crease);
        smoothSum += n * amp;
        billowSum += dome * amp;
        norm += amp;
        p = OCTAVE_ROT * (p * 2.07) + vec3(13.7, -9.2, 5.4);
        amp *= 0.50;
    }

    return vec2(smoothSum, billowSum) / norm;
}

// Ultra-fast 1-fetch / 2-fetch noise for directional shadow taps
float fbmShadow(vec3 p, bool twoOctaves) {
    float n0 = noise3D(p);
    if (!twoOctaves) return n0;
    p = OCTAVE_ROT * (p * 2.07) + vec3(13.7, -9.2, 5.4);
    float n1 = noise3D(p);
    return n0 * 0.67 + n1 * 0.33;
}

// Henyey-Greenstein scattering phase function for realistic sunlit smoke billows
float hgPhase(float cosTheta, float g) {
    float g2 = g * g;
    float denom = max(1.0 + g2 - 2.0 * g * cosTheta, 0.01);
    return (1.0 - g2) / (12.5663706 * denom * sqrt(denom));
}

// Polynomial smooth union for merging fireball cap, stem, and ground skirt
float smin(float a, float b, float k) {
    float h = clamp(0.5 + 0.5 * (b - a) / max(k, 1e-4), 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

// Exact ray-AABB intersection in object space [-1, 1]^3
vec2 intersectBox(vec3 ro, vec3 rd, vec3 boxMin, vec3 boxMax) {
    vec3 safeRd = rd;
    if (abs(safeRd.x) < 1e-6) safeRd.x = 1e-6;
    if (abs(safeRd.y) < 1e-6) safeRd.y = 1e-6;
    if (abs(safeRd.z) < 1e-6) safeRd.z = 1e-6;
    vec3 invRd = 1.0 / safeRd;

    vec3 t0 = (boxMin - ro) * invRd;
    vec3 t1 = (boxMax - ro) * invRd;
    vec3 tmin = min(t0, t1);
    vec3 tmax = max(t0, t1);

    float tNear = max(max(tmin.x, tmin.y), tmin.z);
    float tFar = min(min(tmax.x, tmax.y), tmax.z);
    return vec2(tNear, tFar);
}

// Physically inspired HDR blackbody thermal emission ramp:
// 0.0 (charcoal soot) -> molten magma crimson -> saturated fire orange -> incandescent yellow-gold -> 5500K+ plasma
vec3 blackbodyEmission(float temp) {
    if (temp <= 0.06) return vec3(0.0);

    vec3 c0 = vec3(0.0, 0.0, 0.0);
    vec3 c1 = vec3(0.85, 0.028, 0.002);   // deep glowing magma crimson
    vec3 c2 = vec3(3.40, 0.38, 0.015);    // intense saturated ordnance orange
    vec3 c3 = vec3(7.80, 2.65, 0.22);     // blazing incandescent yellow-gold
    vec3 c4 = vec3(15.20, 12.40, 8.20);   // superheated 5500K+ white-yellow plasma

    vec3 col;
    if (temp < 0.28) {
        col = mix(c0, c1, smoothstep(0.06, 0.28, temp));
    } else if (temp < 0.56) {
        col = mix(c1, c2, smoothstep(0.28, 0.56, temp));
    } else if (temp < 0.88) {
        col = mix(c2, c3, smoothstep(0.56, 0.88, temp));
    } else {
        col = mix(c3, c4, smoothstep(0.88, 1.30, temp));
    }

    // Extra plasma overdrive during initial detonation flash
    float plasmaOverdrive = max(temp - 1.20, 0.0);
    col += vec3(11.5, 10.6, 9.2) * plasmaOverdrive;

    return col;
}

// Asymmetric multi-jet ground blast SDF (4-lobe billowing crown + curling Mach-stem collar + pinched stem)
float groundBlastSDF(vec3 pos, float p, float expand, vec3 seedOff, mat2 seedRot, out vec3 headCenterG) {
    float riseG = pow(p, 0.62);
    headCenterG = vec3(seedOff.x * 0.055, mix(-0.64, 0.22, riseG), seedOff.z * 0.055);
    float headRadG = mix(0.11, 0.40, expand);

    // Core mushroom cap (slightly oblate)
    vec3 dMainVec = (pos - headCenterG) / vec3(1.06, 0.86, 1.06);
    float dCrown = (length(dMainVec) - headRadG) * 0.86;

    // 4 organically offset asymmetric pyroclastic sub-lobes bursting outward & upward
    vec2 l1xz = seedRot * vec2(0.88, 0.34);
    vec2 l2xz = seedRot * vec2(-0.74, 0.62);
    vec2 l3xz = seedRot * vec2(0.08, -0.94);

    vec3 lobe0 = headCenterG + vec3(seedOff.z * 0.07, headRadG * (0.44 + 0.10 * seedOff.y), -seedOff.x * 0.07);
    vec3 lobe1 = headCenterG + vec3(l1xz.x, 0.14 + 0.08 * seedOff.x, l1xz.y) * (headRadG * 0.72);
    vec3 lobe2 = headCenterG + vec3(l2xz.x, -0.05 + 0.09 * seedOff.y, l2xz.y) * (headRadG * 0.76);
    vec3 lobe3 = headCenterG + vec3(l3xz.x, 0.08 - 0.08 * seedOff.z, l3xz.y) * (headRadG * 0.70);

    float dL0 = length(pos - lobe0) - headRadG * 0.74;
    float dL1 = length(pos - lobe1) - headRadG * 0.70;
    float dL2 = length(pos - lobe2) - headRadG * 0.65;
    float dL3 = length(pos - lobe3) - headRadG * 0.68;

    dCrown = smin(dCrown, dL0, 0.13);
    dCrown = smin(dCrown, dL1, 0.12);
    dCrown = smin(dCrown, dL2, 0.12);
    dCrown = smin(dCrown, dL3, 0.12);

    // High-energy Mach-stem ground collar expanding along y_obj = -1 and curling upward at outer lip
    vec2 collarCenterXZ = vec2(seedOff.x * 0.035, seedOff.z * 0.035);
    float collarR = mix(0.14, 0.62, pow(p, 0.30));
    float rXZ = length(pos.xz - collarCenterXZ);

    vec3 dBaseVec = (pos - vec3(collarCenterXZ.x, mix(-0.88, -0.82, expand), collarCenterXZ.y)) / vec3(1.0, 0.28, 1.0);
    float dBaseDisc = (length(dBaseVec) - collarR * 0.88) * 0.28;

    float lipRingR = collarR * 0.84;
    float lipY = mix(-0.86, -0.71, expand);
    float lipTube = mix(0.055, 0.145, expand) * mix(1.0, 0.82, smoothstep(0.55, 1.0, p));
    float dMachLip = length(vec2(rXZ - lipRingR, pos.y - lipY)) - lipTube;
    float dCollar = smin(dBaseDisc, dMachLip, 0.11);

    // Narrower pinched convective fiery stem feeding upward into the turbulent crown
    float stemBot = -0.92;
    float stemTop = max(stemBot + 0.02, headCenterG.y - headRadG * 0.10);
    float stemY = clamp(pos.y, stemBot, stemTop);
    float stemFrac = (stemY - stemBot) / max(stemTop - stemBot, 0.01);
    float pinch = 0.80 + 0.34 * abs(stemFrac - 0.45);
    float stemRad = mix(0.085, 0.185, expand) * mix(1.0, 0.56, smoothstep(0.32, 1.0, p)) * pinch;
    vec2 stemAxisXZ = mix(collarCenterXZ, headCenterG.xz, stemFrac);
    float dStem = length(pos - vec3(stemAxisXZ.x, stemY, stemAxisXZ.y)) - stemRad;

    float dGround = smin(dCrown, dStem, 0.13);
    dGround = smin(dGround, dCollar, 0.14);
    // Flatten cleanly against the ground floor (y_obj = -0.97)
    return max(dGround, -0.97 - pos.y);
}

// Asymmetric 5-jet mid-air burst SDF (jagged, violent radial lobes — never a plain sphere)
float airBurstSDF(vec3 pos, float p, float expand, vec3 seedOff, mat2 seedRot, out vec3 headCenterA) {
    headCenterA = vec3(seedOff.x * 0.05, mix(0.0, 0.12, pow(p, 0.72)), seedOff.z * 0.05);
    float headRadA = mix(0.11, 0.42, expand);
    float dAir = length(pos - headCenterA) - headRadA;

    vec2 j1 = seedRot * vec2(0.86, 0.32);
    vec2 j2 = seedRot * vec2(-0.78, 0.54);
    vec2 j3 = seedRot * vec2(-0.18, -0.92);
    vec2 j4 = seedRot * vec2(0.56, -0.64);
    vec2 j5 = seedRot * vec2(-0.42, 0.28);

    vec3 d1 = normalize(vec3(j1.x, 0.52 + 0.18 * seedOff.y, j1.y));
    vec3 d2 = normalize(vec3(j2.x, -0.46 + 0.16 * seedOff.x, j2.y));
    vec3 d3 = normalize(vec3(j3.x, 0.38 - 0.18 * seedOff.z, j3.y));
    vec3 d4 = normalize(vec3(j4.x, -0.55 - 0.14 * seedOff.y, j4.y));
    vec3 d5 = normalize(vec3(j5.x * 0.55, 0.92, j5.y * 0.55));

    float dJet1 = length(pos - (headCenterA + d1 * (headRadA * 0.68))) - headRadA * 0.62;
    float dJet2 = length(pos - (headCenterA + d2 * (headRadA * 0.64))) - headRadA * 0.58;
    float dJet3 = length(pos - (headCenterA + d3 * (headRadA * 0.70))) - headRadA * 0.56;
    float dJet4 = length(pos - (headCenterA + d4 * (headRadA * 0.60))) - headRadA * 0.60;
    float dJet5 = length(pos - (headCenterA + d5 * (headRadA * 0.62))) - headRadA * 0.58;

    dAir = smin(dAir, dJet1, 0.11);
    dAir = smin(dAir, dJet2, 0.11);
    dAir = smin(dAir, dJet3, 0.11);
    dAir = smin(dAir, dJet4, 0.11);
    dAir = smin(dAir, dJet5, 0.11);
    return dAir;
}

// Base analytic SDF of the evolving blast envelope (branch-skips inactive mode for mobile speed)
float blastEnvelopeSDF(vec3 pos, float p, float expand, float air, vec3 seedOff, mat2 seedRot, out vec3 coreCenter) {
    if (air < 0.01) {
        return groundBlastSDF(pos, p, expand, seedOff, seedRot, coreCenter);
    }
    if (air > 0.99) {
        return airBurstSDF(pos, p, expand, seedOff, seedRot, coreCenter);
    }
    vec3 headCenterG;
    vec3 headCenterA;
    float dG = groundBlastSDF(pos, p, expand, seedOff, seedRot, headCenterG);
    float dA = airBurstSDF(pos, p, expand, seedOff, seedRot, headCenterA);
    coreCenter = mix(headCenterG, headCenterA, air);
    return mix(dG, dA, air);
}

// Compute advected turbulence coordinates with strong toroidal vortex curl-up & Mach-stem roll
vec3 advectCoords(vec3 pos, vec3 coreCenter, float p, float expand, float air, vec3 seedShift) {
    vec3 rel = pos - coreCenter;
    float rXZ = length(rel.xz);
    vec2 radDir = rel.xz / max(rXZ, 1e-4);

    // Vigorous toroidal vortex ring: churns upward in stem, rolls outward over cap, curls under rim
    float torusR = mix(0.14, 0.34, expand);
    vec2 torusVec = vec2(rXZ - torusR, rel.y);
    float vortexMask = exp(-dot(torusVec, torusVec) * 3.8);
    float curlAmount = mix(1.32, 0.52, air) * pow(p, 0.58) * vortexMask;
    vec3 vortexAdvect = vec3(radDir.x * torusVec.y, -torusVec.x, radDir.y * torusVec.y) * curlAmount;

    // Ground Mach-stem collar roll: surges radially outward along the ground and curls up at the lip
    float groundRollMask = (1.0 - air) * smoothstep(-0.42, -0.82, pos.y);
    float lipR = mix(0.14, 0.54, pow(p, 0.30));
    vec2 lipVec = vec2(rXZ - lipR, pos.y + 0.78);
    vec3 collarAdvect = vec3(radDir.x * (lipVec.y - 0.35), -lipVec.x * 0.85, radDir.y * (lipVec.y - 0.35))
                      * (groundRollMask * expand * 0.65);

    // Radial blast burst advection + steady buoyant upward rise
    vec3 radialDir = rel / max(length(rel), 1e-4);
    vec3 radialAdvect = -radialDir * (expand * 0.52);
    vec3 riseAdvect = vec3(0.0, -p * mix(0.92, 0.42, air), 0.0);

    // Crisp pyroclastic turbulence frequency
    float freq = mix(2.95, 2.35, expand);
    vec3 q = (pos + vortexAdvect + collarAdvect + radialAdvect + riseAdvect) * freq + seedShift;

    // Single hardware RGB texture fetch domain warp for rolling Kelvin-Helmholtz eddies
    vec3 w = noise3DVec(q * 0.68 + vec3(0.0, -p * 1.85, 0.0)) - 0.5;
    q += w * mix(0.44, 0.96, expand);

    return q;
}

// Fast density-only evaluation for directional sun-shadow taps
float sampleShadowDensity(vec3 pos, float p, float expand, float air, vec3 seedOff, mat2 seedRot, vec3 seedShift, bool twoOctaves) {
    vec3 boxDist = 1.0 - abs(pos);
    float minBox = min(min(boxDist.x, boxDist.y), boxDist.z);
    if (minBox <= 0.0) return 0.0;

    vec3 coreCenter;
    float sdf = blastEnvelopeSDF(pos, p, expand, air, seedOff, seedRot, coreCenter);
    if (sdf > 0.36) return 0.0;

    vec3 q = (pos - vec3(0.0, p * mix(0.75, 0.30, air), 0.0)) * 2.55 + seedShift;
    float n = fbmShadow(q, twoOctaves);
    float d = sdf - (n - 0.48) * mix(0.22, 0.40, expand);
    float dissipate = smoothstep(0.58, 1.0, p);
    d += dissipate * 0.36;

    float edgeFade = smoothstep(0.0, 0.14, minBox);
    float fadeOut = smoothstep(1.0, 0.78, p);
    return smoothstep(0.05, -0.20, d) * edgeFade * fadeOut;
}

void main() {
    float dur = max(uDuration, 0.001);
    float p = clamp(uTime / dur, 0.0, 1.0);
    if (uTime <= 0.0001 || p >= 0.999) {
        discard;
    }

    // Transform camera and fragment ray into object space [-1, 1]^3
    vec3 ro = (uInvModel * vec4(uCamPos, 1.0)).xyz;
    vec3 fragObj = (uInvModel * vec4(vWorldPos, 1.0)).xyz;
    vec3 rayVec = fragObj - ro;
    float rayVecLen = length(rayVec);
    if (rayVecLen < 1e-6) {
        discard;
    }
    vec3 rd = rayVec / rayVecLen;

    vec2 hit = intersectBox(ro, rd, vec3(-1.0), vec3(1.0));
    float tNear = max(hit.x, 0.0);
    float tFar = hit.y;
    if (tFar <= tNear) {
        discard;
    }

    // Physical timeline parameters
    float air = clamp(uAirBurst, 0.0, 1.0);
    float expand = pow(p, 0.32); // Sedov-Taylor violent supersonic initial expansion
    float onset = smoothstep(0.0, 0.012, p);
    float fadeOut = smoothstep(1.0, 0.78, p);
    float dissipate = smoothstep(0.58, 1.0, p);

    // Per-detonation seed variation & lobe orientation
    vec3 seedShift = vec3(
        fract(uSeed * 13.37) * 37.0,
        fract(uSeed * 29.71) * 37.0,
        fract(uSeed * 47.19) * 37.0
    );
    vec3 seedOff = vec3(
        fract(uSeed * 7.13) * 2.0 - 1.0,
        fract(uSeed * 19.41) * 2.0 - 1.0,
        fract(uSeed * 31.83) * 2.0 - 1.0
    );
    float seedAngle = fract(uSeed * 5.71) * 6.2831853;
    float ca = cos(seedAngle);
    float sa = sin(seedAngle);
    mat2 seedRot = mat2(ca, -sa, sa, ca);

    // Transform world sun direction into object space so smoke shading stays world-consistent
    vec3 sunDirObj = normalize(mat3(uInvModel) * WORLD_SUN_DIR);

    // Physically authentic fire-to-smoke timeline (ZERO lingering fire past p = 0.75!)
    // 0.00->0.12: blinding plasma flash | 0.08->0.50: roaring fireball + black soot caps
    // 0.45->0.75: glowing magma veins + internal smoke bounce | 0.70->1.00: pure soot dissipation
    float flashBoost = exp(-p * 22.0) * 1.48;
    float fireCutoff = smoothstep(0.75, 0.60, p);
    float coreHeat = exp(-p * 2.15) * smoothstep(0.76, 0.50, p);
    float surfaceFireEnv = smoothstep(0.54, 0.16, p);
    float veinWindow = smoothstep(0.03, 0.14, p) * smoothstep(0.74, 0.40, p);
    float sootCrustAge = smoothstep(0.06, 0.28, p);
    float sootCoolExtra = smoothstep(0.20, 0.52, p);

    // Quality-adaptive raymarching setup (24 steps on Tablet, 30 on Balanced, 40 on High)
    float qLevel = clamp(uQuality, 0.0, 1.0);
    int steps = (qLevel < 0.3) ? 24 : ((qLevel < 0.75) ? 30 : 40);
    int fbmOcts = (qLevel >= 0.75) ? 4 : 3;
    bool highShadow = (qLevel >= 0.75);
    float transCutoff = mix(0.04, 0.015, qLevel);

    float rayLen = tFar - tNear;
    float stepSize = rayLen / float(steps);
    float jitter = ign(gl_FragCoord.xy + vec2(fract(uSeed * 17.3) * 19.0));
    float t = tNear + stepSize * jitter;

    // Dense optical depth creates dramatic pitch-black soot caps over blazing interior fire
    float scaleFactor = clamp(pow(max(uScale, 0.25), 0.15), 0.82, 1.35);
    float extinctionCoeff = mix(6.8, 7.8, smoothstep(0.12, 0.85, p)) * scaleFactor;

    // Deep charcoal hydrocarbon soot early/mid, lightening subtly as plume dilutes late
    vec3 smokeAlbedo = mix(vec3(0.055, 0.052, 0.050), vec3(0.185, 0.178, 0.172), smoothstep(0.28, 0.94, p));
    vec3 sunColor = vec3(1.32, 1.16, 0.98);
    vec3 skyAmbient = vec3(0.068, 0.094, 0.148); // cool twilight sky shadow fill
    vec3 groundBounce = vec3(0.042, 0.038, 0.036);

    // Dual-lobe Henyey-Greenstein phase function (crisp backlit silver lining + soft front scatter)
    float cosTheta = dot(rd, sunDirObj);
    float hgForward = hgPhase(cosTheta, 0.56);
    float hgBack = hgPhase(cosTheta, -0.22);
    float sunPhase = clamp(mix(hgBack, hgForward, 0.42) * 8.5 + 0.45, 0.45, 2.55);

    // Internal firelight envelope & color (extinguishes cleanly by p = 0.75)
    float fireLightEnv = (coreHeat * 3.10 + flashBoost * 2.50) * smoothstep(0.75, 0.54, p);
    vec3 internalFireColor = mix(vec3(2.95, 0.44, 0.04), vec3(3.55, 1.32, 0.24), smoothstep(0.54, 0.08, p));

    vec3 accumRgb = vec3(0.0);
    float transmittance = 1.0;

    for (int i = 0; i < 40; ++i) {
        if (i >= steps || transmittance < transCutoff) break;

        vec3 pos = ro + rd * t;
        t += stepSize;

        vec3 boxDist = 1.0 - abs(pos);
        float minBox = min(min(boxDist.x, boxDist.y), boxDist.z);
        if (minBox <= 0.0) continue;

        vec3 coreCenter;
        float sdf = blastEnvelopeSDF(pos, p, expand, air, seedOff, seedRot, coreCenter);

        // Quick conservative skip outside max displacement envelope
        if (sdf > 0.40) continue;

        // Turbulent domain-warped FBM + crisp cauliflower billow lobes
        vec3 q = advectCoords(pos, coreCenter, p, expand, air, seedShift);
        vec2 fb = fbmBillow(q, fbmOcts);
        float smoothN = fb.x;
        float billowN = fb.y;

        // Bold cauliflower dome protrusions + razor-sharp recessed fissures
        float dispAmp = mix(0.18, 0.36, expand);
        float displace = (smoothN - 0.48) * dispAmp + (billowN - 0.58) * (0.18 + 0.10 * expand);
        float d = sdf - displace;

        // Organic wispy erosion during pure soot dissipation (p: 0.58 -> 1.0)
        d += dissipate * (0.22 + 0.38 * (1.0 - billowN));

        // Soft box edge fade to prevent clipping against [-1, 1]^3 walls
        float edgeFade = smoothstep(0.0, 0.14, minBox);
        float rawDensity = smoothstep(0.05, -0.20, d) * edgeFade * onset * fadeOut;

        if (rawDensity <= 0.003) continue;

        // Dense chunky cauliflower lobe modulation
        float density = rawDensity * (0.54 + 0.46 * billowN);

        // --- Physically Authentic Thermal & Soot-Crust Field ---
        float depthIn = clamp(-d / 0.28, 0.0, 1.0);
        vec3 toCore = pos - coreCenter;
        float coreDist2 = dot(toCore, toCore);
        float coreProx = exp(-coreDist2 / max(0.055 + 0.22 * expand * expand, 0.01));

        // Sharp clefts between cauliflower domes expose blazing molten orange-gold fire
        float crevice = smoothstep(0.76, 0.34, billowN);
        // Cooling outer raised domes form pitch-dark charcoal soot caps for dramatic movie contrast
        float sootCap = smoothstep(0.56, 0.84, billowN) * (1.0 - depthIn * 0.72) * sootCrustAge;
        // Turbulent eruptive flame pockets breaking through the soot crust during 0.06 -> 0.50
        float flameBurst = smoothstep(0.46, 0.78, smoothN) * surfaceFireEnv;
        // Ground Mach-stem outer skirt cools slightly earlier into dusty smoke than the fiery crown
        float skirtCool = mix(0.62 + 0.38 * smoothstep(-0.96, -0.56, pos.y), 1.0, air);

        float innerFire = coreHeat * (0.34 + 1.15 * depthIn + 0.95 * coreProx);
        float fissureFire = crevice * veinWindow * (0.30 + 0.64 * coreProx + 0.44 * depthIn) * (0.55 + 0.65 * coreHeat);
        float surfaceFire = flameBurst * (0.52 + 0.66 * coreProx + 0.45 * crevice);
        float flashCore = flashBoost * (0.72 + 0.68 * coreProx);

        float rawTemp = (innerFire + fissureFire + surfaceFire) * skirtCool + flashCore;
        float temp = max(rawTemp - sootCap * (0.58 + 0.36 * sootCoolExtra), 0.0) * fireCutoff;

        // --- Volumetric Absorption & Scattering ---
        float stepTrans = exp(-density * stepSize * extinctionCoeff);
        float stepAlpha = 1.0 - stepTrans;

        // Compute directional sunlight + Beer-Lambert self-shadowing + internal fire bounce
        vec3 scatterLight = vec3(0.0);
        if (temp < 1.18) {
            float sh1 = sampleShadowDensity(pos + sunDirObj * 0.11, p, expand, air, seedOff, seedRot, seedShift, highShadow);
            float sunShadow;
            if (highShadow) {
                float sh2 = sampleShadowDensity(pos + sunDirObj * 0.25, p, expand, air, seedOff, seedRot, seedShift, true);
                sunShadow = exp(-(sh1 * 1.45 + sh2 * 2.25));
            } else {
                sunShadow = exp(-sh1 * 3.10);
            }

            // Crisp sunlit cauliflower tops & deep charcoal recessed folds
            float billowAO = 0.46 + 0.54 * billowN;
            float powder = 0.32 + 0.68 * (1.0 - exp(-density * 3.0));
            float hemi = clamp(pos.y * 0.5 + 0.5, 0.0, 1.0);

            vec3 directSun = sunColor * sunShadow * powder * sunPhase * billowAO * 1.12;
            vec3 ambient = mix(groundBounce, skyAmbient, hemi) * (0.48 + 0.52 * sunShadow) * (0.65 + 0.35 * billowN);

            // Warm orange-red core bounce light illuminating surrounding dark smoke undersides from within
            vec3 internalFire = vec3(0.0);
            if (fireLightEnv > 0.001) {
                float coreFalloff = 1.0 / (0.09 + coreDist2 * 5.2);
                float undersideBoost = 0.72 + 0.58 * clamp(-toCore.y * 1.55 + 0.38, 0.0, 1.0);
                internalFire = internalFireColor * fireLightEnv * coreFalloff * (0.38 + 0.92 * crevice) * undersideBoost;
            }

            scatterLight = smokeAlbedo * (directSun + ambient) + smokeAlbedo * internalFire * 1.85;
        }

        // Step-consistent blackbody emission so blazing core & fissures shine crisply across all quality tiers
        vec3 emission = blackbodyEmission(temp) * (stepAlpha * 1.38 + density * stepSize * 1.15);

        // Premultiplied front-to-back compositing
        accumRgb += transmittance * (scatterLight * stepAlpha + emission);
        transmittance *= stepTrans;
    }

    float alpha = clamp(1.0 - transmittance, 0.0, 1.0);
    if (alpha < 0.001 && dot(accumRgb, vec3(1.0)) < 0.001) {
        discard;
    }

    // Premultiplied RGBA output (expects gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA))
    fragColor = vec4(accumRgb, alpha);
}
`;

// ============================================================================
// 2. SUPERSONIC MACH CONDENSATION DOME / SHOCKWAVE SHELL
//    Blend mode: Additive -> gl.blendFunc(gl.SRC_ALPHA, gl.ONE)
// ============================================================================

export const SHOCKWAVE_VERT = `#version 300 es
precision highp float;

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProj;

out vec3 vWorldPos;
out vec3 vWorldNormal;
out vec3 vLocalPos;

void main() {
    vec4 worldPos = uModel * vec4(aPosition, 1.0);
    vWorldPos = worldPos.xyz;
    vWorldNormal = normalize(mat3(uModel) * aNormal);
    vLocalPos = aPosition;
    gl_Position = uProj * uView * worldPos;
}
`;

export const SHOCKWAVE_FRAG = `#version 300 es
precision highp float;

in vec3 vWorldPos;
in vec3 vWorldNormal;
in vec3 vLocalPos;

uniform vec3 uCamPos;
uniform float uProgress;
uniform float uIntensity;

out vec4 fragColor;

float hash13(vec3 p3) {
    p3 = fract(p3 * 0.1031);
    p3 += dot(p3, p3.zyx + 31.32);
    return fract((p3.x + p3.y) * p3.z);
}

float noise3D(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    vec3 u = f * f * (3.0 - 2.0 * f);

    float n000 = hash13(i + vec3(0.0, 0.0, 0.0));
    float n100 = hash13(i + vec3(1.0, 0.0, 0.0));
    float n010 = hash13(i + vec3(0.0, 1.0, 0.0));
    float n110 = hash13(i + vec3(1.0, 1.0, 0.0));
    float n001 = hash13(i + vec3(0.0, 0.0, 1.0));
    float n101 = hash13(i + vec3(1.0, 0.0, 1.0));
    float n011 = hash13(i + vec3(0.0, 1.0, 1.0));
    float n111 = hash13(i + vec3(1.0, 1.0, 1.0));

    return mix(
        mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
        mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y),
        u.z
    );
}

void main() {
    float p = clamp(uProgress, 0.0, 1.0);
    if (p <= 0.001 || p >= 0.999 || uIntensity <= 0.001) {
        discard;
    }

    vec3 V = normalize(uCamPos - vWorldPos);
    vec3 N = normalize(vWorldNormal);
    float ndotv = abs(dot(N, V));

    // Razor-thin refractive Fresnel condensation rim + subtle Wilson vapor shell
    float fresnel = pow(max(1.0 - ndotv, 0.0), 3.8);
    float machRim = pow(max(1.0 - ndotv, 0.0), 9.0);

    // Fine atmospheric vapor wisps along the shock front
    vec3 unitLocal = normalize(vLocalPos);
    vec3 np = unitLocal * 5.2 + vec3(0.0, -p * 2.6, p * 1.6);
    float vapor = noise3D(np) * 0.62 + noise3D(np * 2.4 + vec3(7.1, -4.3, 2.9)) * 0.38;

    // Subtle radial Mach-stem compression ripple where the shock dome reflects off the ground
    float groundBand = exp(-pow(max(vWorldPos.y, 0.0) * 1.15, 2.0)) * smoothstep(-0.08, 0.03, vWorldPos.y);
    float groundRipple = (0.5 + 0.5 * sin(vLocalPos.y * 36.0 - p * 34.0 + vapor * 4.5)) * groundBand * 0.42;

    // Clean clip below ground plane
    float groundMask = smoothstep(-0.12, 0.04, vWorldPos.y);

    // Crisp instantaneous supersonic onset & rapid physical attenuation (never opaque or cartoony)
    float envelope = smoothstep(0.0, 0.035, p) * pow(max(1.0 - p, 0.0), 2.55);

    float density = (fresnel * (0.26 + 0.48 * vapor) + machRim * 0.88 + groundRipple * (0.35 + 0.65 * fresnel))
                  * envelope * groundMask;

    // Brief warm reflection from initial flash cooling instantly to crisp supersonic condensation white-blue
    vec3 warmTint = vec3(1.25, 0.96, 0.78);
    vec3 vaporTint = vec3(0.76, 0.88, 1.00);
    vec3 color = mix(warmTint, vaporTint, smoothstep(0.0, 0.24, p));
    color += vec3(0.48, 0.56, 0.66) * machRim;

    float alpha = clamp(density * uIntensity * 0.78, 0.0, 0.62);
    if (alpha < 0.002) discard;

    // Additive blending expects gl.blendFunc(gl.SRC_ALPHA, gl.ONE)
    fragColor = vec4(color * (0.82 + 0.42 * uIntensity), alpha);
}
`;

// ============================================================================
// 3. DETONATION FLASH BILLBOARD & ANAMORPHIC LENS BLOOM
//    Blend mode: Additive -> gl.blendFunc(gl.SRC_ALPHA, gl.ONE) or (gl.ONE, gl.ONE)
// ============================================================================

export const FLASH_VERT = `#version 300 es
precision highp float;

layout(location = 0) in vec2 aPosition; // [-1, 1]^2 billboard quad

uniform mat4 uView;
uniform mat4 uProj;
uniform vec3 uCenter;
uniform float uSize;

out vec2 vUv;

void main() {
    // Extract camera right & up basis vectors from view matrix rows
    vec3 camRight = vec3(uView[0][0], uView[1][0], uView[2][0]);
    vec3 camUp    = vec3(uView[0][1], uView[1][1], uView[2][1]);

    vec3 worldPos = uCenter + (camRight * aPosition.x + camUp * aPosition.y) * uSize;
    vUv = aPosition;
    gl_Position = uProj * uView * vec4(worldPos, 1.0);
}
`;

export const FLASH_FRAG = `#version 300 es
precision highp float;

in vec2 vUv;

uniform float uIntensity;
uniform vec3 uColor;

out vec4 fragColor;

void main() {
    if (uIntensity <= 0.001) {
        discard;
    }

    float r = length(vUv);
    if (r >= 1.0) {
        discard;
    }

    // Smooth boundary mask to guarantee zero visible quad edge
    float edgeMask = smoothstep(1.0, 0.72, r);

    // Blinding exponential glare core + wide atmospheric scatter halo
    float core = exp(-r * r * 36.0) * 4.2;
    float innerHalo = exp(-r * 6.5) * 1.25;
    float outerHalo = exp(-r * 2.9) * 0.36;

    // Subtle cinema anamorphic horizontal lens flare streak
    float anamorphic = exp(-abs(vUv.y) * 28.0) * exp(-abs(vUv.x) * 2.4) * 0.78;
    float anamorphicFine = exp(-abs(vUv.y) * 65.0) * exp(-abs(vUv.x) * 1.9) * 0.45;

    // Subtle 6-blade camera aperture starburst
    float angle = atan(vUv.y, vUv.x + 1e-6);
    float rays = pow(abs(cos(angle * 3.0)), 16.0) * exp(-r * 4.6) * 0.42;
    float rays2 = pow(abs(cos(angle * 3.0 + 0.5236)), 20.0) * exp(-r * 5.8) * 0.22;

    // Blend hot white plasma core into warm blast color and cool-amber anamorphic tint
    vec3 whiteCore = vec3(1.0, 0.98, 0.94);
    vec3 streakColor = mix(uColor, vec3(1.0, 0.84, 0.62), 0.55);

    vec3 glow = whiteCore * core
              + mix(whiteCore, uColor, 0.45) * innerHalo
              + uColor * (outerHalo + rays + rays2)
              + streakColor * (anamorphic + anamorphicFine);

    vec3 finalRgb = glow * edgeMask * uIntensity;
    if (dot(finalRgb, vec3(1.0)) < 0.001) {
        discard;
    }

    // Alpha = 1.0 with edge-attenuated HDR RGB works identically under (SRC_ALPHA, ONE) and (ONE, ONE)
    fragColor = vec4(finalRgb, 1.0);
}
`;

// ============================================================================
// 4. WEATHERED CONCRETE/ASPHALT GROUND PLANE WITH BLAST SCORCH & EMBERS
//    Blend mode: Opaque (blending disabled, depth write enabled)
// ============================================================================

export const GROUND_VERT = `#version 300 es
precision highp float;

layout(location = 0) in vec3 aPosition;

uniform mat4 uView;
uniform mat4 uProj;

out vec3 vWorldPos;

void main() {
    vWorldPos = aPosition;
    gl_Position = uProj * uView * vec4(aPosition, 1.0);
}
`;

export const GROUND_FRAG = `#version 300 es
precision highp float;

in vec3 vWorldPos;

uniform vec3 uCamPos;
uniform vec3 uLightPos;
uniform vec3 uLightColor;
uniform float uLightIntensity;
uniform vec3 uScorchPos;
uniform float uScorchRadius;
uniform float uScorchAlpha;
uniform float uEmberGlow;

out vec4 fragColor;

const float PI = 3.14159265;
const vec3 SKY_FOG_COLOR = vec3(0.035, 0.042, 0.058);
const vec3 MOON_DIR = vec3(0.4454354, 0.8413779, 0.2969569); // normalize(vec3(0.45, 0.85, 0.30))

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float noise2D(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);

    float a = hash12(i + vec2(0.0, 0.0));
    float b = hash12(i + vec2(1.0, 0.0));
    float c = hash12(i + vec2(0.0, 1.0));
    float d = hash12(i + vec2(1.0, 1.0));

    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbm2D(vec2 p) {
    float sum = 0.0;
    float amp = 0.5;
    mat2 rot = mat2(0.8, 0.6, -0.6, 0.8);
    for (int i = 0; i < 4; ++i) {
        sum += noise2D(p) * amp;
        p = rot * p * 2.03 + vec2(11.7, 5.3);
        amp *= 0.5;
    }
    return sum;
}

// Micro-height for weathered concrete bump mapping
float concreteHeight(vec2 xz) {
    float macro = noise2D(xz * 0.32);
    float mid = noise2D(xz * 2.15) * 0.55;
    float grit = noise2D(xz * 11.5) * 0.25;
    return macro * 0.5 + mid * 0.35 + grit * 0.15;
}

// Anti-aliased tactical scale grid using screen-space derivatives
float gridLine(vec2 coord, float spacing, float thickness) {
    vec2 scaled = coord / spacing;
    vec2 grid = abs(fract(scaled - 0.5) - 0.5) / max(fwidth(scaled), vec2(1e-4));
    float line = min(grid.x, grid.y);
    return 1.0 - smoothstep(thickness * 0.5, thickness * 0.5 + 1.0, line);
}

// GGX / Trowbridge-Reitz normal distribution function
float distributionGGX(float NdotH, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-5);
}

// Schlick-GGX geometry term
float geometrySchlickGGX(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 1e-5);
}

void main() {
    vec2 xz = vWorldPos.xz;
    vec3 toCam = uCamPos - vWorldPos;
    float camDist = length(toCam);
    vec3 V = toCam / max(camDist, 1e-4);

    // --- 1. Procedural Weathered Concrete / Asphalt Surface ---
    float macroWeather = fbm2D(xz * 0.18);
    float aggregate = fbm2D(xz * 1.9 + vec2(17.2, -9.4));
    float fineGrit = noise2D(xz * 14.0);

    // Subtle expansion-joint concrete slabs
    float slabSeam = gridLine(xz, 8.0, 1.2) * smoothstep(55.0, 8.0, camDist);

    vec3 baseConcrete = mix(vec3(0.072, 0.075, 0.080), vec3(0.118, 0.116, 0.112), macroWeather);
    baseConcrete *= 0.82 + 0.34 * aggregate;
    baseConcrete *= 0.92 + 0.14 * fineGrit;
    baseConcrete *= 1.0 - slabSeam * 0.32;

    // Subtle distance-faded tactical scale grid (major 4m, minor 1m)
    float gridFade = smoothstep(52.0, 5.0, camDist);
    float majorGrid = gridLine(xz, 4.0, 1.0) * 0.14 * gridFade;
    float minorGrid = gridLine(xz, 1.0, 0.85) * 0.055 * smoothstep(26.0, 3.0, camDist);
    baseConcrete += vec3(0.16, 0.21, 0.27) * (majorGrid + minorGrid);

    // Procedural bump normal from concrete micro-height
    float eps = 0.045;
    float hC = concreteHeight(xz);
    float hX = concreteHeight(xz + vec2(eps, 0.0));
    float hZ = concreteHeight(xz + vec2(0.0, eps));
    float bumpStrength = 0.22 * smoothstep(45.0, 4.0, camDist);
    vec3 N = normalize(vec3((hC - hX) / eps * bumpStrength, 1.0, (hC - hZ) / eps * bumpStrength));

    // Spatially varying roughness (smoother worn patches catch crisp grazing firelight reflections)
    float roughness = clamp(0.46 + 0.34 * aggregate - 0.14 * macroWeather, 0.28, 0.88);

    // --- 2. Radial Charred Blast Crater, Soot Rays & Cooling Slag Hairlines ---
    vec2 scorchVec = xz - uScorchPos.xz;
    float scorchDist = length(scorchVec);
    float scorchRad = max(uScorchRadius, 0.001);
    vec2 radialDir = scorchVec / max(scorchDist, 1e-4);

    // Seamless 360-degree radial charred blast streaks + turbulent soot boundary
    float streakBroad = fbm2D(radialDir * 3.8 + vec2(scorchDist * 0.14, -scorchDist * 0.11));
    float streakFine = noise2D(radialDir * 11.5 + vec2(scorchDist * 0.22, scorchDist * 0.18));
    float boundaryNoise = fbm2D(scorchVec * 1.15 + vec2(5.2, -3.7));
    float normDist = scorchDist / scorchRad;
    float rayMask = smoothstep(0.32, 0.78, streakBroad * 0.68 + streakFine * 0.32);
    float warpedDist = normDist + (boundaryNoise - 0.5) * 0.34 - (rayMask - 0.45) * 0.36;

    float scorchAlpha = clamp(uScorchAlpha, 0.0, 1.0);
    float scorchMask = smoothstep(1.18, 0.16, warpedDist) * scorchAlpha;
    float blastStreaks = smoothstep(1.52, 0.35, normDist) * smoothstep(0.18, 0.48, normDist) * rayMask * scorchAlpha;
    float sootRing = smoothstep(1.24, 0.78, warpedDist) * smoothstep(0.38, 0.74, warpedDist) * scorchAlpha;
    float innerCrater = smoothstep(0.56, 0.05, warpedDist) * scorchAlpha;
    float ashRing = smoothstep(1.42, 0.94, warpedDist) * smoothstep(0.62, 0.98, warpedDist) * scorchAlpha;

    // Deep matte carbonized soot crater + charred radial blast streaks + pulverized ash rim
    vec3 albedo = mix(baseConcrete, vec3(0.012, 0.011, 0.011), clamp(scorchMask * 0.94 + blastStreaks * 0.58, 0.0, 0.96));
    albedo = mix(albedo, vec3(0.008, 0.008, 0.008), sootRing * 0.42);
    albedo = mix(albedo, vec3(0.11, 0.105, 0.10), ashRing * 0.22);
    roughness = mix(roughness, 0.94, clamp(scorchMask * 0.82 + blastStreaks * 0.45, 0.0, 0.92));

    // Brief, realistic cooling slag cracks inside crater (no bright lingering neon ground fire)
    vec3 emberEmission = vec3(0.0);
    float slagHeat = pow(clamp(uEmberGlow, 0.0, 1.0), 2.6);
    if (slagHeat > 0.004 && normDist < 0.85) {
        float crackField = 1.0 - abs(fbm2D(scorchVec * 3.1 + vec2(2.1, 8.4)) * 2.0 - 1.0);
        float fineCracks = pow(clamp(crackField, 0.0, 1.0), 9.5);
        float craterCore = smoothstep(0.72, 0.06, warpedDist);
        vec3 coolingSlagCol = mix(vec3(0.55, 0.032, 0.004), vec3(1.95, 0.34, 0.025), slagHeat);
        emberEmission = coolingSlagCol * fineCracks * craterCore * slagHeat * scorchAlpha;
    }

    // --- 3. Physically Inspired Lighting (GGX Specular + Diffuse) ---
    // Twilight ambient + subtle moonlight fill
    float NdotMoon = max(dot(N, MOON_DIR), 0.0);
    vec3 Hmoon = normalize(MOON_DIR + V);
    float moonSpec = distributionGGX(max(dot(N, Hmoon), 0.0), roughness) * 0.035;
    vec3 color = albedo * (vec3(0.16, 0.19, 0.26) + vec3(0.22, 0.25, 0.33) * NdotMoon)
               + vec3(0.14, 0.17, 0.24) * moonSpec;

    // Dynamic explosion fireball point light
    if (uLightIntensity > 0.001) {
        vec3 toLight = uLightPos - vWorldPos;
        float lightDist = length(toLight);
        vec3 L = toLight / max(lightDist, 1e-4);

        // Smooth physical falloff (avoids harsh singularity right under blast)
        float atten = uLightIntensity / (1.0 + 0.055 * lightDist + 0.018 * lightDist * lightDist);
        float NdotL = max(dot(N, L), 0.0);
        float NdotV = max(dot(N, V), 0.001);

        vec3 H = normalize(L + V);
        float NdotH = max(dot(N, H), 0.0);
        float VdotH = max(dot(V, H), 0.0);

        // Cook-Torrance GGX specular with dielectric Fresnel (F0 = 0.04)
        float D = distributionGGX(NdotH, roughness);
        float G = geometrySchlickGGX(NdotV, roughness) * geometrySchlickGGX(NdotL, roughness);
        float F = 0.04 + 0.96 * pow(max(1.0 - VdotH, 0.0), 5.0);

        float spec = (D * G * F) / max(4.0 * NdotV * NdotL, 0.001);
        vec3 diffuse = (1.0 - F) * albedo / PI;

        // Slight soft wrap on diffuse for large volumetric fireball area-light feel + crisp asphalt fire reflection
        float areaWrap = max((dot(N, L) + 0.18) / 1.18, 0.0);
        color += (diffuse * areaWrap * 2.55 + vec3(spec) * NdotL * 1.35) * uLightColor * atten;
    }

    // Add hot crater ember glow + subtle darkening in deep crater pit
    color *= 1.0 - innerCrater * 0.25;
    color += emberEmission;

    // --- 4. Atmospheric Distance Fog into Twilight Sky ---
    float fogFactor = 1.0 - exp(-pow(camDist * 0.0175, 1.85));
    // Warm atmospheric glow in distance fog near the blast
    vec3 fogColor = SKY_FOG_COLOR;
    if (uLightIntensity > 0.001) {
        float lightProx = 1.0 / (1.0 + 0.025 * dot(vWorldPos - uLightPos, vWorldPos - uLightPos));
        fogColor += uLightColor * uLightIntensity * lightProx * 0.012;
    }

    color = mix(color, fogColor, clamp(fogFactor, 0.0, 1.0));
    fragColor = vec4(color, 1.0);
}
`;

// ============================================================================
// 5. FULLSCREEN POST-PROCESSING (SHOCKWAVE REFRACTION, BLOOM, ACES, GAMMA)
//    Procedural fullscreen triangle via gl_VertexID (no VBO needed)
// ============================================================================

export const POST_VERT = `#version 300 es
precision highp float;

out vec2 vUv;

void main() {
    // Fullscreen triangle covering [-1, 1]^2 with UVs in [0, 1]^2
    float x = (gl_VertexID == 1) ? 3.0 : -1.0;
    float y = (gl_VertexID == 2) ? 3.0 : -1.0;
    vUv = vec2(x, y) * 0.5 + 0.5;
    gl_Position = vec4(x, y, 0.0, 1.0);
}
`;

export const POST_FRAG = `#version 300 es
precision highp float;
precision mediump sampler2D;

in vec2 vUv;

uniform sampler2D uSceneTex;
uniform vec2 uTexelSize;
uniform vec2 uShockCenter;
uniform float uShockRadius;
uniform float uShockStrength;
uniform float uFlash;
uniform float uQuality;

out vec4 fragColor;

// Soft-knee HDR bright-pass extraction for crisp cinematic halation without washing out dark soot
vec3 brightPass(vec3 c) {
    float luma = max(c.r, max(c.g, c.b));
    float threshold = 0.95;
    float knee = 0.48;
    float soft = clamp(luma - threshold + knee, 0.0, 2.0 * knee);
    soft = (soft * soft) / max(4.0 * knee, 1e-4);
    float contrib = max(soft, luma - threshold) / max(luma, 1e-4);
    return c * contrib;
}

// ACES Filmic Tone Mapping (Narkowicz fit)
vec3 acesFilmic(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
    // Aspect ratio derived cleanly from texel size (texel = vec2(1/W, 1/H) -> y/x = W/H)
    float aspect = uTexelSize.y / max(uTexelSize.x, 1e-6);

    // --- 1. Radial Refractive Shockwave Distortion + Chromatic Aberration ---
    vec2 sampleUv = vUv;
    vec3 sceneColor;

    if (uShockStrength > 0.0005 && uShockRadius > 0.001) {
        vec2 delta = vUv - uShockCenter;
        vec2 aspectDelta = vec2(delta.x * aspect, delta.y);
        float dist = length(aspectDelta);

        float ringWidth = mix(0.032, 0.072, clamp(uShockRadius, 0.0, 1.0));
        float band = dist - uShockRadius;
        float gaussian = exp(-(band * band) / max(2.0 * ringWidth * ringWidth, 1e-5));

        // Derivative-like bipolar pressure wave: compresses ahead, rarefies behind
        float waveDisp = -(band / max(ringWidth, 1e-4)) * gaussian * uShockStrength;
        vec2 dir = aspectDelta / max(dist, 1e-4);
        vec2 uvOffset = vec2(dir.x / aspect, dir.y) * waveDisp;

        // Subtle prism dispersion along the high-pressure shock front
        float caScale = 0.22;
        vec2 uvR = clamp(vUv + uvOffset * (1.0 + caScale), vec2(0.001), vec2(0.999));
        vec2 uvG = clamp(vUv + uvOffset, vec2(0.001), vec2(0.999));
        vec2 uvB = clamp(vUv + uvOffset * (1.0 - caScale), vec2(0.001), vec2(0.999));

        sceneColor = vec3(
            texture(uSceneTex, uvR).r,
            texture(uSceneTex, uvG).g,
            texture(uSceneTex, uvB).b
        );
        sampleUv = uvG;
    } else {
        sceneColor = texture(uSceneTex, vUv).rgb;
    }

    // --- 2. Quality-Adaptive Bright-Pass Soft Bloom Halo ---
    // Tablet/Balanced: fast 5-tap bloom (60% less memory bandwidth on mobile GPUs); High: 13-tap dual-ring
    vec3 bloom;
    if (uQuality < 0.75) {
        bloom = brightPass(sceneColor) * 0.28;
        vec2 off = uTexelSize * 4.5;
        bloom += brightPass(texture(uSceneTex, clamp(sampleUv + vec2( off.x,  off.y), vec2(0.001), vec2(0.999))).rgb) * 0.18;
        bloom += brightPass(texture(uSceneTex, clamp(sampleUv + vec2(-off.x,  off.y), vec2(0.001), vec2(0.999))).rgb) * 0.18;
        bloom += brightPass(texture(uSceneTex, clamp(sampleUv + vec2( off.x, -off.y), vec2(0.001), vec2(0.999))).rgb) * 0.18;
        bloom += brightPass(texture(uSceneTex, clamp(sampleUv + vec2(-off.x, -off.y), vec2(0.001), vec2(0.999))).rgb) * 0.18;
    } else {
        bloom = brightPass(sceneColor) * 0.16;

        vec2 innerOff = uTexelSize * 3.2;
        bloom += brightPass(texture(uSceneTex, clamp(sampleUv + vec2( innerOff.x,  innerOff.y), vec2(0.001), vec2(0.999))).rgb) * 0.11;
        bloom += brightPass(texture(uSceneTex, clamp(sampleUv + vec2(-innerOff.x,  innerOff.y), vec2(0.001), vec2(0.999))).rgb) * 0.11;
        bloom += brightPass(texture(uSceneTex, clamp(sampleUv + vec2( innerOff.x, -innerOff.y), vec2(0.001), vec2(0.999))).rgb) * 0.11;
        bloom += brightPass(texture(uSceneTex, clamp(sampleUv + vec2(-innerOff.x, -innerOff.y), vec2(0.001), vec2(0.999))).rgb) * 0.11;

        vec2 outerOff = uTexelSize * 9.5;
        vec2 outerDiag = outerOff * 0.70710678;
        bloom += brightPass(texture(uSceneTex, clamp(sampleUv + vec2( outerOff.x,  0.0), vec2(0.001), vec2(0.999))).rgb) * 0.05;
        bloom += brightPass(texture(uSceneTex, clamp(sampleUv + vec2(-outerOff.x,  0.0), vec2(0.001), vec2(0.999))).rgb) * 0.05;
        bloom += brightPass(texture(uSceneTex, clamp(sampleUv + vec2( 0.0,  outerOff.y), vec2(0.001), vec2(0.999))).rgb) * 0.05;
        bloom += brightPass(texture(uSceneTex, clamp(sampleUv + vec2( 0.0, -outerOff.y), vec2(0.001), vec2(0.999))).rgb) * 0.05;
        bloom += brightPass(texture(uSceneTex, clamp(sampleUv + vec2( outerDiag.x,  outerDiag.y), vec2(0.001), vec2(0.999))).rgb) * 0.05;
        bloom += brightPass(texture(uSceneTex, clamp(sampleUv + vec2(-outerDiag.x,  outerDiag.y), vec2(0.001), vec2(0.999))).rgb) * 0.05;
        bloom += brightPass(texture(uSceneTex, clamp(sampleUv + vec2( outerDiag.x, -outerDiag.y), vec2(0.001), vec2(0.999))).rgb) * 0.05;
        bloom += brightPass(texture(uSceneTex, clamp(sampleUv + vec2(-outerDiag.x, -outerDiag.y), vec2(0.001), vec2(0.999))).rgb) * 0.05;
    }

    vec3 hdrColor = sceneColor + bloom * 0.55;

    // --- 3. Initial Detonation Exposure Surge ---
    float flash = clamp(uFlash, 0.0, 2.0);
    hdrColor *= 1.0 + flash * 1.15;
    hdrColor += vec3(1.0, 0.94, 0.84) * (flash * 0.22);

    // --- 4. ACES Filmic Tone Mapping ---
    vec3 color = acesFilmic(max(hdrColor, vec3(0.0)));

    // --- 5. Subtle Cinematic Vignette ---
    vec2 vigPos = (vUv - 0.5) * vec2(1.12, 1.0);
    float vignette = 1.0 - smoothstep(0.42, 1.28, length(vigPos)) * 0.28;
    color *= vignette;

    // --- 6. sRGB Gamma Encoding ---
    color = pow(max(color, vec3(0.0)), vec3(1.0 / 2.2));

    fragColor = vec4(color, 1.0);
}
`;
