// Physics, ballistic particles, faceted 3D debris, ground-dust shockwave,
// lightweight 3D math, and procedural camera shake for a realistic WebGL2 explosion.
// Zero external dependencies.

// ============================================================================
// 1. Lightweight 3D Math Utilities (Column-Major Float32Array for WebGL)
// ============================================================================

export const Vec3 = {
  create(x = 0, y = 0, z = 0) {
    const v = new Float32Array(3);
    v[0] = x;
    v[1] = y;
    v[2] = z;
    return v;
  },

  add(out, a, b) {
    out[0] = a[0] + b[0];
    out[1] = a[1] + b[1];
    out[2] = a[2] + b[2];
    return out;
  },

  sub(out, a, b) {
    out[0] = a[0] - b[0];
    out[1] = a[1] - b[1];
    out[2] = a[2] - b[2];
    return out;
  },

  scale(out, a, s) {
    out[0] = a[0] * s;
    out[1] = a[1] * s;
    out[2] = a[2] * s;
    return out;
  },

  dot(a, b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  },

  length(a) {
    return Math.hypot(a[0], a[1], a[2]);
  },

  normalize(out, a) {
    const len = Math.hypot(a[0], a[1], a[2]);
    if (len > 1e-8) {
      const inv = 1.0 / len;
      out[0] = a[0] * inv;
      out[1] = a[1] * inv;
      out[2] = a[2] * inv;
    } else {
      out[0] = 0;
      out[1] = 0;
      out[2] = 0;
    }
    return out;
  },

  cross(out, a, b) {
    const ax = a[0], ay = a[1], az = a[2];
    const bx = b[0], by = b[1], bz = b[2];
    out[0] = ay * bz - az * by;
    out[1] = az * bx - ax * bz;
    out[2] = ax * by - ay * bx;
    return out;
  }
};

// Reusable scratch buffers for matrix math to avoid per-frame allocations
const _mulScratch = new Float32Array(16);
const _augRows = [
  new Float64Array(8),
  new Float64Array(8),
  new Float64Array(8),
  new Float64Array(8)
];

export const Mat4 = {
  create() {
    const m = new Float32Array(16);
    m[0] = 1;
    m[5] = 1;
    m[10] = 1;
    m[15] = 1;
    return m;
  },

  identity(out) {
    const target = out || new Float32Array(16);
    target.fill(0);
    target[0] = 1;
    target[5] = 1;
    target[10] = 1;
    target[15] = 1;
    return target;
  },

  // Supports both perspective(fovyRad, aspect, near, far) and perspective(out, fovyRad, aspect, near, far)
  perspective(arg0, arg1, arg2, arg3, arg4) {
    let out, fovyRad, aspect, near, far;
    if (typeof arg0 === 'number') {
      out = new Float32Array(16);
      fovyRad = arg0;
      aspect = arg1;
      near = arg2;
      far = arg3;
    } else {
      out = arg0;
      fovyRad = arg1;
      aspect = arg2;
      near = arg3;
      far = arg4;
    }

    const focal = 1.0 / Math.tan(fovyRad * 0.5);
    const invDepth = 1.0 / (near - far);

    out.fill(0);
    out[0] = focal / aspect;
    out[5] = focal;
    out[10] = (far + near) * invDepth;
    out[11] = -1.0;
    out[14] = 2.0 * far * near * invDepth;
    return out;
  },

  // Supports both lookAt(eye, center, up) and lookAt(out, eye, center, up)
  lookAt(arg0, arg1, arg2, arg3) {
    let out, eye, center, up;
    if (arg3 === undefined) {
      out = new Float32Array(16);
      eye = arg0;
      center = arg1;
      up = arg2;
    } else {
      out = arg0;
      eye = arg1;
      center = arg2;
      up = arg3;
    }

    let zx = eye[0] - center[0];
    let zy = eye[1] - center[1];
    let zz = eye[2] - center[2];
    const zLen = Math.hypot(zx, zy, zz);
    if (zLen < 1e-8) {
      return Mat4.identity(out);
    }
    zx /= zLen;
    zy /= zLen;
    zz /= zLen;

    let ux = up[0], uy = up[1], uz = up[2];
    let xx = uy * zz - uz * zy;
    let xy = uz * zx - ux * zz;
    let xz = ux * zy - uy * zx;
    let xLen = Math.hypot(xx, xy, xz);
    if (xLen < 1e-8) {
      // Fallback up vector when viewing parallel to up
      ux = Math.abs(zy) < 0.9 ? 0 : 1;
      uy = Math.abs(zy) < 0.9 ? 1 : 0;
      uz = 0;
      xx = uy * zz - uz * zy;
      xy = uz * zx - ux * zz;
      xz = ux * zy - uy * zx;
      xLen = Math.hypot(xx, xy, xz) || 1;
    }
    xx /= xLen;
    xy /= xLen;
    xz /= xLen;

    const yx = zy * xz - zz * xy;
    const yy = zz * xx - zx * xz;
    const yz = zx * xy - zy * xx;

    out[0] = xx;
    out[1] = yx;
    out[2] = zx;
    out[3] = 0;

    out[4] = xy;
    out[5] = yy;
    out[6] = zy;
    out[7] = 0;

    out[8] = xz;
    out[9] = yz;
    out[10] = zz;
    out[11] = 0;

    out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
    out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
    out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
    out[15] = 1;
    return out;
  },

  multiply(out, a, b) {
    for (let col = 0; col < 4; col++) {
      const colOff = col * 4;
      const b0 = b[colOff];
      const b1 = b[colOff + 1];
      const b2 = b[colOff + 2];
      const b3 = b[colOff + 3];
      for (let row = 0; row < 4; row++) {
        _mulScratch[colOff + row] =
          a[row] * b0 +
          a[4 + row] * b1 +
          a[8 + row] * b2 +
          a[12 + row] * b3;
      }
    }
    out.set(_mulScratch);
    return out;
  },

  // General 4x4 matrix inverse via Gauss-Jordan elimination with partial pivoting.
  // Handles arbitrary invertible matrices (projection, view, affine TRS with non-uniform scale).
  invert(out, src) {
    const input = src === undefined ? out : src;
    const target = src === undefined ? new Float32Array(16) : out;

    for (let r = 0; r < 4; r++) {
      const row = _augRows[r];
      row[0] = input[r];
      row[1] = input[4 + r];
      row[2] = input[8 + r];
      row[3] = input[12 + r];
      row[4] = r === 0 ? 1 : 0;
      row[5] = r === 1 ? 1 : 0;
      row[6] = r === 2 ? 1 : 0;
      row[7] = r === 3 ? 1 : 0;
    }

    for (let col = 0; col < 4; col++) {
      let pivotIdx = col;
      let maxAbs = Math.abs(_augRows[col][col]);
      for (let r = col + 1; r < 4; r++) {
        const val = Math.abs(_augRows[r][col]);
        if (val > maxAbs) {
          maxAbs = val;
          pivotIdx = r;
        }
      }

      if (maxAbs < 1e-12) {
        return null;
      }

      if (pivotIdx !== col) {
        const tmp = _augRows[col];
        _augRows[col] = _augRows[pivotIdx];
        _augRows[pivotIdx] = tmp;
      }

      const pivRow = _augRows[col];
      const invPivot = 1.0 / pivRow[col];
      for (let k = col; k < 8; k++) {
        pivRow[k] *= invPivot;
      }

      for (let r = 0; r < 4; r++) {
        if (r === col) continue;
        const row = _augRows[r];
        const factor = row[col];
        if (factor === 0) continue;
        for (let k = col; k < 8; k++) {
          row[k] -= factor * pivRow[k];
        }
      }
    }

    for (let r = 0; r < 4; r++) {
      const row = _augRows[r];
      target[r] = row[4];
      target[4 + r] = row[5];
      target[8 + r] = row[6];
      target[12 + r] = row[7];
    }
    return target;
  },

  fromTranslationScale(out, tx, ty, tz, sx, sy, sz) {
    out.fill(0);
    out[0] = sx;
    out[5] = sy;
    out[10] = sz;
    out[12] = tx;
    out[13] = ty;
    out[14] = tz;
    out[15] = 1;
    return out;
  },

  // Composes a column-major TRS matrix.
  // pos: [x, y, z]
  // quat: [qx, qy, qz, qw] quaternion OR [rx, ry, rz] XYZ Euler angles (radians)
  // scale: [sx, sy, sz] OR uniform scalar number
  fromTRS(out, pos, quat, scale) {
    let qx = 0, qy = 0, qz = 0, qw = 1;
    if (quat) {
      if (quat.length >= 4) {
        const len = Math.hypot(quat[0], quat[1], quat[2], quat[3]);
        if (len > 1e-8) {
          qx = quat[0] / len;
          qy = quat[1] / len;
          qz = quat[2] / len;
          qw = quat[3] / len;
        }
      } else if (quat.length === 3) {
        const cx = Math.cos(quat[0] * 0.5), sxE = Math.sin(quat[0] * 0.5);
        const cy = Math.cos(quat[1] * 0.5), syE = Math.sin(quat[1] * 0.5);
        const cz = Math.cos(quat[2] * 0.5), szE = Math.sin(quat[2] * 0.5);
        qx = sxE * cy * cz - cx * syE * szE;
        qy = cx * syE * cz + sxE * cy * szE;
        qz = cx * cy * szE - sxE * syE * cz;
        qw = cx * cy * cz + sxE * syE * szE;
      }
    }

    const sx = typeof scale === 'number' ? scale : (scale ? scale[0] : 1);
    const sy = typeof scale === 'number' ? scale : (scale ? scale[1] : 1);
    const sz = typeof scale === 'number' ? scale : (scale ? scale[2] : 1);

    const x2 = qx + qx, y2 = qy + qy, z2 = qz + qz;
    const xx = qx * x2, xy = qx * y2, xz = qx * z2;
    const yy = qy * y2, yz = qy * z2, zz = qz * z2;
    const wx = qw * x2, wy = qw * y2, wz = qw * z2;

    out[0] = (1 - (yy + zz)) * sx;
    out[1] = (xy + wz) * sx;
    out[2] = (xz - wy) * sx;
    out[3] = 0;

    out[4] = (xy - wz) * sy;
    out[5] = (1 - (xx + zz)) * sy;
    out[6] = (yz + wx) * sy;
    out[7] = 0;

    out[8] = (xz + wy) * sz;
    out[9] = (yz - wx) * sz;
    out[10] = (1 - (xx + yy)) * sz;
    out[11] = 0;

    out[12] = pos ? pos[0] : 0;
    out[13] = pos ? pos[1] : 0;
    out[14] = pos ? pos[2] : 0;
    out[15] = 1;
    return out;
  }
};

// ============================================================================
// 2. Procedural Multi-Frequency Camera Shake
// ============================================================================

export class CameraShake {
  constructor() {
    this.trauma = 0.0;
    this.elapsed = 0.0;
    this._phaseX = Math.random() * 62.83;
    this._phaseY = Math.random() * 62.83;
    this._phaseZ = Math.random() * 62.83;
    this._phaseR = Math.random() * 62.83;
    this._out = { offset: [0, 0, 0], roll: 0 };
  }

  addTrauma(amount) {
    if (!Number.isFinite(amount) || amount <= 0) return;
    this.trauma = Math.min(1.5, Math.max(0.0, this.trauma + amount));
    // Nudge phases slightly so overlapping blasts have distinct directional kicks
    this._phaseX += 1.73;
    this._phaseY += 2.41;
    this._phaseR += 1.19;
  }

  update(dt) {
    if (!Number.isFinite(dt) || dt <= 0) {
      return this._out;
    }
    const step = Math.min(dt, 0.05);
    this.elapsed += step;

    if (this.trauma <= 1e-4) {
      this.trauma = 0.0;
      this._out.offset[0] = 0;
      this._out.offset[1] = 0;
      this._out.offset[2] = 0;
      this._out.roll = 0;
      return this._out;
    }

    const t = this.elapsed;
    const tr = this.trauma;
    // Nonlinear response: sharp percussive punch at peak trauma, smooth seismic tail
    const energy = tr * tr;
    const joltWeight = Math.min(1.0, tr * tr * 0.9);

    // Low-frequency ground rumble + mid rattle + high-frequency blast crack
    const nx =
      Math.sin(t * 7.3 + this._phaseX) * 0.42 +
      Math.sin(t * 17.9 + this._phaseX * 1.7) * 0.33 +
      Math.sin(t * 41.3 + this._phaseX * 2.9) * 0.25 * joltWeight;

    const ny =
      Math.cos(t * 6.4 + this._phaseY) * 0.44 +
      Math.sin(t * 19.7 + this._phaseY * 1.3) * 0.32 +
      Math.cos(t * 46.1 + this._phaseY * 2.3) * 0.24 * joltWeight;

    const nz =
      Math.sin(t * 5.8 + this._phaseZ) * 0.50 +
      Math.cos(t * 15.1 + this._phaseZ * 1.9) * 0.30 +
      Math.sin(t * 37.7 + this._phaseZ * 3.1) * 0.20 * joltWeight;

    const nr =
      Math.sin(t * 6.9 + this._phaseR) * 0.48 +
      Math.cos(t * 21.4 + this._phaseR * 1.5) * 0.32 +
      Math.sin(t * 39.2 + this._phaseR * 2.7) * 0.20 * joltWeight;

    const maxPosAmp = 0.42;
    const maxRollAmp = 0.068; // ~3.9 deg at trauma=1.0

    this._out.offset[0] = nx * energy * maxPosAmp;
    this._out.offset[1] = ny * energy * maxPosAmp;
    this._out.offset[2] = nz * energy * (maxPosAmp * 0.65);
    this._out.roll = nr * energy * maxRollAmp;

    // Nonlinear decay: rapid bleed-off of initial jolt, lingering low-trauma rumble
    const decayRate = 0.85 + 1.05 * Math.sqrt(tr);
    this.trauma = Math.max(0.0, this.trauma - decayRate * step);

    return this._out;
  }
}

// ============================================================================
// 3. Internal WebGL2 & Procedural Geometry Helpers
// ============================================================================

function compileShader(gl, type, source, label) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(shader) || 'Unknown shader compile error';
    gl.deleteShader(shader);
    throw new Error(`[ExplosionParticles] ${label} compile failed:\n${info}`);
  }
  return shader;
}

function linkProgram(gl, vsSource, fsSource, label) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSource, `${label} VS`);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSource, `${label} FS`);
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const info = gl.getProgramInfoLog(prog) || 'Unknown program link error';
    gl.deleteProgram(prog);
    throw new Error(`[ExplosionParticles] ${label} link failed:\n${info}`);
  }
  return prog;
}

// Unit centered billboard quad (6 vertices, 2 CCW triangles)
function buildUnitQuad() {
  return new Float32Array([
    -0.5, -0.5,
     0.5, -0.5,
     0.5,  0.5,
    -0.5, -0.5,
     0.5,  0.5,
    -0.5,  0.5
  ]);
}

// Generates a jagged irregular faceted shrapnel/rock polyhedron with flat face normals.
// Starts from a regular octahedron, subdivides once (32 faces), perturbs unique vertices
// radially with angular harmonics, and expands into flat-shaded (pos3, norm3) vertices.
function buildFacetedDebrisMesh() {
  const baseVerts = [
    [ 1,  0,  0],
    [-1,  0,  0],
    [ 0,  1,  0],
    [ 0, -1,  0],
    [ 0,  0,  1],
    [ 0,  0, -1]
  ];
  const baseFaces = [
    [0, 2, 4], [4, 2, 1], [1, 2, 5], [5, 2, 0],
    [4, 3, 0], [1, 3, 4], [5, 3, 1], [0, 3, 5]
  ];

  const verts = baseVerts.map((v) => [v[0], v[1], v[2]]);
  const midpointMap = new Map();

  function getMidpoint(i0, i1) {
    const key = i0 < i1 ? `${i0}_${i1}` : `${i1}_${i0}`;
    if (midpointMap.has(key)) return midpointMap.get(key);
    const a = verts[i0];
    const b = verts[i1];
    let mx = (a[0] + b[0]) * 0.5;
    let my = (a[1] + b[1]) * 0.5;
    let mz = (a[2] + b[2]) * 0.5;
    const len = Math.hypot(mx, my, mz) || 1;
    mx /= len;
    my /= len;
    mz /= len;
    const idx = verts.length;
    verts.push([mx, my, mz]);
    midpointMap.set(key, idx);
    return idx;
  }

  const subFaces = [];
  for (let i = 0; i < baseFaces.length; i++) {
    const [a, b, c] = baseFaces[i];
    const ab = getMidpoint(a, b);
    const bc = getMidpoint(b, c);
    const ca = getMidpoint(c, a);
    subFaces.push([a, ab, ca]);
    subFaces.push([b, bc, ab]);
    subFaces.push([c, ca, bc]);
    subFaces.push([ab, bc, ca]);
  }

  // Deterministic jagged angular perturbation + slight slab anisotropy
  for (let i = 0; i < verts.length; i++) {
    const [vx, vy, vz] = verts[i];
    const jag =
      0.78 +
      0.24 * Math.sin(vx * 4.3 + vy * 2.7 - vz * 1.9) +
      0.16 * Math.cos(vy * 5.1 - vz * 3.7 + vx * 2.1) +
      0.11 * Math.sin((vx + vz) * 6.4);
    verts[i][0] = vx * jag * 1.16;
    verts[i][1] = vy * jag * 0.74;
    verts[i][2] = vz * jag * 0.96;
  }

  const vertexCount = subFaces.length * 3;
  const interleaved = new Float32Array(vertexCount * 6);
  let ptr = 0;

  for (let f = 0; f < subFaces.length; f++) {
    const p0 = verts[subFaces[f][0]];
    const p1 = verts[subFaces[f][1]];
    const p2 = verts[subFaces[f][2]];

    const e1x = p1[0] - p0[0], e1y = p1[1] - p0[1], e1z = p1[2] - p0[2];
    const e2x = p2[0] - p0[0], e2y = p2[1] - p0[1], e2z = p2[2] - p0[2];
    let nx = e1y * e2z - e1z * e2y;
    let ny = e1z * e2x - e1x * e2z;
    let nz = e1x * e2y - e1y * e2x;
    const nLen = Math.hypot(nx, ny, nz) || 1;
    nx /= nLen;
    ny /= nLen;
    nz /= nLen;

    const tri = [p0, p1, p2];
    for (let k = 0; k < 3; k++) {
      interleaved[ptr++] = tri[k][0];
      interleaved[ptr++] = tri[k][1];
      interleaved[ptr++] = tri[k][2];
      interleaved[ptr++] = nx;
      interleaved[ptr++] = ny;
      interleaved[ptr++] = nz;
    }
  }

  return { data: interleaved, vertexCount };
}

// ============================================================================
// 4. WebGL2 (#version 300 es) Shaders for All 4 Realistic Particle Layers
// ============================================================================

// --- Layer A: Velocity-Stretched Incandescent Shrapnel Sparks ---
const SPARK_VS = `#version 300 es
precision highp float;

layout(location = 0) in vec2 aCorner;
layout(location = 1) in vec3 aPos;
layout(location = 2) in vec3 aVel;
layout(location = 3) in vec4 aMeta; // x=ageNorm, y=heat, z=size, w=seed

uniform mat4 uView;
uniform mat4 uProj;
uniform float uAspect;

out vec2 vUv;
out float vAge;
out float vHeat;
out float vSeed;
out float vStretch;

void main() {
  vec4 viewPos = uView * vec4(aPos, 1.0);
  vec4 clipPos = uProj * viewPos;

  // Discard sparks behind the near plane
  if (clipPos.w <= 0.08) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    vUv = vec2(0.0);
    vAge = 1.0;
    vHeat = 0.0;
    vSeed = 0.0;
    vStretch = 1.0;
    return;
  }

  // Project world velocity into screen-space tangent using exact perspective derivative
  vec3 viewVel = mat3(uView) * aVel;
  vec4 clipVel = uProj * vec4(viewVel, 0.0);
  float invW2 = 1.0 / max(clipPos.w * clipPos.w, 0.0004);
  vec2 ndcVel = (clipVel.xy * clipPos.w - clipPos.xy * clipVel.w) * invW2;
  vec2 screenVel = vec2(ndcVel.x * uAspect, ndcVel.y);
  float screenSpeed = length(screenVel);

  vec2 dir = screenSpeed > 0.0005 ? (screenVel / screenSpeed) : vec2(0.0, 1.0);
  vec2 perp = vec2(-dir.y, dir.x);

  // Slim, razor-crisp incandescent magnesium/shrapnel streak width + fast motion stretch
  float baseRadius = clamp((aMeta.z * 0.72) / max(clipPos.w, 0.35), 0.0024, 0.026);
  float streakAdd = clamp(screenSpeed * 0.044, 0.0, 0.28);
  float halfWidth = baseRadius;
  float halfLength = baseRadius + streakAdd * 0.5;

  // Bias quad slightly backward along velocity so the hot fragment head leads the streak
  vec2 quadOffset = perp * (aCorner.x * halfWidth * 2.0) +
                    dir  * ((aCorner.y - 0.22 * clamp(streakAdd * 12.0, 0.0, 1.0)) * halfLength * 2.0);
  vec2 ndcOffset = vec2(quadOffset.x / max(uAspect, 0.1), quadOffset.y);

  gl_Position = vec4(clipPos.xy + ndcOffset * clipPos.w, clipPos.z, clipPos.w);
  vUv = aCorner * 2.0;
  vAge = aMeta.x;
  vHeat = aMeta.y;
  vSeed = aMeta.w;
  vStretch = halfLength / max(halfWidth, 0.0001);
}
`;

const SPARK_FS = `#version 300 es
precision highp float;

in vec2 vUv;
in float vAge;
in float vHeat;
in float vSeed;
in float vStretch;

out vec4 fragColor;

vec3 blackbodyColor(float h) {
  float t = clamp(h, 0.0, 1.40);
  vec3 crimson = vec3(0.45, 0.025, 0.003);
  vec3 fiery   = vec3(1.00, 0.26, 0.02);
  vec3 gold    = vec3(1.00, 0.74, 0.22);
  vec3 white   = vec3(1.00, 0.98, 0.92);

  vec3 c = mix(crimson, fiery, smoothstep(0.06, 0.36, t));
  c = mix(c, gold, smoothstep(0.36, 0.78, t));
  c = mix(c, white, smoothstep(0.76, 1.18, t));
  return c;
}

void main() {
  // Capsule distance along elongated velocity axis
  float segHalf = clamp(1.0 - (1.0 / max(vStretch, 1.0)), 0.0, 0.91);
  float dy = max(abs(vUv.y) - segHalf, 0.0) / max(1.0 - segHalf, 0.09);
  float dist2 = vUv.x * vUv.x + dy * dy;
  if (dist2 > 1.0) discard;

  // Taper tail luminance while keeping leading shrapnel tip white-hot
  float headBias = smoothstep(-1.02, 0.72, vUv.y);
  float core = exp(-dist2 * 6.8);
  float halo = pow(1.0 - dist2, 2.6) * 0.38;
  float shape = core * 1.25 + halo;

  // Subtle crackle flicker only while cooling down
  float twinkleWave = 0.5 + 0.5 * sin(vAge * 64.0 + vSeed * 91.7) * cos(vAge * 37.0 + vSeed * 47.3);
  float lateMask = smoothstep(0.42, 0.90, vAge);
  float sparkle = mix(1.0, 0.42 + 0.88 * twinkleWave, lateMask);

  float lifeFade = (1.0 - smoothstep(0.62, 1.0, vAge)) * smoothstep(0.0, 0.018, vAge);
  float localHeat = vHeat * mix(0.58, 1.20, headBias) + core * 0.30 * vHeat;
  float heatFade = smoothstep(0.05, 0.22, localHeat);
  vec3 col = blackbodyColor(localHeat) * (1.35 + 1.65 * vHeat);

  float alpha = clamp(shape * lifeFade * heatFade * sparkle, 0.0, 1.0);
  if (alpha < 0.005) discard;
  fragColor = vec4(col, alpha);
}
`;

// --- Layer B: Tumbling 3D Faceted Shrapnel / Debris Chunks ---
const DEBRIS_VS = `#version 300 es
precision highp float;

layout(location = 0) in vec3 aLocalPos;
layout(location = 1) in vec3 aLocalNormal;
layout(location = 2) in vec3 aInstPos;
layout(location = 3) in vec4 aInstQuat;
layout(location = 4) in vec4 aInstParams; // x=scale, y=heat, z=alpha, w=seed

uniform mat4 uView;
uniform mat4 uProj;

out vec3 vWorldPos;
out vec3 vWorldNormal;
out vec3 vLocalPos;
out float vHeat;
out float vSeed;

vec3 rotateQuat(vec3 v, vec4 q) {
  vec3 t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

void main() {
  // Realistic varied shrapnel aspect ratios: flat shards, jagged splinters, and rubble chunks
  float s = aInstParams.w;
  float shapeType = fract(s * 7.13);
  vec3 aniso;
  if (shapeType < 0.38) {
    // Flat jagged metal/concrete shard
    aniso = vec3(
      1.05 + 0.65 * fract(s * 13.37),
      0.22 + 0.22 * fract(s * 29.71),
      0.85 + 0.60 * fract(s * 47.13)
    );
  } else if (shapeType < 0.68) {
    // Elongated jagged splinter
    aniso = vec3(
      1.28 + 0.72 * fract(s * 17.91),
      0.40 + 0.30 * fract(s * 31.17),
      0.44 + 0.34 * fract(s * 53.29)
    );
  } else {
    // Fractured angular rubble chunk
    aniso = vec3(
      0.78 + 0.48 * fract(s * 19.43),
      0.66 + 0.44 * fract(s * 37.83),
      0.76 + 0.52 * fract(s * 59.11)
    );
  }

  vec3 scaledPos = aLocalPos * aniso * aInstParams.x;
  vec3 scaledNorm = normalize(aLocalNormal / aniso);

  vec3 worldPos = aInstPos + rotateQuat(scaledPos, aInstQuat);
  vec3 worldNorm = normalize(rotateQuat(scaledNorm, aInstQuat));

  vWorldPos = worldPos;
  vWorldNormal = worldNorm;
  vLocalPos = aLocalPos;
  vHeat = aInstParams.y;
  vSeed = aInstParams.w;

  gl_Position = uProj * uView * vec4(worldPos, 1.0);
}
`;

const DEBRIS_FS = `#version 300 es
precision highp float;

in vec3 vWorldPos;
in vec3 vWorldNormal;
in vec3 vLocalPos;
in float vHeat;
in float vSeed;

uniform vec3 uCamPos;
uniform vec3 uLightPos;
uniform vec3 uLightColor;
uniform float uLightIntensity;

out vec4 fragColor;

void main() {
  vec3 N = normalize(vWorldNormal);
  vec3 V = normalize(uCamPos - vWorldPos);

  // Dark charred concrete & blasted steel facet variation
  float grain = fract(sin(dot(floor(vLocalPos * 7.0), vec3(19.1, 37.7, 53.3)) + vSeed * 17.0) * 4321.13);
  float metallic = smoothstep(0.32, 0.74, fract(vSeed * 11.73));
  vec3 concreteCol = mix(vec3(0.055, 0.052, 0.050), vec3(0.135, 0.122, 0.110), grain);
  vec3 steelCol    = mix(vec3(0.032, 0.034, 0.038), vec3(0.088, 0.090, 0.098), grain);
  vec3 albedo = mix(concreteCol, steelCol, metallic);

  // Cool sky hemisphere + dark scorched ground ambient
  float hemi = N.y * 0.5 + 0.5;
  vec3 ambient = mix(vec3(0.045, 0.042, 0.040), vec3(0.22, 0.28, 0.38), hemi);

  // Crisp directional sky/sun key so tumbling charred fragments stay sharply faceted
  vec3 sunDir = normalize(vec3(0.45, 0.82, 0.35));
  float sunDiff = max(dot(N, sunDir), 0.0);
  vec3 sunHalf = normalize(sunDir + V);
  float sunSpecPow = mix(24.0, 56.0, metallic);
  float sunSpec = pow(max(dot(N, sunHalf), 0.0), sunSpecPow);
  vec3 lit = albedo * (ambient + vec3(0.30, 0.32, 0.36) * sunDiff) +
             vec3(0.14, 0.16, 0.19) * sunSpec * mix(0.6, 1.5, metallic);

  // Dynamic explosion fireball point light with sharp metallic/mineral specular glint
  if (uLightIntensity > 0.001) {
    vec3 toLight = uLightPos - vWorldPos;
    float distSq = dot(toLight, toLight);
    float dist = sqrt(max(distSq, 0.0001));
    vec3 L = toLight / dist;
    float atten = uLightIntensity / (1.0 + 0.105 * distSq);

    float ndl = max(dot(N, L), 0.0);
    vec3 H = normalize(L + V);
    float specPow = mix(36.0, 76.0, metallic);
    float spec = pow(max(dot(N, H), 0.0), specPow);
    float fresnelGlint = pow(1.0 - max(dot(N, V), 0.0), 3.0) * ndl * mix(0.18, 0.52, metallic);

    vec3 specTint = mix(vec3(0.65, 0.48, 0.34), vec3(1.15, 0.92, 0.72), metallic);
    lit += (albedo * ndl * 1.45 + specTint * (spec * mix(0.75, 1.55, metallic) + fresnelGlint)) * uLightColor * atten;
  }

  // Brief molten-hot edge glow during initial 0.0 -> 0.45s ejection (cools rapidly to dark char)
  if (vHeat > 0.008) {
    float edgeFactor = smoothstep(0.66, 1.16, length(vLocalPos));
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 2.2);
    float glowMask = clamp(edgeFactor * 0.70 + fresnel * 0.40, 0.0, 1.0);

    vec3 hotCore = mix(vec3(0.95, 0.16, 0.01), vec3(1.0, 0.74, 0.24), vHeat);
    lit += hotCore * vHeat * vHeat * (0.22 + 1.45 * glowMask);
  }

  fragColor = vec4(lit, 1.0);
}
`;

// --- Layer C: Ground Mach-Stem Shockwave Dust Ring ---
const DUST_VS = `#version 300 es
precision highp float;

layout(location = 0) in vec2 aCorner;
layout(location = 1) in vec3 aInstPos;
layout(location = 2) in vec4 aInstStyle; // x=radius, y=rotRad, z=ageNorm, w=seed
layout(location = 3) in vec4 aInstColor; // rgb=tint, a=opacity

uniform mat4 uView;
uniform mat4 uProj;

out vec2 vUv;
out vec2 vScreenUv;
out vec3 vWorldPos;
out vec3 vCamRight;
out vec3 vCamUp;
out vec3 vCamFwd;
out float vAge;
out float vSeed;
out vec4 vColor;

void main() {
  vec3 camRight = vec3(uView[0][0], uView[1][0], uView[2][0]);
  vec3 camUp    = vec3(uView[0][1], uView[1][1], uView[2][1]);
  vec3 camFwd   = vec3(-uView[0][2], -uView[1][2], -uView[2][2]);

  float c = cos(aInstStyle.y);
  float s = sin(aInstStyle.y);
  vec2 rotCorner = vec2(
    aCorner.x * c - aCorner.y * s,
    aCorner.x * s + aCorner.y * c
  );

  // Subtle horizontal stretch on ground dust puffs so the Mach-stem skirt hugs low & wide
  float radius = aInstStyle.x;
  vec3 worldPos = aInstPos + (camRight * (rotCorner.x * 1.18) + camUp * (rotCorner.y * 0.88)) * (radius * 2.0);

  vUv = aCorner * 2.0;
  vScreenUv = rotCorner * 2.0;
  vWorldPos = worldPos;
  vCamRight = camRight;
  vCamUp = camUp;
  vCamFwd = camFwd;
  vAge = aInstStyle.z;
  vSeed = aInstStyle.w;
  vColor = aInstColor;

  gl_Position = uProj * uView * vec4(worldPos, 1.0);
}
`;

const DUST_FS = `#version 300 es
precision highp float;

in vec2 vUv;
in vec2 vScreenUv;
in vec3 vWorldPos;
in vec3 vCamRight;
in vec3 vCamUp;
in vec3 vCamFwd;
in float vAge;
in float vSeed;
in vec4 vColor;

uniform vec3 uLightPos;
uniform vec3 uLightColor;
uniform float uLightIntensity;

out vec4 fragColor;

// Fast trig-free 2D value hash & 3-octave FBM (tablet-friendly)
float hash21(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.11369, 0.13787));
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

float valueNoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);

  float a = hash21(i);
  float b = hash21(i + vec2(1.0, 0.0));
  float c = hash21(i + vec2(0.0, 1.0));
  float d = hash21(i + vec2(1.0, 1.0));

  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float cloudFbm(vec2 p) {
  float sum = 0.0;
  float amp = 0.56;
  mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
  for (int i = 0; i < 3; i++) {
    sum += amp * valueNoise(p);
    p = rot * p * 2.06 + vec2(7.3, 11.7);
    amp *= 0.48;
  }
  return sum;
}

void main() {
  float r = length(vUv);
  if (r > 1.0) discard;

  // Per-puff seed offset + turbulent Mach-wave billowing drift
  vec2 seedOff = vec2(vSeed * 31.7, vSeed * 57.3);
  vec2 drift = vec2(vAge * 0.95, -vAge * 0.72);
  vec2 p = vUv * 2.45 + seedOff + drift;

  float n1 = cloudFbm(p);
  float n2 = mix(n1, valueNoise(p * 1.75 + vec2(n1 * 0.95, -n1 * 0.75) + vec2(3.1, 5.4)), 0.46);

  // Soft turbulent edge breakup so dust never reads as muddy circular discs
  float radialSoft = 1.0 - smoothstep(0.08, 0.96, r);
  float erosion = mix(0.26, 0.68, vAge);
  float density = smoothstep(erosion, erosion + 0.44, radialSoft * 0.94 + (n2 - 0.36) * 0.78);
  density *= (1.0 - smoothstep(0.76, 1.0, r));
  if (density < 0.008) discard;

  // Faux 3D volumetric cloud normal from world-aligned billboard sphere + FBM bump
  vec2 bumpGrad = vec2(n1 - 0.5, n2 - 0.5) * 0.80;
  vec2 nXY = vScreenUv * 0.76 + bumpGrad;
  float nZ = sqrt(max(0.08, 1.0 - clamp(dot(nXY, nXY), 0.0, 0.92)));
  vec3 worldN = normalize(vCamRight * nXY.x + vCamUp * nXY.y - vCamFwd * nZ);

  // Cool sky top-light + grounded concrete bounce
  float skyFactor = worldN.y * 0.5 + 0.5;
  vec3 ambient = mix(vec3(0.14, 0.13, 0.12), vec3(0.46, 0.52, 0.62), skyFactor);

  // Subtle internal billow self-shadowing
  float crevice = mix(0.70, 1.12, n1);
  vec3 col = vColor.rgb * ambient * crevice;

  // Strong early warm orange rim-lighting & scattering from the blast core
  if (uLightIntensity > 0.001) {
    vec3 toLight = uLightPos - vWorldPos;
    float distSq = dot(toLight, toLight);
    float dist = sqrt(max(distSq, 0.0001));
    vec3 L = toLight / dist;
    float atten = uLightIntensity / (1.0 + 0.075 * distSq);

    float wrapDiff = clamp((dot(worldN, L) + 0.55) / 1.55, 0.0, 1.0);
    float thinRim = pow(1.0 - density, 1.45) * 0.72;
    float warmFactor = (wrapDiff * 1.05 + thinRim) * atten;

    col += (vColor.rgb * 0.78 + vec3(0.45, 0.20, 0.05)) * uLightColor * warmFactor;
  }

  // Crisp fade-in and clean smooth squared dissipation
  float fadeIn = smoothstep(0.0, 0.06, vAge);
  float fadeOut = 1.0 - smoothstep(0.36, 1.0, vAge);
  fadeOut *= fadeOut;
  float alpha = clamp(density * vColor.a * fadeIn * fadeOut, 0.0, 0.78);

  fragColor = vec4(col, alpha);
}
`;

// --- Layer D: Ballistic Smoke-Tailed Ejecta Streamers (Starburst Tendrils) ---
const TRAIL_VS = `#version 300 es
precision highp float;

layout(location = 0) in vec2 aCorner;   // [-0.5, 0.5] quad
layout(location = 1) in vec3 aHeadPos;  // leading hot fragment world position
layout(location = 2) in vec3 aTailPos;  // trailing smoke wake world position
layout(location = 3) in vec4 aMeta;     // x=ageNorm, y=heat, z=baseWidth, w=seed

uniform mat4 uView;
uniform mat4 uProj;
uniform vec3 uCamPos;

out vec2 vUv;        // x=u (0=far tail .. 1=leading head), y=v (-1..1 across ribbon)
out vec3 vWorldPos;
out vec3 vSide;
out float vAge;
out float vHeat;
out float vSeed;
out float vLen;

void main() {
  vec3 seg = aHeadPos - aTailPos;
  float segLen = length(seg);

  if (segLen < 0.015) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    vUv = vec2(0.0);
    vWorldPos = aHeadPos;
    vSide = vec3(1.0, 0.0, 0.0);
    vAge = 1.0;
    vHeat = 0.0;
    vSeed = 0.0;
    vLen = 0.0;
    return;
  }

  vec3 segDir = seg / segLen;
  float u = aCorner.y + 0.5;
  float v = aCorner.x * 2.0;

  float baseW = aMeta.z;
  float age = aMeta.x;

  // Extend slightly past headPos so the brief incandescent ember tip blooms without clipping
  vec3 headExt = aHeadPos + segDir * (baseW * 0.45);
  vec3 spinePos = mix(aTailPos, headExt, u);

  // Camera-aligned ribbon width axis perpendicular to trajectory
  vec3 viewVec = uCamPos - spinePos;
  float viewLen = length(viewVec);
  vec3 viewDir = viewLen > 0.001 ? (viewVec / viewLen) : vec3(0.0, 0.0, 1.0);
  vec3 sideRaw = cross(segDir, viewDir);
  float sideLen = length(sideRaw);
  vec3 camRight = vec3(uView[0][0], uView[1][0], uView[2][0]);
  vec3 side = sideLen > 0.015 ? (sideRaw / sideLen) : camRight;

  // Tapered starburst smoke profile: tight behind fragment tip, billowing along mid-tail, tapering at tail end
  float ageExpand = 1.0 + age * 1.15;
  float tailTaper = mix(0.50, 1.0, smoothstep(0.0, 0.34, u));
  float headTaper = mix(1.0, 0.34, smoothstep(0.74, 1.0, u));
  float halfWidth = baseW * ageExpand * tailTaper * headTaper;

  // Subtle fluid curl sway on trailing smoke as it ages
  float curlSeed = aMeta.w * 37.3;
  float sway = sin(u * 6.5 - age * 4.5 + curlSeed) * baseW * 0.28 * (1.0 - u) * (0.35 + age);
  vec3 worldPos = spinePos + side * (v * halfWidth + sway);

  vUv = vec2(u, v);
  vWorldPos = worldPos;
  vSide = side;
  vAge = age;
  vHeat = aMeta.y;
  vSeed = aMeta.w;
  vLen = segLen;

  gl_Position = uProj * uView * vec4(worldPos, 1.0);
}
`;

const TRAIL_FS = `#version 300 es
precision highp float;

in vec2 vUv;
in vec3 vWorldPos;
in vec3 vSide;
in float vAge;
in float vHeat;
in float vSeed;
in float vLen;

uniform vec3 uCamPos;
uniform vec3 uLightPos;
uniform vec3 uLightColor;
uniform float uLightIntensity;

out vec4 fragColor;

float tHash21(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.11369, 0.13787));
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

float tNoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  float a = tHash21(i);
  float b = tHash21(i + vec2(1.0, 0.0));
  float c = tHash21(i + vec2(0.0, 1.0));
  float d = tHash21(i + vec2(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float trailFbm(vec2 p) {
  float sum = 0.0;
  float amp = 0.56;
  mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
  for (int i = 0; i < 3; i++) {
    sum += amp * tNoise(p);
    p = rot * p * 2.05 + vec2(5.7, 9.3);
    amp *= 0.48;
  }
  return sum;
}

void main() {
  float u = vUv.x; // 0 = far tail, 1 = leading head
  float v = vUv.y; // -1..1 across ribbon

  // Length-scaled turbulent wispy smoke texture scrolling gently along the wake
  float lenScale = clamp(vLen * 1.12, 1.8, 7.2);
  vec2 seedOff = vec2(vSeed * 43.1, vSeed * 71.7);
  vec2 nCoord = vec2(u * lenScale - vAge * 1.35, v * 1.65) + seedOff;

  float n1 = trailFbm(nCoord);
  float n2 = tNoise(nCoord * 1.95 + vec2(n1 * 1.15, -n1 * 0.85) + vec2(2.7, 4.1));
  float turb = n1 * 0.64 + n2 * 0.36;

  // Laminar, tight wake right behind supersonic fragment -> wider turbulent curls toward tail
  float vWarp = v + (n1 - 0.5) * mix(0.68, 0.14, u);
  float crossMask = 1.0 - smoothstep(0.06, 0.96, abs(vWarp));

  // Tapered smoke envelope (u ~ 0.0 -> 0.88)
  float tailFade = smoothstep(0.0, 0.30, u);
  float headCut = 1.0 - smoothstep(0.85, 0.96, u);
  float smokeEnv = crossMask * tailFade * headCut;

  // Progressive noise erosion dissolves tendrils cleanly by 1.1s..1.6s
  float erosion = mix(0.16, 0.64, vAge);
  float smokeDensity = smoothstep(erosion, erosion + 0.40, smokeEnv * 0.96 + (turb - 0.36) * 0.62);
  smokeDensity *= crossMask * tailFade;

  float lifeIn = smoothstep(0.0, 0.04, vAge);
  float lifeOut = 1.0 - smoothstep(0.45, 1.0, vAge);
  lifeOut *= lifeOut;
  float smokeAlpha = clamp(smokeDensity * 0.72 * lifeIn * lifeOut, 0.0, 0.84);

  // Brief incandescent orange-yellow glowing fragment tip during initial 0.0 -> 0.45s
  float tipMask = 0.0;
  vec3 tipCol = vec3(0.0);
  if (vHeat > 0.015 && u > 0.72) {
    float tipStretch = clamp(vLen * 1.85, 3.2, 8.5);
    vec2 tipDelta = vec2((u - 0.91) * tipStretch, v * 2.15);
    float tipDist2 = dot(tipDelta, tipDelta);
    float tipCore = exp(-tipDist2 * 3.6);
    float tipGlow = exp(-tipDist2 * 1.15) * 0.42;
    float heatPresence = smoothstep(0.02, 0.22, vHeat);
    tipMask = clamp((tipCore + tipGlow) * heatPresence, 0.0, 1.0);

    vec3 cEmber = vec3(1.15, 0.22, 0.02);
    vec3 cGold  = vec3(2.85, 1.35, 0.22);
    vec3 cHot   = vec3(4.20, 3.10, 1.45);
    tipCol = mix(cEmber, cGold, smoothstep(0.10, 0.55, vHeat));
    tipCol = mix(tipCol, cHot, smoothstep(0.55, 1.15, vHeat));
  }

  float outAlpha = clamp(smokeAlpha + tipMask * 0.88, 0.0, 0.92);
  if (outAlpha < 0.008) discard;

  // Faux 3D cylindrical ribbon normal for realistic directional & blast lighting
  vec3 viewDir = normalize(uCamPos - vWorldPos);
  vec3 cylN = normalize(vSide * (v * 0.72 + (n1 - 0.5) * 0.38) + viewDir * 0.65 + vec3(0.0, 0.22, 0.0));

  // Charcoal / ash-grey smoke albedo with darker crevices
  vec3 smokeAlbedo = mix(vec3(0.11, 0.105, 0.10), vec3(0.28, 0.265, 0.25), n2);
  float skyHemi = cylN.y * 0.5 + 0.5;
  vec3 ambient = mix(vec3(0.13, 0.125, 0.12), vec3(0.45, 0.52, 0.62), skyHemi);
  vec3 smokeCol = smokeAlbedo * ambient * mix(0.72, 1.12, n1);

  // Warm blast core illumination + translucent edge rim lighting
  if (uLightIntensity > 0.001) {
    vec3 toLight = uLightPos - vWorldPos;
    float distSq = dot(toLight, toLight);
    float dist = sqrt(max(distSq, 0.0001));
    vec3 L = toLight / dist;
    float atten = uLightIntensity / (1.0 + 0.095 * distSq);

    float wrapDiff = clamp((dot(cylN, L) + 0.55) / 1.55, 0.0, 1.0);
    float thinRim = pow(1.0 - smokeDensity, 1.6) * 0.58;
    smokeCol += (smokeAlbedo * 0.85 + vec3(0.32, 0.15, 0.04)) * uLightColor * (wrapDiff + thinRim) * atten;
  }

  // Brief local hot-fragment illumination on smoke immediately behind the tip while glowing
  if (vHeat > 0.02) {
    float nearTip = smoothstep(0.60, 0.90, u) * (1.0 - smoothstep(0.90, 0.98, u));
    smokeCol += vec3(1.15, 0.36, 0.06) * nearTip * vHeat * 0.85;
  }

  float tipBlend = clamp((tipMask * 0.92) / max(outAlpha, 0.001), 0.0, 1.0);
  vec3 finalCol = mix(smokeCol, tipCol, tipBlend) + tipCol * tipMask * 0.35;

  fragColor = vec4(finalCol, outAlpha);
}
`;

// ============================================================================
// 5. ExplosionParticles Class
// ============================================================================

const SPARK_POOL = 500;
const DEBRIS_POOL = 160;
const DUST_POOL = 180;
const TRAIL_POOL = 72;

const SPARK_FLOATS = 10;  // pos3, vel3, ageNorm, heat, size, seed
const DEBRIS_FLOATS = 11; // pos3, quat4, scale, heat, alpha, seed
const DUST_FLOATS = 11;   // pos3, radius, rot, ageNorm, seed, r, g, b, opacity
const TRAIL_FLOATS = 10;  // headPos3, tailPos3, ageNorm, heat, baseWidth, seed

const GRAVITY = -20.0;

function randRange(min, max) {
  return min + Math.random() * (max - min);
}

// Random unit vector with optional hemispherical/conical upward bias
function sampleBurstDirection(airBurst, upwardBias = 0.45) {
  const u = Math.random();
  const v = Math.random();
  const theta = u * Math.PI * 2.0;
  let y;
  if (airBurst) {
    y = 2.0 * v - 1.0;
  } else {
    // Biased upward hemisphere (y in [0.04, 1.0])
    y = 0.04 + Math.pow(v, 1.0 - upwardBias * 0.5) * 0.96;
  }
  const r = Math.sqrt(Math.max(0.0, 1.0 - y * y));
  return [Math.cos(theta) * r, y, Math.sin(theta) * r];
}

export class ExplosionParticles {
  constructor(gl) {
    this.gl = gl;
    this._disposed = false;

    // Compile shader programs
    this._sparkProg = linkProgram(gl, SPARK_VS, SPARK_FS, 'Sparks');
    this._debrisProg = linkProgram(gl, DEBRIS_VS, DEBRIS_FS, 'Debris');
    this._dustProg = linkProgram(gl, DUST_VS, DUST_FS, 'Dust');
    this._trailProg = linkProgram(gl, TRAIL_VS, TRAIL_FS, 'SmokeTrails');

    // Cache uniform locations
    this._sparkLocs = {
      uView: gl.getUniformLocation(this._sparkProg, 'uView'),
      uProj: gl.getUniformLocation(this._sparkProg, 'uProj'),
      uAspect: gl.getUniformLocation(this._sparkProg, 'uAspect')
    };

    this._debrisLocs = {
      uView: gl.getUniformLocation(this._debrisProg, 'uView'),
      uProj: gl.getUniformLocation(this._debrisProg, 'uProj'),
      uCamPos: gl.getUniformLocation(this._debrisProg, 'uCamPos'),
      uLightPos: gl.getUniformLocation(this._debrisProg, 'uLightPos'),
      uLightColor: gl.getUniformLocation(this._debrisProg, 'uLightColor'),
      uLightIntensity: gl.getUniformLocation(this._debrisProg, 'uLightIntensity')
    };

    this._dustLocs = {
      uView: gl.getUniformLocation(this._dustProg, 'uView'),
      uProj: gl.getUniformLocation(this._dustProg, 'uProj'),
      uLightPos: gl.getUniformLocation(this._dustProg, 'uLightPos'),
      uLightColor: gl.getUniformLocation(this._dustProg, 'uLightColor'),
      uLightIntensity: gl.getUniformLocation(this._dustProg, 'uLightIntensity')
    };

    this._trailLocs = {
      uView: gl.getUniformLocation(this._trailProg, 'uView'),
      uProj: gl.getUniformLocation(this._trailProg, 'uProj'),
      uCamPos: gl.getUniformLocation(this._trailProg, 'uCamPos'),
      uLightPos: gl.getUniformLocation(this._trailProg, 'uLightPos'),
      uLightColor: gl.getUniformLocation(this._trailProg, 'uLightColor'),
      uLightIntensity: gl.getUniformLocation(this._trailProg, 'uLightIntensity')
    };

    // Build shared quad geometry & faceted 3D debris geometry
    const quadData = buildUnitQuad();
    this._quadVbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this._quadVbo);
    gl.bufferData(gl.ARRAY_BUFFER, quadData, gl.STATIC_DRAW);

    const debrisMesh = buildFacetedDebrisMesh();
    this._debrisMeshVertCount = debrisMesh.vertexCount;
    this._debrisMeshVbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this._debrisMeshVbo);
    gl.bufferData(gl.ARRAY_BUFFER, debrisMesh.data, gl.STATIC_DRAW);

    // Instance GPU buffers + CPU staging arrays
    this._sparkInstanceData = new Float32Array(SPARK_POOL * SPARK_FLOATS);
    this._sparkInstanceVbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this._sparkInstanceVbo);
    gl.bufferData(gl.ARRAY_BUFFER, this._sparkInstanceData.byteLength, gl.DYNAMIC_DRAW);

    this._debrisInstanceData = new Float32Array(DEBRIS_POOL * DEBRIS_FLOATS);
    this._debrisInstanceVbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this._debrisInstanceVbo);
    gl.bufferData(gl.ARRAY_BUFFER, this._debrisInstanceData.byteLength, gl.DYNAMIC_DRAW);

    this._dustInstanceData = new Float32Array(DUST_POOL * DUST_FLOATS);
    this._dustInstanceVbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this._dustInstanceVbo);
    gl.bufferData(gl.ARRAY_BUFFER, this._dustInstanceData.byteLength, gl.DYNAMIC_DRAW);

    this._trailInstanceData = new Float32Array(TRAIL_POOL * TRAIL_FLOATS);
    this._trailInstanceVbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this._trailInstanceVbo);
    gl.bufferData(gl.ARRAY_BUFFER, this._trailInstanceData.byteLength, gl.DYNAMIC_DRAW);

    // --- Setup Spark VAO ---
    this._sparkVao = gl.createVertexArray();
    gl.bindVertexArray(this._sparkVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this._quadVbo);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 8, 0);
    gl.vertexAttribDivisor(0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, this._sparkInstanceVbo);
    const sparkStride = SPARK_FLOATS * 4;
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, sparkStride, 0);
    gl.vertexAttribDivisor(1, 1);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 3, gl.FLOAT, false, sparkStride, 12);
    gl.vertexAttribDivisor(2, 1);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 4, gl.FLOAT, false, sparkStride, 24);
    gl.vertexAttribDivisor(3, 1);

    // --- Setup Debris VAO ---
    this._debrisVao = gl.createVertexArray();
    gl.bindVertexArray(this._debrisVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this._debrisMeshVbo);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0);
    gl.vertexAttribDivisor(0, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12);
    gl.vertexAttribDivisor(1, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, this._debrisInstanceVbo);
    const debrisStride = DEBRIS_FLOATS * 4;
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 3, gl.FLOAT, false, debrisStride, 0);
    gl.vertexAttribDivisor(2, 1);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 4, gl.FLOAT, false, debrisStride, 12);
    gl.vertexAttribDivisor(3, 1);
    gl.enableVertexAttribArray(4);
    gl.vertexAttribPointer(4, 4, gl.FLOAT, false, debrisStride, 28);
    gl.vertexAttribDivisor(4, 1);

    // --- Setup Dust VAO ---
    this._dustVao = gl.createVertexArray();
    gl.bindVertexArray(this._dustVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this._quadVbo);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 8, 0);
    gl.vertexAttribDivisor(0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, this._dustInstanceVbo);
    const dustStride = DUST_FLOATS * 4;
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, dustStride, 0);
    gl.vertexAttribDivisor(1, 1);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 4, gl.FLOAT, false, dustStride, 12);
    gl.vertexAttribDivisor(2, 1);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 4, gl.FLOAT, false, dustStride, 28);
    gl.vertexAttribDivisor(3, 1);

    // --- Setup Ballistic Smoke-Tailed Ejecta Streamer VAO ---
    this._trailVao = gl.createVertexArray();
    gl.bindVertexArray(this._trailVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this._quadVbo);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 8, 0);
    gl.vertexAttribDivisor(0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, this._trailInstanceVbo);
    const trailStride = TRAIL_FLOATS * 4;
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, trailStride, 0);
    gl.vertexAttribDivisor(1, 1);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 3, gl.FLOAT, false, trailStride, 12);
    gl.vertexAttribDivisor(2, 1);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 4, gl.FLOAT, false, trailStride, 24);
    gl.vertexAttribDivisor(3, 1);

    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);

    // Pre-allocate CPU particle pools (zero runtime GC churn)
    this._sparks = new Array(SPARK_POOL);
    for (let i = 0; i < SPARK_POOL; i++) {
      this._sparks[i] = {
        active: false,
        x: 0, y: 0, z: 0,
        vx: 0, vy: 0, vz: 0,
        age: 0, life: 1,
        drag: 2.2, restitution: 0.45,
        heat: 1.0, coolRate: 1.5,
        size: 0.03, seed: 0,
        flutter: 0
      };
    }

    this._debris = new Array(DEBRIS_POOL);
    for (let i = 0; i < DEBRIS_POOL; i++) {
      this._debris[i] = {
        active: false,
        x: 0, y: 0, z: 0,
        vx: 0, vy: 0, vz: 0,
        qx: 0, qy: 0, qz: 0, qw: 1,
        wx: 0, wy: 0, wz: 0,
        age: 0, life: 1,
        drag: 0.35, restitution: 0.36,
        baseScale: 0.1, heat: 1.0,
        seed: 0
      };
    }

    this._dust = new Array(DUST_POOL);
    for (let i = 0; i < DUST_POOL; i++) {
      this._dust[i] = {
        active: false,
        x: 0, y: 0, z: 0,
        vx: 0, vy: 0, vz: 0,
        age: 0, life: 1,
        drag: 2.6,
        startRadius: 0.35, endRadius: 1.6,
        rot: 0, rotVel: 0,
        r: 0.46, g: 0.42, b: 0.37, opacity: 0.36,
        seed: 0,
        isGroundRing: false,
        curlLift: 0,
        floorY: 0.05,
        maxY: 0.85
      };
    }

    this._trails = new Array(TRAIL_POOL);
    for (let i = 0; i < TRAIL_POOL; i++) {
      this._trails[i] = {
        active: false,
        x: 0, y: 0, z: 0,
        tailX: 0, tailY: 0, tailZ: 0,
        vx: 0, vy: 0, vz: 0,
        age: 0, life: 1.3,
        drag: 1.2,
        followRate: 1.8,
        tailLift: 0.45,
        baseWidth: 0.16,
        heat: 1.1,
        seed: 0,
        floorY: 0.04
      };
    }

    // Pre-allocated sort index lists for clean back-to-front alpha blending
    this._dustSortIndices = new Int32Array(DUST_POOL);
    this._dustSortDistSq = new Float32Array(DUST_POOL);
    this._trailSortIndices = new Int32Array(TRAIL_POOL);
    this._trailSortDistSq = new Float32Array(TRAIL_POOL);

    this._activeSparks = 0;
    this._activeDebris = 0;
    this._activeDust = 0;
    this._activeTrails = 0;
  }

  _allocSlot(pool) {
    let oldestIdx = 0;
    let maxAgeNorm = -1;
    for (let i = 0; i < pool.length; i++) {
      const p = pool[i];
      if (!p.active) return p;
      const norm = p.age / p.life;
      if (norm > maxAgeNorm) {
        maxAgeNorm = norm;
        oldestIdx = i;
      }
    }
    return pool[oldestIdx];
  }

  emit(origin, options = {}) {
    if (this._disposed) return;

    const ox = origin ? origin[0] : 0;
    const oy = origin ? origin[1] : 0;
    const oz = origin ? origin[2] : 0;

    const scale = options.scale !== undefined ? options.scale : 1.0;
    const intensity = options.intensity !== undefined ? options.intensity : 1.0;
    const airBurst = Boolean(options.airBurst);
    const densityScale = options.densityScale !== undefined
      ? Math.max(0.35, Math.min(1.0, options.densityScale))
      : 1.0;

    const clampInt = Math.max(0.2, Math.min(2.0, intensity));

    // ------------------------------------------------------------------
    // Layer A: Velocity-Stretched Incandescent Shrapnel Sparks
    // ------------------------------------------------------------------
    const sparkCount = Math.min(SPARK_POOL, Math.round(360 * clampInt * densityScale));
    for (let i = 0; i < sparkCount; i++) {
      const p = this._allocSlot(this._sparks);
      const isPrimarySpray = i < sparkCount * 0.76;
      const dir = sampleBurstDirection(airBurst, isPrimarySpray ? 0.36 : 0.56);

      const speed = (isPrimarySpray ? randRange(16.0, 38.0) : randRange(10.0, 20.0)) * scale;
      const jitterR = randRange(0.05, 0.35) * scale;

      p.active = true;
      p.x = ox + dir[0] * jitterR;
      p.y = Math.max(airBurst ? -1e6 : 0.05, oy + dir[1] * jitterR);
      p.z = oz + dir[2] * jitterR;

      p.vx = dir[0] * speed;
      p.vy = dir[1] * speed + (airBurst ? 0.0 : randRange(0.8, 3.8) * scale);
      p.vz = dir[2] * speed;

      p.age = 0.0;
      p.life = isPrimarySpray ? randRange(0.45, 1.15) : randRange(0.75, 1.68);
      p.drag = isPrimarySpray ? randRange(2.10, 3.60) : randRange(1.60, 2.70);
      p.restitution = randRange(0.34, 0.62);
      p.heat = isPrimarySpray ? randRange(1.12, 1.42) : randRange(0.92, 1.25);
      p.coolRate = isPrimarySpray ? randRange(1.45, 2.25) : randRange(1.20, 1.85);
      p.size = (isPrimarySpray ? randRange(0.022, 0.044) : randRange(0.020, 0.040)) * scale;
      p.seed = Math.random();
      p.flutter = isPrimarySpray ? randRange(0.15, 0.75) : randRange(0.35, 1.15);
    }

    // ------------------------------------------------------------------
    // Layer B: Tumbling 3D Faceted Shrapnel / Debris Chunks
    // ------------------------------------------------------------------
    const debrisCount = Math.min(DEBRIS_POOL, Math.round(120 * clampInt * densityScale));
    for (let i = 0; i < debrisCount; i++) {
      const p = this._allocSlot(this._debris);
      const dir = sampleBurstDirection(airBurst, 0.52);
      const isLargeChunk = i < debrisCount * 0.25;
      const chunkScale = (isLargeChunk ? randRange(0.105, 0.195) : randRange(0.042, 0.105)) * scale;
      const speed = (isLargeChunk ? randRange(8.0, 17.5) : randRange(13.0, 28.0)) * scale;
      const spawnOff = randRange(0.08, 0.42) * scale;

      p.active = true;
      p.x = ox + dir[0] * spawnOff;
      p.y = Math.max(airBurst ? -1e6 : chunkScale * 0.55, oy + dir[1] * spawnOff);
      p.z = oz + dir[2] * spawnOff;

      p.vx = dir[0] * speed;
      p.vy = dir[1] * speed + (airBurst ? 0.0 : randRange(2.2, 6.4) * scale);
      p.vz = dir[2] * speed;

      // Random initial orientation quaternion
      const u1 = Math.random(), u2 = Math.random() * Math.PI * 2, u3 = Math.random() * Math.PI * 2;
      const s1 = Math.sqrt(1 - u1), s2 = Math.sqrt(u1);
      p.qx = s1 * Math.sin(u2);
      p.qy = s1 * Math.cos(u2);
      p.qz = s2 * Math.sin(u3);
      p.qw = s2 * Math.cos(u3);

      const spinMax = isLargeChunk ? 15.0 : 26.0;
      p.wx = randRange(-spinMax, spinMax);
      p.wy = randRange(-spinMax, spinMax);
      p.wz = randRange(-spinMax, spinMax);

      p.age = 0.0;
      p.life = randRange(1.35, 2.35);
      p.drag = isLargeChunk ? randRange(0.20, 0.38) : randRange(0.30, 0.62);
      p.restitution = randRange(0.26, 0.48);
      p.baseScale = chunkScale;
      p.heat = randRange(0.80, 1.05);
      p.seed = Math.random();
    }

    // ------------------------------------------------------------------
    // Layer C: Ground Mach-Stem Shockwave Dust Ring
    // ------------------------------------------------------------------
    if (!airBurst) {
      const floorBase = Math.max(0.04, oy);

      // Primary Mach-stem shockwave ring: tight, low, fast radial expansion hugging y = 0.08..0.85
      const ringCount = Math.min(130, Math.round(115 * clampInt * densityScale));
      for (let i = 0; i < ringCount; i++) {
        const p = this._allocSlot(this._dust);
        const angle = (i / ringCount) * Math.PI * 2.0 + randRange(-0.12, 0.12);
        const cosA = Math.cos(angle);
        const sinA = Math.sin(angle);
        const initRad = randRange(0.30, 0.85) * scale;
        const speed = randRange(13.5, 24.5) * scale;

        p.active = true;
        p.x = ox + cosA * initRad;
        p.y = Math.max(0.08, oy + randRange(0.08, 0.34) * scale);
        p.z = oz + sinA * initRad;

        p.vx = cosA * speed;
        p.vy = randRange(0.04, 0.48) * scale;
        p.vz = sinA * speed;

        p.age = 0.0;
        p.life = randRange(1.15, 2.05);
        p.drag = randRange(2.20, 3.40);
        p.startRadius = randRange(0.28, 0.52) * scale;
        p.endRadius = randRange(1.20, 2.10) * scale;
        p.rot = randRange(0, Math.PI * 2.0);
        p.rotVel = randRange(-1.55, 1.55);

        // Earthy warm concrete-dust coloration rgb(0.46, 0.42, 0.37)
        const tone = randRange(0.90, 1.10);
        p.r = 0.46 * tone;
        p.g = 0.42 * tone;
        p.b = 0.37 * tone;
        p.opacity = randRange(0.26, 0.44);
        p.seed = Math.random();
        p.isGroundRing = true;
        p.curlLift = randRange(0.55, 1.35) * scale;
        p.floorY = floorBase;
        p.maxY = Math.max(0.08, oy) + randRange(0.45, 0.85) * scale;
      }

      // Secondary low-hugging inner ground dust skirt trailing behind the Mach wall
      const skirtCount = Math.min(45, Math.round(36 * clampInt * densityScale));
      for (let i = 0; i < skirtCount; i++) {
        const p = this._allocSlot(this._dust);
        const angle = (i / skirtCount) * Math.PI * 2.0 + randRange(-0.22, 0.22);
        const cosA = Math.cos(angle);
        const sinA = Math.sin(angle);
        const initRad = randRange(0.22, 0.65) * scale;
        const speed = randRange(6.0, 13.0) * scale;

        p.active = true;
        p.x = ox + cosA * initRad;
        p.y = Math.max(0.08, oy + randRange(0.08, 0.26) * scale);
        p.z = oz + sinA * initRad;

        p.vx = cosA * speed;
        p.vy = randRange(0.02, 0.32) * scale;
        p.vz = sinA * speed;

        p.age = 0.0;
        p.life = randRange(1.00, 1.75);
        p.drag = randRange(2.40, 3.60);
        p.startRadius = randRange(0.26, 0.48) * scale;
        p.endRadius = randRange(1.05, 1.85) * scale;
        p.rot = randRange(0, Math.PI * 2.0);
        p.rotVel = randRange(-1.30, 1.30);

        const tone = randRange(0.86, 1.04);
        p.r = 0.46 * tone;
        p.g = 0.42 * tone;
        p.b = 0.37 * tone;
        p.opacity = randRange(0.20, 0.34);
        p.seed = Math.random();
        p.isGroundRing = true;
        p.curlLift = randRange(0.40, 0.95) * scale;
        p.floorY = floorBase;
        p.maxY = Math.max(0.08, oy) + randRange(0.35, 0.72) * scale;
      }
    } else {
      // Air-burst: crisp, fast-dissipating shockwave ash/condensation wisps
      const airWispCount = Math.min(96, Math.round(78 * clampInt * densityScale));
      for (let i = 0; i < airWispCount; i++) {
        const p = this._allocSlot(this._dust);
        const dir = sampleBurstDirection(true, 0.0);
        const speed = randRange(8.5, 20.5) * scale;
        const off = randRange(0.18, 0.72) * scale;

        p.active = true;
        p.x = ox + dir[0] * off;
        p.y = oy + dir[1] * off;
        p.z = oz + dir[2] * off;

        p.vx = dir[0] * speed;
        p.vy = dir[1] * speed;
        p.vz = dir[2] * speed;

        p.age = 0.0;
        p.life = randRange(0.75, 1.55);
        p.drag = randRange(2.30, 3.60);
        p.startRadius = randRange(0.26, 0.52) * scale;
        p.endRadius = randRange(1.15, 2.05) * scale;
        p.rot = randRange(0, Math.PI * 2.0);
        p.rotVel = randRange(-1.6, 1.6);

        const tone = randRange(0.75, 1.05);
        p.r = 0.38 * tone;
        p.g = 0.36 * tone;
        p.b = 0.34 * tone;
        p.opacity = randRange(0.16, 0.30);
        p.seed = Math.random();
        p.isGroundRing = false;
        p.curlLift = randRange(0.35, 0.95) * scale;
        p.floorY = -1e6;
        p.maxY = 1e6;
      }
    }

    // ------------------------------------------------------------------
    // Layer D: Ballistic Smoke-Tailed Ejecta Streamers (Starburst Tendrils)
    // ------------------------------------------------------------------
    const trailCount = Math.min(TRAIL_POOL, Math.round(64 * clampInt * densityScale));
    for (let i = 0; i < trailCount; i++) {
      const p = this._allocSlot(this._trails);
      const dir = sampleBurstDirection(airBurst, 0.42);
      const speed = randRange(14.0, 34.0) * scale;
      const off = randRange(0.18, 0.65) * scale;

      const sx = ox + dir[0] * off;
      const sy = Math.max(airBurst ? -1e6 : 0.14, oy + dir[1] * off);
      const sz = oz + dir[2] * off;

      p.active = true;
      p.x = sx;
      p.y = sy;
      p.z = sz;
      p.tailX = sx;
      p.tailY = sy;
      p.tailZ = sz;

      p.vx = dir[0] * speed;
      p.vy = dir[1] * speed + (airBurst ? 0.0 : randRange(1.4, 4.8) * scale);
      p.vz = dir[2] * speed;

      p.age = 0.0;
      p.life = randRange(1.10, 1.60);
      p.drag = randRange(0.90, 1.75);
      p.followRate = randRange(1.35, 2.35);
      p.tailLift = randRange(0.28, 0.75) * scale;
      p.baseWidth = randRange(0.11, 0.23) * scale;
      p.heat = randRange(1.00, 1.35);
      p.seed = Math.random();
      p.floorY = airBurst ? -1e6 : Math.max(0.04, oy);
    }

    this._recountActive();
  }

  _recountActive() {
    let sc = 0, dc = 0, uc = 0, tc = 0;
    for (let i = 0; i < SPARK_POOL; i++) if (this._sparks[i].active) sc++;
    for (let i = 0; i < DEBRIS_POOL; i++) if (this._debris[i].active) dc++;
    for (let i = 0; i < DUST_POOL; i++) if (this._dust[i].active) uc++;
    for (let i = 0; i < TRAIL_POOL; i++) if (this._trails[i].active) tc++;
    this._activeSparks = sc;
    this._activeDebris = dc;
    this._activeDust = uc;
    this._activeTrails = tc;
  }

  update(dt) {
    if (this._disposed || !Number.isFinite(dt) || dt <= 0) return;
    const step = Math.min(dt, 0.05);

    // ------------------------------------------------------------------
    // Update Layer A: Velocity-Stretched Incandescent Sparks
    // ------------------------------------------------------------------
    let activeSparks = 0;
    for (let i = 0; i < SPARK_POOL; i++) {
      const p = this._sparks[i];
      if (!p.active) continue;

      p.age += step;
      if (p.age >= p.life) {
        p.active = false;
        continue;
      }
      activeSparks++;

      const dragFactor = Math.exp(-p.drag * step);
      p.vx *= dragFactor;
      p.vy *= dragFactor;
      p.vz *= dragFactor;

      // Mild aerodynamic micro-flutter
      const phase = p.age * 11.0 + p.seed * 62.83;
      p.vx += Math.sin(phase) * p.flutter * step;
      p.vz += Math.cos(phase * 1.13) * p.flutter * step;

      p.vy += GRAVITY * step;

      p.x += p.vx * step;
      p.y += p.vy * step;
      p.z += p.vz * step;

      // Crisp ground skip/bounce with micro-scatter & brief impact spark flash
      if (p.y <= 0.02) {
        p.y = 0.02;
        if (p.vy < 0.0) {
          const impactSpeed = -p.vy;
          if (impactSpeed > 0.65) {
            p.vy = impactSpeed * p.restitution;
            const scatter = impactSpeed * 0.28;
            p.vx = p.vx * 0.74 + (Math.random() - 0.5) * scatter;
            p.vz = p.vz * 0.74 + (Math.random() - 0.5) * scatter;
            // Brief kinetic friction spark flare on concrete ricochet
            p.heat = Math.min(1.30, p.heat + Math.min(0.45, impactSpeed * 0.045));
          } else {
            p.vy = 0.0;
            const groundFric = Math.exp(-9.0 * step);
            p.vx *= groundFric;
            p.vz *= groundFric;
          }
        }
      }

      // Natural cooling: white-gold -> fiery orange -> deep crimson -> dead
      p.heat *= Math.exp(-p.coolRate * 1.45 * step);
    }
    this._activeSparks = activeSparks;

    // ------------------------------------------------------------------
    // Update Layer B: Tumbling 3D Faceted Shrapnel / Debris
    // ------------------------------------------------------------------
    let activeDebris = 0;
    for (let i = 0; i < DEBRIS_POOL; i++) {
      const p = this._debris[i];
      if (!p.active) continue;

      p.age += step;
      if (p.age >= p.life) {
        p.active = false;
        continue;
      }
      activeDebris++;

      const dragFactor = Math.exp(-p.drag * step);
      p.vx *= dragFactor;
      p.vy *= dragFactor;
      p.vz *= dragFactor;
      p.vy += GRAVITY * step;

      p.x += p.vx * step;
      p.y += p.vy * step;
      p.z += p.vz * step;

      // Integrate 3D angular velocity into orientation quaternion
      const halfDt = 0.5 * step;
      const dqX = ( p.wx * p.qw + p.wy * p.qz - p.wz * p.qy) * halfDt;
      const dqY = ( p.wy * p.qw + p.wz * p.qx - p.wx * p.qz) * halfDt;
      const dqZ = ( p.wz * p.qw + p.wx * p.qy - p.wy * p.qx) * halfDt;
      const dqW = (-p.wx * p.qx - p.wy * p.qy - p.wz * p.qz) * halfDt;

      p.qx += dqX;
      p.qy += dqY;
      p.qz += dqZ;
      p.qw += dqW;
      const qLen = Math.hypot(p.qx, p.qy, p.qz, p.qw) || 1.0;
      p.qx /= qLen;
      p.qy /= qLen;
      p.qz /= qLen;
      p.qw /= qLen;

      // Crisp tumbling ground bounce with realistic spin impulse & friction
      const floorH = p.baseScale * 0.42;
      if (p.y <= floorH) {
        p.y = floorH;
        if (p.vy < 0.0) {
          const impact = -p.vy;
          if (impact > 0.65) {
            p.vy = impact * p.restitution;
            p.vx *= 0.66;
            p.vz *= 0.66;
            p.wx = p.wx * 0.60 + p.vz * 2.5 + (Math.random() - 0.5) * impact * 1.6;
            p.wy = p.wy * 0.60 + (Math.random() - 0.5) * impact * 1.4;
            p.wz = p.wz * 0.60 - p.vx * 2.5 + (Math.random() - 0.5) * impact * 1.6;
          } else {
            p.vy = 0.0;
            const slideDamp = Math.exp(-8.5 * step);
            p.vx *= slideDamp;
            p.vz *= slideDamp;
            p.wx *= slideDamp;
            p.wy *= slideDamp;
            p.wz *= slideDamp;
          }
        }
      }

      // Hot edges cool rapidly to dark charred concrete/metal within ~0.45s
      p.heat *= Math.exp(-7.2 * step);
    }
    this._activeDebris = activeDebris;

    // ------------------------------------------------------------------
    // Update Layer C: Ground Mach-Stem Shockwave Dust Ring
    // ------------------------------------------------------------------
    let activeDust = 0;
    for (let i = 0; i < DUST_POOL; i++) {
      const p = this._dust[i];
      if (!p.active) continue;

      p.age += step;
      if (p.age >= p.life) {
        p.active = false;
        continue;
      }
      activeDust++;

      const dragFactor = Math.exp(-p.drag * step);
      p.vx *= dragFactor;
      p.vy *= dragFactor;
      p.vz *= dragFactor;

      if (p.isGroundRing) {
        // Gentle vortex curl upward as radial air drag brakes the Mach wall, hugging y = 0.08..0.85
        const horizSpeed = Math.hypot(p.vx, p.vz);
        const slowFactor = 1.0 / (1.0 + horizSpeed * 0.42);
        const heightHeadroom = Math.max(0.0, 1.0 - Math.max(0.0, p.y - p.floorY) / Math.max(0.25, p.maxY - p.floorY));
        p.vy += p.curlLift * slowFactor * heightHeadroom * step;
      } else {
        p.vy += p.curlLift * 0.45 * step;
      }

      p.x += p.vx * step;
      p.y += p.vy * step;
      p.z += p.vz * step;

      if (p.isGroundRing) {
        if (p.y < p.floorY + 0.04) {
          p.y = p.floorY + 0.04;
          if (p.vy < 0.0) p.vy *= -0.10;
        } else if (p.y > p.maxY) {
          p.y = p.maxY + (p.y - p.maxY) * Math.exp(-5.0 * step);
          p.vy *= Math.exp(-4.0 * step);
        }
      }

      p.rot += p.rotVel * step;
      p.rotVel *= Math.exp(-0.75 * step);
    }
    this._activeDust = activeDust;

    // ------------------------------------------------------------------
    // Update Layer D: Ballistic Smoke-Tailed Ejecta Streamers
    // ------------------------------------------------------------------
    let activeTrails = 0;
    for (let i = 0; i < TRAIL_POOL; i++) {
      const p = this._trails[i];
      if (!p.active) continue;

      p.age += step;
      if (p.age >= p.life) {
        p.active = false;
        continue;
      }
      activeTrails++;

      const dragFactor = Math.exp(-p.drag * step);
      p.vx *= dragFactor;
      p.vy *= dragFactor;
      p.vz *= dragFactor;
      p.vy += GRAVITY * step;

      p.x += p.vx * step;
      p.y += p.vy * step;
      p.z += p.vz * step;

      // Ground impact for low-angle ejecta fragments (skids & extinguishes rapidly)
      if (p.y <= p.floorY + 0.03) {
        p.y = p.floorY + 0.03;
        if (p.vy < 0.0) {
          p.vy = -p.vy * 0.16;
          p.vx *= 0.48;
          p.vz *= 0.48;
          p.heat *= 0.45;
        }
      }

      // Smoke wake trails smoothly behind the fragment with slight thermal buoyancy
      const follow = 1.0 - Math.exp(-p.followRate * step);
      p.tailX += (p.x - p.tailX) * follow;
      p.tailY += (p.y - p.tailY) * follow + p.tailLift * step;
      p.tailZ += (p.z - p.tailZ) * follow;
      if (p.tailY < p.floorY + 0.06) {
        p.tailY = p.floorY + 0.06;
      }

      // Brief glowing ember tip cools rapidly to dark soot within ~0.45s
      p.heat *= Math.exp(-7.5 * step);
    }
    this._activeTrails = activeTrails;
  }

  render(viewMat, projMat, camPos, lightInfo) {
    if (this._disposed) return;
    if (
      this._activeSparks === 0 &&
      this._activeDebris === 0 &&
      this._activeDust === 0 &&
      this._activeTrails === 0
    ) {
      return;
    }

    const gl = this.gl;

    // Resolve camera world position (extract from viewMat if not supplied)
    let cx = 0, cy = 0, cz = 0;
    if (camPos) {
      cx = camPos[0];
      cy = camPos[1];
      cz = camPos[2];
    } else if (viewMat) {
      const tx = viewMat[12], ty = viewMat[13], tz = viewMat[14];
      cx = -(viewMat[0] * tx + viewMat[1] * ty + viewMat[2] * tz);
      cy = -(viewMat[4] * tx + viewMat[5] * ty + viewMat[6] * tz);
      cz = -(viewMat[8] * tx + viewMat[9] * ty + viewMat[10] * tz);
    }

    // Resolve dynamic fireball light (gracefully handles null or zero intensity)
    const lightIntensity = lightInfo && Number.isFinite(lightInfo.intensity) && lightInfo.intensity > 0
      ? lightInfo.intensity
      : 0.0;
    const lx = lightInfo && lightInfo.pos ? lightInfo.pos[0] : 0.0;
    const ly = lightInfo && lightInfo.pos ? lightInfo.pos[1] : 0.0;
    const lz = lightInfo && lightInfo.pos ? lightInfo.pos[2] : 0.0;
    const lr = lightInfo && lightInfo.color ? lightInfo.color[0] : 1.0;
    const lg = lightInfo && lightInfo.color ? lightInfo.color[1] : 0.55;
    const lb = lightInfo && lightInfo.color ? lightInfo.color[2] : 0.18;

    // Extract viewport aspect ratio from projection matrix
    const aspect = projMat && Math.abs(projMat[0]) > 1e-6
      ? Math.abs(projMat[5] / projMat[0])
      : 1.0;

    // Save GL state to restore cleanly after rendering
    const prevBlend = gl.isEnabled(gl.BLEND);
    const prevDepthTest = gl.isEnabled(gl.DEPTH_TEST);
    const prevCullFace = gl.isEnabled(gl.CULL_FACE);
    const prevDepthMask = gl.getParameter(gl.DEPTH_WRITEMASK);
    const prevSrcRgb = gl.getParameter(gl.BLEND_SRC_RGB);
    const prevDstRgb = gl.getParameter(gl.BLEND_DST_RGB);
    const prevSrcAlpha = gl.getParameter(gl.BLEND_SRC_ALPHA);
    const prevDstAlpha = gl.getParameter(gl.BLEND_DST_ALPHA);
    const prevCullMode = gl.getParameter(gl.CULL_FACE_MODE);
    const prevProgram = gl.getParameter(gl.CURRENT_PROGRAM);
    const prevVao = gl.getParameter(gl.VERTEX_ARRAY_BINDING);

    gl.enable(gl.DEPTH_TEST);

    // ------------------------------------------------------------------
    // Pass 1: Opaque Tumbling 3D Faceted Shrapnel Debris (writes depth)
    // ------------------------------------------------------------------
    if (this._activeDebris > 0) {
      let count = 0;
      const out = this._debrisInstanceData;
      for (let i = 0; i < DEBRIS_POOL; i++) {
        const p = this._debris[i];
        if (!p.active) continue;
        const ageNorm = p.age / p.life;
        // Smooth shrink-out over final 20% of lifetime so opaque chunks vanish without popping
        const shrink = ageNorm > 0.80 ? Math.max(0.0, 1.0 - (ageNorm - 0.80) * 5.0) : 1.0;
        const curScale = p.baseScale * shrink;
        if (curScale <= 1e-4) continue;

        const base = count * DEBRIS_FLOATS;
        out[base] = p.x;
        out[base + 1] = p.y;
        out[base + 2] = p.z;
        out[base + 3] = p.qx;
        out[base + 4] = p.qy;
        out[base + 5] = p.qz;
        out[base + 6] = p.qw;
        out[base + 7] = curScale;
        out[base + 8] = p.heat;
        out[base + 9] = shrink;
        out[base + 10] = p.seed;
        count++;
      }

      if (count > 0) {
        gl.disable(gl.BLEND);
        gl.depthMask(true);
        gl.enable(gl.CULL_FACE);
        gl.cullFace(gl.BACK);

        gl.useProgram(this._debrisProg);
        gl.uniformMatrix4fv(this._debrisLocs.uView, false, viewMat);
        gl.uniformMatrix4fv(this._debrisLocs.uProj, false, projMat);
        gl.uniform3f(this._debrisLocs.uCamPos, cx, cy, cz);
        gl.uniform3f(this._debrisLocs.uLightPos, lx, ly, lz);
        gl.uniform3f(this._debrisLocs.uLightColor, lr, lg, lb);
        gl.uniform1f(this._debrisLocs.uLightIntensity, lightIntensity);

        gl.bindBuffer(gl.ARRAY_BUFFER, this._debrisInstanceVbo);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, out.subarray(0, count * DEBRIS_FLOATS));

        gl.bindVertexArray(this._debrisVao);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, this._debrisMeshVertCount, count);
      }
    }

    // ------------------------------------------------------------------
    // Pass 2: Ground Mach-Stem Shockwave Dust Ring (alpha blend)
    // ------------------------------------------------------------------
    if (this._activeDust > 0) {
      let count = 0;
      for (let i = 0; i < DUST_POOL; i++) {
        const p = this._dust[i];
        if (!p.active) continue;
        const dx = p.x - cx;
        const dy = p.y - cy;
        const dz = p.z - cz;
        this._dustSortIndices[count] = i;
        this._dustSortDistSq[count] = dx * dx + dy * dy + dz * dz;
        count++;
      }

      // Insertion sort back-to-front (fast & zero-allocation for <= 180 puffs)
      for (let i = 1; i < count; i++) {
        const keyIdx = this._dustSortIndices[i];
        const keyDist = this._dustSortDistSq[i];
        let j = i - 1;
        while (j >= 0 && this._dustSortDistSq[j] < keyDist) {
          this._dustSortIndices[j + 1] = this._dustSortIndices[j];
          this._dustSortDistSq[j + 1] = this._dustSortDistSq[j];
          j--;
        }
        this._dustSortIndices[j + 1] = keyIdx;
        this._dustSortDistSq[j + 1] = keyDist;
      }

      const out = this._dustInstanceData;
      for (let i = 0; i < count; i++) {
        const p = this._dust[this._dustSortIndices[i]];
        const ageNorm = Math.min(1.0, p.age / p.life);
        // Fast initial billow expansion tapering smoothly
        const grow = 1.0 - Math.pow(1.0 - ageNorm, 2.4);
        const radius = p.startRadius + (p.endRadius - p.startRadius) * grow;

        const base = i * DUST_FLOATS;
        out[base] = p.x;
        out[base + 1] = p.y;
        out[base + 2] = p.z;
        out[base + 3] = radius;
        out[base + 4] = p.rot;
        out[base + 5] = ageNorm;
        out[base + 6] = p.seed;
        out[base + 7] = p.r;
        out[base + 8] = p.g;
        out[base + 9] = p.b;
        out[base + 10] = p.opacity;
      }

      if (count > 0) {
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.depthMask(false);
        gl.disable(gl.CULL_FACE);

        gl.useProgram(this._dustProg);
        gl.uniformMatrix4fv(this._dustLocs.uView, false, viewMat);
        gl.uniformMatrix4fv(this._dustLocs.uProj, false, projMat);
        gl.uniform3f(this._dustLocs.uLightPos, lx, ly, lz);
        gl.uniform3f(this._dustLocs.uLightColor, lr, lg, lb);
        gl.uniform1f(this._dustLocs.uLightIntensity, lightIntensity);

        gl.bindBuffer(gl.ARRAY_BUFFER, this._dustInstanceVbo);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, out.subarray(0, count * DUST_FLOATS));

        gl.bindVertexArray(this._dustVao);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, count);
      }
    }

    // ------------------------------------------------------------------
    // Pass 3: Ballistic Smoke-Tailed Ejecta Streamers (alpha blend)
    // ------------------------------------------------------------------
    if (this._activeTrails > 0) {
      let count = 0;
      for (let i = 0; i < TRAIL_POOL; i++) {
        const p = this._trails[i];
        if (!p.active) continue;
        const mx = (p.x + p.tailX) * 0.5 - cx;
        const my = (p.y + p.tailY) * 0.5 - cy;
        const mz = (p.z + p.tailZ) * 0.5 - cz;
        this._trailSortIndices[count] = i;
        this._trailSortDistSq[count] = mx * mx + my * my + mz * mz;
        count++;
      }

      // Back-to-front insertion sort for <= 72 streamers
      for (let i = 1; i < count; i++) {
        const keyIdx = this._trailSortIndices[i];
        const keyDist = this._trailSortDistSq[i];
        let j = i - 1;
        while (j >= 0 && this._trailSortDistSq[j] < keyDist) {
          this._trailSortIndices[j + 1] = this._trailSortIndices[j];
          this._trailSortDistSq[j + 1] = this._trailSortDistSq[j];
          j--;
        }
        this._trailSortIndices[j + 1] = keyIdx;
        this._trailSortDistSq[j + 1] = keyDist;
      }

      const out = this._trailInstanceData;
      for (let i = 0; i < count; i++) {
        const p = this._trails[this._trailSortIndices[i]];
        const base = i * TRAIL_FLOATS;
        out[base] = p.x;
        out[base + 1] = p.y;
        out[base + 2] = p.z;
        out[base + 3] = p.tailX;
        out[base + 4] = p.tailY;
        out[base + 5] = p.tailZ;
        out[base + 6] = Math.min(1.0, p.age / p.life);
        out[base + 7] = p.heat;
        out[base + 8] = p.baseWidth;
        out[base + 9] = p.seed;
      }

      if (count > 0) {
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.depthMask(false);
        gl.disable(gl.CULL_FACE);

        gl.useProgram(this._trailProg);
        gl.uniformMatrix4fv(this._trailLocs.uView, false, viewMat);
        gl.uniformMatrix4fv(this._trailLocs.uProj, false, projMat);
        gl.uniform3f(this._trailLocs.uCamPos, cx, cy, cz);
        gl.uniform3f(this._trailLocs.uLightPos, lx, ly, lz);
        gl.uniform3f(this._trailLocs.uLightColor, lr, lg, lb);
        gl.uniform1f(this._trailLocs.uLightIntensity, lightIntensity);

        gl.bindBuffer(gl.ARRAY_BUFFER, this._trailInstanceVbo);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, out.subarray(0, count * TRAIL_FLOATS));

        gl.bindVertexArray(this._trailVao);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, count);
      }
    }

    // ------------------------------------------------------------------
    // Pass 4: Velocity-Stretched Incandescent Sparks (additive glow)
    // ------------------------------------------------------------------
    if (this._activeSparks > 0) {
      let count = 0;
      const out = this._sparkInstanceData;
      for (let i = 0; i < SPARK_POOL; i++) {
        const p = this._sparks[i];
        if (!p.active) continue;
        const base = count * SPARK_FLOATS;
        out[base] = p.x;
        out[base + 1] = p.y;
        out[base + 2] = p.z;
        out[base + 3] = p.vx;
        out[base + 4] = p.vy;
        out[base + 5] = p.vz;
        out[base + 6] = Math.min(1.0, p.age / p.life);
        out[base + 7] = p.heat;
        out[base + 8] = p.size;
        out[base + 9] = p.seed;
        count++;
      }

      if (count > 0) {
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
        gl.depthMask(false);
        gl.disable(gl.CULL_FACE);

        gl.useProgram(this._sparkProg);
        gl.uniformMatrix4fv(this._sparkLocs.uView, false, viewMat);
        gl.uniformMatrix4fv(this._sparkLocs.uProj, false, projMat);
        gl.uniform1f(this._sparkLocs.uAspect, aspect);

        gl.bindBuffer(gl.ARRAY_BUFFER, this._sparkInstanceVbo);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, out.subarray(0, count * SPARK_FLOATS));

        gl.bindVertexArray(this._sparkVao);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, count);
      }
    }

    // Restore previous GL state cleanly
    gl.bindVertexArray(prevVao);
    gl.useProgram(prevProgram);
    gl.depthMask(prevDepthMask);
    gl.blendFuncSeparate(prevSrcRgb, prevDstRgb, prevSrcAlpha, prevDstAlpha);
    gl.cullFace(prevCullMode);
    if (prevBlend) gl.enable(gl.BLEND); else gl.disable(gl.BLEND);
    if (prevDepthTest) gl.enable(gl.DEPTH_TEST); else gl.disable(gl.DEPTH_TEST);
    if (prevCullFace) gl.enable(gl.CULL_FACE); else gl.disable(gl.CULL_FACE);
  }

  getActiveCount() {
    return this._activeSparks + this._activeDebris + this._activeDust + this._activeTrails;
  }

  clear() {
    for (let i = 0; i < SPARK_POOL; i++) this._sparks[i].active = false;
    for (let i = 0; i < DEBRIS_POOL; i++) this._debris[i].active = false;
    for (let i = 0; i < DUST_POOL; i++) this._dust[i].active = false;
    for (let i = 0; i < TRAIL_POOL; i++) this._trails[i].active = false;
    this._activeSparks = 0;
    this._activeDebris = 0;
    this._activeDust = 0;
    this._activeTrails = 0;
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    const gl = this.gl;

    this.clear();

    if (this._sparkVao) gl.deleteVertexArray(this._sparkVao);
    if (this._debrisVao) gl.deleteVertexArray(this._debrisVao);
    if (this._dustVao) gl.deleteVertexArray(this._dustVao);
    if (this._trailVao) gl.deleteVertexArray(this._trailVao);

    if (this._quadVbo) gl.deleteBuffer(this._quadVbo);
    if (this._debrisMeshVbo) gl.deleteBuffer(this._debrisMeshVbo);
    if (this._sparkInstanceVbo) gl.deleteBuffer(this._sparkInstanceVbo);
    if (this._debrisInstanceVbo) gl.deleteBuffer(this._debrisInstanceVbo);
    if (this._dustInstanceVbo) gl.deleteBuffer(this._dustInstanceVbo);
    if (this._trailInstanceVbo) gl.deleteBuffer(this._trailInstanceVbo);

    if (this._sparkProg) gl.deleteProgram(this._sparkProg);
    if (this._debrisProg) gl.deleteProgram(this._debrisProg);
    if (this._dustProg) gl.deleteProgram(this._dustProg);
    if (this._trailProg) gl.deleteProgram(this._trailProg);

    this._sparkVao = this._debrisVao = this._dustVao = this._trailVao = null;
    this._quadVbo = this._debrisMeshVbo = null;
    this._sparkInstanceVbo = this._debrisInstanceVbo = this._dustInstanceVbo = this._trailInstanceVbo = null;
    this._sparkProg = this._debrisProg = this._dustProg = this._trailProg = null;
  }
}
