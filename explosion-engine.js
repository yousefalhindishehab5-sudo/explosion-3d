/**
 * ExplosionSystem — Reusable, zero-dependency WebGL2 3D realistic explosion engine.
 *
 * Drop-in usage in any WebGL2 3D game:
 *   import { ExplosionSystem } from './explosion-engine.js';
 *
 *   const explosions = new ExplosionSystem(gl);
 *   explosions.trigger([0, 0, 0], { scale: 1.0, intensity: 1.0, airBurst: false });
 *
 *   // In your game loop:
 *   explosions.update(dt);
 *   const blastLight = explosions.getPrimaryLight(); // optional: feed into your world shaders
 *   const shake = explosions.getCameraShake(dt);     // optional: offset your camera
 *   // ... render your opaque 3D world ...
 *   explosions.render(viewMat, projMat, camPos);
 */

import {
  VOLUMETRIC_VERT, VOLUMETRIC_FRAG,
  SHOCKWAVE_VERT, SHOCKWAVE_FRAG,
  FLASH_VERT, FLASH_FRAG,
  GROUND_VERT, GROUND_FRAG,
  POST_VERT, POST_FRAG
} from './explosion-shaders.js';

import {
  Vec3,
  Mat4,
  CameraShake,
  ExplosionParticles
} from './explosion-particles.js';

export { Vec3, Mat4, CameraShake, ExplosionParticles };

// ============================================================================
// WebGL2 Helpers & Procedural Geometry
// ============================================================================

function compileShader(gl, type, source, label) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(shader);
    gl.deleteShader(shader);
    throw new Error(`[ExplosionSystem] Failed compiling ${label}: ${info}`);
  }
  return shader;
}

function createProgram(gl, vertSrc, fragSrc, label) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vertSrc, `${label}.vert`);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fragSrc, `${label}.frag`);
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const info = gl.getProgramInfoLog(prog);
    gl.deleteProgram(prog);
    throw new Error(`[ExplosionSystem] Failed linking ${label}: ${info}`);
  }
  return prog;
}

function createNoise3DTexture(gl, size = 32) {
  // Deterministic 32x32x32 seamless RGBA8 3D value-noise texture.
  // Hardware trilinear filtering replaces 8-corner software hashes for a ~10x mobile GPU speedup.
  const data = new Uint8Array(size * size * size * 4);
  let state = 0x13579bdf;
  const nextByte = () => {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return (state >>> 24) & 0xff;
  };
  for (let i = 0; i < data.length; i++) {
    data[i] = nextByte();
  }

  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_3D, tex);
  gl.texImage3D(
    gl.TEXTURE_3D,
    0,
    gl.RGBA8,
    size,
    size,
    size,
    0,
    gl.RGBA,
    gl.UNSIGNED_BYTE,
    data
  );
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_S, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_T, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_R, gl.REPEAT);
  gl.bindTexture(gl.TEXTURE_3D, null);
  return tex;
}

function createUnitCubeMesh(gl) {
  // 12 triangles (36 vertices), counter-clockwise outward winding, bounds [-1, 1]^3
  const verts = new Float32Array([
    // +Z front
    -1, -1,  1,   1, -1,  1,   1,  1,  1,
    -1, -1,  1,   1,  1,  1,  -1,  1,  1,
    // -Z back
     1, -1, -1,  -1, -1, -1,  -1,  1, -1,
     1, -1, -1,  -1,  1, -1,   1,  1, -1,
    // +X right
     1, -1,  1,   1, -1, -1,   1,  1, -1,
     1, -1,  1,   1,  1, -1,   1,  1,  1,
    // -X left
    -1, -1, -1,  -1, -1,  1,  -1,  1,  1,
    -1, -1, -1,  -1,  1,  1,  -1,  1, -1,
    // +Y top
    -1,  1,  1,   1,  1,  1,   1,  1, -1,
    -1,  1,  1,   1,  1, -1,  -1,  1, -1,
    // -Y bottom
    -1, -1, -1,   1, -1, -1,   1, -1,  1,
    -1, -1, -1,   1, -1,  1,  -1, -1,  1,
  ]);
  const vao = gl.createVertexArray();
  const vbo = gl.createBuffer();
  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);
  return { vao, vbo, count: 36 };
}

function createUnitSphereMesh(gl, stacks = 22, slices = 32) {
  const positions = [];
  const indices = [];
  for (let i = 0; i <= stacks; i++) {
    const v = i / stacks;
    const phi = v * Math.PI;
    const sinPhi = Math.sin(phi);
    const cosPhi = Math.cos(phi);
    for (let j = 0; j <= slices; j++) {
      const u = j / slices;
      const theta = u * Math.PI * 2;
      const x = sinPhi * Math.cos(theta);
      const y = cosPhi;
      const z = sinPhi * Math.sin(theta);
      // Position and normal are identical on unit sphere
      positions.push(x, y, z, x, y, z);
    }
  }
  const stride = slices + 1;
  for (let i = 0; i < stacks; i++) {
    for (let j = 0; j < slices; j++) {
      const a = i * stride + j;
      const b = a + stride;
      indices.push(a, b, a + 1);
      indices.push(b, b + 1, a + 1);
    }
  }
  const vao = gl.createVertexArray();
  const vbo = gl.createBuffer();
  const ebo = gl.createBuffer();
  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(positions), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0);
  gl.enableVertexAttribArray(1);
  gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ebo);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(indices), gl.STATIC_DRAW);
  gl.bindVertexArray(null);
  return { vao, vbo, ebo, count: indices.length };
}

function createBillboardQuadMesh(gl) {
  const verts = new Float32Array([
    -1, -1,   1, -1,   1,  1,
    -1, -1,   1,  1,  -1,  1
  ]);
  const vao = gl.createVertexArray();
  const vbo = gl.createBuffer();
  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);
  return { vao, vbo, count: 6 };
}

function createGroundMesh(gl, halfSize = 90) {
  const s = halfSize;
  const verts = new Float32Array([
    -s, 0, -s,  -s, 0,  s,   s, 0,  s,
    -s, 0, -s,   s, 0,  s,   s, 0, -s
  ]);
  const vao = gl.createVertexArray();
  const vbo = gl.createBuffer();
  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);
  return { vao, vbo, count: 6 };
}

// Project world position into screen UV [0, 1] for post-process shockwave center
function projectToUV(worldPos, viewMat, projMat) {
  const x = worldPos[0], y = worldPos[1], z = worldPos[2];
  const vx = viewMat[0] * x + viewMat[4] * y + viewMat[8] * z + viewMat[12];
  const vy = viewMat[1] * x + viewMat[5] * y + viewMat[9] * z + viewMat[13];
  const vz = viewMat[2] * x + viewMat[6] * y + viewMat[10] * z + viewMat[14];
  const vw = viewMat[3] * x + viewMat[7] * y + viewMat[11] * z + viewMat[15];

  const cx = projMat[0] * vx + projMat[4] * vy + projMat[8] * vz + projMat[12] * vw;
  const cy = projMat[1] * vx + projMat[5] * vy + projMat[9] * vz + projMat[13] * vw;
  const cw = projMat[3] * vx + projMat[7] * vy + projMat[11] * vz + projMat[15] * vw;

  if (cw <= 0.001) {
    return [0.5, 0.5, false];
  }
  return [(cx / cw) * 0.5 + 0.5, (cy / cw) * 0.5 + 0.5, true];
}

// ============================================================================
// Main Reusable ExplosionSystem Class
// ============================================================================

export class ExplosionSystem {
  constructor(gl, options = {}) {
    this.gl = gl;
    this.explosions = [];
    this.particles = new ExplosionParticles(gl);
    this.shake = new CameraShake();
    this._quality = 0.5;
    this.setQuality(options.quality ?? 'balanced');

    // Persistent scorch decal from the most recent ground blast
    this.scorch = {
      pos: Vec3.create(0, 0, 0),
      radius: 0.0,
      alpha: 0.0,
      emberGlow: 0.0
    };

    // Scratch matrices
    this._modelMat = Mat4.create();
    this._invModelMat = Mat4.create();

    // Compile shader programs
    this._volProg = createProgram(gl, VOLUMETRIC_VERT, VOLUMETRIC_FRAG, 'Volumetric');
    this._shockProg = createProgram(gl, SHOCKWAVE_VERT, SHOCKWAVE_FRAG, 'Shockwave');
    this._flashProg = createProgram(gl, FLASH_VERT, FLASH_FRAG, 'Flash');
    this._groundProg = createProgram(gl, GROUND_VERT, GROUND_FRAG, 'Ground');
    this._postProg = createProgram(gl, POST_VERT, POST_FRAG, 'Post');

    // Cache uniform locations
    this._volLoc = {
      uModel: gl.getUniformLocation(this._volProg, 'uModel'),
      uInvModel: gl.getUniformLocation(this._volProg, 'uInvModel'),
      uView: gl.getUniformLocation(this._volProg, 'uView'),
      uProj: gl.getUniformLocation(this._volProg, 'uProj'),
      uCamPos: gl.getUniformLocation(this._volProg, 'uCamPos'),
      uTime: gl.getUniformLocation(this._volProg, 'uTime'),
      uDuration: gl.getUniformLocation(this._volProg, 'uDuration'),
      uSeed: gl.getUniformLocation(this._volProg, 'uSeed'),
      uScale: gl.getUniformLocation(this._volProg, 'uScale'),
      uAirBurst: gl.getUniformLocation(this._volProg, 'uAirBurst'),
      uQuality: gl.getUniformLocation(this._volProg, 'uQuality'),
      uNoiseTex: gl.getUniformLocation(this._volProg, 'uNoiseTex')
    };

    this._shockLoc = {
      uModel: gl.getUniformLocation(this._shockProg, 'uModel'),
      uView: gl.getUniformLocation(this._shockProg, 'uView'),
      uProj: gl.getUniformLocation(this._shockProg, 'uProj'),
      uCamPos: gl.getUniformLocation(this._shockProg, 'uCamPos'),
      uProgress: gl.getUniformLocation(this._shockProg, 'uProgress'),
      uIntensity: gl.getUniformLocation(this._shockProg, 'uIntensity')
    };

    this._flashLoc = {
      uView: gl.getUniformLocation(this._flashProg, 'uView'),
      uProj: gl.getUniformLocation(this._flashProg, 'uProj'),
      uCenter: gl.getUniformLocation(this._flashProg, 'uCenter'),
      uSize: gl.getUniformLocation(this._flashProg, 'uSize'),
      uIntensity: gl.getUniformLocation(this._flashProg, 'uIntensity'),
      uColor: gl.getUniformLocation(this._flashProg, 'uColor')
    };

    this._groundLoc = {
      uView: gl.getUniformLocation(this._groundProg, 'uView'),
      uProj: gl.getUniformLocation(this._groundProg, 'uProj'),
      uCamPos: gl.getUniformLocation(this._groundProg, 'uCamPos'),
      uLightPos: gl.getUniformLocation(this._groundProg, 'uLightPos'),
      uLightColor: gl.getUniformLocation(this._groundProg, 'uLightColor'),
      uLightIntensity: gl.getUniformLocation(this._groundProg, 'uLightIntensity'),
      uScorchPos: gl.getUniformLocation(this._groundProg, 'uScorchPos'),
      uScorchRadius: gl.getUniformLocation(this._groundProg, 'uScorchRadius'),
      uScorchAlpha: gl.getUniformLocation(this._groundProg, 'uScorchAlpha'),
      uEmberGlow: gl.getUniformLocation(this._groundProg, 'uEmberGlow')
    };

    this._postLoc = {
      uSceneTex: gl.getUniformLocation(this._postProg, 'uSceneTex'),
      uTexelSize: gl.getUniformLocation(this._postProg, 'uTexelSize'),
      uShockCenter: gl.getUniformLocation(this._postProg, 'uShockCenter'),
      uShockRadius: gl.getUniformLocation(this._postProg, 'uShockRadius'),
      uShockStrength: gl.getUniformLocation(this._postProg, 'uShockStrength'),
      uFlash: gl.getUniformLocation(this._postProg, 'uFlash'),
      uQuality: gl.getUniformLocation(this._postProg, 'uQuality')
    };

    // Geometry buffers & hardware 3D noise volume
    this._noise3DTex = createNoise3DTexture(gl, 32);
    this._cube = createUnitCubeMesh(gl);
    this._sphere = createUnitSphereMesh(gl, 22, 32);
    this._quad = createBillboardQuadMesh(gl);
    this._ground = createGroundMesh(gl, 90);
    this._emptyVao = gl.createVertexArray();

    // HDR offscreen render target for bloom + shockwave refraction + ACES filmic pass
    this._hdrExt = gl.getExtension('EXT_color_buffer_float');
    this._fbo = null;
    this._colorTex = null;
    this._depthRbo = null;
    this._fboWidth = 0;
    this._fboHeight = 0;
    this._isHDR = false;
  }

  /**
   * Set visual quality preset ('tablet' | 'balanced' | 'high') or numeric 0..1.
   */
  setQuality(quality) {
    if (typeof quality === 'string') {
      const q = quality.toLowerCase();
      if (q === 'tablet' || q === 'low' || q === 'fast') this._quality = 0.0;
      else if (q === 'high' || q === 'ultra') this._quality = 1.0;
      else this._quality = 0.5;
    } else if (typeof quality === 'number' && Number.isFinite(quality)) {
      this._quality = Math.max(0.0, Math.min(1.0, quality));
    }
  }

  getQuality() {
    return this._quality;
  }

  /**
   * Spawn a realistic 3D explosion at `origin = [x, y, z]`.
   * @param {number[]} origin World position [x, y, z]
   * @param {object} [options]
   * @param {number} [options.scale=1.0] Physical scale multiplier
   * @param {number} [options.intensity=1.0] Light, spark, and shake multiplier
   * @param {number} [options.duration=2.6] Short explosion lifespan in seconds
   * @param {boolean} [options.airBurst=false] True for spherical mid-air burst, false for ground detonation
   * @param {number[]} [options.cameraPos] Optional camera position for distance-attenuated camera shake
   */
  trigger(origin = [0, 0, 0], options = {}) {
    const scale = options.scale ?? 1.0;
    const intensity = options.intensity ?? 1.0;
    const duration = options.duration ?? 2.6;
    const airBurst = Boolean(options.airBurst);
    const seed = options.seed ?? (Math.random() * 100.0 + 1.0);

    const pos = Vec3.create(
      origin[0] ?? 0,
      airBurst ? (origin[1] ?? 3.2) : Math.max(0.0, origin[1] ?? 0.0),
      origin[2] ?? 0
    );

    const blast = {
      pos,
      scale,
      intensity,
      duration,
      airBurst,
      seed,
      age: 0.0,
      shockDuration: Math.min(0.55, duration * 0.24)
    };
    this.explosions.push(blast);

    // Emit ballistic sparks, tumbling 3D shrapnel debris, and Mach ground dust
    const emitOrigin = [pos[0], airBurst ? pos[1] : pos[1] + 0.25 * scale, pos[2]];
    const densityScale = options.densityScale ?? (0.58 + 0.42 * this._quality);
    this.particles.emit(emitOrigin, { scale, intensity, airBurst, densityScale });

    // Apply ground scorch crater + hot ember bed for ground blasts
    if (!airBurst) {
      this.scorch.pos[0] = pos[0];
      this.scorch.pos[1] = 0.0;
      this.scorch.pos[2] = pos[2];
      this.scorch.radius = 2.65 * scale;
      this.scorch.alpha = 0.94;
      this.scorch.emberGlow = 1.0;
    }

    // Distance-attenuated camera concussion shake
    let distFactor = 1.0;
    if (options.cameraPos) {
      const dx = options.cameraPos[0] - pos[0];
      const dy = options.cameraPos[1] - pos[1];
      const dz = options.cameraPos[2] - pos[2];
      const dist = Math.hypot(dx, dy, dz);
      distFactor = Math.min(1.3, 12.0 / Math.max(4.0, dist));
    }
    this.shake.addTrauma(0.68 * Math.sqrt(scale) * intensity * distFactor);

    return blast;
  }

  /**
   * Advance all active explosions, scorch ember cooling, and particle physics.
   * @param {number} dt Delta time in seconds
   */
  update(dt) {
    const clampedDt = Math.min(Math.max(dt, 0.0), 0.05);

    for (let i = this.explosions.length - 1; i >= 0; i--) {
      const e = this.explosions[i];
      e.age += clampedDt;
      if (e.age >= e.duration) {
        this.explosions.splice(i, 1);
      }
    }

    // Cool ground crater embers over ~4.5 seconds, fade scorch very slowly
    if (this.scorch.emberGlow > 0.001) {
      this.scorch.emberGlow *= Math.exp(-clampedDt * 0.72);
    } else {
      this.scorch.emberGlow = 0.0;
    }
    if (this.scorch.alpha > 0.001 && this.explosions.length === 0) {
      this.scorch.alpha = Math.max(0.0, this.scorch.alpha - clampedDt * 0.015);
    }

    this.particles.update(clampedDt);
  }

  /**
   * Returns damped camera concussion shake offset & roll for the current frame.
   */
  getCameraShake(dt) {
    return this.shake.update(Math.min(Math.max(dt, 0.0), 0.05));
  }

  /**
   * Computes the brightest dynamic point light produced by active explosions.
   * Feed this into your game's environment/character shaders for realistic blast lighting!
   */
  getPrimaryLight() {
    let best = null;
    let bestIntensity = 0.0;

    for (let i = 0; i < this.explosions.length; i++) {
      const e = this.explosions[i];
      const p = Math.min(1.0, e.age / e.duration);
      // Violent white-hot flash followed by warm flickering orange fireball glow
      const flash = Math.exp(-p * 20.0) * 2.2;
      const fire = Math.exp(-p * 3.8) * (0.86 + 0.14 * Math.sin(e.age * 37.0 + e.seed * 7.0));
      const intensity = (flash + fire) * 26.0 * e.intensity * (e.scale * e.scale);
      if (intensity > bestIntensity) {
        bestIntensity = intensity;
        const riseY = e.airBurst ? (e.pos[1] + p * 0.6 * e.scale) : (e.pos[1] + (0.65 + 1.8 * Math.pow(p, 0.65)) * e.scale);
        // Color shifts from blinding warm-white -> fiery gold-orange -> deep ember red
        const cool = Math.min(1.0, p * 2.2);
        const r = 1.0;
        const g = 0.94 - 0.56 * cool;
        const b = Math.max(0.04, 0.82 - 0.88 * cool);
        best = {
          pos: [e.pos[0], riseY, e.pos[2]],
          color: [r, g, b],
          intensity
        };
      }
    }

    return best || { pos: [0, 1, 0], color: [1.0, 0.5, 0.1], intensity: 0.0 };
  }

  /**
   * Optional helper to draw the built-in weathered concrete test ground with blast scorch & GGX firelight.
   */
  renderGround(viewMat, projMat, camPos) {
    const gl = this.gl;
    const light = this.getPrimaryLight();

    gl.disable(gl.BLEND);
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    gl.disable(gl.CULL_FACE);

    gl.useProgram(this._groundProg);
    gl.uniformMatrix4fv(this._groundLoc.uView, false, viewMat);
    gl.uniformMatrix4fv(this._groundLoc.uProj, false, projMat);
    gl.uniform3f(this._groundLoc.uCamPos, camPos[0], camPos[1], camPos[2]);
    gl.uniform3f(this._groundLoc.uLightPos, light.pos[0], light.pos[1], light.pos[2]);
    gl.uniform3f(this._groundLoc.uLightColor, light.color[0], light.color[1], light.color[2]);
    gl.uniform1f(this._groundLoc.uLightIntensity, light.intensity);
    gl.uniform3f(this._groundLoc.uScorchPos, this.scorch.pos[0], this.scorch.pos[1], this.scorch.pos[2]);
    gl.uniform1f(this._groundLoc.uScorchRadius, this.scorch.radius);
    gl.uniform1f(this._groundLoc.uScorchAlpha, this.scorch.alpha);
    gl.uniform1f(this._groundLoc.uEmberGlow, this.scorch.emberGlow);

    gl.bindVertexArray(this._ground.vao);
    gl.drawArrays(gl.TRIANGLES, 0, this._ground.count);
    gl.bindVertexArray(null);
  }

  /**
   * Render all 3D explosion layers (volumetric fireball/smoke, debris, dust, shockwave, flash, sparks).
   * Call this right after rendering your game's opaque world geometry.
   */
  render(viewMat, projMat, camPos) {
    const gl = this.gl;
    const light = this.getPrimaryLight();

    // Sort active volumetric explosions back-to-front relative to camera
    const sorted = this.explosions.length > 1
      ? [...this.explosions].sort((a, b) => {
          const da = (a.pos[0] - camPos[0]) ** 2 + (a.pos[1] - camPos[1]) ** 2 + (a.pos[2] - camPos[2]) ** 2;
          const db = (b.pos[0] - camPos[0]) ** 2 + (b.pos[1] - camPos[1]) ** 2 + (b.pos[2] - camPos[2]) ** 2;
          return db - da;
        })
      : this.explosions;

    // ------------------------------------------------------------------------
    // 1. Volumetric Raymarched Fireball & Rising Billowing Smoke Plumes
    //    Premultiplied alpha, back-face culled (FRONT culled) so camera can enter volume
    // ------------------------------------------------------------------------
    if (sorted.length > 0) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.enable(gl.DEPTH_TEST);
      gl.depthMask(false);
      gl.enable(gl.CULL_FACE);
      gl.cullFace(gl.FRONT);

      gl.useProgram(this._volProg);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_3D, this._noise3DTex);
      gl.uniform1i(this._volLoc.uNoiseTex, 0);
      gl.uniform1f(this._volLoc.uQuality, this._quality);
      gl.uniformMatrix4fv(this._volLoc.uView, false, viewMat);
      gl.uniformMatrix4fv(this._volLoc.uProj, false, projMat);
      gl.uniform3f(this._volLoc.uCamPos, camPos[0], camPos[1], camPos[2]);
      gl.bindVertexArray(this._cube.vao);

      for (let i = 0; i < sorted.length; i++) {
        const e = sorted[i];
        const halfExtent = e.scale * 3.85;
        // Ground blast: cube bottom sits just above y = 0 to prevent z-fighting with ground plane
        const centerY = e.airBurst ? e.pos[1] : (e.pos[1] + halfExtent + 0.02);

        Mat4.fromTranslationScale(
          this._modelMat,
          e.pos[0], centerY, e.pos[2],
          halfExtent, halfExtent, halfExtent
        );
        Mat4.invert(this._invModelMat, this._modelMat);

        gl.uniformMatrix4fv(this._volLoc.uModel, false, this._modelMat);
        gl.uniformMatrix4fv(this._volLoc.uInvModel, false, this._invModelMat);
        gl.uniform1f(this._volLoc.uTime, e.age);
        gl.uniform1f(this._volLoc.uDuration, e.duration);
        gl.uniform1f(this._volLoc.uSeed, e.seed);
        gl.uniform1f(this._volLoc.uScale, e.scale);
        gl.uniform1f(this._volLoc.uAirBurst, e.airBurst ? 1.0 : 0.0);

        gl.drawArrays(gl.TRIANGLES, 0, this._cube.count);
      }

      gl.cullFace(gl.BACK);
      gl.disable(gl.CULL_FACE);
      gl.bindVertexArray(null);
    }

    // ------------------------------------------------------------------------
    // 2. Ballistic 3D Shrapnel Debris, Ground Mach Dust Ring, & Velocity-Stretched Sparks
    // ------------------------------------------------------------------------
    this.particles.render(viewMat, projMat, camPos, light);

    // ------------------------------------------------------------------------
    // 3. Supersonic Mach Condensation Dome / Pressure Shockwave
    // ------------------------------------------------------------------------
    if (sorted.length > 0) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
      gl.enable(gl.DEPTH_TEST);
      gl.depthMask(false);
      gl.disable(gl.CULL_FACE);

      gl.useProgram(this._shockProg);
      gl.uniformMatrix4fv(this._shockLoc.uView, false, viewMat);
      gl.uniformMatrix4fv(this._shockLoc.uProj, false, projMat);
      gl.uniform3f(this._shockLoc.uCamPos, camPos[0], camPos[1], camPos[2]);
      gl.bindVertexArray(this._sphere.vao);

      for (let i = 0; i < sorted.length; i++) {
        const e = sorted[i];
        const progress = e.age / e.shockDuration;
        if (progress >= 1.0) continue;

        // Sedov-Taylor rapid blast-wave radius expansion
        const radius = e.scale * (0.45 + 6.4 * Math.pow(progress, 0.44));
        const yCenter = e.airBurst ? e.pos[1] : e.pos[1] + 0.15 * e.scale;
        const yRadius = e.airBurst ? radius : radius * 0.86;

        Mat4.fromTranslationScale(
          this._modelMat,
          e.pos[0], yCenter, e.pos[2],
          radius, yRadius, radius
        );

        gl.uniformMatrix4fv(this._shockLoc.uModel, false, this._modelMat);
        gl.uniform1f(this._shockLoc.uProgress, progress);
        gl.uniform1f(this._shockLoc.uIntensity, e.intensity);

        gl.drawElements(gl.TRIANGLES, this._sphere.count, gl.UNSIGNED_SHORT, 0);
      }

      gl.bindVertexArray(null);
    }

    // ------------------------------------------------------------------------
    // 4. Initial Blinding Detonation Core Flash (0.0 -> 0.22s)
    // ------------------------------------------------------------------------
    if (sorted.length > 0) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
      gl.enable(gl.DEPTH_TEST);
      gl.depthMask(false);
      gl.disable(gl.CULL_FACE);

      gl.useProgram(this._flashProg);
      gl.uniformMatrix4fv(this._flashLoc.uView, false, viewMat);
      gl.uniformMatrix4fv(this._flashLoc.uProj, false, projMat);
      gl.bindVertexArray(this._quad.vao);

      for (let i = 0; i < sorted.length; i++) {
        const e = sorted[i];
        if (e.age > 0.26) continue;

        const tNorm = e.age / 0.26;
        const flashPower = Math.exp(-tNorm * 6.5) * e.intensity;
        const size = e.scale * (1.8 + 4.8 * Math.pow(tNorm, 0.35));
        const flashY = e.airBurst ? e.pos[1] : e.pos[1] + 0.72 * e.scale;

        gl.uniform3f(this._flashLoc.uCenter, e.pos[0], flashY, e.pos[2]);
        gl.uniform1f(this._flashLoc.uSize, size);
        gl.uniform1f(this._flashLoc.uIntensity, flashPower * 2.4);
        gl.uniform3f(this._flashLoc.uColor, 1.0, 0.88 - 0.32 * tNorm, 0.68 - 0.50 * tNorm);

        gl.drawArrays(gl.TRIANGLES, 0, this._quad.count);
      }

      gl.bindVertexArray(null);
    }

    // Cleanly restore default opaque state
    gl.depthMask(true);
    gl.disable(gl.BLEND);
  }

  // ==========================================================================
  // Optional HDR Post-Processing Pass (Bloom + Shockwave Distortion + ACES)
  // ==========================================================================

  _ensureRenderTarget(width, height) {
    if (this._fbo && this._fboWidth === width && this._fboHeight === height) {
      return;
    }
    const gl = this.gl;
    if (this._fbo) gl.deleteFramebuffer(this._fbo);
    if (this._colorTex) gl.deleteTexture(this._colorTex);
    if (this._depthRbo) gl.deleteRenderbuffer(this._depthRbo);

    this._fboWidth = width;
    this._fboHeight = height;

    const trySetup = (useHDR) => {
      const fbo = gl.createFramebuffer();
      const tex = gl.createTexture();
      const rbo = gl.createRenderbuffer();

      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      if (useHDR) {
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, width, height, 0, gl.RGBA, gl.HALF_FLOAT, null);
      } else {
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      }
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);

      gl.bindRenderbuffer(gl.RENDERBUFFER, rbo);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, width, height);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, rbo);

      const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      if (!ok) {
        gl.deleteFramebuffer(fbo);
        gl.deleteTexture(tex);
        gl.deleteRenderbuffer(rbo);
        return null;
      }
      return { fbo, tex, rbo, useHDR };
    };

    const res = (this._hdrExt ? trySetup(true) : null) || trySetup(false);
    if (!res) {
      throw new Error('[ExplosionSystem] Could not create post-processing framebuffer.');
    }
    this._fbo = res.fbo;
    this._colorTex = res.tex;
    this._depthRbo = res.rbo;
    this._isHDR = res.useHDR;
  }

  /**
   * Bind the HDR scene framebuffer before rendering your world + explosions.
   */
  beginHDRPass(width, height) {
    const gl = this.gl;
    this._ensureRenderTarget(width, height);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this._fbo);
    gl.viewport(0, 0, width, height);
  }

  /**
   * Resolve the HDR framebuffer to the screen with shockwave refraction, bloom, and ACES tone mapping.
   */
  endHDRPass(width, height, viewMat, projMat) {
    const gl = this.gl;

    // Pick strongest active shockwave and initial detonation flash for screen-space feedback
    let shockCenter = [0.5, 0.5];
    let shockRadius = 0.0;
    let shockStrength = 0.0;
    let flashAmount = 0.0;

    for (let i = 0; i < this.explosions.length; i++) {
      const e = this.explosions[i];
      const sp = e.age / (e.shockDuration * 1.15);
      if (sp > 0.0 && sp < 1.0) {
        const [u, v, visible] = projectToUV(
          [e.pos[0], e.airBurst ? e.pos[1] : e.pos[1] + 0.8 * e.scale, e.pos[2]],
          viewMat,
          projMat
        );
        if (visible) {
          const str = (1.0 - sp) * (1.0 - sp) * 0.85 * e.intensity;
          if (str > shockStrength) {
            shockStrength = str;
            shockCenter = [u, v];
            shockRadius = 0.04 + sp * 0.92;
          }
        }
      }
      if (e.age < 0.16) {
        const f = Math.exp(-e.age * 28.0) * 0.72 * e.intensity;
        if (f > flashAmount) flashAmount = f;
      }
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, width, height);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.disable(gl.CULL_FACE);

    gl.useProgram(this._postProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this._colorTex);
    gl.uniform1i(this._postLoc.uSceneTex, 0);
    gl.uniform2f(this._postLoc.uTexelSize, 1.0 / Math.max(1, this._fboWidth), 1.0 / Math.max(1, this._fboHeight));
    gl.uniform2f(this._postLoc.uShockCenter, shockCenter[0], shockCenter[1]);
    gl.uniform1f(this._postLoc.uShockRadius, shockRadius);
    gl.uniform1f(this._postLoc.uShockStrength, shockStrength);
    gl.uniform1f(this._postLoc.uFlash, flashAmount);
    gl.uniform1f(this._postLoc.uQuality, this._quality);

    gl.bindVertexArray(this._emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindVertexArray(null);
  }

  getStats() {
    return {
      activeExplosions: this.explosions.length,
      activeParticles: this.particles.getActiveCount(),
      isHDR: this._isHDR
    };
  }

  clear() {
    this.explosions.length = 0;
    this.particles.clear();
    this.scorch.alpha = 0.0;
    this.scorch.emberGlow = 0.0;
  }

  dispose() {
    const gl = this.gl;
    this.particles.dispose();
    [this._volProg, this._shockProg, this._flashProg, this._groundProg, this._postProg]
      .forEach((p) => p && gl.deleteProgram(p));
    [this._cube, this._sphere, this._quad, this._ground].forEach((m) => {
      if (!m) return;
      if (m.vao) gl.deleteVertexArray(m.vao);
      if (m.vbo) gl.deleteBuffer(m.vbo);
      if (m.ebo) gl.deleteBuffer(m.ebo);
    });
    if (this._emptyVao) gl.deleteVertexArray(this._emptyVao);
    if (this._fbo) gl.deleteFramebuffer(this._fbo);
    if (this._colorTex) gl.deleteTexture(this._colorTex);
    if (this._noise3DTex) gl.deleteTexture(this._noise3DTex);
    if (this._depthRbo) gl.deleteRenderbuffer(this._depthRbo);
  }
}
