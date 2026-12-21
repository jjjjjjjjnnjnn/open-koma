/* WebGL2 GLSL shader stage — Warm Ivory Academic Editorial Monograph (zero blue).
 * Dieter Rams / MIT Press / Anthropic / SIGGRAPH Monograph palette:
 *  - Warm ivory paper gradient #F6F3EC -> #FAF8F3 with archival paper grain (<= 1.8%)
 *  - Fine Swiss grid hairlines (#E2DDD2) & warm parchment topographic contour lines
 *  - Soft golden-hour bokeh orbs (warm gold / champagne / copper)
 *  - Single contrast beat: Act 7 0.40s silence drop on warm matte charcoal #161514
 *  - Dark-ink (#1A1918) & copper-bronze (#A65D37) 3D orbital particle vortex -> emblem
 */

window.KomaShaders = (function () {
  const VERT_SRC = `#version 300 es
  precision highp float;
  in vec2 a_pos;
  out vec2 v_uv;
  void main() {
    v_uv = a_pos * 0.5 + 0.5;
    gl_Position = vec4(a_pos, 0.0, 1.0);
  }`;

  const FRAG_SRC = `#version 300 es
  precision highp float;
  in vec2 v_uv;
  out vec4 fragColor;

  uniform vec2 u_res;
  uniform float u_time;
  uniform float u_topoMix;       // warm parchment topographic contours
  uniform float u_gridMix;       // Swiss editorial hairline grid
  uniform float u_haloMix;       // soft golden-hour warm radial halo
  uniform float u_ringMix;       // delicate engraved brass compass ring
  uniform float u_pedestalMix;   // subtle warm alabaster studio lighting (Act 5)
  uniform float u_charcoalMix;   // 1.0 = warm matte charcoal #161514 (ONLY 0.40s silence drop!)
  uniform float u_zoomFlash;     // warm champagne optical zoom bloom
  uniform float u_grain;         // archival cotton paper grain <= 0.018
  uniform vec2 u_glowCenter;

  float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
  }

  float noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(
      mix(hash21(i), hash21(i + vec2(1.0, 0.0)), f.x),
      mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), f.x),
      f.y
    );
  }

  float fbm(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    mat2 rot = mat2(0.80, 0.60, -0.60, 0.80);
    for (int i = 0; i < 3; i++) {
      v += a * noise(p);
      p = rot * p * 2.02 + vec2(1.7, 9.2);
      a *= 0.5;
    }
    return v;
  }

  void main() {
    vec2 uv = v_uv;
    float aspect = u_res.x / max(1.0, u_res.y);
    vec2 p = (uv - 0.5) * vec2(aspect, 1.0);
    vec2 gc = (u_glowCenter - 0.5) * vec2(aspect, 1.0);
    float dgc = length(p - gc);

    // Warm ivory archival paper gradient: #F6F3EC outer -> #FAF8F3 luminous center
    vec3 ivoryOuter = vec3(0.965, 0.953, 0.925);   // #F6F3EC
    vec3 ivoryCenter = vec3(0.980, 0.973, 0.953);  // #FAF8F3
    vec3 gridInk = vec3(0.886, 0.867, 0.824);      // #E2DDD2
    vec3 contourInk = vec3(0.765, 0.722, 0.655);   // warm stone parchment ink
    vec3 warmGold = vec3(0.722, 0.545, 0.290);     // #B88B4A
    vec3 copper = vec3(0.651, 0.365, 0.216);       // #A65D37
    vec3 champagne = vec3(0.953, 0.898, 0.788);
    vec3 charcoal = vec3(0.086, 0.082, 0.078);     // #161514 warm matte charcoal (R > G > B!)

    float radial = exp(-dgc * dgc * 1.15);
    vec3 col = mix(ivoryOuter, ivoryCenter, radial);

    // 1. Soft golden-hour warm halo (Act 2 / Act 3 / Cover — zero blue!)
    if (u_haloMix > 0.001) {
      float t = u_time * 0.14;
      float w1 = fbm(p * 1.35 + vec2(t, -t * 0.45));
      float hPool = exp(-dgc * dgc * 2.1);
      vec3 glow = mix(champagne, warmGold * 0.85 + vec3(0.28, 0.24, 0.18), w1 * 0.55);
      col = mix(col, glow, clamp(hPool * 0.30 * u_haloMix, 0.0, 0.32));
    }

    // 2. Subtle warm alabaster studio pedestal light pool (Act 5)
    if (u_pedestalMix > 0.001) {
      float floorBand = smoothstep(0.06, -0.45, p.y);
      col = mix(col, vec3(0.935, 0.918, 0.882), floorBand * 0.55 * u_pedestalMix);
      float topLight = exp(-pow(p.x, 2.0) * 1.4 - pow(p.y - 0.15, 2.0) * 2.4);
      col = mix(col, vec3(0.992, 0.986, 0.970), topLight * 0.50 * u_pedestalMix);
    }

    // 3. Fine Swiss editorial hairline grid (#E2DDD2)
    if (u_gridMix > 0.001) {
      float cell = 0.10;
      vec2 g = abs(fract((p + 0.5) / cell) - 0.5) * cell;
      float px = 1.15 / max(320.0, min(u_res.x, u_res.y));
      float gx = 1.0 - smoothstep(0.0, px * 1.35, g.x);
      float gy = 1.0 - smoothstep(0.0, px * 1.35, g.y);
      float grid = max(gx, gy);
      col = mix(col, gridInk, grid * 0.62 * u_gridMix);
    }

    // 4. Warm parchment topographic contour lines (MIT Press / monograph texture)
    if (u_topoMix > 0.001) {
      float tf = fbm(p * 2.15 + vec2(u_time * 0.032, -u_time * 0.024));
      float cDist = abs(fract(tf * 10.0) - 0.5);
      float cLine = 1.0 - smoothstep(0.010, 0.030, cDist);
      col = mix(col, contourInk, cLine * 0.24 * u_topoMix);
    }

    // 5. Delicate engraved burnished-brass compass ring (Act 2 & Cover)
    if (u_ringMix > 0.001) {
      float dr = length(p - vec2(0.0, 0.01)) - 0.275;
      float fineRing = exp(-abs(dr) * 145.0);
      float outerRing = exp(-abs(dr - 0.022) * 200.0);
      float ang = atan(p.y - 0.01, p.x);
      float shimmer = 0.65 + 0.35 * sin(ang * 2.0 - u_time * 0.45);
      vec3 rCol = mix(warmGold, copper, shimmer * 0.55);
      col = mix(col, rCol, clamp((fineRing * 0.42 + outerRing * 0.16) * u_ringMix, 0.0, 0.50));
    }

    // Warm champagne optical zoom transition flash (never blue/white-blown!)
    if (u_zoomFlash > 0.001) {
      float fg = exp(-dgc * dgc * 2.8);
      col = mix(col, vec3(0.985, 0.962, 0.918), clamp(fg * u_zoomFlash * 0.65, 0.0, 0.72));
    }

    // Subtle warm paper edge vignette
    float r2 = dot(uv - 0.5, uv - 0.5) * 1.9;
    col *= (1.0 - 0.055 * clamp(r2, 0.0, 1.0));

    // Single contrast beat: warm matte charcoal #161514 during exact 0.40s silence drop
    col = mix(col, charcoal, clamp(u_charcoalMix, 0.0, 1.0));

    // Archival cotton paper grain (<= 1.8% luma noise; kills banding cleanly)
    float gSeed = hash21(uv * u_res + fract(u_time * 11.3) * 173.1) - 0.5;
    float gAmt = mix(u_grain, u_grain * 0.45, u_charcoalMix);
    col += gSeed * gAmt;

    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
  }`;

  const P_VERT = `#version 300 es
  precision highp float;
  in vec3 a_seed;
  in vec2 a_target;
  uniform float u_time;
  uniform float u_vortexMix;
  uniform float u_lockProgress;
  uniform float u_bokehMix;
  uniform float u_aspect;
  uniform float u_pxScale;
  out float v_alpha;
  out float v_colorMix;
  out float v_mode;
  void main() {
    float ease = 1.0 - pow(1.0 - clamp(u_lockProgress, 0.0, 1.0), 4.0);
    if (u_vortexMix > 0.01) {
      v_mode = 1.0; // Dark-ink & copper-bronze vortex particles
      float ang = a_seed.x + u_time * (1.25 + a_seed.z * 1.4) * (1.0 - ease * 0.94);
      float rad = mix(0.16 + a_seed.y * 0.54, 0.0, ease);
      float zDepth = sin(ang * 1.4 + a_seed.z * 6.2831) * 0.30 * (1.0 - ease);
      vec2 orbit = vec2(cos(ang) * rad, sin(ang) * rad * 0.60 + zDepth * 0.18);
      vec2 pos = mix(orbit, a_target, ease);
      gl_Position = vec4(pos.x / u_aspect, pos.y, 0.0, 1.0);
      gl_PointSize = max(3.0, mix(5.2 + a_seed.z * 6.5, 5.8, ease) * (1.0 + zDepth * 0.4) * u_pxScale);
      v_alpha = u_vortexMix * mix(0.42 + 0.42 * a_seed.z, 0.92, ease);
      v_colorMix = a_seed.z;
    } else {
      v_mode = 0.0; // Soft golden-hour warm bokeh orbs on ivory paper
      float t = u_time * (0.07 + a_seed.z * 0.08) + a_seed.x;
      vec2 pos = vec2(sin(t * 0.72 + a_seed.y * 6.28) * 0.84, cos(t * 0.52 + a_seed.x) * 0.42);
      gl_Position = vec4(pos.x, pos.y, 0.0, 1.0);
      gl_PointSize = (18.0 + a_seed.y * 56.0) * u_pxScale;
      v_alpha = u_bokehMix * (0.08 + 0.12 * (1.0 - a_seed.y));
      v_colorMix = a_seed.z;
    }
  }`;

  const P_FRAG = `#version 300 es
  precision highp float;
  in float v_alpha;
  in float v_colorMix;
  in float v_mode;
  out vec4 fragColor;
  void main() {
    vec2 c = gl_PointCoord - 0.5;
    float d = length(c) * 2.0;
    if (d > 1.0) discard;
    if (v_mode > 0.5) {
      // Crisp ink & copper-bronze particle dots (standard alpha blend over ivory!)
      float disc = 1.0 - smoothstep(0.55, 1.0, d);
      vec3 charcoal = vec3(0.102, 0.098, 0.094); // #1A1918
      vec3 copper = vec3(0.651, 0.365, 0.216);   // #A65D37
      vec3 gold = vec3(0.722, 0.545, 0.290);     // #B88B4A
      vec3 col = v_colorMix < 0.55 ? charcoal : (v_colorMix < 0.84 ? copper : gold);
      fragColor = vec4(col, disc * v_alpha);
    } else {
      // Ultra-soft golden-hour warm bokeh orbs on ivory paper
      float soft = pow(1.0 - d, 2.2);
      vec3 gold = vec3(0.78, 0.62, 0.36);
      vec3 copper = vec3(0.76, 0.50, 0.34);
      vec3 col = mix(gold, copper, v_colorMix * 0.55);
      fragColor = vec4(col, soft * v_alpha);
    }
  }`;

  function compile(gl, type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh) || "Shader error");
    return sh;
  }

  function link(gl, vs, fs) {
    const p = gl.createProgram();
    gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, vs));
    gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) || "Link error");
    return p;
  }

  function buildEmblemTargets(count) {
    const seeds = new Float32Array(count * 3);
    const targets = new Float32Array(count * 2);
    let s = 202604;
    const rand = () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
    const rectPerim = (hx, hy, u) => {
      const per = 4 * (hx + hy);
      let d = u * per;
      if (d < 2 * hx) return [-hx + d, -hy];
      d -= 2 * hx;
      if (d < 2 * hy) return [hx, -hy + d];
      d -= 2 * hy;
      if (d < 2 * hx) return [hx - d, hy];
      d -= 2 * hx;
      return [-hx, hy - d];
    };
    for (let i = 0; i < count; i++) {
      seeds[i * 3 + 0] = rand() * Math.PI * 2.0;
      seeds[i * 3 + 1] = rand();
      seeds[i * 3 + 2] = rand();
      let pt;
      if (i < count * 0.54) pt = rectPerim(0.24, 0.19, i / (count * 0.54));
      else if (i < count * 0.88) pt = rectPerim(0.145, 0.11, (i - count * 0.54) / (count * 0.34));
      else {
        const a = rand() * Math.PI * 2.0;
        const r = Math.sqrt(rand()) * 0.032;
        pt = [Math.cos(a) * r, Math.sin(a) * r];
      }
      targets[i * 2 + 0] = pt[0];
      targets[i * 2 + 1] = pt[1] + 0.04;
    }
    return { seeds, targets };
  }

  return function createGLStage(canvas) {
    const gl = canvas.getContext("webgl2", { antialias: true, preserveDrawingBuffer: true, alpha: false });
    if (!gl) throw new Error("WebGL2 unavailable");
    const bgProg = link(gl, VERT_SRC, FRAG_SRC);
    const pProg = link(gl, P_VERT, P_FRAG);

    const quadVao = gl.createVertexArray();
    gl.bindVertexArray(quadVao);
    const qb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, qb);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const aPos = gl.getAttribLocation(bgProg, "a_pos");
    gl.enableVertexAttribArray(aPos);
    gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

    const COUNT = 280;
    const { seeds, targets } = buildEmblemTargets(COUNT);
    const pVao = gl.createVertexArray();
    gl.bindVertexArray(pVao);
    const sb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, sb);
    gl.bufferData(gl.ARRAY_BUFFER, seeds, gl.STATIC_DRAW);
    const aSeed = gl.getAttribLocation(pProg, "a_seed");
    gl.enableVertexAttribArray(aSeed);
    gl.vertexAttribPointer(aSeed, 3, gl.FLOAT, false, 0, 0);

    const tb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, tb);
    gl.bufferData(gl.ARRAY_BUFFER, targets, gl.STATIC_DRAW);
    const aTarget = gl.getAttribLocation(pProg, "a_target");
    gl.enableVertexAttribArray(aTarget);
    gl.vertexAttribPointer(aTarget, 2, gl.FLOAT, false, 0, 0);

    const U = (p, n) => gl.getUniformLocation(p, n);
    const bgU = {
      res: U(bgProg, "u_res"), time: U(bgProg, "u_time"),
      topoMix: U(bgProg, "u_topoMix"), gridMix: U(bgProg, "u_gridMix"),
      haloMix: U(bgProg, "u_haloMix"), ringMix: U(bgProg, "u_ringMix"),
      pedestalMix: U(bgProg, "u_pedestalMix"), charcoalMix: U(bgProg, "u_charcoalMix"),
      zoomFlash: U(bgProg, "u_zoomFlash"), grain: U(bgProg, "u_grain"),
      glowCenter: U(bgProg, "u_glowCenter"),
    };
    const pU = {
      time: U(pProg, "u_time"), vortexMix: U(pProg, "u_vortexMix"),
      lockProgress: U(pProg, "u_lockProgress"), bokehMix: U(pProg, "u_bokehMix"),
      aspect: U(pProg, "u_aspect"), pxScale: U(pProg, "u_pxScale"),
    };

    return {
      render(st) {
        const w = canvas.width, h = canvas.height;
        gl.viewport(0, 0, w, h);
        gl.disable(gl.BLEND);
        gl.useProgram(bgProg);
        gl.bindVertexArray(quadVao);
        gl.uniform2f(bgU.res, w, h);
        gl.uniform1f(bgU.time, st.time);
        gl.uniform1f(bgU.topoMix, st.topoMix || 0);
        gl.uniform1f(bgU.gridMix, st.gridMix || 0);
        gl.uniform1f(bgU.haloMix, st.haloMix || 0);
        gl.uniform1f(bgU.ringMix, st.ringMix || 0);
        gl.uniform1f(bgU.pedestalMix, st.pedestalMix || 0);
        gl.uniform1f(bgU.charcoalMix, st.charcoalMix || 0);
        gl.uniform1f(bgU.zoomFlash, st.zoomFlash || 0);
        gl.uniform1f(bgU.grain, st.grain !== undefined ? st.grain : 0.013);
        gl.uniform2f(bgU.glowCenter, st.glowX || 0.5, st.glowY || 0.48);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

        if ((st.vortexMix > 0.01 || st.bokehMix > 0.01) && (st.charcoalMix || 0) < 0.99) {
          gl.enable(gl.BLEND);
          gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
          gl.useProgram(pProg);
          gl.bindVertexArray(pVao);
          gl.uniform1f(pU.time, st.time);
          gl.uniform1f(pU.vortexMix, st.vortexMix || 0);
          gl.uniform1f(pU.lockProgress, st.lockProgress || 0);
          gl.uniform1f(pU.bokehMix, st.bokehMix || 0);
          gl.uniform1f(pU.aspect, w / Math.max(1, h));
          gl.uniform1f(pU.pxScale, Math.min(w, h) / 1080.0);
          gl.drawArrays(gl.POINTS, 0, COUNT);
        }
      },
    };
  };
})();
