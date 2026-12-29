// Shared WGSL primitives for the material graph's nodes: Unity's lighting
// (Lit, Lambert, the reflection probe) and the colour and vector maths a
// Shader Graph builds from.
// Hand-ported material shaders concatenate this block before their own code.

export const NODES_WGSL = /* wgsl */ `

// ─── RGB ↔ HSV ──────────────────────────────────────────────────────

fn rgb_to_hsv(rgb: vec3f) -> vec3f {
  let c_max = max(rgb.r, max(rgb.g, rgb.b));
  let c_min = min(rgb.r, min(rgb.g, rgb.b));
  let delta = c_max - c_min;

  var h = 0.0;
  if (delta > 1e-6) {
    if (c_max == rgb.r) {
      h = (rgb.g - rgb.b) / delta;
      if (h < 0.0) { h += 6.0; }
    } else if (c_max == rgb.g) {
      h = 2.0 + (rgb.b - rgb.r) / delta;
    } else {
      h = 4.0 + (rgb.r - rgb.g) / delta;
    }
    h /= 6.0;
  }
  let s = select(0.0, delta / c_max, c_max > 1e-6);
  return vec3f(h, s, c_max);
}

fn hsv_to_rgb(hsv: vec3f) -> vec3f {
  let h = hsv.x;
  let s = hsv.y;
  let v = hsv.z;
  if (s < 1e-6) { return vec3f(v); }

  let hh = fract(h) * 6.0;
  let sector = u32(hh);
  let f = hh - f32(sector);
  let p = v * (1.0 - s);
  let q = v * (1.0 - s * f);
  let t = v * (1.0 - s * (1.0 - f));

  switch (sector) {
    case 0u: { return vec3f(v, t, p); }
    case 1u: { return vec3f(q, v, p); }
    case 2u: { return vec3f(p, v, t); }
    case 3u: { return vec3f(p, q, v); }
    case 4u: { return vec3f(t, p, v); }
    default: { return vec3f(v, p, q); }
  }
}

// ─── HUE_SAT node ───────────────────────────────────────────────────

fn hue_sat(hue: f32, saturation: f32, value: f32, fac: f32, color: vec3f) -> vec3f {
  var hsv = rgb_to_hsv(color);
  hsv.x = fract(hsv.x + hue - 0.5);
  hsv.y = clamp(hsv.y * saturation, 0.0, 1.0);
  hsv.z *= value;
  return mix(color, hsv_to_rgb(hsv), fac);
}

// hue_sat specialization for hue=0.5 (identity hue shift — fract(h + 0.5 - 0.5) = h).
// Branchless equivalent that skips the rgb_to_hsv → hsv_to_rgb roundtrip: WebKit's
// Metal backend serializes the 3-way if chain in rgb_to_hsv and the 6-way switch in
// hsv_to_rgb, where this form compiles to linear SIMD ops + a single select.
fn hue_sat_id(saturation: f32, value: f32, fac: f32, color: vec3f) -> vec3f {
  let m = max(max(color.r, color.g), color.b);
  let n = min(min(color.r, color.g), color.b);
  // Unclamped (sat*old_s ≤ 1): reproj = mix(vec3f(m), color, saturation).
  // Clamped (saturated to 1):   reproj = (color - n) * m / (m - n).
  let range = max(m - n, 1e-6);
  let unclamped = mix(vec3f(m), color, saturation);
  let clamped = (color - vec3f(n)) * m / range;
  let needs_clamp = (m - n) * saturation >= m;
  let reproj = select(unclamped, clamped, needs_clamp);
  return mix(color, reproj * value, fac);
}

// ─── BRIGHTCONTRAST node ────────────────────────────────────────────

fn bright_contrast(color: vec3f, bright: f32, contrast: f32) -> vec3f {
  let a = 1.0 + contrast;
  let b = bright - contrast * 0.5;
  return max(vec3f(0.0), color * a + vec3f(b));
}

// ─── INVERT node ────────────────────────────────────────────────────

fn invert(fac: f32, color: vec3f) -> vec3f {
  return mix(color, vec3f(1.0) - color, fac);
}

fn invert_f(fac: f32, val: f32) -> f32 {
  return mix(val, 1.0 - val, fac);
}

// ─── Color ramp (VALTORGB) — 2-stop variants ───────────────────────
// All 7 presets use exclusively 2-stop ramps.

fn ramp_constant(f: f32, p0: f32, c0: vec4f, p1: f32, c1: vec4f) -> vec4f {
  return select(c0, c1, f >= p1);
}

// CONSTANT ramp with screen-space edge AA — kills sparkle where fwidth(f) straddles a hard step (NPR terminator)
fn ramp_constant_edge_aa(f: f32, edge: f32, c0: vec4f, c1: vec4f) -> vec4f {
  let w = max(fwidth(f) * 1.75, 6e-6);
  let t = smoothstep(edge - w, edge + w, f);
  return mix(c0, c1, t);
}

fn ramp_linear(f: f32, p0: f32, c0: vec4f, p1: f32, c1: vec4f) -> vec4f {
  let t = saturate((f - p0) / max(p1 - p0, 1e-6));
  return mix(c0, c1, t);
}

// LINEAR ramp, three stops. Both halves are evaluated and selected between rather
// than branched on, so there is no divergence; saturate outside each span already
// gives Blender's clamp-to-end-stop behaviour.
fn ramp_linear3(f: f32, p0: f32, c0: vec4f, p1: f32, c1: vec4f, p2: f32, c2: vec4f) -> vec4f {
  let lo = mix(c0, c1, saturate((f - p0) / max(p1 - p0, 1e-6)));
  let hi = mix(c1, c2, saturate((f - p1) / max(p2 - p1, 1e-6)));
  return select(lo, hi, f >= p1);
}

fn ramp_cardinal(f: f32, p0: f32, c0: vec4f, p1: f32, c1: vec4f) -> vec4f {
  // cardinal spline with 2 stops degrades to smoothstep
  let t = saturate((f - p0) / max(p1 - p0, 1e-6));
  let ss = t * t * (3.0 - 2.0 * t);
  return mix(c0, c1, ss);
}

// ─── MATH node operations ───────────────────────────────────────────

// Transcribed from Blender 5.2's gpu_shader_common_math.glsl, including the
// safe-guards — a Math node that divides by zero yields 0 there, not inf, and a
// graph written against that behaviour relies on it.
fn math_add(a: f32, b: f32) -> f32 { return a + b; }
fn math_subtract(a: f32, b: f32) -> f32 { return a - b; }
fn math_multiply(a: f32, b: f32) -> f32 { return a * b; }
fn math_divide(a: f32, b: f32) -> f32 { return select(0.0, a / b, b != 0.0); }
fn math_multiply_add(a: f32, b: f32, c: f32) -> f32 { return a * b + c; }
fn math_power(a: f32, b: f32) -> f32 { return pow(max(a, 0.0), b); }
fn math_logarithm(a: f32, b: f32) -> f32 { return select(0.0, log(a) / log(b), a > 0.0 && b > 0.0 && b != 1.0); }
fn math_sqrt(a: f32) -> f32 { return sqrt(max(a, 0.0)); }
fn math_inversesqrt(a: f32) -> f32 { return inverseSqrt(max(a, 1e-8)); }
fn math_absolute(a: f32) -> f32 { return abs(a); }
fn math_exponent(a: f32) -> f32 { return exp(a); }
fn math_minimum(a: f32, b: f32) -> f32 { return min(a, b); }
fn math_maximum(a: f32, b: f32) -> f32 { return max(a, b); }
fn math_less_than(a: f32, b: f32) -> f32 { return select(0.0, 1.0, a < b); }
fn math_greater_than(a: f32, b: f32) -> f32 { return select(0.0, 1.0, a > b); }
fn math_sign(a: f32) -> f32 { return sign(a); }
// The tolerance floors at 1e-5 in Blender, so a zero third input still compares.
fn math_compare(a: f32, b: f32, c: f32) -> f32 { return select(0.0, 1.0, abs(a - b) <= max(c, 1e-5)); }
fn math_smooth_min(a: f32, b: f32, c: f32) -> f32 {
  if (c == 0.0) { return min(a, b); }
  let h = max(c - abs(a - b), 0.0) / c;
  return min(a, b) - h * h * h * c * (1.0 / 6.0);
}
fn math_smooth_max(a: f32, b: f32, c: f32) -> f32 { return -math_smooth_min(-a, -b, c); }
fn math_round(a: f32) -> f32 { return floor(a + 0.5); }
fn math_floor(a: f32) -> f32 { return floor(a); }
fn math_ceil(a: f32) -> f32 { return ceil(a); }
fn math_truncate(a: f32) -> f32 { return trunc(a); }
fn math_fraction(a: f32) -> f32 { return a - floor(a); }
// Blender's MODULO is fmod (truncated), not floorMod — the sign follows a.
fn math_modulo(a: f32, b: f32) -> f32 { return select(0.0, a - b * trunc(a / b), b != 0.0); }
fn math_floored_modulo(a: f32, b: f32) -> f32 { return select(0.0, a - floor(a / b) * b, b != 0.0); }
fn math_snap(a: f32, b: f32) -> f32 { return floor(select(0.0, a / b, b != 0.0)) * b; }
fn math_wrap(a: f32, b: f32, c: f32) -> f32 {
  let range = b - c;
  return select(c, a - range * floor((a - c) / range), range != 0.0);
}
fn math_pingpong(a: f32, b: f32) -> f32 {
  return select(0.0, abs(fract((a - b) / (b * 2.0)) * b * 2.0 - b), b != 0.0);
}
fn math_sine(a: f32) -> f32 { return sin(a); }
fn math_cosine(a: f32) -> f32 { return cos(a); }
fn math_tangent(a: f32) -> f32 { return tan(a); }
fn math_arcsine(a: f32) -> f32 { return asin(clamp(a, -1.0, 1.0)); }
fn math_arccosine(a: f32) -> f32 { return acos(clamp(a, -1.0, 1.0)); }
fn math_arctangent(a: f32) -> f32 { return atan(a); }
fn math_arctan2(a: f32, b: f32) -> f32 { return atan2(a, b); }
fn math_radians(a: f32) -> f32 { return radians(a); }
fn math_degrees(a: f32) -> f32 { return degrees(a); }

// ─── RGB Curves, as five samples ──────────────────────────────────

/**
 * Blender's RGB Curves holds arbitrary control points, which cannot cross into a
 * shader as sockets. So the curve arrives SAMPLED: five values at t = 0, .25,
 * .5, .75, 1, and this rebuilds it with the same monotone (Fritsch-Carlson)
 * interpolation the Filmic LUT uses — C1 continuous, and it cannot overshoot,
 * which matters because a curve that overshoots turns a highlight roll-off into
 * a bright ring.
 *
 * Five points captures the levels-and-contrast adjustments these curves are
 * actually used for. A curve with more structure than that will not survive, and
 * should be a ramp instead.
 */
fn curve_slope(d0: f32, d1: f32) -> f32 {
  if (d0 * d1 <= 0.0) { return 0.0; }
  let m = (d0 + d1) * 0.5;
  return sign(d0) * min(abs(m), 2.0 * min(abs(d0), abs(d1)));
}
fn curve5(t0: f32, y0: f32, y1: f32, y2: f32, y3: f32, y4: f32) -> f32 {
  let t = clamp(t0, 0.0, 1.0) * 4.0;
  let i = min(floor(t), 3.0);
  let f = t - i;
  // NO local array, deliberately. This used to build array<f32, 5> and index it
  // with the runtime k — and a dynamic index on function-local memory is the one
  // construct this codebase has already caught Metal lowering to a
  // per-invocation copy plus a switch (the filmic LUT note in composite.ts).
  // rgb_curve calls this three times per node per pixel, so on a graph-heavy
  // close-up that lowering was paid in the hottest loop the frame has. Four
  // segments select cleanly: the values below are the SAME subtractions the
  // array indexing produced, chosen by k instead of loaded through it —
  // bit-identical results, no local memory, nothing for the backend to spill.
  let k = i32(i);
  let s0 = y1 - y0;
  let s1 = y2 - y1;
  let s2 = y3 - y2;
  let s3 = y4 - y3;
  let pa = select(select(y0, y1, k == 1), select(y2, y3, k == 3), k >= 2);
  let pb = select(select(y1, y2, k == 1), select(y3, y4, k == 3), k >= 2);
  // Secants either side of each knot, clamped at the ends.
  let dHere = pb - pa;
  let dPrev = select(s0, select(s1, s2, k == 3), k >= 2);
  let dNext = select(select(s1, s2, k == 1), s3, k >= 2);
  let m0 = curve_slope(dPrev, dHere);
  let m1 = curve_slope(dHere, dNext);
  let f2 = f * f;
  let f3 = f2 * f;
  return (2.0 * f3 - 3.0 * f2 + 1.0) * pa + (f3 - 2.0 * f2 + f) * m0 +
         (-2.0 * f3 + 3.0 * f2) * pb + (f3 - f2) * m1;
}
fn rgb_curve(c: vec3f, y0: f32, y1: f32, y2: f32, y3: f32, y4: f32) -> vec3f {
  return vec3f(
    curve5(c.r, y0, y1, y2, y3, y4),
    curve5(c.g, y0, y1, y2, y3, y4),
    curve5(c.b, y0, y1, y2, y3, y4),
  );
}

// ─── Normal Map / Vector Transform ────────────────────────────────

/**
 * Normal Map, with the tangent frame derived rather than read.
 *
 * Blender reads a per-vertex tangent; PMX files do not carry one, so there is
 * nothing to read. The frame is rebuilt per-pixel from screen-space derivatives
 * of position and UV — the standard substitute, exact on flat-ish shading and
 * off only where UVs are severely sheared. Cheaper than the alternative (running
 * a tangent-generation pass over every imported mesh) and invisible on the
 * character work this is for.
 */
fn node_normal_map(color: vec3f, strength: f32, N: vec3f, worldPos: vec3f, uv: vec2f) -> vec3f {
  let dp1 = dpdx(worldPos);
  let dp2 = dpdy(worldPos);
  let duv1 = dpdx(uv);
  let duv2 = dpdy(uv);
  let det = duv1.x * duv2.y - duv2.x * duv1.y;
  if (abs(det) < 1e-12) { return N; }
  let inv = 1.0 / det;
  let T = safe_normal((dp1 * duv2.y - dp2 * duv1.y) * inv);
  let B = safe_normal(cross(N, T));
  // Tangent-space [0,1] → [-1,1], then into world.
  let t = color * 2.0 - vec3f(1.0);
  // Strength scales the tangent tilt (x, y), as Unity's _NormalScale and
  // Blender's Normal Map strength both do — so it may exceed 1 and steepen a
  // shallow map, which a lerp toward the map could never do.
  let s = max(strength, 0.0);
  return safe_normal(T * (t.x * s) + B * (t.y * s) + N * t.z);
}

/**
 * The same, for a map packed the way game engines store normals (DXT5nm /
 * BC5): X in alpha, Y in green, Z rebuilt from the two. Aether Gazer's stage
 * normals are packed so (and its red channel is a constant 1). A converter
 * normally swizzles these to a plain RGB map; this reads one that was not.
 */
fn node_normal_map_packed(color: vec4f, strength: f32, N: vec3f, worldPos: vec3f, uv: vec2f) -> vec3f {
  let xy = vec2f(color.a * color.r, color.g) * 2.0 - vec2f(1.0);
  let z = sqrt(max(1.0 - dot(xy, xy), 0.0));
  return node_normal_map(vec3f(xy, z) * 0.5 + vec3f(0.5), strength, N, worldPos, uv);
}

/** Vector Transform, world ↔ camera. Object space IS world here: a PMX model is
 *  placed by its own transform and shaded in world space, so there is no
 *  separate object frame to convert into. */
fn vector_world_to_camera(v: vec3f) -> vec3f { return (camera.view * vec4f(v, 0.0)).xyz; }
fn vector_camera_to_world(v: vec3f) -> vec3f { return (transpose(camera.view) * vec4f(v, 0.0)).xyz; }
fn point_world_to_camera(p: vec3f) -> vec3f { return (camera.view * vec4f(p, 1.0)).xyz; }

// ─── Style-group image maps (Image Texture on a non-PMX slot) ──────
// One function per slot because WGSL has no texture arrays-of-bindings here; the
// slot is topology, exactly like a Math node's operation.

/**
 * The world's radiance arriving from a direction — what a reflection sees.
 *
 * The engine's ambient is irradiance: the SH fit of the sky integrated over a
 * hemisphere, evaluated along the NORMAL. That is the right answer for diffuse
 * light and the wrong one for a mirror, which needs radiance along the
 * REFLECTION vector and needs it sharp. A stage ripped from a game asks for
 * this on nearly every surface — it is what a Unity material's DEFAULT_REFLECTION
 * keyword means — 
 * and so does every metal the app has ever drawn.
 *
 * ROUGHNESS PICKS A MIP, which is the cheap prefilter: the chain is built by
 * successive halving at upload, so a level is a box average of the sky over a
 * widening solid angle. A cosine-lobe convolution would be more correct; the
 * visible difference is confined to the middle of the roughness range, and the
 * chain costs one downsample per level instead of a render pass per level.
 *
 * Without an HDRI there is nothing to reflect but the flat world colour, which
 * is what the ambient already is — so the two agree and a scene without a sky
 * texture sees no change at all.
 */
fn rzWorldSpecular(dir: vec3f, roughness: f32) -> vec3f {
  return rzWorldSpecularLod(dir, roughness, 0.0);
}

/**
 * The same, with the blur curve chosen. unity = 0 is the sqrt ramp above; 1 is
 * Unity's reflection-probe lookup, mip = p·(1.7 − 0.7p)·8 — the curve a game's
 * glossy floor was tuned under, about a level sharper than sqrt through the
 * glossy range (roughness 0.1–0.3) and the same by 0.5.
 *
 * Its levels map one to one onto this chain's: a cube of N texels a face and an
 * equirect 4N wide resolve the same angle per texel, so a cube's last level —
 * one texel a face — is this chain's log2(width/4), and the curve stops there
 * rather than averaging the whole sky, as the game's does.
 */
fn rzWorldSpecularLod(dir: vec3f, roughness: f32, unity: f32) -> vec3f {
  // A crease reflects less of the sky, as it receives less of it.
  return _rzWorldSpecularLodOpen(dir, roughness, unity) * _rzAo;
}
fn _rzWorldSpecularLodOpen(dir: vec3f, roughness: f32, unity: f32) -> vec3f {
  // A SKY TEXTURE, or the best the scene has. The flag is 2 when an HDRI is
  // installed, 1 when the world is a gradient fitted to the same harmonics,
  // and 0 when it is one flat colour — and in the last two cases the ambient
  // already answers by direction, which is a blurred sky and exactly what a
  // world without a picture can honestly reflect.
  if (light.sh[0].w < 1.5) { return rzWorldAmbient(normalize(dir)); }
  let d = normalize(dir);
  // The composite's own convention, restated: LH world with +Z forward, which
  // is what makes a reflection line up with the dome the viewer can see.
  let u = 0.5 + atan2(d.x, d.z) * 0.15915494309;
  let v = 0.5 - asin(clamp(d.y, -1.0, 1.0)) * 0.31830988618;
  let levels = f32(textureNumLevels(worldEnvTexture) - 1u);
  // sqrt, not linear: mip n covers roughly twice the angle of n-1, so a linear
  // ramp spends most of its travel in the blurry end and a mirror-to-satin
  // sweep happens entirely in the first tenth of the dial.
  let r = clamp(roughness, 0.0, 1.0);
  let unityLod = min(r * (1.7 - 0.7 * r) * 8.0, max(levels - 2.0, 0.0));
  let lod = clamp(mix(sqrt(r) * levels, unityLod, unity), 0.0, levels);
  return textureSampleLevel(worldEnvTexture, diffuseSampler, vec2f(u, v), lod).rgb * light.ambientColor.w;
}

// ── Aether Gazer's character shading, step by step ──
// From the decompiled ForwardBase pass of SimPipeline/Character/Debug. Its
// spaces are the game's: a view space looking down -Z (Unity's camera space),
// which the engine's +Z-forward view is turned into by negating z.

/** CharacterEffect's key light, in sim_TowardMatrix's frame: the camera's
 *  backward direction flattened to the ground (d), up, and up × d. The
 *  direction points toward the light. */
fn ag_key_light(inclination: f32, azimuth: f32) -> vec3f {
  let f = vec3f(camera.view[0].z, camera.view[1].z, camera.view[2].z);
  let flat = vec3f(-f.x, 0.0, -f.z);
  let len = length(flat);
  let d = select(vec3f(0.0, 0.0, 1.0), flat / max(len, 1e-5), len > 1e-5);
  let incl = radians(inclination);
  let az = radians(-azimuth);
  let c = cos(incl);
  let k = vec3f(sin(az) * -c, sin(incl), cos(az) * c);
  return normalize(vec3f(d.z, 0.0, -d.x) * k.x + vec3f(0.0, 1.0, 0.0) * k.y + d * k.z);
}

/** u on the shadow ramp: N·L, darkened by the mask's occlusion
 *  (1 - min((1 - ao) * scale, 1)), and min'd with the sun's cast shadow. */
fn ag_shade_term(n: vec3f, l: vec3f, ao: f32, aoScale: f32, receive: f32, wp: vec3f) -> f32 {
  let ndl = max(dot(n, l), 0.0);
  var t = (1.0 - min((1.0 - ao) * aoScale, 1.0)) * ndl;
  if (receive > 0.5) { t = min(t, rzSunOcclusion(wp, n)); }
  return t;
}

/** A ramp image's uv, kept off the image's edge texels so a repeating sampler
 *  does not blend the far end in. The row is Unity's v, which runs up from the
 *  image's bottom row; the image is uploaded top row first. */
fn ag_ramp_uv(value: f32, row: f32) -> vec3f {
  return vec3f(clamp(value, 0.002, 0.998), clamp(1.0 - row, 0.002, 0.998), 0.0);
}

/** The view-space reflection, as the game builds it: the view ray mirrored on
 *  the normal, into camera space, halved and pushed half a unit toward the
 *  eye, normalised. xy*0.5+0.5 is the sphere image's uv (xyz here, z unused),
 *  and z how much it faces the eye (w). */
fn ag_view_reflection(n: vec3f, v: vec3f) -> vec4f {
  let r = reflect(-v, n);
  let rv = vec3f(
    camera.view[0].x * r.x + camera.view[1].x * r.y + camera.view[2].x * r.z,
    camera.view[0].y * r.x + camera.view[1].y * r.y + camera.view[2].y * r.z,
    -(camera.view[0].z * r.x + camera.view[1].z * r.y + camera.view[2].z * r.z),
  );
  let m = normalize(rv * 0.5 + vec3f(0.0, 0.0, 0.5));
  // A sphere image is addressed as Unity reads it, v up: flipped for the
  // top-row-first upload.
  return vec4f(m.x * 0.5 + 0.5, 0.5 - m.y * 0.5, 0.0, m.z);
}

/** The matcap's lift: max(mask * (matcap * strength - 1) + 1, 1). */
fn ag_matcap(color: vec3f, matcap: vec3f, strength: f32, mask: f32) -> vec3f {
  return color * max(mask * (matcap * strength - vec3f(1.0)) + vec3f(1.0), vec3f(1.0));
}

/** The rim: smoothstep'd to the silhouette by facing, limited to the two rim
 *  directions (CharacterEffect: (cos a·s, sin a·s, z), a = azimuth·π,
 *  s = sqrt(1 - z²)), laid on as a colour dodge: min(max(c, 2), c / (1 - 2·rim)). */
fn ag_rim(color: vec3f, facing: f32, uvw: vec3f, rimColor: vec3f, threshold: f32, fade: f32, range: f32,
          inclination: f32, azimuth1: f32, azimuth2: f32, mask: f32) -> vec3f {
  let m = vec3f(uvw.x * 2.0 - 1.0, 1.0 - uvw.y * 2.0, facing);
  let t = saturate((facing - (threshold + fade)) / (threshold - (threshold + fade)));
  let edge = t * t * (3.0 - 2.0 * t);
  let s = sqrt(max(1.0 - inclination * inclination, 0.0));
  let a1 = azimuth1 * 3.1415927;
  let a2 = azimuth2 * 3.1415927;
  let d1 = vec3f(cos(a1) * s, sin(a1) * s, inclination);
  let d2 = vec3f(cos(a2) * s, sin(a2) * s, inclination);
  let along = saturate(max(dot(m, d1), dot(m, d2)) + range);
  let rim = min(edge, along) * rimColor;
  let f = min(rim * mask * 2.0, vec3f(0.99));
  return min(max(color, vec3f(2.0)), color / (vec3f(1.0) - f));
}

/** The fill: inner to outer by pow(1 - facing², softness + 2), laid over by
 *  its amount. */
fn ag_fill(color: vec3f, facing: f32, inner: vec3f, outer: vec3f, amount: f32, softness: f32) -> vec3f {
  let k = pow(max(1.0 - facing * facing, 0.0), softness + 2.0);
  return mix(color, mix(inner, outer, k), amount);
}

// ── Aether Gazer's PBR character shading (SimPipeline/Character/PBR/Uber) ──
// The ForwardBase pass of the game's current character shader, decompiled and
// written back out step by step. Its ramp image carries the whole tone of the
// look in rows: the diffuse ramp in the row the material picks, the specular
// ramp at 0.95, the environment's floor at 0.85.

/** A ramp image on a group slot, read at a computed coordinate — mip 0 only,
 *  as the game reads it, and so legal wherever the shading branches. */
fn _ag_ramp(slot: u32, uv: vec2f) -> vec4f {
  // Unity's v runs up from the bottom row; the image is uploaded top row first.
  let c = clamp(vec2f(uv.x, 1.0 - uv.y), vec2f(0.002), vec2f(0.998));
  switch slot {
    case 1u: { return textureSampleLevel(groupTexture1, diffuseSampler, c, 0.0); }
    case 2u: { return textureSampleLevel(groupTexture2, diffuseSampler, c, 0.0); }
    case 3u: { return textureSampleLevel(groupTexture3, diffuseSampler, c, 0.0); }
    default: { return textureSampleLevel(groupTexture0, diffuseSampler, c, 0.0); }
  }
}

/**
 * The whole lighting of one Uber material under the character's key light:
 *   diffuse = base·(1−metal) · ramp(min(shadow, occlusion·N·L), row)
 *   specular = GGX through the ramp's 0.95 row, × F0, plus the rim, × the
 *              shade term
 *   ambient = the object's SH at n × diffuse
 *   reflection = the scene's environment along the reflected view, at a
 *              roughness mip, × the mobile environment-BRDF fit
 *              (F0·A + ramp(N·L·B, 0.85))
 * Lamps and fog are the engine's, laid on after.
 */
fn ag_uber(slot: u32, base: vec3f, metallic: f32, roughness: f32, occlusion: f32, n: vec3f, l: vec3f,
           lightColor: vec3f, row: f32, receive: f32, rimMask: f32, rimMid: f32, rimWidth: f32, rimTint: vec3f,
           rimIntensity: f32, rimAlbedo: f32, rimInLight: f32, emissive: vec3f, reflection: f32,
           studio: vec3f, studioBlend: f32, shade: f32, face: f32, faceSpec: f32, hair: f32, hairSpec: vec3f,
           wp: vec3f, v: vec3f) -> vec3f {
  let diffuse = base * (1.0 - metallic);
  let f0 = mix(vec3f(0.04), base, metallic);
  let pr = clamp(roughness, 0.0, 1.0);
  let r = max(pr * pr, 0.0078125);
  let a2 = r * r;
  let h = safe_normal(v + l);
  let ndl = saturate(dot(n, l));
  let ndv = saturate(dot(v, n));
  let ndh = saturate(dot(n, h));
  let vdh = saturate(dot(v, h));
  let ldh = saturate(dot(l, h));

  // where on the ramp: N·L under occlusion, and the sun's cast shadow
  var shadow = 1.0;
  if (receive > 0.5) { shadow = rzSunOcclusion(wp, n); }
  // A face replaces N·L with its SDF shade; anything else reads N·L.
  let u = min(shadow, occlusion * select(ndl, shade, shade >= 0.0));
  let ramp = _ag_ramp(slot, vec2f(u, row)).rgb;

  // GGX, as the pass writes it, then through the ramp's specular row
  let dd = ndh * ndh * (a2 - 1.0) + 1.0;
  let D = select(a2 / (dd * dd), 1.0, dd * dd == a2);
  let vis = min(0.5 / (ndl * (ndv * (1.0 - r) + r) + ndv * (ndl * (1.0 - r) + r)), 1.0);
  let vis2 = min(0.5 / (ldh * (vdh * (1.0 - r) + r) + vdh * (ldh * (1.0 - r) + r)), 1.0);
  let x = saturate(D * vis * a2 / vis2);
  let specRamp = _ag_ramp(slot, vec2f(x, 0.95)).rgb;
  let spec = clamp(vis * specRamp * min(1.0 / a2, 2048.0), vec3f(0.0), vec3f(10.0));

  // the rim: toward the silhouette on the lit side, tinted toward the albedo
  let lit = select(0.0, 1.0, u > 0.001);
  let t = saturate(((ndl * 0.25 + 0.75) * (1.0 - ndv) * lit - (rimMid - rimWidth)) / max(2.0 * rimWidth, 1e-4));
  let edge = t * t * (3.0 - 2.0 * t);
  let tint = min(rimTint * rimIntensity * mix(vec3f(1.0), base, rimAlbedo) * 2.0 * rimMask, vec3f(0.99));
  let rim = tint * edge * (1.0 + rimInLight * (u - 1.0));

  // A face (FACE_MODE) takes no GGX: its light is the ramp, the rim and its
  // SDF highlight (ag_face_spec), grey, × (0.9u + 0.1).
  let isFace = face > 0.5;
  // Hair (_ANISOTROPIC_SPECULAR) takes its angel ring (ag_hair_ring) in place of
  // GGX, not × F0: × (0.29u + 0.1/π).
  let isHair = hair > 0.5;
  var hl = select(spec * f0, hairSpec * (0.29 * u + 0.03183099), isHair);
  hl = select(hl, vec3f(faceSpec * (0.9 * u + 0.1)), isFace);
  // under the key light's colour, as the pass ends its direct term (× _LocalLightColor)
  let direct = ((hl + rim) * u + diffuse * ramp) * lightColor;

  // the environment, with the game's fit of the split-sum
  let a004 = min((1.0 - pr) * (1.0 - pr), exp2(-9.28 * ndv)) * (1.0 - pr) + (0.0425 - 0.0275 * pr);
  let A = -a004 * 1.04 + (1.04 - 0.572 * pr);
  let ns = saturate(dot(n, mix(reflect(-l, n), h, 0.8)));
  let B = _ag_ramp(slot, vec2f(ns * (a004 * 1.04 + (0.022 * pr - 0.04)), 0.85)).r;
  let env = rzWorldSpecularLod(reflect(-v, n), pr, 1.0) * reflection;

  // ... and the environment at a flat 0.0157 rather than through the BRDF fit.
  let envTerm = select((f0 * A + B) * env, env * 0.0157, isFace || isHair);
  // the ambient: the scene's, blended toward the studio's by the material
  let ambient = mix(rzObjectAmbient(n), studio, saturate(studioBlend)) * _rzAo;
  return emissive + ambient * diffuse + envTerm + direct;
}


/**
 * How much an albedo reads as skin, 0..1 — for a general look that has no
 * game property mask to pick a surface's ramp row with. Skin across the game's
 * newer characters (and the PMX textures ripped from them) is warm — red over
 * green over blue, a hue within about 0..45 degrees — moderately saturated and
 * fairly light; cloth, hair, metal and eyes are rarely all three.
 */
fn ag_skin(c: vec3f) -> f32 {
  let s = clamp(c, vec3f(0.0), vec3f(1.0));
  let mx = max(s.r, max(s.g, s.b));
  let mn = min(s.r, min(s.g, s.b));
  let sat = (mx - mn) / max(mx, 1e-4);
  // hue in degrees for the red-to-yellow sextant, where skin lives
  let hue = select(-1.0, 60.0 * (s.g - s.b) / max(mx - mn, 1e-4), s.r >= s.g && s.g >= s.b && mx - mn > 1e-4);
  let warm = smoothstep(-2.0, 4.0, hue) * (1.0 - smoothstep(38.0, 52.0, hue));
  let tinted = smoothstep(0.06, 0.14, sat) * (1.0 - smoothstep(0.55, 0.75, sat));
  let light = smoothstep(0.35, 0.55, mx);
  return warm * tinted * light;
}

/**
 * The face's shade from its SDF image (Uber FACE_MODE, _SDFType 0), in place of
 * N·L: the key light taken into the face's frame and flattened, the field read
 * at the uv and at its mirror, the side the light is on choosing which, both
 * compared against the light's front-to-back angle with _BlendSmoothness, then
 * softened by how level the light is and a half-Lambert. The face frame is the
 * head bone's, turned to the game's convention (x to the face's right, z out of
 * it). An SDF is painted in the face's uvs, so it belongs to models that share
 * the game's face layout; a white slot reads as a face lit evenly until the
 * light goes behind it.
 */
fn ag_face_sdf(slot: u32, uv: vec2f, l: vec3f, n: vec3f, smoothness: f32, invert: f32) -> f32 {
  let hb = skinMats[u32(max(material.headBoneIndex, 0.0))];
  let fx = -normalize(hb[0].xyz);
  let fy = normalize(hb[1].xyz);
  let fz = -normalize(hb[2].xyz);
  let lf = normalize(vec3f(dot(l, fx), dot(l, fy), dot(l, fz)));
  let fl = lf.xz * inverseSqrt(max(dot(lf.xz, lf.xz), 1.1754944e-38));
  let u0 = mix(uv.x, 1.0 - uv.x, invert);
  let s1 = _ag_ramp(slot, vec2f(u0, 1.0 - uv.y));
  let s2 = _ag_ramp(slot, vec2f(1.0 - u0, 1.0 - uv.y));
  let left = fl.x < 0.0;
  let a = select(s2.x, s1.x, left);
  let b = select(s1.x, s2.x, left);
  let flag = select(0.0, 1.0, s1.w > 0.5);
  let k = max(smoothness, 0.001);
  let th = fl.y * -0.5 + 0.5;
  let w = 1.0 - th;
  var m1 = max(saturate((a - th) / k + 0.5), saturate((b - w - 1.0) / k + 0.5));
  m1 = min(m1, min(saturate((2.0 - a - w) / k + 0.5), saturate((2.0 - b - w) / k + 0.5)));
  var m2 = max(saturate((b - th - 1.0) / k + 0.5), saturate((a - w) / k + 0.5));
  m2 = min(m2, min(saturate((a + w) / k + 0.5), saturate((b + w) / k + 0.5)));
  var r = flag * (m1 - m2) + m2;
  r *= (1.0 - abs(lf.y)) * 0.5 + 0.5;
  r *= saturate(dot(n, l)) * 0.5 + 0.5;
  return r;
}

/** The game's face frame (_World2Face) from the head bone: x to the face's
 *  right, y up, z out of it — a vector in world space taken into it. */
fn _ag_face_frame(d: vec3f) -> vec3f {
  let hb = skinMats[u32(max(material.headBoneIndex, 0.0))];
  return vec3f(dot(d, -normalize(hb[0].xyz)), dot(d, normalize(hb[1].xyz)), dot(d, -normalize(hb[2].xyz)));
}

/**
 * The face's shade from its newer SDF image (Uber FACE_MODE, _SDFType 1), in
 * place of N·L. The image paints, per texel, a normal in the face's level
 * plane (alpha: its angle off the face's forward, toward the side the light
 * is on) and how far it replaces the surface's own (red); three taps soften
 * it. The painted normal yields to the real one as the light climbs, and the
 * shade is a linear step of it against the light, _BlendSmoothness wide.
 */
fn ag_face_sdf_new(slot: u32, uv: vec2f, l: vec3f, n: vec3f, smoothness: f32, invert: f32) -> f32 {
  let lf = normalize(_ag_face_frame(l));
  let nf = normalize(_ag_face_frame(n));
  let flip = lf.x > 0.0;
  // Unity's v runs up: uv is the mesh's (PMX, v down)
  let ub = vec2f(mix(uv.x, 1.0 - uv.x, invert), 1.0 - uv.y);
  let x0 = select(ub.x, 1.0 - ub.x, flip);
  let x1 = select(ub.x - 0.004, 1.0 - (ub.x - 0.004), flip);
  let x2 = select(ub.x + 0.004, 1.0 - (ub.x + 0.004), flip);
  let t0 = _ag_ramp(slot, vec2f(x0, ub.y));
  let t1 = _ag_ramp(slot, vec2f(x1, ub.y - 0.004));
  let t2 = _ag_ramp(slot, vec2f(x2, ub.y - 0.004));
  let w = (t0.r + t1.r + t2.r) / 3.0;
  let th = ((t0.a + t1.a + t2.a) / 3.0 * 2.0 - 1.0) * 1.5707964;
  let side = select(vec3f(-1.0, 0.0, 0.0), vec3f(1.0, 0.0, 0.0), flip);
  var ns = side * sin(th) + vec3f(0.0, 0.0, 1.0) * cos(th);
  ns = normalize(mix(ns, nf, lf.y * lf.y));
  ns = normalize(mix(nf, ns, w));
  let sm = max(smoothness, 0.001);
  let lo = -sm * w;
  let hi = w * (sm - 1.0) + 1.0;
  return (clamp(dot(ns, lf), lo, hi) - lo) / (hi - lo);
}

/**
 * The face's highlight (Uber FACE_MODE with the newer SDF), its GGX: the
 * SDF image's green and blue paint a nose and cheek glint per light angle, lit
 * where both pass a threshold set by how far the light, swung 85% toward the
 * camera, comes from the front; the painted band slides up with the view
 * (_AnisotropyShift). × _Anisotropy/π, the light's frontality and N·V. The
 * pass lays it on as u·(0.9u + 0.1)·this — ag_uber's face_spec.
 */
fn ag_face_spec(slot: u32, uv: vec2f, l: vec3f, n: vec3f, v: vec3f, anisotropy: f32, shift: f32) -> f32 {
  let lf = _ag_face_frame(l);
  let lxz = lf.xz * inverseSqrt(max(dot(lf.xz, lf.xz), 1.1754944e-38));
  // unity_CameraToWorld column 2: OpenGL-style, the camera's BACK, toward the viewer
  let cf = _ag_face_frame(vector_camera_to_world(vec3f(0.0, 0.0, 1.0))).xz;
  let hd = normalize(mix(lxz, cf, 0.85));
  let ub = vec2f(uv.x, 1.0 - uv.y);
  let s = _ag_ramp(slot, vec2f(select(ub.x, 1.0 - ub.x, hd.x < 0.0), ub.y - v.y * shift));
  let t = clamp(saturate(-hd.y - 0.70710677) * 3.4142134, 0.01, 0.99);
  let on = select(0.0, 1.0, s.g >= 1.0 - t && s.b >= t);
  return on * anisotropy / 3.14159265 * saturate((lxz.y * 0.5 + 0.5) * 4.0 - 3.0) * saturate(dot(n, v));
}

/**
 * Aether Gazer's pupil (SimPipeline/Character/Eye, ForwardBase): unlit. The
 * iris is a parallax-occlusion relief on the depth image (slot 0, red = height
 * up from 1 − depth), marched in the eye's own tangent frame toward the eye of
 * the viewer, _MinLayer..._MaxLayer layers as the view grazes; the material's
 * picture is read where the march stops, brightened by its depth × _Intensity.
 * A matcap (slot 2) on the normal map (slot 1, tangent normal as 0..1) scales
 * it by (1 + matcap), and the sparkle mask (slot 3, blue / green) adds its
 * glints, pulsing and wobbling with the clock. × level (_ProbeLightingBase).
 */
fn ag_eye(uv: vec2f, n: vec3f, v: vec3f, wp: vec3f, heightScale: f32, minLayer: f32, maxLayer: f32,
          intensity: f32, mainColor: vec3f, matColor: vec3f, matPow: f32, maskScale: f32, maskSoft: f32,
          mask2: f32, mask2Color: vec3f, mask3: f32, mask3Color: vec3f, blink: f32, blinkScale: f32,
          scaleSpeed: f32, rotateSpeed: f32, blinkAngle: f32, level: f32) -> vec3f {
  // the tangent frame of the mesh uvs, as the march walks them
  let dp1 = dpdx(wp);
  let dp2 = dpdy(wp);
  let du1 = dpdx(uv);
  let du2 = dpdy(uv);
  let det = du1.x * du2.y - du2.x * du1.y;
  let inv = select(0.0, 1.0 / det, abs(det) > 1e-12);
  let tu = (dp1 * du2.y - dp2 * du1.y) * inv;
  let tv = (dp2 * du1.x - dp1 * du2.x) * inv;
  let vt = vec3f(dot(v, safe_normal(tu)), dot(v, safe_normal(tv)), dot(v, n));
  let vz = max(abs(vt.z), 1e-3);
  let layers = mix(ceil(maxLayer), ceil(minLayer), saturate(abs(vt.z)));
  // against the view, both ways in these uvs: measured, the iris error 48 -> 10 of 255
  let stp = vec3f(-vt.xy * heightScale, vz) / (layers * vz);
  var p = vec3f(uv, 0.0) + stp;
  var prev = vec3f(uv, 0.0);
  var depth = 1.0 - textureSampleLevel(groupTexture0, diffuseSampler, p.xy, 0.0).r;
  var prevDepth = 0.0;
  for (var i = 0; i < 16; i++) {
    if (p.z >= depth) { break; }
    prev = p;
    prevDepth = depth;
    p += stp;
    depth = 1.0 - textureSampleLevel(groupTexture0, diffuseSampler, p.xy, 0.0).r;
  }
  // between the last two layers, where the ray crossed the relief
  let after = depth - p.z;
  let before = prevDepth - prev.z;
  let w = select(0.0, after / (after - before), abs(after - before) > 1e-6);
  let uvP = mix(p.xy, prev.xy, w);
  let dLast = depth;
  var alb = textureSampleLevel(diffuseTexture, diffuseSampler, uvP, 0.0).rgb * mainColor;
  alb += alb * dLast * intensity;
  // the matcap, multiplied in
  let nm = node_normal_map(textureSampleLevel(groupTexture1, diffuseSampler, uv, 0.0).rgb, 1.0, n, wp, uv);
  let vn = (camera.view * vec4f(nm, 0.0)).xy;
  let mc = textureSampleLevel(groupTexture2, diffuseSampler, vn * 0.5 + 0.5, 0.0).rgb * matColor * matPow;
  var col = alb + alb * mc;
  // the glints: the mask wobbled about the eye's centre, pulsing
  let t = camera.time;
  let a = sin(radians(cos(t * rotateSpeed) * blinkAngle));
  let c = cos(a);
  let d = uv - vec2f(0.5);
  let uvR = select(uv, vec2f(c * d.x - a * d.y, a * d.x + c * d.y) + 0.5, blink > 0.5);
  let m = textureSampleLevel(groupTexture3, diffuseSampler, uvR, 0.0);
  let lo = saturate(maskScale - maskSoft);
  let hi = saturate(maskScale + maskSoft);
  let s1 = select(0.0, smoothstep(lo, hi, m.g), mask2 > 0.5);
  let s2 = select(0.0, smoothstep(lo, hi, m.b), mask3 > 0.5);
  let k = select(1.0, (sin(12.0 * t * scaleSpeed) * 0.5 + 0.7) * blinkScale, blink > 0.5);
  col += saturate(k * s1 * mask2Color + k * s2 * mask3Color);
  return col * level;
}

/**
 * Aether Gazer's hair highlight, its angel ring (Uber _ANISOTROPIC_SPECULAR,
 * _HairLightingMode 0): a band painted in the hair's uvs (the slot's image),
 * sliding up the strands as the view climbs (_AnisotropyShift), × the ring's
 * colour and N·V·_Anisotropy. ag_uber's hair_spec; it lays on the u factor.
 */
fn ag_hair_ring(slot: u32, uv: vec2f, n: vec3f, v: vec3f, color: vec3f, anisotropy: f32, shift: f32) -> vec3f {
  let ub = vec2f(uv.x, 1.0 - uv.y);
  let b = _ag_ramp(slot, vec2f(ub.x, ub.y - v.y * shift)).rgb;
  return b * color * (saturate(dot(n, v)) * anisotropy);
}

fn group_tex0(uv: vec2f) -> vec4f { return textureSample(groupTexture0, diffuseSampler, uv); }
fn group_tex1(uv: vec2f) -> vec4f { return textureSample(groupTexture1, diffuseSampler, uv); }
fn group_tex2(uv: vec2f) -> vec4f { return textureSample(groupTexture2, diffuseSampler, uv); }
fn group_tex3(uv: vec2f) -> vec4f { return textureSample(groupTexture3, diffuseSampler, uv); }

// ─── VECTOR MATH node operations ───────────────────────────────────

fn vector_add(a: vec3f, b: vec3f) -> vec3f { return a + b; }
fn vector_subtract(a: vec3f, b: vec3f) -> vec3f { return a - b; }
fn vector_multiply(a: vec3f, b: vec3f) -> vec3f { return a * b; }
fn vector_divide(a: vec3f, b: vec3f) -> vec3f {
  return vec3f(math_divide(a.x, b.x), math_divide(a.y, b.y), math_divide(a.z, b.z));
}
fn vector_multiply_add(a: vec3f, b: vec3f, c: vec3f) -> vec3f { return a * b + c; }
fn vector_cross(a: vec3f, b: vec3f) -> vec3f { return cross(a, b); }
fn vector_project(a: vec3f, b: vec3f) -> vec3f {
  let l = dot(b, b);
  return select(vec3f(0.0), b * (dot(a, b) / l), l != 0.0);
}
fn vector_reflect(a: vec3f, b: vec3f) -> vec3f { return reflect(a, safe_normal(b)); }
fn vector_refract(a: vec3f, b: vec3f, ior: f32) -> vec3f { return refract(a, safe_normal(b), ior); }
fn vector_faceforward(a: vec3f, b: vec3f, c: vec3f) -> vec3f {
  return select(a, -a, dot(b, c) < 0.0);
}
fn vector_dot(a: vec3f, b: vec3f) -> f32 { return dot(a, b); }
fn vector_distance(a: vec3f, b: vec3f) -> f32 { return length(a - b); }
fn vector_length(a: vec3f) -> f32 { return length(a); }
fn vector_scale(a: vec3f, s: f32) -> vec3f { return a * s; }
// Blender returns the zero vector rather than NaN for a degenerate input.
fn vector_normalize(a: vec3f) -> vec3f {
  let l = length(a);
  return select(vec3f(0.0), a / l, l > 0.0);
}
fn vector_absolute(a: vec3f) -> vec3f { return abs(a); }
fn vector_minimum(a: vec3f, b: vec3f) -> vec3f { return min(a, b); }
fn vector_maximum(a: vec3f, b: vec3f) -> vec3f { return max(a, b); }
fn vector_floor(a: vec3f) -> vec3f { return floor(a); }
fn vector_ceil(a: vec3f) -> vec3f { return ceil(a); }
fn vector_fraction(a: vec3f) -> vec3f { return a - floor(a); }
fn vector_modulo(a: vec3f, b: vec3f) -> vec3f {
  return vec3f(math_modulo(a.x, b.x), math_modulo(a.y, b.y), math_modulo(a.z, b.z));
}
fn vector_snap(a: vec3f, b: vec3f) -> vec3f {
  return vec3f(math_snap(a.x, b.x), math_snap(a.y, b.y), math_snap(a.z, b.z));
}
fn vector_wrap(a: vec3f, b: vec3f, c: vec3f) -> vec3f {
  return vec3f(math_wrap(a.x, b.x, c.x), math_wrap(a.y, b.y, c.y), math_wrap(a.z, b.z, c.z));
}

/** Vector Rotate, axis-angle form — Rodrigues about an arbitrary axis. */
fn vector_rotate_axis(v: vec3f, center: vec3f, axis: vec3f, angle: f32) -> vec3f {
  let n = safe_normal(axis);
  let p = v - center;
  let c = cos(angle);
  return center + p * c + cross(n, p) * sin(angle) + n * dot(n, p) * (1.0 - c);
}
fn vector_rotate_euler(v: vec3f, center: vec3f, rot: vec3f) -> vec3f {
  let p = v - center;
  let cx = cos(rot.x); let sx = sin(rot.x);
  let cy = cos(rot.y); let sy = sin(rot.y);
  let cz = cos(rot.z); let sz = sin(rot.z);
  // XYZ order, matching Blender's default euler.
  let rx = vec3f(p.x, p.y * cx - p.z * sx, p.y * sx + p.z * cx);
  let ry = vec3f(rx.x * cy + rx.z * sy, rx.y, -rx.x * sy + rx.z * cy);
  return center + vec3f(ry.x * cz - ry.y * sz, ry.x * sz + ry.y * cz, ry.z);
}

// Blender's implicit Color → Float socket conversion uses BT.601 grayscale
// (rgb_to_grayscale in blenkernel/intern/node.cc). When a material graph plugs a
// Color output into a Math node's Value input, this is the scalar it actually sees.
fn color_to_value(c: vec3f) -> f32 {
  return 0.299 * c.r + 0.587 * c.g + 0.114 * c.b;
}

// ─── MIX node (blend_type variants) ────────────────────────────────

fn mix_blend(fac: f32, a: vec3f, b: vec3f) -> vec3f {
  return mix(a, b, fac);
}

fn mix_overlay(fac: f32, a: vec3f, b: vec3f) -> vec3f {
  let lo = 2.0 * a * b;
  let hi = vec3f(1.0) - 2.0 * (vec3f(1.0) - a) * (vec3f(1.0) - b);
  let overlay = select(hi, lo, a < vec3f(0.5));
  return mix(a, overlay, fac);
}

fn mix_multiply(fac: f32, a: vec3f, b: vec3f) -> vec3f {
  return mix(a, a * b, fac);
}

fn mix_lighten(fac: f32, a: vec3f, b: vec3f) -> vec3f {
  return mix(a, max(a, b), fac);
}

// Blender Mix (Color) blend LINEAR_LIGHT: result = mix(A, A + 2*B - 1, Fac)
fn mix_linear_light(fac: f32, a: vec3f, b: vec3f) -> vec3f {
  return mix(a, a + 2.0 * b - vec3f(1.0), fac);
}

// The rest of Blender's blend set, transcribed from
// gpu_shader_material_mix_color.glsl. Note DODGE, BURN and DIVIDE are
// per-channel with their own guards there, not vector expressions.
fn mix_add(fac: f32, a: vec3f, b: vec3f) -> vec3f { return mix(a, a + b, fac); }
fn mix_subtract(fac: f32, a: vec3f, b: vec3f) -> vec3f { return mix(a, a - b, fac); }
fn mix_darken(fac: f32, a: vec3f, b: vec3f) -> vec3f { return mix(a, min(a, b), fac); }
fn mix_difference(fac: f32, a: vec3f, b: vec3f) -> vec3f { return mix(a, abs(a - b), fac); }
fn mix_exclusion(fac: f32, a: vec3f, b: vec3f) -> vec3f {
  return max(mix(a, a + b - 2.0 * a * b, fac), vec3f(0.0));
}
fn mix_screen(fac: f32, a: vec3f, b: vec3f) -> vec3f {
  let facm = 1.0 - fac;
  return vec3f(1.0) - (vec3f(facm) + fac * (vec3f(1.0) - b)) * (vec3f(1.0) - a);
}
fn mix_soft_light(fac: f32, a: vec3f, b: vec3f) -> vec3f {
  let facm = 1.0 - fac;
  let scr = vec3f(1.0) - (vec3f(1.0) - b) * (vec3f(1.0) - a);
  return facm * a + fac * ((vec3f(1.0) - a) * b * a + a * scr);
}
fn mix_dodge_1(fac: f32, a: f32, b: f32) -> f32 {
  if (a == 0.0) { return 0.0; }
  let t = 1.0 - fac * b;
  if (t <= 0.0) { return 1.0; }
  return min(a / t, 1.0);
}
fn mix_dodge(fac: f32, a: vec3f, b: vec3f) -> vec3f {
  return vec3f(mix_dodge_1(fac, a.r, b.r), mix_dodge_1(fac, a.g, b.g), mix_dodge_1(fac, a.b, b.b));
}
fn mix_burn_1(fac: f32, a: f32, b: f32) -> f32 {
  let facm = 1.0 - fac;
  let t = facm + fac * b;
  if (t <= 0.0) { return 0.0; }
  return clamp(1.0 - (1.0 - a) / t, 0.0, 1.0);
}
fn mix_burn(fac: f32, a: vec3f, b: vec3f) -> vec3f {
  return vec3f(mix_burn_1(fac, a.r, b.r), mix_burn_1(fac, a.g, b.g), mix_burn_1(fac, a.b, b.b));
}
fn mix_divide_1(fac: f32, a: f32, b: f32) -> f32 {
  return select(a, (1.0 - fac) * a + fac * a / b, b != 0.0);
}
fn mix_divide(fac: f32, a: vec3f, b: vec3f) -> vec3f {
  return vec3f(mix_divide_1(fac, a.r, b.r), mix_divide_1(fac, a.g, b.g), mix_divide_1(fac, a.b, b.b));
}
// The HSV-routed blends: take one channel from B, the rest from A.
fn mix_hue(fac: f32, a: vec3f, b: vec3f) -> vec3f {
  let hsvB = rgb_to_hsv(b);
  if (hsvB.y == 0.0) { return a; }
  var hsv = rgb_to_hsv(a);
  hsv.x = hsvB.x;
  return mix(a, hsv_to_rgb(hsv), fac);
}
fn mix_saturation(fac: f32, a: vec3f, b: vec3f) -> vec3f {
  var hsv = rgb_to_hsv(a);
  if (hsv.y == 0.0) { return a; }
  hsv.y = mix(hsv.y, rgb_to_hsv(b).y, fac);
  return hsv_to_rgb(hsv);
}
fn mix_color_blend(fac: f32, a: vec3f, b: vec3f) -> vec3f {
  let hsvB = rgb_to_hsv(b);
  if (hsvB.y == 0.0) { return a; }
  var hsv = rgb_to_hsv(a);
  hsv.x = hsvB.x;
  hsv.y = hsvB.y;
  return mix(a, hsv_to_rgb(hsv), fac);
}
fn mix_value(fac: f32, a: vec3f, b: vec3f) -> vec3f {
  var hsv = rgb_to_hsv(a);
  hsv.z = mix(hsv.z, rgb_to_hsv(b).z, fac);
  return hsv_to_rgb(hsv);
}

// ─── Colour utility nodes ──────────────────────────────────────────

/** Gamma node — Blender guards the zero case rather than emitting NaN. */
fn node_gamma(c: vec3f, g: f32) -> vec3f {
  return vec3f(
    select(0.0, pow(c.r, g), c.r > 0.0),
    select(0.0, pow(c.g, g), c.g > 0.0),
    select(0.0, pow(c.b, g), c.b > 0.0),
  );
}

/** Map Range, linear, with the clamp Blender applies when the toggle is on. */
fn map_range_linear(v: f32, fromMin: f32, fromMax: f32, toMin: f32, toMax: f32) -> f32 {
  let d = fromMax - fromMin;
  return select(0.0, toMin + ((v - fromMin) / d) * (toMax - toMin), d != 0.0);
}
fn map_range_clamped(v: f32, fromMin: f32, fromMax: f32, toMin: f32, toMax: f32) -> f32 {
  let r = map_range_linear(v, fromMin, fromMax, toMin, toMax);
  return clamp(r, min(toMin, toMax), max(toMin, toMax));
}
/** Map Range, smoothstep interpolation. */
fn map_range_smooth(v: f32, fromMin: f32, fromMax: f32, toMin: f32, toMax: f32) -> f32 {
  let d = fromMax - fromMin;
  if (d == 0.0) { return 0.0; }
  let t = clamp((v - fromMin) / d, 0.0, 1.0);
  return toMin + (t * t * (3.0 - 2.0 * t)) * (toMax - toMin);
}

/** RGB→HSL and back, for Separate/Combine Color's HSL mode. */
fn rgb_to_hsl(c: vec3f) -> vec3f {
  let mx = max(c.r, max(c.g, c.b));
  let mn = min(c.r, min(c.g, c.b));
  let l = (mx + mn) * 0.5;
  if (mx == mn) { return vec3f(0.0, 0.0, l); }
  let d = mx - mn;
  let s = select(d / (2.0 - mx - mn), d / (mx + mn), l <= 0.5);
  var h: f32;
  if (mx == c.r) { h = (c.g - c.b) / d + select(0.0, 6.0, c.g < c.b); }
  else if (mx == c.g) { h = (c.b - c.r) / d + 2.0; }
  else { h = (c.r - c.g) / d + 4.0; }
  return vec3f(h / 6.0, s, l);
}
fn hsl_channel(p: f32, q: f32, t0: f32) -> f32 {
  var t = fract(t0);
  if (t < 1.0 / 6.0) { return p + (q - p) * 6.0 * t; }
  if (t < 0.5) { return q; }
  if (t < 2.0 / 3.0) { return p + (q - p) * (2.0 / 3.0 - t) * 6.0; }
  return p;
}
fn hsl_to_rgb(hsl: vec3f) -> vec3f {
  if (hsl.y == 0.0) { return vec3f(hsl.z); }
  let q = select(hsl.z + hsl.y - hsl.z * hsl.y, hsl.z * (1.0 + hsl.y), hsl.z < 0.5);
  let p = 2.0 * hsl.z - q;
  return vec3f(
    hsl_channel(p, q, hsl.x + 1.0 / 3.0),
    hsl_channel(p, q, hsl.x),
    hsl_channel(p, q, hsl.x - 1.0 / 3.0),
  );
}

// Luminance for Shader→RGB scalar gates (linear RGB, Rec.709 weights)
fn luminance_rec709_linear(c: vec3f) -> f32 {
  return dot(max(c, vec3f(0.0)), vec3f(0.2126, 0.7152, 0.0722));
}

/** URP's LightingLambert for the main light, plus the ambient: the light a
 *  white surface facing n receives — light·max(N·L, 0)·shadow + ambient, in
 *  Unity's units. What a toon shader in Shader Graph ramps. .rgb is the light,
 *  .a its luminance (Unity's Luminance, Rec. 709). */
fn urp_lambert(n: vec3f, l: vec3f, sun_rgb: vec3f, ambient_rgb: vec3f, shadow: f32) -> vec4f {
  let c = sun_rgb * (max(dot(n, l), 0.0) * shadow) + ambient_rgb;
  return vec4f(c, luminance_rec709_linear(c));
}

// ─── FRESNEL node ───────────────────────────────────────────────────
// Schlick approximation matching Blender's Fresnel node

fn fresnel(ior: f32, n: vec3f, v: vec3f) -> f32 {
  let r = (ior - 1.0) / (ior + 1.0);
  let f0 = r * r;
  let cos_theta = clamp(dot(n, v), 0.0, 1.0);
  let m = 1.0 - cos_theta;
  let m2 = m * m;
  let m5 = m2 * m2 * m;
  return f0 + (1.0 - f0) * m5;
}

// ─── LAYER_WEIGHT node ──────────────────────────────────────────────

fn layer_weight_fresnel(blend: f32, n: vec3f, v: vec3f) -> f32 {
  let eta = max(1.0 - blend, 1e-4);
  let r = (1.0 - eta) / (1.0 + eta);
  let f0 = r * r;
  let cos_theta = clamp(abs(dot(n, v)), 0.0, 1.0);
  let m = 1.0 - cos_theta;
  let m2 = m * m;
  let m5 = m2 * m2 * m;
  return f0 + (1.0 - f0) * m5;
}

fn layer_weight_facing(blend: f32, n: vec3f, v: vec3f) -> f32 {
  var facing = abs(dot(n, v));
  let b = clamp(blend, 0.0, 0.99999);
  if (b != 0.5) {
    let exponent = select(2.0 * b, 0.5 / (1.0 - b), b >= 0.5);
    facing = pow(facing, exponent);
  }
  return 1.0 - facing;
}

// ─── SHADER_TO_RGB (white DiffuseBSDF) ──────────────────────────────
// Eevee captures lit diffuse: (albedo/π)*sun*N·L*shadow + ambient (linear). Albedo=1.
// Matches default.ts direct term scale so VALTORGB thresholds from Blender JSON stay valid.

// ─── SUBSURFACE node ────────────────────────────────────────────────
// Marks this fragment for the screen-space scattering pass (passes/subsurface.ts)
// and passes its colour through. The strength lands in the aux target's .b via
// the epilogue, stored as a quarter so an 8-bit channel carries 0–4: 1 is
// ray-mmd's skin width, 0 leaves the pixel out of the pass.
/** The scene's ambient occlusion at this fragment (rz_scene_ao, set by the
 *  fragment's prelude): how open the surface is, 1 where the setting is off.
 *  Ambient light and reflections are multiplied by it; direct light, the sun's
 *  and the lamps', by _rzAoDirect, the share of it the setting's direct dial
 *  lets through (1 = none of it). Emission takes neither. */
var<private> _rzAo: f32 = 1.0;
var<private> _rzAoDirect: f32 = 1.0;
/** A lamp's colour as a surface receives it. */
fn _rzLampColor(i: u32) -> vec3f { return rzLightColor(i) * _rzAoDirect; }
var<private> _rzSubsurface: f32 = 0.0;

/** The aux target's .b: the subsurface strength, a quarter of it, which the
 *  scattering pass reads to find skin (0 everywhere else). */
fn rz_aux_mark() -> f32 {
  return floor(_rzSubsurface * 127.0 + 0.5) / 255.0;
}

fn rz_subsurface(strength: f32, color: vec3f) -> vec3f {
  _rzSubsurface = clamp(strength, 0.0, 4.0) * 0.25;
  return color;
}

// ─── BUMP node ──────────────────────────────────────────────────────
// Screen-space bump from a scalar height field. Needs dFdx/dFdy which
// WGSL provides as dpdx/dpdy.

fn bump(strength: f32, height: f32, normal: vec3f, world_pos: vec3f) -> vec3f {
  let dhdx = dpdx(height);
  let dhdy = dpdy(height);
  let dpdx_pos = dpdx(world_pos);
  let dpdy_pos = dpdy(world_pos);
  let perturbed = normalize(normal) - strength * (dhdx * normalize(cross(dpdy_pos, normal)) + dhdy * normalize(cross(normal, dpdx_pos)));
  return normalize(perturbed);
}

// LH engine + WebGPU fragment Y: flip dhdy contribution so height peaks read as outward bumps vs Blender reference
// The same bump measured against the WORLD instead of the screen.
//
// bump_lh below takes dpdx(height) — the change across one PIXEL — and drops
// the world size of that pixel on the floor when it normalizes the cross
// products. Its slope is therefore per pixel, so the same surface ripples at a
// distance, where a pixel spans metres, and goes glass-flat underfoot, where it
// spans millimetres. For skin and cloth that reads as detail which holds its
// size on screen, which is why it stays; for water it is the difference between
// a pool and a mirror, because water is the thing you stand next to.
//
// Dividing each derivative by its own footprint gives the true world gradient:
// view-independent, and strength becomes a real slope — 0.25 means a quarter
// rise over a run, whatever the camera does.
fn bump_world(strength: f32, height: f32, normal: vec3f, world_pos: vec3f) -> vec3f {
  let dpdx_pos = dpdx(world_pos);
  let dpdy_pos = dpdy(world_pos);
  let dhdx = dpdx(height) / max(length(dpdx_pos), 1e-8);
  let dhdy = dpdy(height) / max(length(dpdy_pos), 1e-8);
  let perturbed = normalize(normal) - strength * (dhdx * normalize(cross(dpdy_pos, normal)) - dhdy * normalize(cross(normal, dpdx_pos)));
  return normalize(perturbed);
}

// Blender's Bump node, term for term (node_bump in its
// gpu_shader_material_bump.glsl): the height is a DISTANCE off the surface in
// world units, so the slope is true to the surface at any zoom, and strength
// mixes the surface's normal toward the bumped one instead of scaling the
// slope. Free of handedness: the determinant carries the frame's.
fn bump_distance(strength: f32, distance: f32, height: f32, normal: vec3f, world_pos: vec3f) -> vec3f {
  let N = normalize(normal);
  let dPdx = dpdx(world_pos);
  let dPdy = dpdy(world_pos);
  let Rx = cross(dPdy, N);
  let Ry = cross(N, dPdx);
  let det = dot(dPdx, Rx);
  let surfgrad = dpdx(height) * Rx + dpdy(height) * Ry;
  let bumped = abs(det) * N - distance * sign(det) * surfgrad;
  let result = select(N, normalize(bumped), dot(bumped, bumped) > 1e-20);
  return normalize(mix(N, result, clamp(strength, 0.0, 1.0)));
}

fn bump_lh(strength: f32, height: f32, normal: vec3f, world_pos: vec3f) -> vec3f {
  let dhdx = dpdx(height);
  let dhdy = dpdy(height);
  let dpdx_pos = dpdx(world_pos);
  let dpdy_pos = dpdy(world_pos);
  let perturbed = normalize(normal) - strength * (dhdx * normalize(cross(dpdy_pos, normal)) - dhdy * normalize(cross(normal, dpdx_pos)));
  return normalize(perturbed);
}

// ─── NOISE texture (Perlin-style) ───────────────────────────────────
// Simplified gradient noise matching Blender's default noise output.

// PCG-style integer hash. Replaces the classic 'fract(sin(q) * LARGE)' trick because
// WebKit's Metal backend compiles 'sin' to a full transcendental op (slow), while
// Safari's Apple-GPU scalar ALU handles int muls/xors near free. Inputs arrive as
// integer-valued floats (floor(p) + unit offsets) from _noise3, so vec3i cast is exact.
fn _hash33(p: vec3f) -> vec3f {
  var h = vec3u(vec3i(p) + vec3i(32768));
  h = h * vec3u(1664525u, 1013904223u, 2654435761u);
  h = (h.yzx ^ h) * vec3u(2246822519u, 3266489917u, 668265263u);
  h = h ^ (h >> vec3u(16u));
  // Mask to 24 bits — above that f32 loses precision on the u32→f32 convert.
  let hm = h & vec3u(16777215u);
  return vec3f(hm) * (2.0 / 16777216.0) - 1.0;
}

fn _noise3(p: vec3f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);

  return mix(
    mix(
      mix(dot(_hash33(i + vec3f(0,0,0)), f - vec3f(0,0,0)),
          dot(_hash33(i + vec3f(1,0,0)), f - vec3f(1,0,0)), u.x),
      mix(dot(_hash33(i + vec3f(0,1,0)), f - vec3f(0,1,0)),
          dot(_hash33(i + vec3f(1,1,0)), f - vec3f(1,1,0)), u.x), u.y),
    mix(
      mix(dot(_hash33(i + vec3f(0,0,1)), f - vec3f(0,0,1)),
          dot(_hash33(i + vec3f(1,0,1)), f - vec3f(1,0,1)), u.x),
      mix(dot(_hash33(i + vec3f(0,1,1)), f - vec3f(0,1,1)),
          dot(_hash33(i + vec3f(1,1,1)), f - vec3f(1,1,1)), u.x), u.y),
    u.z);
}

fn tex_noise(p: vec3f, scale: f32, detail: f32, roughness: f32, distortion: f32) -> f32 {
  var q = p;
  if (abs(distortion) > 1e-6) {
    let w = _noise3(p * scale * 1.37 + vec3f(2.31, 5.17, 8.09));
    q = p + (w * 2.0 - 1.0) * distortion;
  }
  let coords = q * scale;
  var value = 0.0;
  var amplitude = 1.0;
  var frequency = 1.0;
  var total_amp = 0.0;
  let octaves = i32(clamp(detail, 0.0, 15.0)) + 1;
  for (var i = 0; i < octaves; i++) {
    value += amplitude * _noise3(coords * frequency);
    total_amp += amplitude;
    amplitude *= roughness;
    frequency *= 2.0;
  }
  return value / max(total_amp, 1e-6) * 0.5 + 0.5;
}

// tex_noise specialization: detail=2.0 (3 octaves), roughness=0.5, distortion=0.
// WebKit can't unroll tex_noise's for-loop because 'octaves' is a runtime value;
// this variant is fully unrolled with constants folded (total_amp = 1.75).
fn tex_noise_d2(p: vec3f, scale: f32) -> f32 {
  let c = p * scale;
  let v = _noise3(c) + 0.5 * _noise3(c * 2.0) + 0.25 * _noise3(c * 4.0);
  return v * (1.0 / 1.75) * 0.5 + 0.5;
}

// ─── TEX_GRADIENT (linear) ──────────────────────────────────────────
// Used by Stockings preset. Maps the input vector's X to a 0–1 gradient.

fn tex_gradient_linear(uv: vec3f) -> f32 {
  return clamp(uv.x, 0.0, 1.0);
}

// ─── TEX_VORONOI ────────────────────────────────────────────────────
// 3D F1 voronoi. _f1 returns Distance; _color returns per-cell hash color
// (matches Blender voronoi.cc: outColor = hash_int3_to_float3(cell + targetOffset)).

fn tex_voronoi_f1(p: vec3f, scale: f32) -> f32 {
  let coords = p * scale;
  let i = floor(coords);
  let f = fract(coords);
  var min_dist = 1e10;
  for (var z = -1; z <= 1; z++) {
    for (var y = -1; y <= 1; y++) {
      for (var x = -1; x <= 1; x++) {
        let neighbor = vec3f(f32(x), f32(y), f32(z));
        let point = _hash33(i + neighbor) * 0.5 + 0.5;
        let diff = neighbor + point - f;
        min_dist = min(min_dist, dot(diff, diff));
      }
    }
  }
  return sqrt(min_dist);
}

// The per-cell jitter hash IS the Color output in Blender — reuse the same hash
// tap for jitter + color instead of computing two.
fn tex_voronoi_color(p: vec3f, scale: f32) -> vec3f {
  let coords = p * scale;
  let i = floor(coords);
  let f = fract(coords);
  var min_dist = 1e10;
  var min_hash = vec3f(0.5);
  for (var z = -1; z <= 1; z++) {
    for (var y = -1; y <= 1; y++) {
      for (var x = -1; x <= 1; x++) {
        let neighbor = vec3f(f32(x), f32(y), f32(z));
        let h = _hash33(i + neighbor) * 0.5 + 0.5;
        let diff = neighbor + h - f;
        let d = dot(diff, diff);
        if (d < min_dist) {
          min_dist = d;
          min_hash = h;
        }
      }
    }
  }
  return min_hash;
}

// ─── SEPXYZ node ────────────────────────────────────────────────────

fn separate_xyz(v: vec3f) -> vec3f { return v; }

// ─── VECT_MATH (cross product) ──────────────────────────────────────

fn vect_math_cross(a: vec3f, b: vec3f) -> vec3f { return cross(a, b); }

// ─── MAPPING node ───────────────────────────────────────────────────
// Point-type mapping: scale, rotate (euler XYZ), translate.

fn mapping_point(v: vec3f, loc: vec3f, rot: vec3f, scl: vec3f) -> vec3f {
  var p = v * scl;
  // simplified: skip rotation when all angles are zero (common case)
  if (abs(rot.x) + abs(rot.y) + abs(rot.z) > 1e-6) {
    let cx = cos(rot.x); let sx = sin(rot.x);
    let cy = cos(rot.y); let sy = sin(rot.y);
    let cz = cos(rot.z); let sz = sin(rot.z);
    let rx = vec3f(p.x, cx*p.y - sx*p.z, sx*p.y + cx*p.z);
    let ry = vec3f(cy*rx.x + sy*rx.z, rx.y, -sy*rx.x + cy*rx.z);
    p = vec3f(cz*ry.x - sz*ry.y, sz*ry.x + cz*ry.y, ry.z);
  }
  return p + loc;
}

// ─── NORMAL_MAP node (tangent-space) ────────────────────────────────
// Applies a tangent-space normal map. Requires TBN from vertex stage.

fn normal_map(strength: f32, map_color: vec3f, normal: vec3f, tangent: vec3f, bitangent: vec3f) -> vec3f {
  let ts = map_color * 2.0 - 1.0;
  let perturbed = normalize(tangent * ts.x + bitangent * ts.y + normal * ts.z);
  return normalize(mix(normal, perturbed, strength));
}

// ─── URP's direct specular ──────────────────────────────────────────

// URP's direct-light specular, as a game on URP (or a fork of it) shades its
// lamps and sun: D·V·F folded into a2 / (d²·max(0.1, LoH²)·(4a + 2)), a the
// SQUARED roughness, exactly as URP writes it — this engine's lights are in
// Unity's units (LIGHT UNITS). Returns BRDF × NL.
fn bsdf_urp(N: vec3f, L: vec3f, V: vec3f, NL: f32, roughness: f32) -> f32 {
  let a = max(roughness * roughness, 6.1035156e-5);
  let a2 = a * a;
  let H = safe_normal(L + V);
  let NH = max(dot(N, H), 0.0);
  let LH = max(dot(L, H), 0.0);
  let d = NH * NH * (a2 - 1.0) + 1.00001;
  return a2 / (d * d * max(0.1, LH * LH) * (a * 4.0 + 2.0)) * NL;
}


// The PMX sphere map, applied the way MMD applies it: the texture is a
// VIEW-SPACE lighting mask, sampled by the camera-space normal rather than by
// any UV the mesh carries, which is why it tracks the viewer and reads as a
// highlight. The material's own mode picks the operator — .sph (1) multiplies
// the shaded base, .spa (2) adds — so a graph asks for the effect and the model
// decides which it meant. Mode 0, or a material with no sphere texture (the 1×1
// white fallback is bound then), is an exact no-op.
// The PMX toon ramp, top row lit (fac 1) to bottom row shadowed (fac 0), down
// the first column as MMD samples it. Rows are loaded and blended here rather
// than sampled: a sampler would wrap the bottom row into the top, and a load
// is legal in any control flow a graph puts it in.
fn pmx_toon_map(fac: f32) -> vec3f {
  let size = textureDimensions(toonTexture, 0);
  let last = max(size.y, 1u) - 1u;
  let v = clamp(1.0 - fac, 0.0, 1.0) * f32(last);
  let y0 = min(u32(floor(v)), last);
  let y1 = min(y0 + 1u, last);
  let a = textureLoad(toonTexture, vec2u(0u, y0), 0).rgb;
  let b = textureLoad(toonTexture, vec2u(0u, y1), 0).rgb;
  return mix(a, b, v - floor(v));
}

fn pmx_sphere_map(base: vec3f, strength: f32, N: vec3f) -> vec3f {
  if (material.sphereMode < 0.5) {
    return base;
  }
  let camera_n = safe_normal((camera.view * vec4f(N, 0.0)).xyz);
  let sphere_uv = clamp(camera_n.xy * 0.5 + vec2f(0.5), vec2f(0.0), vec2f(1.0));
  let sphere_rgb = textureSample(sphereTexture, diffuseSampler, sphere_uv).rgb;
  let amount = max(strength, 0.0);
  if (material.sphereMode < 1.5) {
    return mix(base, base * sphere_rgb, min(amount, 1.0));
  }
  return base + sphere_rgb * amount;
}

// ─── The scene's lamps, on a PBR closure ───────────────────────────
//
// A lamp reaches a material as rzLightsDiffuse, added outside the graph and
// multiplied by the raw texture: Lambert and nothing else, because that layer
// cannot know what the surface is. On a principled closure it can. A floor at
// roughness 0.23 under forty candles carries forty glints, and a metal
// REFLECTS a lamp instead of having it painted on — without this a ported
// stage is a photograph of itself, lit but never shining.
//
// Same reach as _rzLightOne: the inverse square past the lamp's bulb, the
// (1 − (d/R)⁴)² window that makes the radius real, the squared cone. N·L is
// inside bsdf_ggx. Declared here for bsdf_ggx and resolved against the lights
// API the material prelude brings; the ground pass takes that API without
// this file and is untouched.
//
// It walks the light grid a second time — the lamps THIS CELL can see, which
// is what the grid is for — and with no lamps at all neither walk runs.

// The walk also yields the DIFFUSE layer, against the prelude's normal
// (_rzLampN, not the mapped N) and in the order rzLightsDiffuse sums it, so the
// epilogue's rzLightsDiffuseOnce is that function's exact answer without a
// second pass over the grid. See lights.ts.
//
// Each highlight also comes out as Blender's Principled draws it (.p, and .q
// weighted by its rise toward grazing, _rzGrazing), for a closure that asks
// for it (urp_lit's fresnel): its reflectance is then f0·p + (1 − f0)·q per
// lamp. URP's own
// lobe is not that with a Fresnel added — its V·F shortcut,
// 1/(max(0.1, L·H²)(4a + 2)), already rises at grazing, and Schlick on top of
// it counted the rise twice (a third too bright in a glossy floor's
// reflection of a strip).
struct _RzLampPair { d: vec3f, s: vec3f, p: vec3f, q: vec3f, b: vec3f };
// THE LOBES THIS MATERIAL READS, set per compile (compileGraph): URP's (.s) and
// Principled's (.p, .q). A Lit at fresnel 0 reads only the first, at fresnel 1
// only the second, and the lobe nothing reads is compiled out of every lamp.
const RZ_LOBE_URP: bool = /*RZ_LOBE_URP*/true;
const RZ_LOBE_PRINCIPLED: bool = /*RZ_LOBE_PRINCIPLED*/true;
var<private> _rzLampPrincipled: vec3f = vec3f(0.0);
var<private> _rzLampPrincipledGrazing: vec3f = vec3f(0.0);

/**
 * How far a Principled surface's reflectance rises from f0 toward 1 at this
 * pair of directions: the EXACT Fresnel of a dielectric at Principled's
 * default IOR 1.5 (f0 0.04), as Cycles evaluates it, put as
 * (F(L·H) − 0.04)/0.96 so f0 + (1 − f0)·this is that Fresnel. Schlick's
 * (1 − L·H)⁵ is a sixth low from 45° to 65°, a few percent high past 80°. For a metal (f0 its
 * colour) it stands in for Cycles' F82 tint, close where (1 − f0) is small.
 */
fn _rzGrazing(l: vec3f, v: vec3f) -> f32 {
  let c = clamp(dot(l, safe_normal(l + v)), 1e-4, 1.0);
  let g = sqrt(1.25 + c * c);            // n² − 1 + c², n = 1.5
  let a = (g - c) / (g + c);
  let b = (c * (g + c) - 1.0) / (c * (g - c) + 1.0);
  let f = 0.5 * a * a * (1.0 + b * b);
  return saturate((f - 0.04) / 0.96);
}

/**
 * Cycles' microfacet lobe without its Fresnel: GGX's D and Smith's
 * height-correlated visibility, α = roughness², times π for this engine's
 * light units (LIGHT UNITS — URP's lobe carries the same π). Returns
 * π·D·V; the caller multiplies by N·L (or a tube's irradiance) and the
 * reflectance.
 */
fn _rzGgxSmith(N: vec3f, L: vec3f, V: vec3f, roughness: f32) -> f32 {
  let a = max(roughness * roughness, 6.1035156e-5);
  let a2 = a * a;
  let H = safe_normal(L + V);
  let NH = saturate(dot(N, H));
  let NL = saturate(dot(N, L));
  let NV = clamp(dot(N, V), 1e-4, 1.0);
  let d = NH * NH * (a2 - 1.0) + 1.0;
  let vis = 0.5 / max(NL * sqrt(NV * NV * (1.0 - a2) + a2) + NV * sqrt(NL * NL * (1.0 - a2) + a2), 1e-5);
  return a2 / max(d * d, 1e-8) * vis;
}

/** One point of a tube's highlight, per unit of its length: (URP's lobe,
 *  Principled's, Principled's grazing part), each × the strip's cosine there
 *  (1 for a tube glowing every way), the surface's and 1/r². */
fn _rzTubeSample(x: vec3f, p: vec3f, n: vec3f, v: vec3f, roughness: f32, facing: f32, aim: vec3f, bulb: f32) -> vec3f {
  let d = x - p;
  let rr = max(length(d), 1e-4);
  let l = d / rr;
  let ce = select(1.0, max(-dot(aim, l), 0.0), facing > 0.5);
  let cr = max(dot(n, l), 0.0);
  if (ce <= 0.0 || cr <= 0.0) { return vec3f(0.0); }
  let k = ce / max(rr * rr, bulb * bulb);
  var lobes = vec3f(0.0);
  if (RZ_LOBE_URP) { lobes.x = bsdf_urp(n, l, v, cr, roughness) * k; }
  if (RZ_LOBE_PRINCIPLED) {
    let pp = _rzGgxSmith(n, l, v, roughness) * cr * k;
    lobes.y = pp;
    lobes.z = pp * _rzGrazing(l, v);
  }
  return lobes;
}

/**
 * A tube's diffuse and highlight (see _rzTubeIrradiance in lights.ts).
 *
 * THE HIGHLIGHT IS INTEGRATED ALONG IT: the lobe at each point of the strip,
 * with its cosine, the surface's and 1/r², by Gauss-Legendre over three pieces
 * split around where the reflected ray passes nearest the segment — 4 points
 * across the lobe's window there, 2 on either side. The window's half-width
 * is the lobe's own at that distance, 0.85·α·d/sin (the ray's angle to the
 * tube), plus the bulb. Against the exact integral over a 2 × 0.1 m strip
 * from twelve views it is within 5% at roughness 0.35 and 7% at 0.6 (a
 * quarter low at 0.15, where the lobe is narrower than the strip is wide).
 * Karis's representative point, the lobe's peak times the whole strip's
 * light, was 0.2 to 2 times it across one floor.
 */
fn _rzTubeOne(i: u32, p: vec3f, n: vec3f, v: vec3f, roughness: f32, c: vec3f, h: vec3f, reach: f32) -> _RzLampPair {
  var out = _RzLampPair(vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0));
  let q = _rzTubeNearest(p, c, h);
  let qd = length(q - p);
  if (qd >= reach) { return out; }
  let t = clamp(qd / max(reach, 1e-4), 0.0, 1.0);
  let t2 = t * t;
  let window = 1.0 - t2 * t2;
  let bulb = rzLightNear(i);
  let aim = rzLightAim(i);
  let facing = select(0.0, 1.0, dot(aim, aim) > 0.5);
  let col = _rzLampColor(i) * (window * window);
  out.d = col * _rzTubeIrradiance(p, _rzLampN, c, h, aim, bulb);
  if (rzLightSpecular(i) <= 0.0 || _rzTubeIrradiance(p, n, c, h, aim, bulb) <= 0.0) { return out; }
  let r = reflect(-v, n);
  let L0 = c - h - p;
  let Ld = 2.0 * h;
  let lenD = max(length(Ld), 1e-6);
  let rLd = dot(r, Ld);
  let s0 = clamp((dot(r, L0) * rLd - dot(L0, Ld)) / max(dot(Ld, Ld) - rLd * rLd, 1e-8), 0.0, 1.0);
  let dr = length(L0 + Ld * s0);
  let sinT = sqrt(max(1.0 - (rLd / lenD) * (rLd / lenD), 1e-4));
  let a = max(roughness * roughness, 6.1035156e-5);
  let w = min(0.85 * a * dr / (lenD * sinT) + bulb / lenD, 1.0);
  let lo = max(s0 - w, 0.0);
  let hi = min(s0 + w, 1.0);
  let base = c - h;
  var acc = vec3f(0.0);
  // the two side pieces, 2 points each (±1/√3, weight 1)
  let g2 = 0.5773503;
  if (lo > 1e-6) {
    let m = lo * 0.5;
    acc = acc + (_rzTubeSample(base + Ld * (m - m * g2), p, n, v, roughness, facing, aim, bulb)
               + _rzTubeSample(base + Ld * (m + m * g2), p, n, v, roughness, facing, aim, bulb)) * m;
  }
  if (hi < 1.0 - 1e-6) {
    let m = (1.0 - hi) * 0.5;
    let mid = hi + m;
    acc = acc + (_rzTubeSample(base + Ld * (mid - m * g2), p, n, v, roughness, facing, aim, bulb)
               + _rzTubeSample(base + Ld * (mid + m * g2), p, n, v, roughness, facing, aim, bulb)) * m;
  }
  // the lobe's window, 4 points
  let m = (hi - lo) * 0.5;
  let mid = lo + m;
  acc = acc + (_rzTubeSample(base + Ld * (mid - m * 0.8611363), p, n, v, roughness, facing, aim, bulb) * 0.3478548
             + _rzTubeSample(base + Ld * (mid - m * 0.3399810), p, n, v, roughness, facing, aim, bulb) * 0.6521452
             + _rzTubeSample(base + Ld * (mid + m * 0.3399810), p, n, v, roughness, facing, aim, bulb) * 0.6521452
             + _rzTubeSample(base + Ld * (mid + m * 0.8611363), p, n, v, roughness, facing, aim, bulb) * 0.3478548) * m;
  out.s = col * acc.x;
  out.p = col * acc.y;
  out.q = col * acc.z;
  return out;
}

// Lit's translucency: set before its lamp walk, which then also sums the light
// landing on the FAR side of the surface (the prelude normal turned round).
var<private> _rzLampWantBack: bool = false;
var<private> _rzLampBack: vec3f;
/** The mean free path per channel, world units, of the surface being shaded. */
var<private> _rzLampMfp: vec3f;
/** The size of form a scatter's reach is measured against when it wraps the
 *  light round a terminator: a path as long as this wraps it all the way. */
const RZ_SCATTER_FORM: f32 = 2.5;
/** How far a shadow's edge is carried, in mean free paths. */
const RZ_SCATTER_REACH: f32 = 1.5;

/** N·L as a scattering surface receives it, per channel: the light carried
 *  past the terminator by a path of this length. */
fn _rzScatterWrap(ndl: f32, mfp: vec3f) -> vec3f {
  let w = clamp(mfp / RZ_SCATTER_FORM, vec3f(0.0), vec3f(1.0));
  // between the wrap that keeps a face square to the light whole and the one
  // that takes from it all the far side gains: fitted to Blender's hair,
  // skin and wings together
  return clamp((vec3f(ndl) + w) / pow(vec3f(1.0) + w, vec3f(1.5)), vec3f(0.0), vec3f(1.0));
}

fn _rzLampOne(i: u32, p: vec3f, n: vec3f, v: vec3f, roughness: f32) -> _RzLampPair {
  var out = _RzLampPair(vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0));
  if (!_rzLightReaches(i)) { return out; }
  let pr = _rzLightVec(i, 0u);
  let d = pr.xyz - p;
  let dist = length(d);
  let h = rzLightTube(i);
  if (dist >= pr.w + length(h)) { return out; }
  if (RZ_LAMP_TUBES && dot(h, h) > 0.0) { return _rzTubeOne(i, p, n, v, roughness, pr.xyz, h, pr.w); }
  let toLight = d / max(dist, 1e-4);
  let ndlRaw = dot(_rzLampN, toLight);
  let ndlD = max(ndlRaw, 0.0);
  let ndl = dot(n, toLight);
  // The far side's share is worked out only for a surface that passes light
  // (Lit's translucency): everything else leaves a lamp behind it here.
  if (ndlD <= 0.0 && ndl <= 0.0 && !_rzLampWantBack) { return out; }
  let t = clamp(dist / max(pr.w, 1e-4), 0.0, 1.0);
  let t2 = t * t;
  let window = 1.0 - t2 * t2;
  let bulb = rzLightNear(i);
  let falloff = window * window / max(dist * dist, bulb * bulb);
  // A point light's cone saturates to 1, so a scene with no spots skips it.
  var aim = 1.0;
  if (RZ_LAMP_SPOTS) {
    let cone = rzLightCone(i);
    aim = clamp((dot(-toLight, rzLightAim(i)) - cone.x) / max(cone.y - cone.x, 1e-4), 0.0, 1.0);
    // Outside a spot's cone everything below is scaled by zero: stop before the
    // cookie is read and the highlight is worked out for nothing.
    if (aim <= 0.0) { return out; }
  }
  let cRaw = _rzLampColor(i) * rzLightCookie(i, toLight);
  let shade = _rzLampShadow(i, p, _rzLampN);
  // A scattering surface: the light wraps past the terminator, and a shadow's
  // edge is as soft as the path under the surface is long, channel by channel
  // (red travels furthest). What this adds over the plain diffuse below is
  // kept apart, as the surface's own.
  if (_rzLampWantBack) {
    // each channel's shadow is read over its own path's reach: the longest
    // and the next, and the shortest halfway from that to the sharp one
    let m3 = _rzLampMfp * RZ_SCATTER_REACH;
    let far = max(m3.x, max(m3.y, m3.z));
    let near = min(m3.x, min(m3.y, m3.z));
    let mid = m3.x + m3.y + m3.z - far - near;
    let sFar = _rzLampShadowWide(i, p, _rzLampN, far);
    let sMid = _rzLampShadowWide(i, p, _rzLampN, mid);
    let sNear = mix(shade, sMid, clamp(near / max(mid, 1e-4), 0.0, 1.0));
    let thin = select(select(vec3f(sNear), vec3f(sMid), m3 >= vec3f(mid)), vec3f(sFar), m3 >= vec3f(far));
    out.b = cRaw * (falloff * aim * aim) * (_rzScatterWrap(ndlRaw, _rzLampMfp) * thin - vec3f(ndlD * shade));
  }
  if (ndlD <= 0.0 && ndl <= 0.0) { return out; }
  let c = cRaw * shade;
  if (ndlD > 0.0) { out.d = c * (ndlD * falloff * aim * aim); }
  if (ndl > 0.0) {
    let k = falloff * aim * aim * rzLightSpecular(i);
    if (RZ_LOBE_URP) { out.s = c * (bsdf_urp(n, toLight, v, ndl, roughness) * k); }
    // A lamp with a size is a wider highlight (Karis' sphere light: the lobe
    // opened by the angle the bulb fills). Principled's lobe only: URP's
    // lamps are points, and a game stage's highlights stay as they were. A
    // lamp that names no size (the default bulb) is a point here too.
    if (RZ_LOBE_PRINCIPLED) {
      let wide = sqrt(clamp(roughness * roughness + max(bulb - RZ_LAMP_NEAR, 0.0) / (2.0 * max(dist, 1e-4)), 0.0, 1.0));
      out.p = c * (_rzGgxSmith(n, toLight, v, wide) * ndl * k);
      out.q = out.p * _rzGrazing(toLight, v);
    }
  }
  return out;
}

fn rzLampsSpecular(p: vec3f, n: vec3f, v: vec3f, roughness: f32) -> vec3f {
  var d = vec3f(0.0);
  var s = vec3f(0.0);
  var pr = vec3f(0.0);
  var q = vec3f(0.0);
  var back = vec3f(0.0);
  // One walk, one call site (see _rzLampWalkStart): the grid's lamps for this
  // cell, then the effects'.
  var walk = _rzLampWalkStart(p);
  for (var step = 0u; step < RZ_LAMP_WALK_STEPS; step = step + 1u) {
    walk = _rzLampWalkNext(walk);
    let i = walk.i;
    if (i == RZ_LAMP_WALK_END) { break; }
    let one = _rzLampOne(i, p, n, v, roughness);
    d = d + one.d;
    s = s + one.s;
    pr = pr + one.p;
    q = q + one.q;
    back = back + one.b;
  }
  _rzLampBack = back;
  _rzLampPrincipled = pr;
  _rzLampPrincipledGrazing = q;
  // The first closure's walk speaks for the fragment; a second principled in
  // the same graph shares p and the prelude normal, so its answer is the same.
  if (!_rzLampDiffuseSet) {
    _rzLampDiffuse = d;
    _rzLampDiffuseSet = true;
  }
  return s;
}

// ─── Additional lights, handed to the graph ─────────────
//
// Shader Graph's "Additional Lights" idiom: every lamp's diffuse and a
// Blinn-Phong highlight, pow(N·H, e), for the graph to combine the way its
// shader does. The game's water adds the diffuse into its body BEFORE tinting
// it by its own colour and glints each lamp on that lobe — neither of which
// the epilogue's layer (lamps × the slot-0 picture, added after) can say. So a
// graph that reads them owns the lamps' diffuse and the epilogue adds none.
//
// Same reach as _rzLightOne: bulb, window, squared cone, cookie. A point
// behind the surface gets neither term, as the game's step(N·L ≥ 0) has it.

fn _rzAddLightOne(i: u32, p: vec3f, n: vec3f, v: vec3f, e: f32) -> _RzLampPair {
  var out = _RzLampPair(vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0));
  if (!_rzLightReaches(i)) { return out; }
  let pr = _rzLightVec(i, 0u);
  // a tube is met at its nearest point here: a graph's Blinn-Phong glint has
  // no representative-point form
  let tube = rzLightTube(i);
  let at = select(pr.xyz, _rzTubeNearest(p, pr.xyz, tube), RZ_LAMP_TUBES && dot(tube, tube) > 0.0);
  let d = at - p;
  let dist = length(d);
  if (dist >= pr.w) { return out; }
  let toLight = d / max(dist, 1e-4);
  let ndl = dot(n, toLight);
  if (ndl < 0.0) { return out; }
  let t = clamp(dist / max(pr.w, 1e-4), 0.0, 1.0);
  let t2 = t * t;
  let window = 1.0 - t2 * t2;
  let bulb = rzLightNear(i);
  let falloff = window * window / max(dist * dist, bulb * bulb);
  // A point light's cone saturates to 1, so a scene with no spots skips it.
  var aim = 1.0;
  if (RZ_LAMP_SPOTS) {
    let cone = rzLightCone(i);
    aim = clamp((dot(-toLight, rzLightAim(i)) - cone.x) / max(cone.y - cone.x, 1e-4), 0.0, 1.0);
    // Outside a spot's cone everything below is scaled by zero: stop before the
    // cookie is read and the highlight is worked out for nothing.
    if (aim <= 0.0) { return out; }
  }
  let reach = _rzLampColor(i) * rzLightCookie(i, toLight) * (falloff * aim * aim * _rzLampShadow(i, p, n));
  out.d = reach * ndl;
  out.s = reach * pow(saturate(dot(n, safe_normal(toLight + v))), e) * rzLightSpecular(i);
  return out;
}

fn rz_additional_lights(p: vec3f, n: vec3f, v: vec3f, e: f32) -> _RzLampPair {
  var acc = _RzLampPair(vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0));
  // One walk, one call site (see _rzLampWalkStart in lights.ts).
  var walk = _rzLampWalkStart(p);
  for (var step = 0u; step < RZ_LAMP_WALK_STEPS; step = step + 1u) {
    walk = _rzLampWalkNext(walk);
    let i = walk.i;
    if (i == RZ_LAMP_WALK_END) { break; }
    let one = _rzAddLightOne(i, p, n, v, e);
    acc.d = acc.d + one.d;
    acc.s = acc.s + one.s;
  }
  _rzLampDiffuseTaken = true;
  return acc;
}

// ─── Principled's sheen ─────────────────────────────────────────────
// How much light a sheen of weight 1 and a white tint returns at this view
// angle: EEVEE's own curve, term for term (principled_sheen in Blender's
// gpu_shader_material_principled.glsl — a fit to the microfibre lobe's
// albedo). Checked against a sheen-only ball rendered in Blender.
fn rz_sheen_albedo(nv: f32, roughness: f32) -> f32 {
  let r = clamp(roughness, 0.0, 1.0);
  let den = 35.6694 * r * r - 24.4269 * r * nv - 0.1405 * nv * nv + 6.1211 * r + 0.28105 * nv - 0.1405;
  let num = 58.5299 * r * r - 85.0941 * r * nv + 9.8955 * nv * nv + 1.9250 * r + 74.2268 * nv - 0.2246;
  return saturate(den / num);
}

// ─── Lit: URP's PBR, term for term ─────────────
//
// What Unity's Lit shader (URP's UniversalFragmentPBR) computes, so a
// surface authored with its inputs looks the way it does in Unity: stage,
// props, scenery and weather. Light units are Unity's (see LIGHT UNITS in
// lights.ts) — no 1/π anywhere.

/** URP's EnvironmentBRDFSpecular: the reflection's reflectance —
 *  1/(α² + 1)·mix(f0, grazing, (1 − N·V)⁴), grazing = saturate(s + reflectivity). */
fn urp_env_brdf(f0: vec3f, roughness: f32, smoothness: f32, reflectivity: f32, NV: f32) -> vec3f {
  let a = max(roughness * roughness, 0.0078125);
  let grazing = saturate(smoothness + reflectivity);
  let f = pow(saturate(1.0 - NV), 4.0);
  return (1.0 / (a * a + 1.0)) * mix(f0, vec3f(grazing), f);
}

/**
 * A box projection: where a ray from p along d leaves the box, seen from the
 * probe's capture point. What turns one cube captured at the middle of a room
 * into a reflection that lines up with that room from anywhere inside it —
 * the floor near the bar reflects the bar, not whatever was opposite the
 * capture point. A point outside the box (or a box of zero size) keeps the
 * plain direction.
 */
fn rz_box_project(d: vec3f, p: vec3f, bmin: vec3f, bmax: vec3f, c: vec3f) -> vec3f {
  let dd = select(d, vec3f(1e-5), abs(d) < vec3f(1e-5));
  let far = max((bmax - p) / dd, (bmin - p) / dd);
  let t = min(min(far.x, far.y), far.z);
  let inside = all(p > bmin) && all(p < bmax);
  return select(d, normalize(p + d * t - c), inside && t > 0.0);
}

/**
 * A flat mirror's reflection (Engine.setMaterialMirror): still water, a
 * polished floor. The scene was drawn again from the camera folded through
 * the plane, so this point's own position through that camera is the texel
 * its reflection landed on — exact, where a probe is a blur from somewhere
 * else.
 *
 * Everything else stays the material's: its Fresnel weighs this, its
 * roughness picks how soft (the target's mips, on the probe's own curve), and
 * its normal BREAKS the picture — a ripple leans the reflected ray off the
 * flat mirror's, and the lookup slides along the plane by that lean, as far
 * as a ray leaving at that angle travels before it meets something
 * (RZ_PLANAR_REACH, nearer the eye less: a ripple under the camera is small
 * on screen).
 *
 * Where the pass drew nothing the ray left the scene: the sky, from the world.
 */
const RZ_PLANAR_REACH: f32 = 25.0;
fn rzPlanarSpecular(dir: vec3f, wp: vec3f, r: f32) -> vec3f {
  let toEye = camera.viewPos - wp;
  let v = normalize(toEye);
  let pn = probe.mirrorPlane.xyz * sign(dot(v, probe.mirrorPlane.xyz));
  let d = normalize(dir);
  let lean = d - reflect(-v, pn);
  let slide = lean - pn * dot(lean, pn);
  let reach = min(length(toEye) * 0.5, RZ_PLANAR_REACH);
  let mc = probe.mirrorVP * vec4f(wp + slide * reach, 1.0);
  let mndc = mc.xy / max(mc.w, 1e-6);
  let muv = clamp(vec2f(mndc.x * 0.5 + 0.5, 0.5 - mndc.y * 0.5), vec2f(0.0), vec2f(1.0));
  let lod = min(r * (1.7 - 0.7 * r) * 6.0, probe.mirror.y);
  let refl = textureSampleLevel(mirrorTex, diffuseSampler, muv, lod).rgb;
  let cov = saturate(textureSampleLevel(mirrorMask, diffuseSampler, muv, lod).g);
  // premultiplied by its coverage already: the sky shows through the rest
  return refl + rzWorldSpecularLod(d, r, 1.0) * (1.0 - cov);
}

/**
 * The scene's reflection: the stage's own reflection probe where the engine
 * captured one (Engine reflection probe — rendered from the stage's middle,
 * GGX-prefiltered, box-projected to the stage's bounds, or a local probe's own
 * point and box, outside which the sky stands in), else the world's sky.
 *
 * ROUGHNESS PICKS THE MIP ON UNITY'S CURVE, r·(1.7 − 0.7r)·6 on a cube of
 * seven levels (64² down to 1²) — URP's PerceptualRoughnessToMipmapLevel with
 * UNITY_SPECCUBE_LOD_STEPS 6, which the prefilter that built the levels assumed.
 */
fn rzProbeSpecular(dir: vec3f, wp: vec3f, roughness: f32) -> vec3f {
  let r = clamp(roughness, 0.0, 1.0);
  if (probe.mirror.x > 0.5 && abs(dot(probe.mirrorPlane.xyz, wp) + probe.mirrorPlane.w) < probe.mirror.z) {
    return rzPlanarSpecular(dir, wp, r);
  }
  if (probe.boxMin.w < 0.5) { return rzWorldSpecularLod(dir, r, 1.0); }
  // A local probe (boxMax.w 1) holds only its box: past it, the sky.
  let outside = any(wp <= probe.boxMin.xyz) || any(wp >= probe.boxMax.xyz);
  if (probe.boxMax.w > 0.5 && outside) { return rzWorldSpecularLod(dir, r, 1.0); }
  let levels = f32(textureNumLevels(probeCube) - 1u);
  let lod = min(r * (1.7 - 0.7 * r) * 6.0, levels);
  let d = rz_box_project(normalize(dir), wp, probe.boxMin.xyz, probe.boxMax.xyz, probe.center.xyz);
  return textureSampleLevel(probeCube, diffuseSampler, d, lod).rgb * (probe.center.w * _rzAo);
}

/**
 * URP's Lit, whole: the sun and every lamp, the ambient, the reflection and
 * the emission, as UniversalFragmentPBR adds them.
 *
 *   diffuse  = base·(1 − f)·(1 − m)     specular = mix(f, base, m),  f = 0.08·spec
 *   (spec 0.5 is URP's own dielectric 0.04 — Unreal's and HDRP's Specular)
 *   direct   = (diffuse + specular·DirectBRDFSpecular)·light·N·L·shadow
 *   indirect = (diffuse·SH(n) + probe(R, mip(1 − s))·EnvironmentBRDF)·occlusion
 *   out      = direct + indirect + emission
 *
 * Alpha below 1 is Transparent with Preserve Specular Lighting (URP's
 * _ALPHAPREMULTIPLY_ON): the diffuse is weighted by alpha, reflection and
 * highlights are not, and the coverage is alpha·0.96(1 − m) + reflectivity —
 * a window keeps its reflections at any transparency. Pair it with a group
 * blending "premultiplied". The result is .rgb and that coverage is .a.
 *
 * As the surface (the graph's output), the lamps' diffuse is
 * shaded here by THIS surface's albedo and the epilogue adds none; as a layer
 * of a larger look it leaves them to the epilogue. The cast's shadow on a
 * stage multiplies the lit part.
 *
 * sheen is Principled's sheen as a colour (weight × tint): Blender's sheen
 * layer, its strength by view angle measured from Blender (rz_sheen_albedo),
 * over a surface it dims by what it takes. scatterRadius × scatterScale is the
 * mean free path under the surface per channel, world units (Principled's
 * Subsurface Radius × Scale): the light wraps past the terminator and a lamp's
 * shadow softens over the path's reach. Both zero by default.
 */
fn urp_lit(base: vec3f, metallic: f32, smoothness: f32, spec: f32, occlusion: f32, emission: vec3f, alpha: f32,
           fresnel: f32, sheen: vec3f, sheenRoughness: f32, scatterRadius: vec3f, scatterScale: f32,
           N: vec3f, L: vec3f, V: vec3f, sun_rgb: vec3f, amb_rgb: vec3f, shadow: f32, wp: vec3f,
           surface: bool) -> vec4f {
  let m = clamp(metallic, 0.0, 1.0);
  let sm = clamp(smoothness, 0.0, 1.0);
  let r = 1.0 - sm;
  let a = clamp(alpha, 0.0, 1.0);
  let NL = saturate(dot(N, L));
  let NV = clamp(dot(N, V), 1e-4, 1.0);
  let f = 0.08 * clamp(spec, 0.0, 1.0);
  let oneMinusReflectivity = (1.0 - f) * (1.0 - m);
  let reflectivity = 1.0 - oneMinusReflectivity;
  let diffuse = base * oneMinusReflectivity * a;
  let specular = mix(vec3f(f), base, m);
  // The lamps first: their walk caches the diffuse layer it passes over, and
  // this reads that cache rather than calling rzLightsDiffuseOnce — whose
  // fallback walk can never run after rzLampsSpecular, but would still be
  // compiled in (D3D inlines every call): a whole second lamp walk per material.
  let mfp = max(scatterRadius, vec3f(0.0)) * max(scatterScale, 0.0);
  _rzLampWantBack = mfp.x + mfp.y + mfp.z > 0.0;
  _rzLampMfp = mfp;
  let lampSpec = rzLampsSpecular(wp, N, V, r);
  var lampDiff = vec3f(0.0);
  if (surface) {
    lampDiff = select(_rzLampDiffuse, vec3f(0.0), _rzLampDiffuseTaken);
    _rzLampDiffuseTaken = true;
  }
  let ao = clamp(occlusion, 0.0, 1.0);
  var urpSpec = vec3f(0.0);
  if (RZ_LOBE_URP) { urpSpec = specular * (bsdf_urp(N, L, V, NL, r) * sun_rgb * shadow + lampSpec); }
  var directSpec = urpSpec;
  let fz = clamp(fresnel, 0.0, 1.0);
  if (RZ_LOBE_PRINCIPLED && fz > 0.0) {
    let sunP = _rzGgxSmith(N, L, V, r) * NL * sun_rgb * shadow;
    let principled = specular * (sunP + _rzLampPrincipled)
                   + (vec3f(1.0) - specular) * (sunP * _rzGrazing(L, V) + _rzLampPrincipledGrazing);
    directSpec = mix(urpSpec, principled, fz);
  }
  let direct = diffuse * (sun_rgb * (NL * shadow) + lampDiff) + directSpec;
  let indirect = diffuse * amb_rgb * ao
               + rzProbeSpecular(reflect(-V, N), wp, r) * ao * urp_env_brdf(specular, r, sm, reflectivity, NV);
  // Sheen, layered as Principled layers it: the layer returns its colour ×
  // its albedo at this view angle of all the light the surface receives (sun,
  // lamps, world), and what lies under it keeps only the rest — a blue sheen
  // on pale hair makes it bluer AND darker.
  var layer = vec3f(0.0);
  var under = 1.0;
  let sh = max(sheen, vec3f(0.0));
  if (sh.x + sh.y + sh.z > 0.0) {
    let cover = sh * rz_sheen_albedo(NV, sheenRoughness);
    under = 1.0 - saturate(max(cover.x, max(cover.y, cover.z)));
    layer = cover * a * (sun_rgb * (NL * shadow) + select(vec3f(0.0), _rzLampDiffuse, _rzLampDiffuseSet) + amb_rgb * ao);
  }
  // Scatter: what a path under the surface adds to its diffuse — the sun's
  // light wrapped past the terminator, the lamps' wrapped and let through.
  var through = vec3f(0.0);
  if (_rzLampWantBack) {
    through = diffuse * (sun_rgb * shadow * (_rzScatterWrap(dot(N, L), mfp) - vec3f(NL)) + _rzLampBack);
  }
  let lit = (direct + indirect + through) * under + layer;
  return vec4f(lit + max(emission, vec3f(0.0)), a * oneMinusReflectivity + reflectivity);
}

/**
 * A packed property map, read the game's way: R metal, G perceptual
 * roughness (answered as Unity's smoothness, 1 − r), B occlusion, A emission
 * mask, each remapped through the material's own range — v = min +
 * (max − min)·tex for the first three, and
 * e = max((A − min)/(max − min), 0) for the glow, so max is the alpha that
 * means "full glow" and anything brighter overdrives. A min equal to its max
 * turns the glow off (the game's default, 1 and 1).
 *
 * A slot with no map in it (the 1×1 stand-in) answers with the constants
 * instead, which is how one look serves a set that brought maps and a model
 * that did not. Returns (metal, smoothness, occlusion, emission).
 */
fn rz_property_map(t: vec4f, bound: bool, consts: vec4f, mn: vec4f, mx: vec4f) -> vec4f {
  if (!bound) { return consts; }
  let mro = mn.xyz + (mx.xyz - mn.xyz) * t.xyz;
  let span = mx.w - mn.w;
  let e = select(0.0, max((t.w - mn.w) / span, 0.0), abs(span) > 1e-6);
  return vec4f(mro.x, 1.0 - mro.y, mro.z, e);
}

/** The highlights alone: the sun's and every lamp's specular on a GGX lobe
 *  (URP's, α = r²), untinted — light, to be multiplied by whatever the
 *  surface's reflectance is. What a water or a glass shader adds as its glint
 *  on top of a reflection it computes itself. */
fn rz_glossy_direct(N: vec3f, L: vec3f, V: vec3f, sun_rgb: vec3f, shadow: f32, wp: vec3f, roughness: f32) -> vec3f {
  let r = clamp(roughness, 0.0, 1.0);
  let NL = saturate(dot(N, L));
  return bsdf_urp(N, L, V, NL, r) * sun_rgb * shadow + rzLampsSpecular(wp, N, V, r);
}

/** Does group slot k hold a real image, rather than the 1×1 stand-in a
 *  missing map is bound as? */
fn rz_group_bound0() -> bool { return textureDimensions(groupTexture0).x > 1u; }
fn rz_group_bound1() -> bool { return textureDimensions(groupTexture1).x > 1u; }
fn rz_group_bound2() -> bool { return textureDimensions(groupTexture2).x > 1u; }
fn rz_group_bound3() -> bool { return textureDimensions(groupTexture3).x > 1u; }

`;
