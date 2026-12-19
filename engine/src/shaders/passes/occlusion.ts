/**
 * Screen-space ambient occlusion, a setting of the scene
 * (Engine.setAmbientOcclusion): how much of the hemisphere above a surface is
 * open within a distance, cosine-weighted, as Blender's Ambient Occlusion node
 * gives it.
 *
 * Built the way engines with a forward renderer build it (Unity URP's SSAO on
 * its DepthNormals source), in four steps:
 *
 *   1. SURFACES. The models are drawn once more, unshaded, into a target of
 *      their own: the surface's SMOOTH normal (its vertex normals, skinned) in
 *      view space, and its view depth. A normal rebuilt from the depth buffer
 *      is the triangle's own, flat across it, and a low-poly arm then comes
 *      out in visible blocks, one shade per face; the vertex normals are what
 *      the mesh's author rounded it with.
 *   2. THE INTEGRAL, horizon-based (Jimenez et al., "Practical Real-Time
 *      Strategies for Accurate Indirect Occlusion", 2016): for each of a few
 *      slices through the view vector, the highest thing on either side within
 *      the distance bounds an arc, and the visible part of the cosine lobe
 *      inside that arc has a closed form. Into a target of its own, at HALF
 *      the frame's size: the term is soft, and it is most of the pass's cost.
 *   3. A BLUR that keeps to the surface: two separable passes weighted by
 *      depth, which take out what a fixed handful of slices leaves behind.
 *   4. THE COMPOSITE, which brings it back to full size by depth too (each
 *      pixel takes the half-size texels on its own surface): every model pixel (the aux target's .b, non-zero where a
 *      model material drew; the ground, outlines and particles leave it clear)
 *      multiplied in the HDR resolve by how open it is.
 *
 * Everything in the depth buffer occludes (the floor under a foot included);
 * only what step 1 drew has a smooth normal, and a pixel it did not draw (a
 * native stage's) falls back to the normal from depth.
 */
import { DISSOLVE_WGSL, JELLY_VERTEX_WGSL, OBJECT_LIGHT_STRUCT_WGSL, XRAY_WGSL } from "../materials/common"

/** The surfaces target: view normal in xyz, view depth in w (0 = nothing). */
export const OCCLUSION_SURFACE_FORMAT: GPUTextureFormat = "rgba16float"

/**
 * Step 1's module. On the main pipeline layout, so it draws with the bind
 * groups the colour pass already built, and it runs the colour pass's own
 * cuts (alpha, dissolve, x-ray) so it claims exactly the pixels that drew.
 */
export function occlusionSurfaceWgsl(): string {
  return /* wgsl */ `
${DISSOLVE_WGSL}
struct CameraUniforms { view: mat4x4f, projection: mat4x4f, viewPos: vec3f, _p: f32, };
// The head of the material block and its tail, as the depth prepass reads it.
struct MaterialUniforms {
  diffuseColor: vec3f,
  alpha: f32,
  _skip0: vec4f,
  _skip1: vec4f,
  _skip2: f32,
  materialId: f32,
  _skip3: f32,
  dissolve: f32,
};

@group(0) @binding(0) var<uniform> camera: CameraUniforms;
@group(0) @binding(2) var diffuseSampler: sampler;
@group(1) @binding(0) var<storage, read> skinMats: array<mat4x4f>;
${OBJECT_LIGHT_STRUCT_WGSL}
@group(1) @binding(1) var<uniform> objectLight: ObjectLight;
${XRAY_WGSL}
${JELLY_VERTEX_WGSL}
@group(2) @binding(0) var diffuseTexture: texture_2d<f32>;
@group(2) @binding(1) var<uniform> material: MaterialUniforms;

struct VSOut {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
  @location(1) restPos: vec3f,
  // x right, y up, z INTO the screen: the occlusion pass's view space.
  @location(2) normal: vec3f,
  @location(3) depth: f32,
};

@vertex fn vs(
  @location(0) position: vec3f,
  @location(1) normal: vec3f,
  @location(2) uv: vec2f,
  @location(3) joints0: vec4<u32>,
  @location(4) weights0: vec4<f32>,
) -> VSOut {
  let weightSum = weights0.x + weights0.y + weights0.z + weights0.w;
  let invWeightSum = select(1.0, 1.0 / weightSum, weightSum > 0.0001);
  let w = select(vec4f(1.0, 0.0, 0.0, 0.0), weights0 * invWeightSum, weightSum > 0.0001);
  var pos4 = vec4f(position, 1.0);
  if (objectLight.jelly[0].w > 0.0) { pos4 = vec4f(rzJellyVertex(position, joints0, w), 1.0); }
  let n4 = vec4f(normal, 0.0);
  var skinned = vec4f(0.0);
  var n = vec3f(0.0);
  for (var i = 0u; i < 4u; i++) {
    let m = skinMats[joints0[i]];
    skinned += (m * pos4) * w[i];
    n += (m * n4).xyz * w[i];
  }
  let vp = camera.view * vec4f(skinned.xyz, 1.0);
  var vn = (camera.view * vec4f(n, 0.0)).xyz;
  var o: VSOut;
  o.position = camera.projection * vp;
  // Whichever way this camera's view space looks down its z, the pass's looks
  // INTO the screen: clip w is the distance in front of the eye.
  if (o.position.w * vp.z < 0.0) { vn.z = -vn.z; }
  o.uv = uv;
  o.restPos = position;
  o.normal = vn;
  o.depth = o.position.w;
  return o;
}

@fragment fn fs(in: VSOut) -> @location(0) vec4f {
  let a = material.alpha * textureSample(diffuseTexture, diffuseSampler, in.uv).a;
  if (a < 0.5) { discard; }
  if (rz_dissolve_on(material.dissolve) && rz_dissolve_gap(in.restPos, material.dissolve) > 0.0) { discard; }
  if (rz_xray_cut(in.position, material.materialId)) { discard; }
  let len = length(in.normal);
  // A vertex with no normal (a degenerate one) leaves the pixel to the fallback.
  if (len < 1e-5) { return vec4f(0.0); }
  return vec4f(in.normal / len, in.depth);
}
`
}

export const OCCLUSION_WGSL = /* wgsl */ `
@group(0) @binding(0) var maskTex: texture_2d<f32>;
@group(0) @binding(1) var depthTex: texture_depth_multisampled_2d;
// dofU[2] = (projA, projB): the same z-buffer inversion the composite uses.
@group(0) @binding(2) var<uniform> dofU: array<vec4f, 3>;
// aoU[0] = (distance in world units, strength, _, _); aoU[1] = (tanHalfFov·aspect, tanHalfFov, width, height).
@group(0) @binding(3) var<uniform> aoU: array<vec4f, 2>;
// Step 1's surfaces: the smooth view normal, and the view depth it was drawn at.
@group(0) @binding(4) var surfaceTex: texture_2d<f32>;

struct VsOut { @builtin(position) pos: vec4f };

@vertex fn vs(@builtin(vertex_index) i: u32) -> VsOut {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  var o: VsOut;
  o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
  return o;
}

fn size() -> vec2i { return vec2i(aoU[1].zw); }

fn linearDepth(c: vec2i) -> f32 {
  let z = textureLoad(depthTex, c, 0);
  return clamp(dofU[2].y / (z - dofU[2].x), 0.05, 100000.0);
}

// View space: x right, y up, z into the screen.
fn viewPos(c: vec2i) -> vec3f {
  let d = linearDepth(c);
  let uv = (vec2f(c) + 0.5) / aoU[1].zw;
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  return vec3f(ndc * aoU[1].xy * d, d);
}

const PI: f32 = 3.14159265;
const HALF_PI: f32 = 1.57079633;
const SLICES: i32 = 4;
const STEPS: i32 = 6;

fn viewAt(c: vec2i, d: f32) -> vec3f {
  let uv = (vec2f(c) + 0.5) / aoU[1].zw;
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  return vec3f(ndc * aoU[1].xy * d, d);
}

fn sampleDepth(c: vec2i, i: i32) -> f32 {
  return clamp(dofU[2].y / (textureLoad(depthTex, c, i) - dofU[2].x), 0.05, 100000.0);
}

/** The normal of the face under pixel c (at view position P), from depth: each
 *  axis from the neighbour nearer in depth, so a silhouette does not bend it. */
fn faceNormal(c: vec2i, P: vec3f, V: vec3f) -> vec3f {
  let s = size();
  let Pl = viewPos(max(c - vec2i(1, 0), vec2i(0)));
  let Pr = viewPos(min(c + vec2i(1, 0), s - 1));
  let Pu = viewPos(max(c - vec2i(0, 1), vec2i(0)));
  let Pd = viewPos(min(c + vec2i(0, 1), s - 1));
  // At the frame's edge one neighbour is the pixel itself: take the other, or
  // the cross product is zero and the edge row comes out black.
  let left = c.x > 0 && (c.x >= s.x - 1 || abs(Pl.z - P.z) < abs(Pr.z - P.z));
  let up = c.y > 0 && (c.y >= s.y - 1 || abs(Pu.z - P.z) < abs(Pd.z - P.z));
  let dx = select(Pr - P, P - Pl, left);
  let dy = select(Pd - P, P - Pu, up);
  let N = normalize(cross(dy, dx));
  return select(N, -N, dot(N, V) < 0.0);
}

/** The open part of the hemisphere over the surface at pixel c, depth d: 1 is
 *  all of it. */
fn openAt(c: vec2i, d: f32) -> f32 {
  let s = size();
  let P = viewAt(c, d);
  let V = normalize(-P);
  // The smooth normal, where step 1 drew THIS surface: its depth there is the
  // depth here. Anything else (a native stage, an edge where the two
  // disagree) takes the face's own from depth.
  let surf = textureLoad(surfaceTex, c, 0);
  var N = faceNormal(c, P, V);
  if (surf.w > 0.0 && abs(surf.w - d) < 0.02 * d + 0.02) {
    N = surf.xyz;
    // A back face seen through a double-sided material.
    if (dot(N, V) < 0.0) { N = -N; }
  }

  let R = aoU[0].x;
  // the distance as pixels at this depth, kept to a quarter of the frame
  let radiusPx = min(R / (aoU[1].y * P.z) * aoU[1].w * 0.5, aoU[1].w * 0.25);
  if (radiusPx < 1.0) { return 1.0; }

  var vis = 0.0;
  for (var k = 0; k < SLICES; k++) {
    // FEWER SLICES, TURNED PER PIXEL. Four fixed directions leave four-fold
    // streaks; turned by a 4x4 pattern over the half-size target they cover
    // sixteen between neighbours, and step 3's blur (seven taps each way, a
    // whole tile) averages them into the answer of all sixteen.
    let turn = f32(((c.x / 2) & 3) + ((c.y / 2) & 3) * 4);
    let phi = PI * (f32(k) + fract(turn * 0.5625 + 0.03125)) / f32(SLICES);
    let dir2 = vec2f(cos(phi), sin(phi));
    let dir3 = vec3f(dir2, 0.0);
    let ortho = dir3 - dot(dir3, V) * V;
    let axis = normalize(cross(dir3, V));
    let projN = N - axis * dot(N, axis);
    let projLen = length(projN);
    if (projLen < 1e-4) { continue; }
    let cosN = clamp(dot(projN, V) / projLen, -1.0, 1.0);
    let n = sign(dot(ortho, projN)) * acos(cosN);
    // each side's horizon starts at the surface's own tangent plane
    var hc = vec2f(cos(n - HALF_PI), cos(n + HALF_PI));
    let low = hc;
    for (var i = 0; i < STEPS; i++) {
      let t = f32(i + 1) / f32(STEPS);
      let px = max(t * t * radiusPx, f32(i + 1));
      // screen y runs down, view y up
      let off = vec2f(dir2.x, -dir2.y) * px;
      for (var side = 0; side < 2; side++) {
        let tc = c + vec2i(round(select(off, -off, side == 0)));
        if (tc.x < 0 || tc.y < 0 || tc.x >= s.x || tc.y >= s.y) { continue; }
        let d = viewPos(tc) - P;
        let len = length(d);
        // past the distance a thing does not count; it fades out toward it
        let fall = saturate(1.0 - (len * len) / (R * R));
        let h = mix(low[side], dot(d / max(len, 1e-5), V), fall);
        hc[side] = max(hc[side], h);
      }
    }
    let h0 = n + max(-acos(clamp(hc.x, -1.0, 1.0)) - n, -HALF_PI);
    let h1 = n + min(acos(clamp(hc.y, -1.0, 1.0)) - n, HALF_PI);
    let sinN = sin(n);
    vis += projLen * 0.25 * ((cosN + 2.0 * h0 * sinN - cos(2.0 * h0 - n)) + (cosN + 2.0 * h1 * sinN - cos(2.0 * h1 - n)));
  }
  return saturate(vis / f32(SLICES));
}

// Step 2: how open each model pixel is, raw (1 = all of the hemisphere). The
// target is half the frame: each of its texels answers for the frame pixel at
// twice its coordinate.
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let c = min(vec2i(pos.xy) * 2, size() - 1);
  // .b: a model surface sets its low bit (nodes.ts rz_aux_mark). Tested as
  // non-zero and not by that bit, because at an antialiased edge the value is
  // an average of its samples and its low bit means nothing.
  if (u32(textureLoad(maskTex, c, 0).b * 255.0 + 0.5) == 0u) { return vec4f(1.0); }
  return vec4f(openAt(c, sampleDepth(c, 0)), 0.0, 0.0, 1.0);
}
`

/**
 * Step 3: one direction of the blur. Nine taps, each weighted by how close its
 * depth is to the centre's, so the soft result of a surface never leaks over a
 * silhouette onto another.
 */
export const OCCLUSION_BLUR_WGSL = /* wgsl */ `
@group(0) @binding(0) var aoTex: texture_2d<f32>;
@group(0) @binding(1) var depthTex: texture_depth_multisampled_2d;
@group(0) @binding(2) var<uniform> dofU: array<vec4f, 3>;
override VERTICAL: bool = false;

struct VsOut { @builtin(position) pos: vec4f };

@vertex fn vs(@builtin(vertex_index) i: u32) -> VsOut {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  var o: VsOut;
  o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
  return o;
}

// The depth of a half-size texel: its frame pixel's.
fn depthAt(c: vec2i) -> f32 {
  let f = min(c * 2, vec2i(textureDimensions(depthTex)) - 1);
  return clamp(dofU[2].y / (textureLoad(depthTex, f, 0) - dofU[2].x), 0.05, 100000.0);
}

@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let c = vec2i(pos.xy);
  let s = vec2i(textureDimensions(aoTex));
  let d = depthAt(c);
  let step = select(vec2i(1, 0), vec2i(0, 1), VERTICAL);
  var sum = 0.0;
  var wsum = 0.0;
  for (var i = -3; i <= 3; i++) {
    let tc = clamp(c + step * i, vec2i(0), s - 1);
    let dz = (depthAt(tc) - d) / (0.01 * d + 0.01);
    let w = exp(-f32(i * i) / 4.5) * exp(-dz * dz);
    sum += textureLoad(aoTex, tc, 0).r * w;
    wsum += w;
  }
  return vec4f(sum / wsum, 0.0, 0.0, 1.0);
}
`

/**
 * Step 4: the model pixels of the HDR resolve times their openness.
 *
 * AN EDGE PIXEL IS AN AVERAGE. The colour under it is the mean of its MSAA
 * samples, which may lie on two surfaces (hair over a cheek); one surface's
 * occlusion multiplied over the whole pixel undoes that mean and the
 * silhouette comes out stepped. Where a pixel's depth samples disagree it
 * takes the openness around it plainly, both sides of the edge alike.
 */
export const OCCLUSION_APPLY_WGSL = /* wgsl */ `
@group(0) @binding(0) var aoTex: texture_2d<f32>;
@group(0) @binding(1) var depthTex: texture_depth_multisampled_2d;
@group(0) @binding(2) var maskTex: texture_2d<f32>;
// aoU[0] = (distance, strength, _, _)
@group(0) @binding(3) var<uniform> aoU: array<vec4f, 2>;
@group(0) @binding(4) var<uniform> dofU: array<vec4f, 3>;

struct VsOut { @builtin(position) pos: vec4f };

@vertex fn vs(@builtin(vertex_index) i: u32) -> VsOut {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  var o: VsOut;
  o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
  return o;
}

fn depthAt(c: vec2i, i: i32) -> f32 {
  return clamp(dofU[2].y / (textureLoad(depthTex, c, i) - dofU[2].x), 0.05, 100000.0);
}

@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let c = vec2i(pos.xy);
  if (u32(textureLoad(maskTex, c, 0).b * 255.0 + 0.5) == 0u) { discard; }
  let z0 = depthAt(c, 0);
  let z1 = depthAt(c, 1);
  let z2 = depthAt(c, 2);
  let z3 = depthAt(c, 3);
  let near = min(min(z0, z1), min(z2, z3));
  let far = max(max(z0, z1), max(z2, z3));
  // The four half-size texels round this pixel, bilinear, and on a pixel of
  // one surface each also by how near its depth is to this one's: the
  // openness of the collar is not smeared onto the neck behind it. An edge
  // pixel takes them plainly, both sides alike.
  let edge = far - near > 0.02 * near + 0.01;
  let s = vec2i(textureDimensions(aoTex));
  let full = vec2i(textureDimensions(depthTex));
  let h = (vec2f(c) + 0.5) * 0.5 - 0.5;
  let base = vec2i(floor(h));
  let f = h - floor(h);
  var sum = 0.0;
  var wsum = 0.0;
  for (var y = 0; y <= 1; y++) {
    for (var x = 0; x <= 1; x++) {
      let tc = clamp(base + vec2i(x, y), vec2i(0), s - 1);
      var w = select(1.0 - f.x, f.x, x == 1) * select(1.0 - f.y, f.y, y == 1) + 1e-3;
      if (!edge) {
        let dz = (depthAt(min(tc * 2, full - 1), 0) - z0) / (0.01 * z0 + 0.01);
        w *= exp(-dz * dz) + 1e-4;
      }
      sum += textureLoad(aoTex, tc, 0).r * w;
      wsum += w;
    }
  }
  let open = sum / wsum;
  // STRENGTH IS AN EXPONENT: 0 leaves the pixel as it was, 1 is the integral
  // as measured. A depth buffer is a solid heightfield, where a path tracer
  // takes what it finds for thin and lets most of the sky back in behind it:
  // measured against EEVEE's own Ambient Occlusion node (a render of the node
  // alone, per material), its answer is this one's fourth root, 0.25 here.
  let ao = pow(open, aoU[0].y);
  return vec4f(ao, ao, ao, 1.0);
}
`
