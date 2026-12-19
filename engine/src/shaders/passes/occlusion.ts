/**
 * Screen-space ambient occlusion, a setting of the scene
 * (Engine.setAmbientOcclusion): how much of the hemisphere above a surface is
 * open within a distance, cosine-weighted, as Blender's Ambient Occlusion node
 * gives it.
 *
 * It darkens every model pixel afterwards, by a multiply blend straight into
 * the HDR resolve. Which pixels is the aux target's .b, where every model
 * material sets its low bit; the ground, outlines and particles leave it clear.
 *
 * AN EDGE PIXEL IS FOUR ANSWERS. The colour under it is the average of its
 * MSAA samples, which may lie on two surfaces (hair over a cheek); occlusion
 * measured at one of them and multiplied over the whole pixel undoes that
 * average and the silhouette comes out stepped. Where a pixel's depth samples
 * disagree, the integral is taken at each and averaged, as the colour was.
 *
 * The integral is horizon-based (Jimenez et al., "Practical Real-Time Strategies
 * for Accurate Indirect Occlusion", 2016): for each of a few slices through the
 * view vector, the highest thing on either side within the distance bounds an
 * arc, and the visible part of the cosine lobe inside that arc has a closed
 * form. Fixed slices, no noise: the term is low-frequency, and there is no
 * temporal filter here to hide a dither.
 *
 * Normals are rebuilt from depth (this engine keeps no G-buffer).
 */
export const OCCLUSION_WGSL = /* wgsl */ `
@group(0) @binding(0) var maskTex: texture_2d<f32>;
@group(0) @binding(1) var depthTex: texture_depth_multisampled_2d;
// dofU[2] = (projA, projB): the same z-buffer inversion the composite uses.
@group(0) @binding(2) var<uniform> dofU: array<vec4f, 3>;
// aoU[0] = (distance in world units, strength, _, _); aoU[1] = (tanHalfFov·aspect, tanHalfFov, width, height).
@group(0) @binding(3) var<uniform> aoU: array<vec4f, 2>;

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
const SLICES: i32 = 8;
const STEPS: i32 = 8;

fn viewAt(c: vec2i, d: f32) -> vec3f {
  let uv = (vec2f(c) + 0.5) / aoU[1].zw;
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  return vec3f(ndc * aoU[1].xy * d, d);
}

fn sampleDepth(c: vec2i, i: i32) -> f32 {
  return clamp(dofU[2].y / (textureLoad(depthTex, c, i) - dofU[2].x), 0.05, 100000.0);
}

/** The open part of the hemisphere over the surface at pixel c, depth d: 1 is
 *  all of it. */
fn openAt(c: vec2i, d: f32) -> f32 {
  let s = size();
  let P = viewAt(c, d);
  let V = normalize(-P);
  // The normal from depth, each axis from the neighbour nearer in depth, so a
  // silhouette does not bend it.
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
  var N = normalize(cross(dy, dx));
  if (dot(N, V) < 0.0) { N = -N; }

  let R = aoU[0].x;
  // the distance as pixels at this depth, kept to a quarter of the frame
  let radiusPx = min(R / (aoU[1].y * P.z) * aoU[1].w * 0.5, aoU[1].w * 0.25);
  if (radiusPx < 1.0) { return 1.0; }

  var vis = 0.0;
  for (var k = 0; k < SLICES; k++) {
    let phi = PI * (f32(k) + 0.5) / f32(SLICES);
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

@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let c = vec2i(pos.xy);
  // .b: a model surface sets its low bit (nodes.ts rz_aux_mark). Tested as
  // non-zero and not by that bit, because at an antialiased edge the value is
  // an average of its samples and its low bit means nothing.
  if (u32(textureLoad(maskTex, c, 0).b * 255.0 + 0.5) == 0u) { discard; }
  let d0 = sampleDepth(c, 0);
  let d1 = sampleDepth(c, 1);
  let d2 = sampleDepth(c, 2);
  let d3 = sampleDepth(c, 3);
  let near = min(min(d0, d1), min(d2, d3));
  let far = max(max(d0, d1), max(d2, d3));
  var open = 0.0;
  // Two surfaces under one pixel: further apart than a slope alone would put
  // its samples.
  if (far - near > 0.02 * near + 0.01) {
    open = 0.25 * (openAt(c, d0) + openAt(c, d1) + openAt(c, d2) + openAt(c, d3));
  } else {
    open = openAt(c, d0);
  }
  // STRENGTH IS AN EXPONENT: 0 leaves the pixel as it was, 1 is the integral
  // as measured. A depth buffer is a solid heightfield, where a path tracer
  // takes what it finds for thin and lets most of the sky back in behind it:
  // measured against EEVEE's own Ambient Occlusion node (a render of the node
  // alone, per material), its answer is this one's fourth root, 0.25 here.
  let ao = pow(open, aoU[0].y);
  return vec4f(ao, ao, ao, 1.0);
}
`
