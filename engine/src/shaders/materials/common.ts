import { sceneFsOutWgsl } from "../passes/scene-contract"
import { lightsApi } from "../lights"
import { SHADOW_CASCADES } from "../../shadow-cascades"
import { sunShadowWgsl } from "../scene-light-api"
import { WORLD_AMBIENT_WGSL } from "../lights"

// Shared WGSL blocks concatenated by every material shader.
// Splits the boilerplate (uniform structs, bind group layout, skinning VS, PCF shadow)
// away from the per-material fragment code so each material file only contains what
// makes it visually distinct.
//
// Concat order in every material:
//   NODES_WGSL              (nodes.ts — math/noise/BSDF helpers)
//   COMMON_BINDINGS_WGSL    (uniform structs + @group/@binding declarations)
//   SAMPLE_SHADOW_WGSL      (3×3 PCF shadow sampler; reads bindings above)
//   COMMON_VS_WGSL          (skinning vertex shader; reads bindings above)
//   <material's own constants + @fragment fn fs>
//
// WGSL is a whole-module compile — declaration order at module scope doesn't matter,
// but the readable order is: types → bindings → helpers → entry points.

// ─── Uniform structs + bind group layout ────────────────────────────
// Every material pipeline uses the same bind group layout, so the same bindings are
// declared here once. Groups:
//   group(0): per-frame scene (camera, lights, shadow map, BRDF LUT via nodes.ts)
//   group(1): per-model skinning
//   group(2): per-material (diffuse texture + material uniforms)

/** The jelly eyes' vertex move (jelly-eyes.ts). Every pass that places model
 *  vertices takes it, or a pass that skips it draws the iris where it was —
 *  the shadow map then shades half the moved iris with its own unmoved copy.
 *  Reads `objectLight.jelly` and `material.materialId`, which the including
 *  module declares. */
export const JELLY_VERTEX_WGSL = /* wgsl */ `
fn _rzJellyTurn(q: vec2f, a: f32) -> vec2f {
  let c = cos(a);
  let s = sin(a);
  return vec2f(c * q.x - s * q.y, s * q.x + c * q.y);
}

/**
 * Where the jelly puts an iris vertex. The iris is the part of the eye the eye
 * bones carry, so it is moved as a whole, in bind space before skinning:
 * scaled about its centre (the CPU composes the blink's spring, the lid's
 * press and her motion's knock into one scale), turned and drifted a hair on
 * the spring, brought forward a hair, and rolled about the eye bone with a
 * closing expression — inside the white, which stays where it is. A highlight
 * layer (this draw's material is one of jelly[1].w's) takes the iris's move,
 * then its own scale, turn and tremble, before the roll. Vertices take it by their weight on the eye bones
 * (jelly[2].w, jelly[3].w), so nothing else on the face moves.
 */
fn rzJellyVertex(p: vec3f, joints: vec4<u32>, nw: vec4f) -> vec3f {
  let j = objectLight.jelly;
  let ids = u32(j[1].w);
  let mid = u32(material.materialId);
  let hl = mid > 0u && (mid == (ids & 4095u) || mid == (ids >> 12u));
  var out = p;
  for (var e = 0u; e < 2u; e++) {
    let bone = j[2u + e].w;
    if (bone < 0.0) { continue; }
    let b = u32(bone);
    let w = dot(nw, select(vec4f(0.0), vec4f(1.0), joints == vec4<u32>(b)));
    if (w <= 0.0) { continue; }
    let c = j[e].xyz;
    // A rig that carries both eyes on one bone: each vertex follows its own side.
    if (j[2].w == j[3].w && e == 0u && distance(p.xy, j[1].xy) < distance(p.xy, j[0].xy)) { continue; }
    if (j[2].w == j[3].w && e == 1u && distance(p.xy, j[0].xy) <= distance(p.xy, j[1].xy)) { continue; }
    let t = j[4u + e];
    let m = j[6u + e];
    let h = j[10u + e];
    var q = _rzJellyTurn((p.xy - c.xy) * t.xy, t.z) + m.xy;
    // Forward is −Z (MMD faces −Z).
    var push = h.z;
    if (hl) {
      // Sliding over the iris's dome on its own, a highlight sheet a hair in
      // front of it would sink into it where the dome bulges more and the two
      // fight for depth; so it comes forward by as far as it slid — a slope of
      // one, steeper than the dome anywhere it draws.
      let before = q;
      q = _rzJellyTurn(q * h.xy, t.w) + m.zw;
      push += length(q - before);
    }
    var moved = vec3f(c.xy + q, p.z - push);
    let roll = j[8u + e];
    if (roll.w != 0.0) {
      let d = moved - roll.xyz;
      let rd = _rzJellyTurn(d.yz, roll.w);
      moved = roll.xyz + vec3f(d.x, rd.x, rd.y);
    }
    out = mix(p, moved, w);
  }
  return out;
}
`

/** A model's ObjectLight as WGSL declares it (see the layout below). One copy
 *  for every pass that binds it, so their layouts cannot drift. */
export const OBJECT_LIGHT_STRUCT_WGSL =
  "struct ObjectLight { layers: vec4u, ambient: vec4f, sh: array<vec4f, 9>, fill: vec4f, jelly: array<vec4f, 12>, bloom: f32, hairOverEyes: f32, rim: f32, _pad: f32, xray: array<vec4f, 4>, xrayMask: array<vec4u, 16>, matLayers: array<vec4u, 128>, eye: array<vec4f, 7> }"

/**
 * The see-through window (#xray): a rectangle on the frame, in pixels —
 * xray[0] is (left, top, right, bottom), xray[3].x is 1 while a window is open
 * on this model — and which of the model's materials it cuts: a bit a
 * material, by its 1-based draw index (materialId), up to 512. Tested against
 * the fragment's own position, so it sits where the lens is, whatever moves
 * behind it. Declared after the pass's own `objectLight` binding.
 */
export const XRAY_WGSL = /* wgsl */ `
fn rz_xray_inside(fp: vec4f) -> bool {
  if (objectLight.xray[3].x < 0.5) { return false; }
  let r = objectLight.xray[0];
  return fp.x >= r.x && fp.y >= r.y && fp.x <= r.z && fp.y <= r.w;
}
fn rz_xray_cut(fp: vec4f, materialId: f32) -> bool {
  let i = u32(materialId);
  if (i >= 512u) { return false; }
  let word = objectLight.xrayMask[i / 128u][(i / 32u) % 4u];
  if (((word >> (i % 32u)) & 1u) == 0u) { return false; }
  return rz_xray_inside(fp);
}
`

/**
 * The rendering layers this draw is on: its material's own where the model
 * gives it some (objectLight.matLayers, by the 1-based materialId, up to 511),
 * else the model's. A game lights its renderers one by one — URP hands each
 * object its own few lamps — and a converted stage is one model of many such
 * renderers, so the bits a light is tested against have to be able to differ
 * from material to material. Zero, which every model leaves there, is "the
 * model's". Declared after the pass's own `objectLight` and `material` bindings.
 */
export const DRAW_LAYERS_WGSL = /* wgsl */ `
fn rzDrawLayers() -> u32 {
  let i = u32(material.materialId);
  if (i >= 512u) { return objectLight.layers.x; }
  let own = objectLight.matLayers[i / 4u][i % 4u];
  return select(objectLight.layers.x, own, own != 0u);
}
`

export const COMMON_BINDINGS_WGSL = /* wgsl */ `

struct CameraUniforms {
  view: mat4x4f,
  projection: mat4x4f,
  viewPos: vec3f,
  /** Render-target height in device pixels. */
  viewportHeight: f32,
  /** The scene clock in seconds — what the time node reads. Paused with the
   *  transport and stepped exactly by an export, so an animated material lands
   *  in the file where it stood on screen. (No backticks in here: this WGSL
   *  lives in a template literal and one would end it.) */
  time: f32,
  /** What the graph footprint is scaled by: 1 on screen; while an export pins
   *  the render size, its height over the canvas's, so a pattern sized in pixels
   *  takes the same share of the frame in the file as it did on screen. */
  footprintScale: f32,
  // NOTHING AFTER THIS. A trailing vec3f aligns to 16 and pushes the struct to
  // 176 bytes against a 160-byte buffer, which fails validation on every
  // pipeline at once; ending on the two f32s rounds the struct to exactly 160.
};

struct Light {
  direction: vec4f,
  color: vec4f,
};

struct LightUniforms {
  ambientColor: vec4f,
  lights: array<Light, 4>,
  /** Irradiance SH of the HDRI world; [0].w is the on-flag. */
  sh: array<vec4f, 9>,
  /** The scene fog (Engine.setSceneFog): haze (colour, amount), (distance,
   *  height), then the second layer the same. Amount 0 is none. */
  fog: array<vec4f, 4>,
  /** The cast's shadow on a stage (Engine.setStageCastShadow): colour, amount;
   *  amount 0 is off. Then the view-projection its map was drawn with. */
  castShadow: vec4f,
  castVP: mat4x4f,
  /** The rendering layers each directional light reaches, slot by slot — a
   *  draw is lit by the first whose bits it shares (rzMainLight). */
  dirLayers: vec4u,
  /** The cast's rim light (Engine.setRimLight): colour × intensity,
   *  power. Black is off. Then the scene's ambient occlusion
   *  (Engine.setAmbientOcclusion): on-flag, strength, direct share. */
  rim: array<vec4f, 2>,
  /** The shadowed spots' view-projections, by tile (Engine LAMP_SHADOWS). */
  lampVP: array<mat4x4f, 11>,
};

// Per-material uniforms. Every material binds this layout even if it ignores fields;
// the engine keeps one bind group layout across all material pipelines. The PMX
// classic-material fields (ambient/specular/shininess) are carried for graph nodes that
// want them; most graphs read only diffuseColor + alpha.
struct MaterialUniforms {
  diffuseColor: vec3f,   // PMX diffuse rgb — the material_diffuse node reads this
  alpha: f32,            // 0 → discard; <1 → transparent draw call
  ambient: vec3f,        // PMX ambient rgb
  shininess: f32,        // PMX specular power
  specular: vec3f,       // PMX specular rgb
  sphereMode: f32,       // 0 none · 1 multiply (sph) · 2 add (spa)
  // Skeleton index of the 頭 (head) bone, or -1. Lets the eye shader gate
  // the post-alpha-eye stencil by camera-vs-face hemisphere.
  headBoneIndex: f32,
  // The draw's identity, for the id attachment: which material, which object.
  // They ride HERE, in padding this struct already carried, so the buffer's
  // size and layout are untouched and the indirect-draw path keeps working —
  // the ids arrive with the same per-draw uniform the material already binds,
  // rather than needing a channel of their own. Zero while ids are off, and
  // zero is the reserved "nothing" value, so reading them then is not wrong,
  // just empty. f32 because the buffer is written as floats; the shader casts.
  materialId: f32,
  objectId: f32,
  // How much of this material is still THERE: 1 whole, 0 gone. Rides the last
  // of the padding this struct already carried, for the same reason the ids do
  // — the buffer's size and layout are untouched, so the indirect-draw path and
  // every existing pipeline keep working, and a material that never dissolves
  // pays one float it was already paying.
  //
  // A material morph rebuilds this block from its base copy, which is why the
  // engine writes the value into that copy as well as into the live buffer: a
  // face morphing while she dissolves must not come back solid for those frames.
  dissolve: f32,
  // The material's own normal map (binding 9): how far it tilts the shading
  // normal, zero for a material without one, and whether its green runs the
  // other way (a DirectX map on an OpenGL reader). The block grew by a row
  // for these; the sixteen floats before them sit where they always did.
  normalStrength: f32,
  normalFlip: f32,
  // How it lies on the material's UVs, about their centre: how many times it
  // repeats each way (1 lays it as painted, more tiles it as a detail map: a
  // weave, a grain), how far it is slid, in UV units, and how far it is
  // turned, in radians (a slanted grain made to run level). A sixth row.
  normalScale: vec2f,
  normalOffset: vec2f,
  normalRotate: f32,
};

struct VertexOutput {
  // @invariant: the opaque depth prepass rasterises this same skinned position
  // through a DIFFERENT shader module, and the colour pass then depth-tests
  // less-equal against what it wrote. Without invariance a backend is free to
  // optimise the two position computations differently, and a one-ulp
  // disagreement is a pixel of missing character. Invariance pins both to the
  // same result; it costs only that freedom.
  @builtin(position) @invariant position: vec4f,
  @location(0) normal: vec3f,
  @location(1) uv: vec2f,
  @location(2) worldPos: vec3f,
  // Bind-pose object-space position (the raw pre-skin vertex attribute). Procedural
  // textures (noise bump, sparkle, Generated-coord gradients) key off this instead of
  // worldPos so the pattern rides with the surface — otherwise the mesh swims through a
  // world-static noise field under any skinning deformation or root (センター) motion.
  // At rest skinMats are identity so restPos == worldPos, which is why existing noise-
  // scale constants stay valid without retuning.
  @location(3) restPos: vec3f,
  /** The scene fog's two amounts, computed PER VERTEX as the game does — see
   *  Engine.setSceneFog — and interpolated across the face. */
  @location(5) fog: vec2f,
  /** The vertex colour, RGBA — white on a mesh that carries none. A PMX keeps
   *  it in its first additional UV (what a converted game stage writes there:
   *  a plant's occlusion rides in its alpha). The attribute node reads it. */
  @location(6) vcolor: vec4f,
  /** The second UV set — a PMX's second additional UV (xy), else the first
   *  UV again. The uv_map node's uv2. */
  @location(7) uv2: vec2f,
};

/** One fog layer's amount at a vertex of view depth d and world height y. */
fn _rzFogAmount(d: f32, y: f32, col: vec4f, p: vec4f) -> f32 {
  if (col.w <= 0.0) { return 0.0; }
  let f = clamp(d * p.x + p.y, 0.0, 1.0);
  let h = clamp((p.z - y) / p.w, -1.0, 1.0);
  return (1.0 - clamp(f - (1.0 - f) * h, 0.0, 1.0)) * col.w;
}

// One view-projection per shadow cascade, inner to outer — the volumes built
// by shadow-cascades.ts, in the same order.
struct LightVP { viewProj: array<mat4x4f, ${SHADOW_CASCADES.length}>, };

@group(0) @binding(0) var<uniform> camera: CameraUniforms;
@group(0) @binding(1) var<uniform> light: LightUniforms;
@group(0) @binding(2) var diffuseSampler: sampler;
// The sun's shadow atlas: every cascade in its own tile — see shadow-cascades.ts.
@group(0) @binding(3) var shadowAtlas: texture_depth_2d;
@group(0) @binding(4) var shadowSampler: sampler_comparison;
@group(0) @binding(5) var<uniform> lightVP: LightVP;
// The world's own sky, for a surface that REFLECTS it rather than merely being
// lit by it. Equirect, in the same layout and the same linear radiance the
// composite draws the dome from, and mipped — a rough surface reads a coarser
// level, which is what a prefiltered environment is for. A scene with no HDRI
// has the 1x1 fallback bound here; rzWorldSpecular checks the SH flag and
// answers with the flat ambient instead, so nothing samples the placeholder.
@group(0) @binding(8) var worldEnvTexture: texture_2d<f32>;
// The cast's own shadow map for a stage's floor — see _rzCastShadow.
@group(0) @binding(10) var castShadowMap: texture_depth_2d;
// The scene's ambient occlusion (passes/occlusion.ts): half the frame's size,
// (openness, the view depth it was measured at). A 1x1 white outside the
// camera's own view (a mirror, a probe face, a preview), which reads as open.
@group(0) @binding(7) var sceneAoTexture: texture_2d<f32>;

/**
 * How open the surface under this fragment is, 0–1, with the setting's
 * strength applied; 1 where the setting is off or step 1 drew nothing here.
 *
 * The four half-size texels round the fragment, bilinear, each weighted by
 * how near the depth it was measured at is to THIS fragment's: at a
 * silhouette each surface takes its own answer, so nothing is stepped and
 * nothing leaks from a collar onto the neck behind it. A fragment none of
 * them was measured for (a sheer layer over the surface that was) is open.
 */
fn rz_scene_ao(fp: vec4f) -> f32 {
  if (light.rim[1].x == 0.0) { return 1.0; }
  let s = vec2i(textureDimensions(sceneAoTexture));
  // the half-size texel (x, y) answers for the frame pixel (2x, 2y)
  let h = (fp.xy - 0.5) * 0.5;
  let base = vec2i(floor(h));
  let f = h - floor(h);
  // position.w is 1 / clip w, and clip w is the distance in front of the eye
  let d = 1.0 / max(fp.w, 1e-6);
  var sum = 0.0;
  var wsum = 0.0;
  for (var y = 0; y <= 1; y++) {
    for (var x = 0; x <= 1; x++) {
      let t = textureLoad(sceneAoTexture, clamp(base + vec2i(x, y), vec2i(0), s - 1), 0).rg;
      let dz = (t.y - d) / (0.02 * d + 0.02);
      let w = (select(1.0 - f.x, f.x, x == 1) * select(1.0 - f.y, f.y, y == 1) + 0.01) * exp(-dz * dz);
      sum += t.x * w;
      wsum += w;
    }
  }
  if (wsum < 1e-4) { return 1.0; }
  // STRENGTH IS AN EXPONENT: 0 leaves the light as it was, 1 is the integral
  // as measured. A depth buffer is a solid heightfield, where a path tracer
  // takes what it finds for thin and lets most of the sky back in behind it:
  // measured against EEVEE's own Ambient Occlusion node (a render of the node
  // alone, per material), its answer is this one's fourth root, 0.25 here.
  return pow(saturate(sum / wsum), light.rim[1].y);
}

/** The stage's reflection probe (Engine.captureReflectionProbe): where it was
 *  captured (xyz) and its strength (w); the box it projects onto, min with the
 *  on-flag in w, then max with the local flag in w (1: outside the box the
 *  sky stands in). Off (boxMin.w 0) the sky stands in everywhere. */
struct ProbeUniforms {
  center: vec4f,
  boxMin: vec4f,
  boxMax: vec4f,
  // A stage's flat mirror (Engine.setMaterialMirror): the camera folded
  // through its plane, times the projection — where a point of the plane finds
  // its reflection in mirrorTex; the plane (normal, offset); and (on, the
  // target's last mip, how thick a slab about the plane counts as on it, 0).
  mirrorVP: mat4x4f,
  mirrorPlane: vec4f,
  mirror: vec4f,
};
// A cube, GGX-prefiltered down its mips — see rzProbeSpecular in nodes.ts.
@group(0) @binding(11) var probeCube: texture_cube<f32>;
@group(0) @binding(12) var<uniform> probe: ProbeUniforms;
// The planar reflection (the mirror pass's resolve, mipped) and its coverage
// in .g — see rzPlanarSpecular in nodes.ts. A 1x1 stand-in while no stage
// material is a mirror, and in the mirror pass itself, which is drawing them.
@group(0) @binding(13) var mirrorTex: texture_2d<f32>;
@group(0) @binding(14) var mirrorMask: texture_2d<f32>;

/**
 * How much of the cast stands between this point and the stage's shadow
 * direction, 0–1 — setStageCastShadow. A 5×5 comparison filter at 1.5 texels:
 * the game blurs its character shadow before laying it, and a single tap reads
 * as a stencil.
 */
/** One tile of the cast + lamp shadow map, as a share of it. */
// One tile of the map, as a share of it: the map is the stage's cast shadow
// alone until a lamp first asks for a shadow, and 4 × 3 tiles from then on.
fn _rzLampTile() -> vec2f { return vec2f(1024.0) / vec2f(textureDimensions(castShadowMap)); }

/**
 * How much of spot i's light reaches p, 0–1: 1 for a lamp with no shadow tile
 * (record word 19). A 3×3 comparison filter a texel and a half apart, the
 * point stepped off its surface along n so a face does not shade itself.
 */
fn _rzLampShadow(i: u32, p: vec3f, n: vec3f) -> f32 {
  let tile = u32(_rzLightVec(i, 4u).w);
  if (tile == 0u) { return 1.0; }
  // The bias is in WORLD units, off the surface and toward the lamp: a
  // perspective map's depth is far from linear, and a fixed step in it is
  // centimetres beside the lamp and metres at the far wall.
  let toLamp = normalize(rzLightPos(i) - p);
  let c = light.lampVP[tile - 1u] * vec4f(p + n * 0.03 + toLamp * 0.05, 1.0);
  if (c.w <= 0.0) { return 1.0; }
  let ndc = c.xyz / c.w;
  if (abs(ndc.x) >= 1.0 || abs(ndc.y) >= 1.0 || ndc.z <= 0.0 || ndc.z >= 1.0) { return 1.0; }
  let org = vec2f(f32(tile % 4u), f32(tile / 4u));
  let uv = (org + vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5)) * _rzLampTile();
  let ts = 1.5 / vec2f(textureDimensions(castShadowMap));
  let lo = org * _rzLampTile() + ts;
  let hi = (org + vec2f(1.0)) * _rzLampTile() - ts;
  let z = ndc.z;
  var lit = 0.0;
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, clamp(uv + vec2f(-1.0, -1.0) * ts, lo, hi), z);
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, clamp(uv + vec2f(0.0, -1.0) * ts, lo, hi), z);
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, clamp(uv + vec2f(1.0, -1.0) * ts, lo, hi), z);
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, clamp(uv + vec2f(-1.0, 0.0) * ts, lo, hi), z);
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, clamp(uv, lo, hi), z);
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, clamp(uv + vec2f(1.0, 0.0) * ts, lo, hi), z);
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, clamp(uv + vec2f(-1.0, 1.0) * ts, lo, hi), z);
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, clamp(uv + vec2f(0.0, 1.0) * ts, lo, hi), z);
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, clamp(uv + vec2f(1.0, 1.0) * ts, lo, hi), z);
  return lit / 9.0;
}

/**
 * Spot i's shadow at p as a scattering surface receives it: the same map read
 * over a disc of this radius, world units, so an edge is as soft as the light
 * travels under the surface. 4 × 4 filtered taps; the point is lifted toward
 * the lamp with the radius, so a slanted face does not shade itself across it.
 */
fn _rzLampShadowWide(i: u32, p: vec3f, n: vec3f, radius: f32) -> f32 {
  let tile = u32(_rzLightVec(i, 4u).w);
  if (tile == 0u) { return 1.0; }
  let m = light.lampVP[tile - 1u];
  let toLamp = normalize(rzLightPos(i) - p);
  let q = p + n * 0.03 + toLamp * (0.05 + radius * 0.6);
  let c = m * vec4f(q, 1.0);
  if (c.w <= 0.0) { return 1.0; }
  let ndc = c.xyz / c.w;
  if (abs(ndc.x) >= 1.0 || abs(ndc.y) >= 1.0 || ndc.z <= 0.0 || ndc.z >= 1.0) { return 1.0; }
  // the radius in the map: a step of it across the beam, projected
  let side = normalize(cross(toLamp, select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(toLamp.y) > 0.9)));
  let c2 = m * vec4f(q + side * radius, 1.0);
  let org = vec2f(f32(tile % 4u), f32(tile / 4u));
  let tileSize = _rzLampTile();
  let r = clamp(length(c2.xy / max(c2.w, 1e-4) - ndc.xy) * 0.5, 0.0, 0.08) * tileSize;
  let uv = (org + vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5)) * tileSize;
  let ts = 1.5 / vec2f(textureDimensions(castShadowMap));
  let lo = org * tileSize + ts;
  let hi = (org + vec2f(1.0)) * tileSize - ts;
  var lit = 0.0;
  for (var y = 0; y < 4; y++) {
    for (var x = 0; x < 4; x++) {
      let o = (vec2f(f32(x), f32(y)) - 1.5) / 1.5;
      lit += textureSampleCompareLevel(castShadowMap, shadowSampler, clamp(uv + o * r, lo, hi), ndc.z);
    }
  }
  return lit / 16.0;
}

/**
 * How far inside what spot i lights p lies, in world units along its beam: the
 * depth between the first surface its map holds and p. Lit's translucency
 * fades the light a lamp sends through by it, so a wing glows and a head does
 * not. 0 for a lamp with no shadow tile: nothing is known to be in the way.
 */
fn _rzLampThickness(i: u32, p: vec3f) -> f32 {
  let tile = u32(_rzLightVec(i, 4u).w);
  if (tile == 0u) { return 0.0; }
  let m = light.lampVP[tile - 1u];
  let c = m * vec4f(p, 1.0);
  if (c.w <= 0.0) { return 0.0; }
  let ndc = c.xyz / c.w;
  if (abs(ndc.x) >= 1.0 || abs(ndc.y) >= 1.0 || ndc.z <= 0.0 || ndc.z >= 1.0) { return 0.0; }
  let org = vec2f(f32(tile % 4u), f32(tile / 4u));
  let uv = (org + vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5)) * _rzLampTile();
  let size = vec2f(textureDimensions(castShadowMap));
  let d = textureLoad(castShadowMap, vec2i(uv * size), 0);
  // The map's depth is a + b / w, w the distance along the beam (the clip w):
  // a and b read back out of the view-projection, whose last row is the beam.
  let beam = vec3f(m[0][3], m[1][3], m[2][3]);
  let a = dot(vec3f(m[0][2], m[1][2], m[2][2]), beam);
  let b = m[3][2] - a * m[3][3];
  return max(c.w - b / min(d - a, -1e-6), 0.0);
}

fn _rzCastShadow(wp: vec3f) -> f32 {
  if (light.castShadow.w <= 0.0) { return 0.0; }
  let c = light.castVP * vec4f(wp, 1.0);
  let ndc = c.xyz / c.w;
  if (abs(ndc.x) >= 1.0 || abs(ndc.y) >= 1.0 || ndc.z <= 0.0 || ndc.z >= 1.0) { return 0.0; }
  // the first tile of the 4 × 3 map (its taps may read a texel of the next
  // tile at the very edge, where the cast's shadow has long ended)
  let uv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * _rzLampTile();
  let ts = 1.5 / vec2f(textureDimensions(castShadowMap));
  var lit = 0.0;
  // 5x5 taps. Straight-line, no loop: Safari on Apple GPU family 9 guards every WGSL loop with a volatile counter.
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, uv + vec2f(-2.0, -2.0) * ts, ndc.z - 0.001);
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, uv + vec2f(-1.0, -2.0) * ts, ndc.z - 0.001);
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, uv + vec2f(0.0, -2.0) * ts, ndc.z - 0.001);
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, uv + vec2f(1.0, -2.0) * ts, ndc.z - 0.001);
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, uv + vec2f(2.0, -2.0) * ts, ndc.z - 0.001);
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, uv + vec2f(-2.0, -1.0) * ts, ndc.z - 0.001);
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, uv + vec2f(-1.0, -1.0) * ts, ndc.z - 0.001);
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, uv + vec2f(0.0, -1.0) * ts, ndc.z - 0.001);
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, uv + vec2f(1.0, -1.0) * ts, ndc.z - 0.001);
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, uv + vec2f(2.0, -1.0) * ts, ndc.z - 0.001);
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, uv + vec2f(-2.0, 0.0) * ts, ndc.z - 0.001);
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, uv + vec2f(-1.0, 0.0) * ts, ndc.z - 0.001);
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, uv + vec2f(0.0, 0.0) * ts, ndc.z - 0.001);
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, uv + vec2f(1.0, 0.0) * ts, ndc.z - 0.001);
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, uv + vec2f(2.0, 0.0) * ts, ndc.z - 0.001);
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, uv + vec2f(-2.0, 1.0) * ts, ndc.z - 0.001);
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, uv + vec2f(-1.0, 1.0) * ts, ndc.z - 0.001);
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, uv + vec2f(0.0, 1.0) * ts, ndc.z - 0.001);
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, uv + vec2f(1.0, 1.0) * ts, ndc.z - 0.001);
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, uv + vec2f(2.0, 1.0) * ts, ndc.z - 0.001);
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, uv + vec2f(-2.0, 2.0) * ts, ndc.z - 0.001);
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, uv + vec2f(-1.0, 2.0) * ts, ndc.z - 0.001);
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, uv + vec2f(0.0, 2.0) * ts, ndc.z - 0.001);
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, uv + vec2f(1.0, 2.0) * ts, ndc.z - 0.001);
  lit += textureSampleCompareLevel(castShadowMap, shadowSampler, uv + vec2f(2.0, 2.0) * ts, ndc.z - 0.001);
  return 1.0 - lit / 25.0;
}
@group(1) @binding(0) var<storage, read> skinMats: array<mat4x4f>;
// What this object's lighting is, apart from the scene's, as the game's
// pipeline gives each renderer its own:
//   layers.x  its rendering-layer bits, which decide the lights that reach it —
//             a stage's daylight and the cast's key are two lights on two
//             layers, as the game lights them;
//   ambient.x 1 while it has an ambient of its own (Engine.setModelAmbient),
//             0 for the world's;
//   sh        that ambient's irradiance, folded as the world's (ibl.ts);
//   fill.rgb  its fill (Engine.setModelFill), added after its graph times its
//             surface colour — zero for a model that has none.
//   jelly     its jelly eyes (Engine.setModelJellyEyes, jelly-eyes.ts), not
//             lighting but per-model all the same, so it rides here:
//               [0] left iris centre (bind space), strength — 0 is off
//               [1] right iris centre, the highlight layers' materialIds
//                   (a + b·4096, 0 none)
//               [2] left iris half extents, closure, eye bone (−1 none)
//               [3] the right's
//               [4] left scale x, y, twist, highlight turn (radians)
//               [5] the right's
//               [6] left drift x, y, highlight's own offset x, y (bind units)
//               [7] the right's
//               [8] left eye bone's head (the roll's pivot), roll (radians)
//               [9] the right's
//               [10] left highlight scale x, y, forward push (bind units), 0
//               [11] the right's
//   bloom     1 while it feeds the bloom, 0 when it is left out
//             (Engine.setModelBloom): the bloom mask its surfaces and
//             outlines write.
//   hairOverEyes  how opaque its hair is where it covers its eyes, in the
//             see-through-hair pass (Engine.setModelHairOverEyes), 0.25 unset.
//   eye       its eye highlight and glow (Engine.setModelEyeHighlight,
//             setModelEyeGlow), the last seven
//             rows of the block:
//               [0] left iris centre at rest (bind space), its radius
//               [1] the right's
//               [2] strength (0 is off), size, the iris materials' ids
//                   (a + b·4096, twice)
//               [3] its colour (linear), glow
//               [4] shake (its speed in w), the glow's strength (0 is off),
//                   the highlight's turn in radians (z)
//               [5] the glow's tint (linear), how open the lids are (left + right·256, each 0..255)
//               [6] the light the glow throws on what is round the eyes,
//                   how far it reaches (w)
${OBJECT_LIGHT_STRUCT_WGSL}
@group(1) @binding(1) var<uniform> objectLight: ObjectLight;
${XRAY_WGSL}

${JELLY_VERTEX_WGSL}
/**
 * The light glowing eyes throw (Engine.setModelEyeGlow) on this fragment of
 * her: 1 at an iris, falling away over a few iris widths. Measured in BIND
 * space, where her face and the hair about it keep their places round the
 * eyes whatever her pose, so it lights her lids, cheeks and fringe as a lamp
 * in each eye would, and the back of her head is far out of its reach.
 */
fn rzEyeSpill(p: vec3f) -> f32 {
  let e = objectLight.eye;
  var s = 0.0;
  for (var i = 0u; i < 2u; i++) {
    let r = e[i].w;
    if (r <= 0.0) { continue; }
    let near = (p - e[i].xyz) / r;
    // Even over the eye's own surround: the lids and lashes sit on the iris,
    // and a peak there reads as light coming through the lid. They take what
    // the skin just past them takes, no more and no less.
    let q = length(vec2f(near.x / 2.2, near.y / 1.2));
    let d = near * max(1.0, 1.3 / max(q, 0.01));
    // Wide across the face, shallow in depth: a fringe in front takes it, the
    // skull behind does not.
    let reach = max(e[6].w, 0.01);
    let d2 = (dot(d.xy, d.xy) + d.z * d.z * 0.35) / (reach * reach);
    // How open its lids are (0..255, the left eye in the low byte): a shut
    // eye throws nothing.
    let lids = e[5].w;
    let open = select(lids - floor(lids / 256.0) * 256.0, floor(lids / 256.0), i == 1u) / 255.0;
    s = max(s, open * (exp(-d2 / 4.0) * 0.55 + exp(-d2 / 1.0) * 0.45));
  }
  // Denser as it is drawn in: the same light in less room, thinner spread wide.
  return s * clamp(1.0 / max(e[6].w, 0.01), 0.5, 2.5);
}

/**
 * The eye highlight (Engine.setModelEyeHighlight): x is how much of this
 * fragment is a catchlight, y the glow round it, each 0..1; z is 1 on an iris
 * (what Engine.setModelEyeGlow lights). Two spots a fixed
 * place on each iris, as an anime eye is painted: a leaning oval up and to the
 * viewer's left, a small round one opposite. Placed in BIND space about the
 * iris's rest centre, so they ride the iris wherever the eye turns and under
 * any eye look; only the iris's own materials take them, so a lash crossing
 * the iris stays a lash.
 *
 * They tremble on the scene clock (the shake): a few hundredths of the iris
 * to and fro, the oval's edge breathing as it goes. Still while the transport
 * is, and the same in an export as on screen.
 */
fn rzEyeHighlight(p: vec3f) -> vec3f {
  // A pixel's width in bind units, taken before anything branches on where
  // the fragment is: a derivative must be asked for in uniform control flow.
  let px = fwidth(p.x) + fwidth(p.y);
  let e = objectLight.eye;
  let mid = u32(material.materialId);
  let a = u32(e[2].z);
  let b = u32(e[2].w);
  if (mid == 0u || !(mid == (a & 4095u) || mid == (a >> 12u) || mid == (b & 4095u) || mid == (b >> 12u))) { return vec3f(0.0); }
  let t = camera.time * e[4].w;
  let shake = e[4].x;
  // Two sines a side, off beat with each other: a tremble, not a swing.
  let jit = shake * 0.022 * vec2f(sin(t * 9.1) + 0.6 * sin(t * 15.7 + 1.3), sin(t * 10.3 + 2.1) + 0.6 * sin(t * 17.9));
  let rc = cos(e[4].z);
  let rs = sin(e[4].z);
  var mark = vec2f(0.0);
  for (var i = 0u; i < 2u; i++) {
    let r = e[i].w;
    if (r <= 0.0) { continue; }
    // In iris radii; +X is her left, which a viewer facing her sees on the right.
    let q0 = (p.xy - e[i].xy) / r;
    // The pair turned about the iris's centre, by the same angle in both eyes.
    let q = vec2f(q0.x * rc + q0.y * rs, q0.y * rc - q0.x * rs);
    let w = px / r;
    let big = 0.17 * e[2].y;
    let small = 0.075 * e[2].y;
    // The oval, leaning with the iris's rim, its edge breathing in three lobes.
    let o = q - vec2f(-0.32, 0.22) - jit;
    let lean = vec2f(o.x * 0.8 + o.y * 0.6, o.y * 0.8 - o.x * 0.6) / vec2f(0.82, 1.3);
    let dBig = length(lean) / (1.0 + shake * 0.05 * sin(3.0 * atan2(lean.y, lean.x) + t * 6.0));
    let dSmall = length(q - vec2f(0.3, -0.34) + jit * 1.4);
    let spots = max(1.0 - smoothstep(big - w, big + w, dBig), 1.0 - smoothstep(small - w, small + w, dSmall));
    // The glow: a soft falloff to about half as far again as each spot.
    let halo = max(exp(-dBig * dBig / (big * big * 1.5)), exp(-dSmall * dSmall / (small * small * 1.5)));
    // This eye's own depth only: the other eye's iris is a face away.
    mark = max(mark, vec2f(spots, halo) * step(abs(p.z - e[i].z), r * 2.0));
  }
  // z: this is an iris, for the glow.
  return vec3f(mark, 1.0);
}
/** The light arriving at a surface of this object facing n: its own ambient
 *  where loaded data gave it one (a stage's probes, a character's), else the
 *  world's. The same polynomial rzWorldAmbient evaluates. */
fn rzObjectAmbient(n: vec3f) -> vec3f {
  if (objectLight.ambient.x < 0.5) { return rzWorldAmbient(n); }
  let s = objectLight.sh;
  let c = s[0].xyz + s[1].xyz * n.y + s[2].xyz * n.z + s[3].xyz * n.x
    + s[4].xyz * (n.x * n.y) + s[5].xyz * (n.y * n.z) + s[6].xyz * (3.0 * n.z * n.z - 1.0)
    + s[7].xyz * (n.x * n.z) + s[8].xyz * (n.x * n.x - n.y * n.y);
  return max(c, vec3f(0.0));
}

/** The directional light slot that lights this draw: a light kept to layers
 *  of its own that this draw is on (the cast's key, beside a stage's sun),
 *  else the first whose layers it shares, else the sun's. A light that
 *  reaches every layer stands in for nobody. */
fn rzMainLight() -> u32 {
  let mine = rzDrawLayers();
  // Straight-line, no loop: Safari on Apple GPU family 9 guards every WGSL loop with a volatile counter.
  if (light.dirLayers[1] != 0xffffffffu && (light.dirLayers[1] & mine) != 0u) { return 1u; }
  if (light.dirLayers[2] != 0xffffffffu && (light.dirLayers[2] & mine) != 0u) { return 2u; }
  if (light.dirLayers[3] != 0xffffffffu && (light.dirLayers[3] & mine) != 0u) { return 3u; }
  if ((light.dirLayers[0] & mine) != 0u) { return 0u; }
  if ((light.dirLayers[1] & mine) != 0u) { return 1u; }
  if ((light.dirLayers[2] & mine) != 0u) { return 2u; }
  if ((light.dirLayers[3] & mine) != 0u) { return 3u; }
  return 0u;
}
@group(2) @binding(0) var diffuseTexture: texture_2d<f32>;
@group(2) @binding(1) var<uniform> material: MaterialUniforms;
// The PMX toon ramp and sphere map, read by the toon_map and sphere_map nodes. A
// material without one gets the 1×1 white fallback bound here.
@group(2) @binding(2) var toonTexture: texture_2d<f32>;
@group(2) @binding(3) var sphereTexture: texture_2d<f32>;
// Extra maps supplied by the STYLE GROUP rather than by the PMX — the lightmap /
// ILM / ramp textures a Blender-authored look is built on. A PMX material carries
// exactly one image, and this whole family of shading encodes shadow thresholds,
// specular masks and material IDs in the channels of a second and third. Unset
// slots get the 1×1 white fallback, so a graph reading one that was never
// supplied sees white rather than garbage.
@group(2) @binding(5) var groupTexture0: texture_2d<f32>;
@group(2) @binding(6) var groupTexture1: texture_2d<f32>;
@group(2) @binding(7) var groupTexture2: texture_2d<f32>;
@group(2) @binding(8) var groupTexture3: texture_2d<f32>;
// The MATERIAL's own normal map (Engine.setMaterialNormalMap), under whatever
// look it wears: fs() tilts its shading normal by it before the graph runs.
// Not a group slot, so a look that fills all four of those still takes it.
@group(2) @binding(9) var materialNormalTexture: texture_2d<f32>;

// Four-bone blended normals can cancel to ~zero on physics-driven parts
// (opposing bone rotations at 50/50 weights) — normalize(0) is 0/0 = NaN,
// which poisons the whole shading stack and flashes through bloom. Fall
// back to up for degenerate normals instead.
// A fragment's colour as it may leave the material: every channel finite. A NaN
// or Inf from any graph on any GPU is one pixel here, written as nothing; let
// through, it blooms into a block and the skin blur smears it into bars. Read
// off the exponent bits, which fast math cannot fold away.
fn rz_finite(c: vec4f) -> vec4f {
  let e = bitcast<vec4u>(c) & vec4u(0x7f800000u);
  return select(vec4f(0.0), c, e != vec4u(0x7f800000u));
}

fn safe_normal(nIn: vec3f) -> vec3f {
  let l2 = dot(nIn, nIn);
  if (l2 < 1e-12) { return vec3f(0.0, 1.0, 0.0); }
  return nIn * inverseSqrt(l2);
}

`;

// ─── Shadow sampler (3×3 PCF, cascade-selected) ─────────────────────
// Normal-bias 0.08, depth-bias 0.001 NDC; the lookup is sunShadowWgsl in
// scene-light-api.ts, shared with the ground and effects.
//
// Selection: the first cascade whose box covers the point — with a margin that
// keeps the whole PCF kernel inside its tile — else LIT. Lit is a fix, not
// merely a default: past every cascade there is no occlusion information, and
// comparing against unrelated depths would silently shadow any stage deeper
// than the boxes.

const SAMPLE_SHADOW_WGSL = /* wgsl */ `
${sunShadowWgsl("_rzSun", "shadowAtlas", "shadowSampler", "lightVP.viewProj")}

/** The sun's cast shadow alone, without sampleShadow's facing test: what a
 *  character's ramp is min'd with (its own N·L carries the terminator). */
fn rzSunOcclusion(worldPos: vec3f, n: vec3f) -> f32 {
  let castAmt = light.lights[0].direction.w;
  if (castAmt <= 0.0) { return 1.0; }
  let a = _rzSunLocate(worldPos + n * 0.08);
  if (a.w < 0.0) { return 1.0; }
  return mix(1.0, _rzSunTaps(a), castAmt);
}

fn sampleShadow(worldPos: vec3f, n: vec3f) -> f32 {
  // THE SCENE'S ONE SHADOW SWITCH, and it lives on the sun because the sun is
  // the only thing that casts. Lit is the answer when it is off: returning 0
  // would be "fully shadowed", the opposite of what a disabled shadow means.
  let castAmt = light.lights[0].direction.w;
  if (castAmt <= 0.0) { return 1.0; }
  // A surface turned from the sun is in its own shade — when the sun is what
  // keys it. Under a key of its own layer the atlas is only the occluders'
  // shadow, and the key's N·L decides its terminator.
  if (rzMainLight() == 0u && dot(n, -light.lights[0].direction.xyz) <= 0.0) { return 0.0; }
  let a = _rzSunLocate(worldPos + n * 0.08);
  if (a.w < 0.0) { return 1.0; }
  return mix(1.0, _rzSunTaps(a), castAmt);
}

/**
 * The cast's shadow on a stage surface where the stage ROOFS the cast from the
 * sun, 0–1 — setStageCastShadow on a graph-drawn stage (a GLB's). Under open
 * sky the sun's own map already lays the cast's shadow, and laying this one too
 * doubled it; under a ceiling the sun reaches neither the floor nor her, the
 * lamps cast nothing, and she stood on the floor with no shadow at all. So
 * per pixel: find the point of the cast that throws this shadow (the cast
 * map's nearest depth, walked back toward the light along the map's z row),
 * step off her toward the light, and ask the sun's map whether it reaches
 * there. Lit: the sun shadow has it, answer 0. Shadowed: this is the only
 * shadow she gets. Zero on everything that is not a stage (objectLight
 * layers.y).
 */
fn rzRoofedCastShadow(wp: vec3f) -> f32 {
  if (light.castShadow.w <= 0.0 || objectLight.layers.y == 0u) { return 0.0; }
  let cover = _rzCastShadow(wp);
  if (cover <= 0.0) { return 0.0; }
  let ndc = (light.castVP * vec4f(wp, 1.0)).xyz;
  let size = vec2i(textureDimensions(castShadowMap)) / vec2i(4, 3);
  let px = vec2i(vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * vec2f(size));
  // The nearest of her over the filter's footprint: a penumbra texel's own
  // depth may be the cleared 1.
  var occ = 1.0;
  occ = min(occ, textureLoad(castShadowMap, clamp(px + vec2i(-2, -2), vec2i(0), size - 1), 0));
  occ = min(occ, textureLoad(castShadowMap, clamp(px + vec2i(0, -2), vec2i(0), size - 1), 0));
  occ = min(occ, textureLoad(castShadowMap, clamp(px + vec2i(2, -2), vec2i(0), size - 1), 0));
  occ = min(occ, textureLoad(castShadowMap, clamp(px + vec2i(-2, 0), vec2i(0), size - 1), 0));
  occ = min(occ, textureLoad(castShadowMap, clamp(px + vec2i(0, 0), vec2i(0), size - 1), 0));
  occ = min(occ, textureLoad(castShadowMap, clamp(px + vec2i(2, 0), vec2i(0), size - 1), 0));
  occ = min(occ, textureLoad(castShadowMap, clamp(px + vec2i(-2, 2), vec2i(0), size - 1), 0));
  occ = min(occ, textureLoad(castShadowMap, clamp(px + vec2i(0, 2), vec2i(0), size - 1), 0));
  occ = min(occ, textureLoad(castShadowMap, clamp(px + vec2i(2, 2), vec2i(0), size - 1), 0));
  if (occ >= ndc.z) { return 0.0; }
  // Orthographic: depth grows away from the light at |g| per unit.
  let g = vec3f(light.castVP[0].z, light.castVP[1].z, light.castVP[2].z);
  let k = length(g);
  let q = wp - (g / k) * ((ndc.z - occ) / k + 0.5);
  return cover * (1.0 - rzSunOcclusion(q, vec3f(0.0)));
}

`;

// ─── Skinning vertex shader ─────────────────────────────────────────
// Four-bone linear blend skinning. Renormalizes weights when they don't sum to 1
// (PMX models occasionally ship with unnormalized weights on extras like hair tips).
// VS normalize on the outgoing normal is skipped — interpolation denormalizes it
// anyway and every fragment shader does `normalize(input.normal)` as its first line.

const COMMON_VS_WGSL = /* wgsl */ `

@vertex fn vs(
  @location(0) position: vec3f,
  @location(1) normal: vec3f,
  @location(2) uv: vec2f,
  @location(3) joints0: vec4<u32>,
  @location(4) weights0: vec4<f32>,
  // The extra stream (Engine: the model's attribute buffer, slot 4).
  @location(5) vcolor: vec4<f32>,
  @location(6) uv2: vec2<f32>
) -> VertexOutput {
  var output: VertexOutput;
  output.vcolor = vcolor;
  output.uv2 = uv2;
  let weightSum = weights0.x + weights0.y + weights0.z + weights0.w;
  let invWeightSum = select(1.0, 1.0 / weightSum, weightSum > 0.0001);
  let nw = select(vec4f(1.0, 0.0, 0.0, 0.0), weights0 * invWeightSum, weightSum > 0.0001);
  var pos4 = vec4f(position, 1.0);
  if (objectLight.jelly[0].w > 0.0) { pos4 = vec4f(rzJellyVertex(position, joints0, nw), 1.0); }
  var skinnedPos = vec4f(0.0);
  var skinnedNrm = vec3f(0.0);
  // The four bones. Straight-line, no loop: Safari on Apple GPU family 9 guards every WGSL loop with a volatile counter.
  {
    let m = skinMats[joints0[0]];
    let w = nw[0];
    skinnedPos += (m * pos4) * w;
    skinnedNrm += (mat3x3f(m[0].xyz, m[1].xyz, m[2].xyz) * normal) * w;
  }
  {
    let m = skinMats[joints0[1]];
    let w = nw[1];
    skinnedPos += (m * pos4) * w;
    skinnedNrm += (mat3x3f(m[0].xyz, m[1].xyz, m[2].xyz) * normal) * w;
  }
  {
    let m = skinMats[joints0[2]];
    let w = nw[2];
    skinnedPos += (m * pos4) * w;
    skinnedNrm += (mat3x3f(m[0].xyz, m[1].xyz, m[2].xyz) * normal) * w;
  }
  {
    let m = skinMats[joints0[3]];
    let w = nw[3];
    skinnedPos += (m * pos4) * w;
    skinnedNrm += (mat3x3f(m[0].xyz, m[1].xyz, m[2].xyz) * normal) * w;
  }
  output.position = camera.projection * camera.view * vec4f(skinnedPos.xyz, 1.0);
  output.normal = skinnedNrm;
  output.uv = uv;
  output.worldPos = skinnedPos.xyz;
  output.restPos = position;
  let viewZ = (camera.view * vec4f(skinnedPos.xyz, 1.0)).z;
  output.fog = vec2f(
    _rzFogAmount(viewZ, skinnedPos.y, light.fog[0], light.fog[1]),
    _rzFogAmount(viewZ, skinnedPos.y, light.fog[2], light.fog[3]),
  );
  return output;
}

`;

// ─── FS output struct ───────────────────────────────────────────────
// Location 0: final radiance+alpha (blended into rg11b10ufloat; the HDR target
// has no alpha channel, but the blend equation still uses the .a you write here
// as the src-alpha factor that premultiplies rgb into the HDR target).
// Location 1: auxiliary rgba8unorm carrying
//   .r = bloom mask (1 = contributes to bloom, 0 = skip — e.g. ground).
//   .g = accumulated canvas alpha — the channel that used to live in hdr.a
//        before the switch to rg11b10ufloat. Sampled by composite to
//        un-premultiply color for tonemap and to set the final drawable alpha
//        (needed for the `premultiplied` canvas alphaMode that blends the
//        WebGPU surface over the page background).
//   .b = the subsurface strength ÷ 4 a graph's `subsurface` node set (nodes.ts
//        rz_aux_mark), read by the scattering pass.
// FS output at location 1 must be vec4f — the blend state references src.a.
// Materials write mask = vec4f(1.0, 1.0, _rzSubsurface, color.a); ground writes
// vec4f(0.0, 1.0, 0.0, edgeFade). With src.a coming from the 4th component and
// src-alpha blending enabled:
//   out.r = mask_r · src.a + dst.r · (1-src.a)   (bloom mask, weighted by alpha)
//   out.g = 1.0    · src.a + dst.g · (1-src.a)   (canonical premultiplied alpha-over)

// The struct itself comes from scene-contract, which owns what the scene pass's
// attachments ARE — this is one of the two shaders that gains an output when
// one is added, and the graph generator emits against this same declaration.
//
// A FUNCTION, and no longer part of the prelude constant below, because the id
// attachment is a device capability probed at init: a struct baked at import
// time would be built before the answer exists. The graph appends it where the
// constant used to end, so the assembled module is unchanged.
export function commonFsOutWgsl(): string {
  return `\n\n${sceneFsOutWgsl()}\n`;
}

// ─── Dissolve ───────────────────────────────────────────────────────
/**
 * Whether a fragment survives the dissolve, and how close it is to the front.
 *
 * ONE implementation, shared by the colour pass and the depth prepass, and that
 * is the whole reason it lives here rather than in either of them. The prepass
 * claims depth for fragments the colour pass will shade; if the two disagreed
 * about which flakes are gone, the model would keep writing depth where it no
 * longer draws — holes that occlude the floor behind her and read as sky.
 *
 * OBJECT SPACE, off the bind-pose position, for the same reason the procedural
 * texture nodes use restPos: a world-space field would let the flakes swim
 * through her as she moves, and a screen-space one would leave them hanging in
 * the air while she turns. In object space the pattern is painted ON the
 * surface — the flakes stay where they were on her arm as the arm moves.
 *
 * The hash is value noise rather than a bare hash so the flakes come apart in
 * clumps of a few millimetres rather than as single-pixel snow, which at any
 * distance is just a fade.
 */
export const DISSOLVE_WGSL = /* wgsl */ `
/** Clump size, in object-space units — MMD's are roughly centimetres.
 *
 *  Raised from 0.42: at that size the pieces are near enough to speckle that a
 *  departure reads as a fade rather than as a body coming apart, which is the
 *  thing the clumping exists to avoid. Hand-sized pieces are visible ones. */
const RZ_DISSOLVE_GRAIN: f32 = 1.2;
/** How much the clumps pull a fragment off its own grit value — the whole of
 *  the LOOK, and none of the rate. See rz_dissolve_threshold. */
const RZ_DISSOLVE_CLUMP: f32 = 0.6;
/** Grit cell, as a fraction of a clump. See rz_dissolve_threshold: this is what
 *  keeps a material SMALLER than a clump from having one threshold for all of
 *  it, and it has to be smaller than the SMALLEST material a model carries —
 *  an eye highlight, a button, a buckle — not merely small. Two and a half
 *  millimetres on a normal model, which is under all of them. */
const RZ_DISSOLVE_GRIT: f32 = 0.021;
/** How wide the glowing front is, in threshold units. Thin: the front is a
 *  rim, and a wide one lights whole limbs at once. */
const RZ_DISSOLVE_EDGE: f32 = 0.11;
/** What the front burns with. Emission, added after lighting and after the
 *  graph — a colour that ramps or takes a shadow reads as paint, not as heat.
 *  Above 1 on purpose: it is meant to reach the bloom pyramid. Blue-violet,
 *  the same light the motes leaving her are drawn and lit with. */
const RZ_BURN_COLOR: vec3f = vec3f(0.45, 0.62, 2.40);

fn rz_dissolve_hash(p: vec3f) -> f32 {
  // INTEGER, for exactly the reason _hash33 in nodes.ts is, and its comment
  // says it: above 24 bits an f32 loses the low ones. The float hash this
  // replaces multiplied three terms into the hundreds of millions and took
  // fract() of the product — which past 2^24 is not noise, it is a quantised
  // staircase, and wherever that staircase landed on zero the threshold was
  // zero. A surface whose threshold is zero never crosses it: it stays behind
  // while the rest of her leaves, and it sits inside the burning front the
  // whole time she is gone. Those were the white pieces that would not go.
  //
  // Floored first, unlike _hash33: vec3i() truncates toward zero, so -0.5 and
  // +0.5 are the same cell, and half this model is at negative x.
  var h = vec3u(vec3i(floor(p)) + vec3i(32768));
  h = h * vec3u(1664525u, 1013904223u, 2654435761u);
  h = (h.yzx ^ h) * vec3u(2246822519u, 3266489917u, 668265263u);
  h = h ^ (h >> vec3u(16u));
  return f32((h.x ^ h.y ^ h.z) & 16777215u) * (1.0 / 16777216.0);
}

/** Value noise over that hash — smooth within a flake, uncorrelated between. */
fn rz_dissolve_field(p: vec3f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let c000 = rz_dissolve_hash(i);
  let c100 = rz_dissolve_hash(i + vec3f(1.0, 0.0, 0.0));
  let c010 = rz_dissolve_hash(i + vec3f(0.0, 1.0, 0.0));
  let c110 = rz_dissolve_hash(i + vec3f(1.0, 1.0, 0.0));
  let c001 = rz_dissolve_hash(i + vec3f(0.0, 0.0, 1.0));
  let c101 = rz_dissolve_hash(i + vec3f(1.0, 0.0, 1.0));
  let c011 = rz_dissolve_hash(i + vec3f(0.0, 1.0, 1.0));
  let c111 = rz_dissolve_hash(i + vec3f(1.0, 1.0, 1.0));
  let x00 = mix(c000, c100, u.x);
  let x10 = mix(c010, c110, u.x);
  let x01 = mix(c001, c101, u.x);
  let x11 = mix(c011, c111, u.x);
  return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

/**
 * The threshold this fragment is measured against.
 *
 * NOISE ALONE, so the whole body comes apart at once — a hand, a shoulder and
 * an ankle all thinning together rather than a line travelling up her. It was
 * tilted by height at first, on the argument that a sweep reads as something
 * happening TO her; what it actually reads as is a wipe, and a wipe has a
 * direction, an edge and a speed the rest of the effect knows nothing about.
 * Everywhere at once is also the honest match for what leaves: the motes are
 * shed from every limb in the same breath.
 *
 * TWO SCALES. Clumps alone meant every fragment of a material SMALLER than one
 * cell shared a single threshold: an eye highlight, a brow, a button, a hair
 * clip. All of it sat inside the glowing front at once, so the piece flashed
 * white as a whole and then popped — the two things a disintegration must never
 * do. The grit is a per-cell hash at a fraction of the clump, so a part a few
 * millimetres across still comes apart in pieces.
 *
 * THE GRIT IS THE BASE, though, and the clumps only push a fragment off it.
 * That ordering is what makes the dissolve smooth, and it is not obvious: the
 * two used to be WEIGHTED AND ADDED, and a sum is not uniformly distributed
 * however uniform each half is. It piles up in the middle, so most of the
 * surface had a threshold near a half — all of it went as the dissolve swept
 * through the middle, and what remained was the thin tail near zero. That tail
 * was the second stage everyone could see: a body that mostly vanished, then a
 * scatter of glowing scraps, then nothing.
 *
 * WRAPPED, not added. Offsetting a uniform value and taking fract() leaves it
 * EXACTLY uniform, where scaling a sum back into range only flattens the middle
 * — measured over four hundred thousand samples, the sum removed 12% of her per
 * step at the halfway mark and 0.1% at each end (a 110x swing), the scaled sum
 * still swung 89x, and the wrap is flat: 5.0% per step from the first flake to
 * the last, a ratio of 1.0.
 *
 * That flatness IS the smoothness. An uneven rate is what produced the two
 * stages you could see — a body that mostly vanished at once, then a scatter of
 * scraps that took as long again to follow.
 *
 * The clumping survives the wrap: neighbouring fragments share a clump value,
 * so the offset moves them together. What wraps past 1 comes back at 0 and goes
 * at the other end instead, which costs a little speckle in a region and buys
 * an even rate everywhere.
 */
fn rz_dissolve_threshold(restPos: vec3f) -> f32 {
  let grit = rz_dissolve_hash(floor(restPos / (RZ_DISSOLVE_GRAIN * RZ_DISSOLVE_GRIT)));
  let clump = rz_dissolve_field(restPos / RZ_DISSOLVE_GRAIN) - 0.5;
  return fract(grit + clump * RZ_DISSOLVE_CLUMP);
}

/**
 * THE OTHER WAY TO COME APART: in patches. The speckle above thins her evenly,
 * which at a glance is a body going dim, whole until most of it is gone. Here
 * the threshold is a smooth field a hand across, so from the first moment
 * visible pieces of her are missing and the holes grow until they meet. A
 * little grit feathers each hole's edge.
 *
 * The field is value noise, which piles up in the middle; the smoothstep
 * spreads it back out so pieces go from the start and not all at half way.
 * An effect asks for it with const DISSOLVE_PATCHES = 1.
 */
fn rz_dissolve_patches(restPos: vec3f) -> f32 {
  let grit = rz_dissolve_hash(floor(restPos / (RZ_DISSOLVE_GRAIN * RZ_DISSOLVE_GRIT)));
  let f = rz_dissolve_field(restPos / 1.3) * 0.66 + rz_dissolve_field(restPos / 0.45 + vec3f(7.3)) * 0.34;
  return clamp(smoothstep(0.27, 0.73, f) * 0.86 + grit * 0.14, 0.0, 1.0);
}

/**
 * THE THIRD WAY: A SWEEP. The two above take her apart everywhere at once,
 * which is a body fading. A sweep is a FRONT that crosses her from one side to
 * the other: ahead of it she is whole, behind it she is gone, and the leaving
 * happens along one ragged line, which is where an effect puts its dust.
 *
 * Along one of her own axes, in the bind pose like everything here, so the
 * front stays where it is on her as she moves: from her head down, her feet
 * up, either side, front or back. How far along the axis a piece sits, pushed
 * about by the same field the patches use so the front is torn and not ruled.
 * An effect asks for it with const DISSOLVE_SWEEP = 1..6 (or a dial of that
 * name): top, bottom, her left, her right, front, back go first.
 */
/**
 * How long a stretch of her is coming apart at once, in model units. Not a
 * line that travels: across this stretch she thins as fine speckle, nearly
 * whole at its far end and nearly gone at its near one.
 */
const RZ_SWEEP_BAND: f32 = 6.0;
fn rz_dissolve_sweep_axis(k0: i32) -> vec3f {
  // 7..12 are the same six sides, going by a torn edge (rz_dissolve_edge).
  // 13..18 the six again, going in blocks (a style 2 edge).
  let k = (k0 - 1) % 6 + 1;
  if (k == 2) { return vec3f(0.0, -1.0, 0.0); }
  if (k == 3) { return vec3f(1.0, 0.0, 0.0); }
  if (k == 4) { return vec3f(-1.0, 0.0, 0.0); }
  if (k == 5) { return vec3f(0.0, 0.0, -1.0); }
  if (k == 6) { return vec3f(0.0, 0.0, 1.0); }
  return vec3f(0.0, 1.0, 0.0);
}
/** A sweep that goes by ONE TORN EDGE, not a stretch of speckle: cloth burning
 *  away, where the line matters. An effect asks with const DISSOLVE_EDGE = 1;
 *  written as sides 7..12, so anything from 6950 up is one. */
fn rz_dissolve_edge(d: f32) -> bool {
  return d >= 6950.0;
}
fn rz_dissolve_sweep(restPos: vec3f, k: i32) -> f32 {
  if (k > 12) {
    // IN BLOCKS: the cloth is cut into cells, a hand across with some split in
    // four, and a cell goes whole, a little before or after its place in the
    // line. What is left is a stepped, pixelled edge, a costume being rewritten
    // rather than burnt.
    let coarse = floor(restPos / 0.5);
    let size = select(0.5, 0.25, rz_dissolve_hash(coarse) > 0.5);
    let cell = floor(restPos / size);
    return dot((cell + vec3f(0.5)) * size, rz_dissolve_sweep_axis(k))
      + (rz_dissolve_hash(cell + vec3f(3.0, 11.0, 5.0)) - 0.5) * 1.8;
  }
  if (k > 6) {
    // Three sizes of the smooth field and no grit: tongues a hand wide, a
    // finger-wide fray and a ragged fringe on that, about a unit either way.
    // And HOLES: where a fourth field peaks the cloth goes early, so pits open
    // ahead of the line and grow until it reaches them, as paper burns.
    let torn = (rz_dissolve_field(restPos / 1.1) - 0.5) * 1.4
      + (rz_dissolve_field(restPos / 0.3 + vec3f(7.3)) - 0.5) * 0.6
      + (rz_dissolve_field(restPos / 0.09 + vec3f(3.1)) - 0.5) * 0.22;
    let pit = smoothstep(0.64, 0.9, rz_dissolve_field(restPos / 0.5 + vec3f(19.7))) * 1.3;
    return dot(restPos, rz_dissolve_sweep_axis(k)) + torn + pit;
  }
  // The speckle's own threshold, spread along the axis, and a slow wander so
  // the stretch is not a level band.
  let tear = (rz_dissolve_threshold(restPos) - 0.5) * RZ_SWEEP_BAND
    + (rz_dissolve_field(restPos / 2.2) - 0.5) * 1.6;
  return dot(restPos, rz_dissolve_sweep_axis(k)) + tear;
}

/**
 * HOW A MATERIAL'S DISSOLVE IS WRITTEN, one float, and how every pass that
 * draws the body reads it back, so they all agree about which pieces are gone:
 *   0..1               how much is left, coming apart as speckle;
 *   2..3               the same, 2 added: in patches;
 *   1000 k + 500 + f   a sweep along axis k (1..6), the front standing at f
 *                      along it in model units: what lies past f is gone.
 * Whole is always plain 1, whichever way she was going.
 */
fn rz_dissolve_on(d: f32) -> bool {
  return d >= 900.0 || rz_dissolve_left(d) < 0.9995;
}
/** How much is left, 0..1, for the two that count it; a sweep is mid-way. */
fn rz_dissolve_left(d: f32) -> f32 {
  if (d >= 900.0) { return 0.5; }
  return select(d, d - 2.0, d >= 1.5);
}
/** How far past going this piece is: above 0 it is gone, and just under 0 it
 *  is at the front (the colour pass burns there). In threshold units. */
fn rz_dissolve_gap(restPos: vec3f, d: f32) -> f32 {
  if (d >= 900.0) {
    let k = floor(d / 1000.0 + 0.0001);
    // The edge's rim is a quarter of a unit; the speckle stretch's, most of one.
    return (rz_dissolve_sweep(restPos, i32(k)) - (d - 1000.0 * k - 500.0)) / select(8.0, 2.5, k > 6.5);
  }
  if (d >= 1.5) { return rz_dissolve_patches(restPos) - (d - 2.0); }
  return rz_dissolve_threshold(restPos) - d;
}
`

// ─── Convenience: full shared prelude ───────────────────────────────
// Material files compose this as `${NODES_WGSL}${COMMON_MATERIAL_PRELUDE_WGSL}` to
// pull in everything structural. Each material then adds its own constants + fs().

// The FSOut struct is NOT in here any more — see commonFsOutWgsl above. Every
// consumer of this constant appends it immediately, which is where it was.
export const COMMON_MATERIAL_PRELUDE_WGSL =
  COMMON_BINDINGS_WGSL + DRAW_LAYERS_WGSL + WORLD_AMBIENT_WGSL + lightsApi(0, 6, "rzDrawLayers()", { binding: 9, sampler: "diffuseSampler" }, true) + SAMPLE_SHADOW_WGSL + COMMON_VS_WGSL
