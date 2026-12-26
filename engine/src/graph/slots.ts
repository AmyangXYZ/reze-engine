// fs() shell assembly. The graph computes only `final_color`; everything around it —
// texture sample, alpha discard, lighting context, built-in gates, and the FSOut/mask
// write — is composed here from two orthogonal, engine-owned axes:
//   RenderClass ("auto" | "eye" | "hair")  — stencil/cull/draw-order + eye rear-gate +
//                                             hair over-eyes alpha. See render-class.ts.
//   AlphaMode   ("opaque" | "hashed")       — standard threshold discard vs Wyman hashed.
// A style group supplies both; this file turns them into the WGSL shell around fsBody.
// See docs/style-groups-spec.md §5, §7.

import { NODES_WGSL } from "../shaders/materials/nodes"
import { COMMON_MATERIAL_PRELUDE_WGSL, DISSOLVE_WGSL, commonFsOutWgsl } from "../shaders/materials/common"
import { sceneIdWriteWgsl } from "../shaders/passes/scene-contract"
import type { AlphaMode, RenderClass, StyleBlend } from "./render-class"

// ── Module-scope declarations ──
// hair: the over-eyes pipeline-override constant (a second pipeline is compiled with
// IS_OVER_EYES=1). hashed: the Wyman & McGuire object-space hashed-alpha helpers.
const HAIR_OVER_EYES_DECL = `override IS_OVER_EYES: bool = false;

`

const HASHED_ALPHA_DECLS = `fn _hash3d_wm(a: vec3f) -> f32 {
  return _hash33(a).x * 0.5 + 0.5;
}
fn hashed_alpha_threshold(co: vec3f) -> f32 {
  let alphaHashScale: f32 = 1.0;
  let max_deriv = max(length(dpdx(co)), length(dpdy(co)));
  let pix_scale = 1.0 / max(alphaHashScale * max_deriv, 1e-6);
  let pix_scale_log = log2(pix_scale);
  let px_lo = exp2(floor(pix_scale_log));
  let px_hi = exp2(ceil(pix_scale_log));
  let a_lo = _hash3d_wm(floor(px_lo * co));
  let a_hi = _hash3d_wm(floor(px_hi * co));
  let fac = fract(pix_scale_log);
  let x = mix(a_lo, a_hi, fac);
  let a = min(fac, 1.0 - fac);
  let one_a = 1.0 - a;
  let denom = 1.0 / max(2.0 * a * one_a, 1e-6);
  let one_x = 1.0 - x;
  let case_lo = (x * x) * denom;
  let case_mid = (x - 0.5 * a) / max(one_a, 1e-6);
  let case_hi = 1.0 - (one_x * one_x) * denom;
  var threshold = select(case_hi, select(case_lo, case_mid, x >= a), x < one_a);
  return clamp(threshold, 1e-6, 1.0);
}

`

// Eye's built-in rear-view gate (open-shell PMX heads don't occlude the eye from behind,
// so gate by camera-vs-face hemisphere via the 頭 bone; discard drops color + depth +
// the stencil stamp together). Injected between the view vectors and the lighting setup.
const EYE_REAR_GATE = `
  if (material.headBoneIndex >= 0.0) {
    let hm = skinMats[u32(material.headBoneIndex)];
    let faceDir = -normalize(hm[2].xyz);
    if (dot(faceDir, v) < -0.15) { discard; }
  }
`

const PLAIN_SAMPLE = `  let tex_s = textureSample(diffuseTexture, diffuseSampler, input.uv);
`

// ── Adjust-tier uniforms — fixed 16-vec4f block (256 B) shared by the single material
// bind group layout; non-graph draws bind a zero buffer. ──
const STYLE_UNIFORMS_WGSL = `struct StyleUniforms { p: array<vec4f, 16> };
@group(2) @binding(4) var<uniform> style: StyleUniforms;

`

function decls(renderClass: RenderClass, alphaMode: AlphaMode): string {
  // The dissolve helpers are ALWAYS declared, unlike the hashed-alpha ones.
  // They cost nothing on a material that never dissolves — the branch that
  // calls them is uniform across a draw and folds away — and making them
  // conditional would mean deciding at COMPILE time which materials may ever
  // come apart, which is the one thing a runtime value must not need.
  return (
    DISSOLVE_WGSL +
    (alphaMode === "hashed" ? HASHED_ALPHA_DECLS : "") +
    (renderClass === "hair" ? HAIR_OVER_EYES_DECL : "")
  )
}

// fs() header up to and including the graph body's context locals. Composed so the
// hand-written material shaders' local names (tex_color, n, v, l, sun, amb, shadow) are
// preserved exactly — the registry's context nodes and emit functions reference them.
function prelude(renderClass: RenderClass, alphaMode: AlphaMode, blend: StyleBlend): string {
  // ADDITIVE NEVER GATES ON ALPHA. Its blend adds colour and reads no alpha at
  // all, so a surface painted this way carries its picture in RGB and leaves
  // alpha at zero — a game's sky layers do exactly that. Discarding on alpha
  // throws every one of those fragments away before the blend can add them,
  // which is what made X309's nebula and starfield invisible while its cloud
  // dome (opaque) came through.
  const discard =
    blend === "additive"
      ? ""
      : alphaMode === "hashed"
        ? "  if (alpha < hashed_alpha_threshold(input.restPos)) { discard; }"
        : "  if (alpha < 0.001) { discard; }"
  const gate = renderClass === "eye" ? EYE_REAR_GATE : ""
  // Double-sided shading, winding-independent: a normal pointing away from the
  // camera means we're seeing the surface's other side — flip it. Only genuinely
  // camera-averted fragments change (front surfaces have dot(n,v) > 0 and are
  // untouched), unlike a front_facing test, which PMX's clockwise winding
  // inverts. Fixes inner skirt linings (裙子白1-style flipped-normal copies)
  // shading near-black through sheer outer layers. Eye is exempt: its normals
  // shade as authored.
  const flip =
    renderClass === "eye" ? "" : "\n  n = select(-n, n, dot(n, v) >= 0.0);"
  // The material's own normal map (Engine.setMaterialNormalMap), before anything
  // reads n: the graph, the shadow lookup and the lamps all see the surface it
  // describes. Hair takes one like any surface (strand relief). Eyes are left
  // as authored: an eye shades by its own normals.
  const ownNormal =
    renderClass === "eye"
      ? ""
      : `
  if (material.normalStrength > 0.0) {
    // Turned, tiled and slid about the UVs' centre. The tilt is laid along
    // these same UVs (the frame comes from their derivatives), so a turned
    // map tilts the surface the way its picture now runs.
    let rz_nc = cos(material.normalRotate);
    let rz_ns = sin(material.normalRotate);
    let rz_nq = input.uv - vec2f(0.5);
    let rz_nuv = vec2f(rz_nq.x * rz_nc - rz_nq.y * rz_ns, rz_nq.x * rz_ns + rz_nq.y * rz_nc) * material.normalScale
      + vec2f(0.5) + material.normalOffset;
    let rz_nm = textureSample(materialNormalTexture, diffuseSampler, rz_nuv).rgb;
    let rz_g = select(rz_nm.g, 1.0 - rz_nm.g, material.normalFlip > 0.5);
    n = node_normal_map(vec3f(rz_nm.r, rz_g, rz_nm.b), material.normalStrength, n, input.worldPos, rz_nuv);
  }`
  return `@fragment fn fs(input: VertexOutput) -> FSOut {
${PLAIN_SAMPLE}  // The see-through window (#xray): her clothes are not drawn inside it.
  if (rz_xray_cut(input.position, material.materialId)) { discard; }
  // MMD alpha semantics: material alpha × texture alpha, capped at 1 as MMD
  // does (a PMX can author alpha above 1; blended, it burns the material white).
  let alpha = saturate(material.alpha * tex_s.a);
${discard}

  // ── Dissolve ──
  //
  // A fragment is either THERE or it is not: the flake is thrown away rather
  // than faded. A fade would be an opacity slider — she would go see-through
  // and you would read the wall through her hair — while a threshold takes her
  // apart in pieces, which is the thing being asked for. The depth prepass runs
  // this identical test (rz_dissolve_threshold, shared), so depth and colour
  // agree about which pieces are gone.
  //
  // The surviving edge glows: fragments within RZ_DISSOLVE_EDGE of the front
  // are the ones about to go, and lighting them is what makes the boundary read
  // as burning away rather than as a stencil moving over her.
  var rz_burn = 0.0;
  // What is about to burn, charred: only behind a torn edge (rz_dissolve_edge).
  var rz_char = 1.0;
  if (rz_dissolve_on(material.dissolve)) {
    // PER FRAGMENT, from the bind-pose position: the pieces are the noise's,
    // grit inside clumps, never the mesh's triangles, so a large face comes
    // apart as finely as a small one. The prepass, the shadow map and the
    // outline hull run the same function on the same interpolated input, so
    // every pass agrees about which flakes are gone.
    let rz_gap = rz_dissolve_gap(input.restPos, material.dissolve);
    if (rz_gap > 0.0) { discard; }
    // Put OUT as the last of her goes. Near zero the front is wider than what
    // is left of the surface, so every surviving fragment sits inside it and
    // the final scraps are pure glow — a body that ends as a handful of white
    // specks rather than as a body. The taper costs nothing while she is mostly
    // there, because it is already 1 by a fifth of the way in.
    rz_burn = smoothstep(-RZ_DISSOLVE_EDGE, 0.0, rz_gap)
            * smoothstep(0.0, 0.22, rz_dissolve_left(material.dissolve));
    if (rz_dissolve_edge(material.dissolve)) {
      // What the edge is made of (DISSOLVE_STYLE, beside the burn's colour):
      // 1 a burn, 2 electric, 3 a shift in blocks.
      let rz_style = objectLight.xray[1].w;
      if (rz_style > 2.5) {
        // The blocks about to go light up whole, each cell at one level (the
        // gap is a cell's), ruled with scan lines that run up the cloth.
        let rz_lit = smoothstep(-0.5, -0.04, rz_gap);
        let rz_scan = 0.5 + 0.5 * step(0.45, fract(input.restPos.y * 7.0 - camera.time * 1.6));
        rz_burn = max(rz_burn, rz_lit * rz_scan);
      } else if (rz_style > 1.5) {
        // Arcs crawl over the cloth behind the edge: the thin lines where a
        // smooth field crosses its middle, redrawn 24 times a second so they
        // jump rather than flow.
        // Thin and kinked: a wide field bent by a fine one, so a line runs a
        // hand's length and jogs along the way. They strike in patches that
        // change ten times a second, never the whole cloth at once.
        let rz_tick = floor(camera.time * 24.0);
        let rz_o = vec3f(rz_tick * 0.61, rz_tick * 0.37, rz_tick * 0.83);
        let rz_kink = (rz_dissolve_field(input.restPos / 0.11 + rz_o.zxy) - 0.5) * 0.3;
        let rz_field = rz_dissolve_field(input.restPos / 0.55 + rz_o) + rz_kink;
        let rz_arc = pow(saturate(1.0 - abs(rz_field - 0.5) * 26.0), 2.0);
        let rz_strike = step(0.5, rz_dissolve_hash(floor(input.restPos / 1.3) + vec3f(floor(camera.time * 10.0) * 3.0, 0.0, 0.0)));
        let rz_reach = smoothstep(-1.1, -0.05, rz_gap);
        rz_burn = max(rz_burn, rz_arc * rz_reach * mix(0.25, 1.0, rz_strike) * 2.2);
      } else {
        // Charred well back from the line, with embers still alight in it:
        // fine veins that creep upward and flicker, brightest at the line.
        rz_char = mix(1.0, 0.04, smoothstep(-0.6, -0.14, rz_gap));
        let rz_e = rz_dissolve_field(input.restPos / 0.1 + vec3f(0.0, -camera.time * 0.8, 0.0));
        let rz_vein = pow(saturate(1.0 - abs(rz_e - 0.5) * 5.0), 2.0);
        let rz_heat = smoothstep(-0.55, -0.05, rz_gap);
        rz_burn = max(rz_burn, rz_vein * rz_heat * rz_heat * (0.75 + 0.25 * sin(camera.time * 13.0 + rz_e * 40.0)));
      }
    }
  }

  var n = safe_normal(input.normal);
  let v = normalize(camera.viewPos - input.worldPos);${flip}${ownNormal}
${gate}
  // The key: the directional light this draw's layers take — the sun unless a
  // light on its own layer stands in. The shadow stays the sun's atlas, as the
  // game keeps the scene's shadow under a character's own key.
  let rz_key = rzMainLight();
  let l = -light.lights[rz_key].direction.xyz;
  // NO KEY WHERE NONE REACHES: rzMainLight falls back to the sun's slot, and
  // a sun kept off this draw's layers — the cast's alone, beside a stage lit
  // only by its own lamps — must not light it through the fallback.
  let rz_keyed = (light.dirLayers[rz_key] & rzDrawLayers()) != 0u;
  let sun = select(vec3f(0.0), light.lights[rz_key].color.xyz * light.lights[rz_key].color.w, rz_keyed);
  // Lit through the see-through window: what it reveals would otherwise wear
  // the shadow of the clothes it cut, which reads as dirt rather than as cloth.
  // The scene's ambient occlusion, where the setting is on (1 where it is
  // off): the ambient below takes all of it, direct light the dial's share.
  _rzAo = rz_scene_ao(input.position);
  _rzAoDirect = mix(1.0, _rzAo, light.rim[1].z);
  let shadow = select(sampleShadow(input.worldPos, n), 1.0, rz_xray_inside(input.position)) * _rzAoDirect;
  // The ambient: this object's own where loaded data gave it one — the game
  // gives every renderer its own — else the world's flat colour or the HDRI's
  // irradiance at this normal.
  let amb = rzObjectAmbient(n) * _rzAo;
  let tex_color = tex_s.rgb;
  // The normal the lamps' diffuse layer is lit by, for a principled walk to
  // compute it on the way (rzLightsDiffuseOnce). n is final from here on.
  _rzLampN = n;
`
}

// Tail of fs(): consumes `final_color` + locals, writes FSOut. hashed forces output
// alpha to 1 (the discard already did the cutout); hair scales alpha for the over-eyes
// pass when IS_OVER_EYES is compiled true.
function epilogue(renderClass: RenderClass, alphaMode: AlphaMode, hasOpacity: boolean, blend: StyleBlend, takesLight: boolean): string {
  // A graph that computes its own opacity wins, including over hashed: hashed
  // writes 1 because its discard already decided the cutout, and a graph asking
  // for a curve is asking for the opposite of a cutout. Additive writes 1 for a
  // third reason: its colour blend ignores src alpha entirely, so the only thing
  // alpha still reaches is the aux target's coverage — and a sky layer that
  // reported zero coverage would be invisible to bloom and to the composite.
  const alphaBase =
    blend === "additive" ? "1.0" : hasOpacity ? "final_opacity" : alphaMode === "hashed" ? "1.0" : "alpha"
  // Empty while ids are off, so the epilogue is exactly what it was. The values
  // ride in the per-draw material uniform (see MaterialUniforms), which is what
  // keeps this working through the indirect-draw path.
  const ID_WRITE = sceneIdWriteWgsl("out", "u32(material.materialId)", "u32(material.objectId)")
  // The positional lights, ADDED to whatever the graph decided and tinted by
  // the surface's own texture colour — a red lamp on a blue dress must not wash
  // it toward white. Deliberately outside the graph: this layer does not
  // re-ramp, because two ramped terminators crossing a cheek read as plastic.
  //
  // With no lights rzLightsDiffuse returns exactly zero and its loop never
  // runs, so every scene that declares none renders bit-for-bit as it did
  // before lights existed. That is the property this whole feature is gated on.
  // Modulated by `albedo`, a named local that TODAY is exactly tex_color — the
  // raw texture. That is an approximation with a known failure: a graph that
  // recolours a surface is lit by a colour it no longer shows. The local exists
  // so the fix has an address — when graphs gain an optional albedo output
  // (material-track era), it lands here and every light is corrected at once,
  // instead of a hunt through the epilogue's string templates.
  //
  // ONLY ON A GRAPH THAT TAKES LIGHT. An emission-only graph — Unlit, a stage's
  // painted sheet — is Blender's Emission shader, which no lamp reaches; adding
  // the lamps to it turned X340's floor shadow, a white-RGB picture at a soft
  // alpha, into a glowing disc under the spot above it.
  //
  // The model's fill (Engine.setModelFill) rides here too, as brightness: the
  // surface colour times the fill, on every pixel of her alike. In the graph's
  // ambient an NPR ramp would read it as LIGHT — sliding it would move her
  // shadows, and under a hard step flip whole regions at once. After the graph
  // it lifts her evenly and leaves every shadow where it is.
  const LIT = takesLight ? ` + (rzLightsDiffuseOnce(input.worldPos, n) + objectLight.fill.rgb) * albedo` : ""
  // The cast's shadow on a stage the sun cannot reach under its roof
  // (rzRoofedCastShadow), over everything the surface took — the lamps
  // included, since they are what light a closed room. Zero off a stage.
  const CAST = takesLight
    ? `  out.color = vec4f(out.color.rgb * mix(vec3f(1.0), light.castShadow.rgb, rzRoofedCastShadow(input.worldPos) * light.castShadow.w), out.color.a);\n`
    : ""

  const ALBEDO = `  let albedo = tex_color;
`
  // The cast's rim light (Engine.setRimLight), ADDED after the graph like the
  // lamps: the textbook term, color × intensity × (1 − N·V)^power, smooth
  // from the silhouette inward on every edge alike. |N·V| rather than a clamp
  // so a double-sided sheet seen from behind is not lit across its whole back.
  // Only on a graph that takes light, and only on a character (objectLight.rim).
  const RIM = takesLight
    ? `  var rim = vec3f(0.0);
  if (objectLight.rim > 0.5 && max(light.rim[0].x, max(light.rim[0].y, light.rim[0].z)) > 0.0) {
    rim = light.rim[0].xyz * pow(max(1.0 - abs(dot(n, normalize(camera.viewPos - input.worldPos))), 0.0), light.rim[0].w);
  }
`
    : ""
  const RIM_ADD = takesLight ? " + rim" : ""
  // The dissolve's burning edge, ADDED after the graph and after the lights —
  // it is emission, not a surface colour, so nothing may ramp or shadow it. Zero
  // on every fragment of every material that is not dissolving, which is what
  // keeps this out of the way of a scene that never uses it.
  // An effect's own colour for it where it gave one (DISSOLVE_COLOR), kept in
  // the model's spare xray row; the engine's blue otherwise.
  const BURN_COLOR = `select(RZ_BURN_COLOR, objectLight.xray[1].rgb, objectLight.xray[1].w > 0.5)`
  const BURN = ` + ${BURN_COLOR} * rz_burn`
  // The char darkens the surface and leaves the glow: taken out and put back.
  const CHAR = `  if (rz_char < 1.0) { out.color = vec4f((out.color.rgb - ${BURN_COLOR} * rz_burn) * rz_char + ${BURN_COLOR} * rz_burn, out.color.a); }\n`
  // The scene fog, last, as the game lays it over a lit surface; an
  // emission-only graph takes none (the game's effect shaders have no fog).
  // A premultiplied colour takes its fog premultiplied too: the haze a pane
  // adds is the haze over its own coverage, the rest arrives through what is
  // behind it (the game scales its fog by the output alpha the same way).
  const fogOver = blend === "premultiplied" ? " * out.color.a" : ""
  const FOG = takesLight
    ? `  out.color = vec4f(mix(mix(out.color.rgb, light.fog[0].rgb${fogOver}, input.fog.x), light.fog[2].rgb${fogOver}, input.fog.y), out.color.a);\n`
    : ""
  // MULTIPLY WRITES A FILTER, NOT A COLOUR. What it darkens was lit already —
  // the iris under an eye shadow took the sun and its own glow — so the shade
  // takes no light of its own: lit, a light-grey shadow came out brighter than
  // the eye and multiplied it WHITER. The multiplier is the surface's own
  // colour, its texture times the PMX diffuse as every look's base is, or what
  // an emission-only graph paints, which is already a colour no light reaches.
  // Faded by coverage here (the blend reads no alpha), capped at 1 so it can
  // only darken, and with no lamps, burn or fog — all three are light. The aux
  // is kept by the blend, so the mask written is never stored.
  if (blend === "multiply") {
    const filter = takesLight ? "tex_color * material.diffuseColor" : "final_color"
    return `  var out: FSOut;
  out.color = vec4f(mix(vec3f(1.0), saturate(${filter}), ${alphaBase}), ${alphaBase});
  out.mask = vec4f(0.0);
${ID_WRITE}  return out;
`
  }
  // The light glowing eyes throw on the rest of her: every material of hers
  // takes it, the hair over her brow included. Added as light, and weighted by
  // the fragment's own coverage (the target is premultiplied).
  const SPILL = `  if (objectLight.eye[4].y > 0.0) {
    // Stronger past the default strength: at 8 it throws half as much again.
    let reach = 0.9 * (1.0 + 0.5 * smoothstep(1.0, 8.0, objectLight.eye[4].y));
    out.color = vec4f(out.color.rgb + objectLight.eye[6].rgb * (rzEyeSpill(input.restPos) * objectLight.eye[4].y * reach * out.color.a), out.color.a);
  }\n`
  if (renderClass === "hair") {
    return `${ALBEDO}${RIM}  var outAlpha = ${alphaBase};
  if (IS_OVER_EYES) { outAlpha = ${alphaBase} * objectLight.hairOverEyes; }

  var out: FSOut;
  out.color = vec4f(final_color${LIT}${RIM_ADD}${BURN}, outAlpha);
${CHAR}${CAST}${FOG}${SPILL}  out.color = rz_finite(out.color);
  out.mask = vec4f(objectLight.bloom, 1.0, rz_aux_mark(), out.color.a);
${ID_WRITE}  return out;
`
  }
  // The eye glow and highlight, over whatever the look made of the iris: light of its
  // own, so it is laid on after the scene's shadow and fog have had their say.
  const EYE = `  if (objectLight.eye[2].x > 0.0 || objectLight.eye[4].y > 0.0) {
    let hl = rzEyeHighlight(input.restPos);
    // The glow first: always the iris as its look painted it, given light.
    // Brighter, and deeper in colour as it brightens: a pale iris pushed past
    // white would only bleach, and its pattern with it. Each pixel keeps its
    // own brightness as the base, so a dark line stays a dark line; and only
    // where the iris has a colour to deepen, or a grey shadow across it would
    // be pushed to whatever faint hue it leans to.
    var lit = out.color.rgb;
    let g = objectLight.eye[4].y * hl.z;
    let peak = max(max(lit.r, lit.g), max(lit.b, 0.0001));
    let chroma = 1.0 - min(min(lit.r, lit.g), lit.b) / peak;
    var added = max(pow(lit / peak, vec3f(1.0 + g * 1.3 * chroma)) * peak * (1.0 + g * 2.5) - lit, vec3f(0.0));
    // The tint colours the light that was added, never the iris under it:
    // white leaves it the iris's own, a colour turns it to that colour by as
    // much as the colour is one.
    let tint = objectLight.eye[5].rgb;
    let tp = max(max(tint.r, tint.g), max(tint.b, 0.0001));
    let tc = 1.0 - min(min(tint.r, tint.g), tint.b) / tp;
    added = mix(added, tint * max(max(added.r, added.g), added.b) / tp, tc) * tp;
    // A strong coloured glow takes the iris part of the way with it: red
    // light added to a yellow-green iris is only orange, where blue on the
    // same iris goes white. Part of the way only (two thirds at most): turned
    // whole, the eye is one channel of light, which clips to a flat disc of
    // the tint, and what is left of its own colour is what keeps its pattern.
    // A white tint (tc 0) leaves it alone.
    lit = mix(lit, tint / tp * peak, tc * 0.66 * smoothstep(0.0, 3.0, g));
    lit += added;
    let hc = objectLight.eye[3].rgb * objectLight.eye[2].x;
    let on = step(0.0001, objectLight.eye[2].x);
    out.color = vec4f(mix(lit, hc, hl.x * on) + hc * (hl.y * (1.0 - hl.x) * objectLight.eye[3].w * on), out.color.a);
  }\n`
  return `${ALBEDO}${RIM}  var out: FSOut;
  out.color = vec4f(final_color${LIT}${RIM_ADD}${BURN}, ${alphaBase});
${CHAR}${CAST}${FOG}${SPILL}${EYE}  out.color = rz_finite(out.color);
  out.mask = vec4f(objectLight.bloom, 1.0, rz_aux_mark(), out.color.a);
${ID_WRITE}  return out;
`
}

/**
 * Assemble a full WGSL module: shared node library + bindings/skinning prelude, optional
 * StyleUniforms, render-class/alpha-mode declarations, the composed fs() shell, and the
 * graph's node body.
 */
export function assembleModule(
  renderClass: RenderClass,
  alphaMode: AlphaMode,
  fsBody: string,
  includeStyleUniforms: boolean,
  hasOpacity = false,
  blend: StyleBlend = "over",
  takesLight = true,
): string {
  return (
    NODES_WGSL +
    COMMON_MATERIAL_PRELUDE_WGSL +
    // Exactly where it sat inside the prelude constant. It moved out because
    // the id attachment is probed at init and this module is assembled per
    // compile, which is late enough to know the answer.
    commonFsOutWgsl() +
    (includeStyleUniforms ? STYLE_UNIFORMS_WGSL : "") +
    decls(renderClass, alphaMode) +
    prelude(renderClass, alphaMode, blend) +
    fsBody +
    "\n" +
    epilogue(renderClass, alphaMode, hasOpacity, blend, takesLight) +
    "}\n"
  )
}
