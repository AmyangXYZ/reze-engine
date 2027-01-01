/**
 * The scene tap: the frame as the scene left it, for effects that bend light.
 *
 * ITS OWN FILE, AND IT IMPORTS NOTHING — the same rule and the same reason as
 * cast-layout.ts. composite.ts already imports from lights.ts, so putting the
 * stub in composite and importing it back into lights closes a cycle, and the
 * first thing to touch that cycle throws "Cannot access RZ_LIGHT_STRUCT_WGSL
 * before initialization" at module load: the whole engine failing to start on
 * an import order nobody chose. Three modules need these strings; none of them
 * may depend on another to get them.
 */

/**
 * rzScene(uv) — the frame as the scene left it.
 *
 * The one thing a foreground could not do: an effect knew WHERE the scene was,
 * through bgWorldPos and the depth tap, but never what COLOUR it was. Anything
 * that RESAMPLES the picture needs this — refraction, heat haze, glass, a
 * pixelated cast, and every CRT trick worth having (barrel curve, the RGB
 * ghost, a torn line dragged sideways) is a read of the frame at a uv other
 * than this pixel's own.
 *
 * WHAT IT IS NOT. The field pass runs BEFORE the composite, so this is the
 * resolved scene — models, stage, ground — and nothing the composite adds
 * afterwards: not the background colour, not a background effect, not the tone
 * map, not the grade. Warping it warps the cast and the floor while the
 * backdrop behind them stays put. That is a real limit, not a bug to route
 * around, and an effect that wants the whole finished picture wants a pass
 * after the composite instead.
 *
 * HDR and LINEAR for the same reason — it is read before the tone map, so
 * values run past 1 and an effect doing display-space arithmetic on them
 * should tone them itself.
 *
 * Legal because of pass order, and only that: the field pass runs after the
 * scene pass has ended and RESOLVED, so this samples a finished texture rather
 * than one being written into. Same reason the depth tap works, and it breaks
 * the same way if either ever moves.
 *
 * ITS OWN SAMPLER, deliberately. castDistanceApi and gridReadApi already both
 * declare one at binding 18, which is legal only while no single entry point
 * references both; borrowing either made every effect that also touches the
 * grid reference two variables at one binding, and WGSL rejects the module.
 * Clamp-to-edge is what stops a warped offset wrapping the far side of the
 * screen into the picture.
 */
/** rzSceneSoft: what a pyramid level reads as. Measured on the picture (the
 *  Gaussian that takes the sharp frame to the same gradient energy): level L,
 *  read with _rzSoftLevel's four taps, is a sigma of this times 2^L pixels,
 *  from level 1 up and within 3%. Below level 1 the read is a cross-fade from
 *  the sharp frame, so sigma runs straight from 0 to twice this. */
export const SOFT_LEVEL_SIGMA = "1.0"

export function sceneTapApi(
  group: number,
  tex: number,
  samp: number,
  layers: readonly [number, number, number, number],
  reflection: boolean,
  soft: boolean = false,
): string {
  return /* wgsl */ `
@group(${group}) @binding(${tex}) var _rzSceneTex: texture_2d<f32>;
@group(${group}) @binding(${samp}) var _rzSceneSamp: sampler;
// The field layers as the other effects left them — see rzSceneFrame. Bound to
// the pair the others drew into for a filter, and to a 1x1 transparent for
// everything else: an effect cannot sample the pair it is drawing into.
// The half-size pair's two slots carry the reflection pass and its coverage
// for an effect that declared \`#reflection\` (never a filter): the layout is
// at the sampled-texture cap, and a plain effect reads no layers.
@group(${group}) @binding(${layers[0]}) var _rzLayerBgFull: texture_2d<f32>;
@group(${group}) @binding(${layers[1]}) var _rzLayerFgFull: texture_2d<f32>;
@group(${group}) @binding(${layers[2]}) var _rzLayerBgHalf: texture_2d<f32>;
@group(${group}) @binding(${layers[3]}) var _rzLayerFgHalf: texture_2d<f32>;

/** The full and the half pair into one, premultiplied OVER — the composite's
 *  _rzFieldPairs, restated so this file keeps importing nothing. A resolution
 *  boundary is a layer boundary, and the pair holding the last effect is in
 *  front (viewU[5].w, bit 4: the half pair), exactly as the composite reads them. */
fn _rzLayerOver(full: vec4f, half: vec4f) -> vec4f {
  let halfTop = (u32(viewU[5].w) & 4u) != 0u;
  let top = select(full, half, halfTop);
  let bot = select(half, full, halfTop);
  return vec4f(top.rgb + bot.rgb * (1.0 - top.a), top.a + bot.a * (1.0 - top.a));
}
fn _rzLayerBg(uv: vec2f) -> vec4f {
  let p = _rzTapUv(uv);
  return _rzLayerOver(
    clamp(textureSampleLevel(_rzLayerBgFull, _rzSceneSamp, p, 0.0), vec4f(0.0), vec4f(1.0)),
    clamp(textureSampleLevel(_rzLayerBgHalf, _rzSceneSamp, p, 0.0), vec4f(0.0), vec4f(1.0)));
}
fn _rzLayerFg(uv: vec2f) -> vec4f {
  let p = _rzTapUv(uv);
  return _rzLayerOver(
    clamp(textureSampleLevel(_rzLayerFgFull, _rzSceneSamp, p, 0.0), vec4f(0.0), vec4f(1.0)),
    clamp(textureSampleLevel(_rzLayerFgHalf, _rzSceneSamp, p, 0.0), vec4f(0.0), vec4f(1.0)));
}

/** uv as the mount gives it (y=0 at the BOTTOM, the shadertoy convention the
 *  composite documents) turned into a texture coordinate (y=0 at the top).
 *  Sampling the mount's uv straight returns the scene upside down, which is a
 *  bug that looks like an art direction — so it is done here once rather than in
 *  every effect that reads the frame. */
fn _rzTapUv(uv: vec2f) -> vec2f {
  return clamp(vec2f(uv.x, 1.0 - uv.y), vec2f(0.0), vec2f(1.0));
}

/**
 * How much of this pixel the scene COVERS, 0..1.
 *
 * The half of the frame that colour alone cannot tell you, and the reason a
 * ground that fades to nothing at its rim came back as a hard-edged slab. The
 * scene renders into a PREMULTIPLIED target, so a plane drawn at 48% with a
 * radial falloff stores a dimmer colour, not a lighter one — read the colour and
 * ignore this and you get an opaque dark rectangle where there was a fading
 * sheet. It is also finer than any depth test: depth is binary and a plane
 * writes it across its whole square whatever its alpha does.
 */
fn rzSceneAlpha(uv: vec2f) -> f32 {
  let sz = vec2f(textureDimensions(maskTex));
  let p = clamp(_rzTapUv(uv) * sz, vec2f(0.0), sz - vec2f(1.0));
  return textureLoad(maskTex, vec2<i32>(p), 0).g;
}

/**
 * The scene at uv in LINEAR light, straight rather than premultiplied, with the
 * bloom the composite would add to it. What the view transform takes.
 *
 * Divided back out by coverage, so this is the colour the geometry HAS rather
 * than the colour it contributes. Where nothing was drawn the division is
 * meaningless and the result is black — pair it with rzSceneAlpha, never use it
 * alone.
 */
fn rzScene(uv: vec2f) -> vec3f {
  let p = _rzTapUv(uv);
  let pm = textureSampleLevel(_rzSceneTex, _rzSceneSamp, p, 0.0).rgb;
  let straight = pm / max(rzSceneAlpha(uv), 1e-6);
  let bloom = textureSampleLevel(bloomTex, bloomSamp, p, 0.0).rgb * viewU[1].xyz * viewU[1].w;
  return straight + bloom;
}
/** Alias, matching bgWorldPos and the rest of the bg-prefixed surface. */
fn bgScene(uv: vec2f) -> vec3f { return rzScene(uv); }

/**
 * How far the scene is at ANY pixel — the depth tap, off this fragment's leash.
 *
 * foreground() is handed the depth of its OWN pixel, which answers "is this
 * behind me" and nothing else. Anything that resamples asks a different
 * question: it reads the frame somewhere else and needs to know whether the
 * scene was even drawn THERE. One pixel's depth cannot say, and without it an
 * effect that replaces pixels has to replace all of them — painting the empty
 * sky black because that is what the scene texture holds where nothing drew.
 *
 * NO NEW BINDING. The depth buffer has been in this group since foreground got
 * its argument and linearDepth already inverts it; this only lets an effect name
 * a pixel other than its own. Metres along the view axis, the same units as the
 * depth argument and as rzProject's z, so comparing them is a subtraction.
 *
 * Cleared depth inverts to the far plane, so "nothing here" reads as a very
 * large number rather than as zero.
 */
fn rzSceneDepth(uv: vec2f) -> f32 {
  let sz = vec2f(textureDimensions(depthTex));
  let p = clamp(vec2f(uv.x, 1.0 - uv.y) * sz, vec2f(0.0), sz - vec2f(1.0));
  return linearDepth(vec2<i32>(p));
}

/**
 * The far plane, in the same metres rzSceneDepth answers in.
 *
 * Read straight from the uniform the camera writes it into, NOT re-derived by
 * inverting a cleared depth. That inversion is projB / (1 - projA), whose sign
 * depends on which way round the projection maps z — and when it comes out
 * wrong it does not error, it clamps to the near plane and every rzSceneHit
 * answers false, so the effect silently draws nothing at all.
 */
fn rzSceneFar() -> f32 {
  return max(dofU[2].z, 0.05);
}

/**
 * Was anything actually DRAWN at this uv?
 *
 * The question every effect that resamples has to ask, and the one no author
 * should answer with a constant. The far plane is not a fixed number here — it
 * tracks the camera (roughly its orbit radius times twelve), so a threshold
 * picked by eye is right at one distance and wrong at every other. Guess high
 * and empty sky reads as geometry, and an effect that replaces pixels paints the
 * background black; guess low and the far half of a stage disappears.
 *
 * Compared against the plane itself, with a hair of margin for the precision the
 * inversion loses out there.
 */
fn rzSceneHit(uv: vec2f) -> bool {
  return rzSceneDepth(uv) < rzSceneFar() * 0.995;
}

/**
 * The scene at uv, in the SAME space as the pixel it would replace.
 *
 * rzScene is linear and pre-tone-map. Anything that resamples has to put what it
 * fetched back into display space, and every effect that tried did it by hand —
 * a Reinhard shoulder and a 2.2 gamma, near enough at a glance and wrong
 * everywhere it mattered. The tell is a mosaic or a glitch applied to part of
 * the frame: the treated region reads a shade off from the untreated one beside
 * it, and no amount of tuning closes it, because the engine's curve is Filmic or
 * AgX with the scene's own exposure and grade, not a shoulder.
 *
 * So it is not approximated. This is the composite's own chain — exposure,
 * viewTransform, the grade when the scene has one, then the display gamma —
 * applied to the same sample. Fetch a pixel at its own uv through this and you
 * get the pixel that is already there, so a displacement of zero is invisible
 * and the boundary of any masked effect disappears.
 *
 * The gamma is applied unconditionally rather than behind APPLY_GAMMA: the
 * override is a pipeline constant the field pass need not share, and pow(x, 1)
 * is the identity, so writing it out is both safer and equivalent.
 */
fn rzSceneDisplay(uv: vec2f) -> vec3f {
  return rzDisplay(rzScene(uv));
}

/**
 * Scene-linear light to what the screen shows, the way the scene's own pixels
 * get there: exposure, the view transform, the grade, the output gamma. For an
 * effect that shades in light (rzWorldSpecular, rzSunColor) and returns
 * display colour, so a highlight it draws rolls off exactly as hers do.
 */
fn rzDisplay(c: vec3f) -> vec3f {
  var o = max(viewTransform(c * exp2(viewU[0].x)), vec3f(0.0));
  if (viewU[9].w > 0.5) { o = _rzGradeScene(o); }
  return pow(max(o, vec3f(0.0)), vec3f(viewU[0].y));
}

/**
 * The scene MIRRORED in this effect's \`#reflection\` plane, where it lands
 * on screen: rgb in display space (straight, like rzSceneDisplay), a its
 * coverage — 0 where the mirrored scene drew nothing, and everywhere for an
 * effect without the directive.
 *
 * A point of the plane finds its reflection at its OWN screen uv: the pass is
 * the scene through the camera folded in the plane, and a point in the plane
 * folds onto itself. So water shading the pixel at uv reads rzReflection(uv),
 * and a ripple is an offset added to uv. \`blur\` 0 is a polished mirror, 1
 * the softest level of the pass's own chain.
 */
fn rzReflection(uv: vec2f, blur: f32) -> vec4f {
  ${
    reflection
      ? `let p = _rzTapUv(uv);
  let lod = clamp(blur, 0.0, 1.0) * f32(textureNumLevels(_rzLayerBgHalf) - 1u);
  let l0 = floor(lod);
  let k = lod - l0;
  // Colour is premultiplied by coverage: the two blur together and divide after.
  let pm = mix(textureSampleLevel(_rzLayerBgHalf, _rzSceneSamp, p, l0).rgb,
               textureSampleLevel(_rzLayerBgHalf, _rzSceneSamp, p, l0 + 1.0).rgb, k);
  let a = clamp(mix(textureSampleLevel(_rzLayerFgHalf, _rzSceneSamp, p, l0).g,
                    textureSampleLevel(_rzLayerFgHalf, _rzSceneSamp, p, l0 + 1.0).g, k), 0.0, 1.0);
  if (a < 1e-4) { return vec4f(0.0); }
  return vec4f(rzDisplay(pm / a), a);`
      : "return vec4f(0.0);"
  }
}

/**
 * The frame as it stands: the scene over its background, and both layers of
 * every other field effect, laid down in the order the composite would lay
 * them. One call, and the answer already carries the ground's fade, its
 * opacity, the background showing through both, and whatever the other
 * effects drew — a waveform, a caption, a glow.
 *
 * CALLING THIS MAKES THE EFFECT A FILTER. A filter runs after every other
 * field effect, at full resolution, and what it returns replaces the layers it
 * read: its own output is composed over them in its pass (buildFieldShader),
 * so nothing drawn before it is lost and nothing is drawn twice. Two filters
 * run in document order, each reading the one before. The layers are a
 * pass-order fact — a filter reads the pair the others drew into while it
 * draws into a page of its own (renderFieldPass).
 *
 * This is what a FILTER wants — anything re-rendering the whole frame on a
 * tube, a low-resolution screen, or a card. Reaching for rzSceneDisplay and a
 * depth test instead rebuilds this by hand and gets it wrong in one specific
 * way every time: coverage is not a yes or no, and treating it as one turns
 * every soft edge in the scene into a hard one.
 *
 * NOT INCLUDED: depth of field, and an equirect background (a 360 dome reads
 * as its average rather than its texture).
 */
fn rzSceneFrame(uv: vec2f) -> vec3f {
  // The foreground layer over the frame — the composite's own order.
  let lf = _rzLayerFg(uv);
  return lf.rgb + _rzSceneBehind(uv) * (1.0 - lf.a);
}

/** The frame UNDER the other effects' foreground layers: the background layer
 *  over the base, the scene over both. What rzSceneSoft's pyramid is made of. */
fn _rzSceneBehind(uv: vec2f) -> vec3f {
  let a = clamp(rzSceneAlpha(uv), 0.0, 1.0);
  let bg = viewU[2];
  let bgA = select(0.0, 1.0, bg.w > 0.5);
  let lb = _rzLayerBg(uv);
  let under = lb.rgb + bg.rgb * bgA * (1.0 - lb.a);
  return rzSceneDisplay(uv) * a + under * (1.0 - a);
}

/**
 * The scene OUT OF FOCUS: the scene over everything behind it (its background
 * and the other effects' background layers), WITHOUT their foreground layers,
 * blurred by \`blur\` — a Gaussian's sigma as a share of the frame's short
 * side. 0 is the sharp picture; 0.01 is a soft focus; 0.05 is shapes of colour.
 *
 * One read, whatever the blur: the engine composes that picture once a frame
 * and fills a chain of halved, low-passed levels under it (the colour pyramid
 * every engine keeps for frosted glass), and this reads the two levels the
 * blur falls between. Reading the frame around a pixel tap by tap costs the
 * taps at every pixel, grains when they are few, and cannot know what is
 * behind a soft edge.
 *
 * CALLING THIS MAKES THE EFFECT A FILTER, like rzSceneFrame — but one that goes
 * UNDER the other effects' foregrounds instead of over them: it did not read
 * them, so lyrics, frames and captions stay sharp on top of what it returns.
 * (An effect calling both is an ordinary filter, over everything.)
 *
 * The pyramid rides the world sky's binding — the field layout is at the
 * sampled-texture cap — so an effect that calls this reads its own soft
 * picture from rzWorldSpecular. NOT INCLUDED, as in rzSceneFrame: depth of
 * field, and an equirect background.
 */
fn rzSceneSoft(uv: vec2f, blur: f32) -> vec3f {
  ${
    soft
      ? `let p = _rzTapUv(uv);
  let dims = vec2f(textureDimensions(_rzSkyTex));
  let top = f32(textureNumLevels(_rzSkyTex) - 1u);
  // Sigma in pixels to a level — see SOFT_LEVEL_SIGMA.
  let s = max(blur, 0.0) * min(dims.x, dims.y) / ${SOFT_LEVEL_SIGMA};
  let lod = min(select(log2(max(s, 2.0)), s * 0.5, s < 2.0), top);
  if (lod <= 0.0) { return textureSampleLevel(_rzSkyTex, _rzSceneSamp, p, 0.0).rgb; }
  let l0 = floor(lod);
  return mix(_rzSoftLevel(p, l0, dims), _rzSoftLevel(p, min(l0 + 1.0, top), dims), lod - l0);`
      : "return _rzSceneBehind(uv);"
  }
}
${
  soft
    ? `/** One level of the pyramid, read smoothly: four taps half a texel of that
 *  level apart. Bilinear alone shows a coarse level's texels as squares. */
fn _rzSoftLevel(p: vec2f, level: f32, dims: vec2f) -> vec3f {
  if (level <= 0.0) { return textureSampleLevel(_rzSkyTex, _rzSceneSamp, p, 0.0).rgb; }
  let t = 0.5 * exp2(level) / dims;
  return 0.25 * (textureSampleLevel(_rzSkyTex, _rzSceneSamp, p + vec2f(t.x, t.y), level).rgb
    + textureSampleLevel(_rzSkyTex, _rzSceneSamp, p + vec2f(-t.x, t.y), level).rgb
    + textureSampleLevel(_rzSkyTex, _rzSceneSamp, p + vec2f(t.x, -t.y), level).rgb
    + textureSampleLevel(_rzSkyTex, _rzSceneSamp, p + vec2f(-t.x, -t.y), level).rgb);
}`
    : ""
}

/**
 * The scene's background: rgb is the picked colour in DISPLAY space, and w says
 * what kind it is — 0 transparent (a backdrop or an alpha export is showing
 * through), 1 a flat colour, above 1 an equirect dome.
 *
 * For effects that need to know what sits behind the scene. It is NOT what a
 * background effect drew — those compose in the pass after this one — so an
 * effect that paints over the background with this erases them.
 */
fn rzBackground() -> vec4f { return viewU[2]; }
`
}

/**
 * The same names, for the modules with no finished scene to give.
 *
 * An effect file is spliced into EVERY module it has a mount in, so a water
 * effect with a gridStep compiles its foreground() inside the SIM shader as
 * well — dead code there that nothing calls, but code that still has to
 * resolve. Without this, adding a scene read to any effect that also drives a
 * grid fails to install with "unresolved call target rzScene".
 *
 * Black, not a guess: every one of these modules steps BEFORE the scene pass
 * resolves, so at the moment they run the frame does not exist.
 */
export const SCENE_TAP_STUB = /* wgsl */ `
fn rzScene(uv: vec2f) -> vec3f { return vec3f(0.0); }
fn bgScene(uv: vec2f) -> vec3f { return rzScene(uv); }
/** Far, which in these modules is true: no geometry has been drawn yet. */
fn rzSceneDepth(uv: vec2f) -> f32 { return 1e9; }
fn rzSceneFar() -> f32 { return 1e9; }
fn rzSceneHit(uv: vec2f) -> bool { return false; }
fn rzSceneAlpha(uv: vec2f) -> f32 { return 0.0; }
fn rzSceneDisplay(uv: vec2f) -> vec3f { return vec3f(0.0); }
fn rzDisplay(c: vec3f) -> vec3f { return c; }
fn rzSceneFrame(uv: vec2f) -> vec3f { return vec3f(0.0); }
fn rzSceneSoft(uv: vec2f, blur: f32) -> vec3f { return vec3f(0.0); }
fn rzReflection(uv: vec2f, blur: f32) -> vec4f { return vec4f(0.0); }
fn rzBackground() -> vec4f { return vec4f(0.0); }
/** The kept frame (historyStep) belongs to the field module, for the same reason. */
fn rzHistory(uv: vec2f) -> vec4f { return vec4f(0.0); }
fn rzHistoryPrev(uv: vec2f) -> vec4f { return vec4f(0.0); }
`
