// What an effect DECLARES about itself — parsed once, in one place.
//
// An effect file is WGSL plus a handful of lines that configure how the engine
// mounts it: which resolution it draws at, how it blends, which bones it
// follows, what knobs it exposes. Those lines are not comments. They decide
// whether the file gets what it asks for, and the failure they used to have was
// the worst kind available.
//
// WHY `#` AND NOT `// @`. The old spelling put directives inside comments,
// which meant two things. Authors read them as comments and wrote notes on the
// same line — every parser was anchored to end-of-line, so the note silently
// unmade the directive, and three shipped effects ran at half the resolution
// their own first line said they needed while a fourth quietly stopped being
// additive. Nothing failed and nothing was reported, because nothing had been
// declared to fail. And it could not be fixed by being strict: a comment
// beginning with `@` is a legitimate thing to write, so an unrecognised one can
// only ever be a warning.
//
// WGSL has no `#` syntax of its own. A line starting with `#` is therefore
// unambiguously ours, an unknown one is an ERROR rather than a guess, and the
// sigil is the one every shader author already reads as "directive" from
// `#pragma`. The cost usually quoted for this — that the file stops being valid
// WGSL — is not a cost we pay: an effect calls rzSubject, rzTrail and reads
// `params`, none of which exist until the engine splices them in, so these
// files have never compiled anywhere else.
//
// STRIPPED BY BLANKING, not by deleting: the compiler sees an empty line where
// each directive was, so every diagnostic's line number still points at the
// line the author is looking at.

/**
 * A bone an effect follows: `#anchor <bone> [trail] [along <d>]`.
 *
 * `along` is for an effect that comes off a point ON the bone rather than at its
 * joint — threads leaving the knuckles, not the wrist; a flame at a sword's tip.
 * The point is `d` model units down the bone's own axis: the direction a PMX
 * editor draws the bone pointing (its tail, as an offset or as the bone it
 * points at), turned by the bone's pose, scaled with the model. A left and a
 * right wrist point opposite ways, so one number mirrors itself. A bone with no
 * tail has no axis, and the point stays at the joint.
 *
 * Everything the anchor feeds reads the moved point: rzAnchor, the trail, the
 * ribbon. Two effects naming the same bone at different `along` are two anchors.
 *
 * `trail step d` records the path the way a game's trail does (Unity's
 * minVertexDistance): the newest point follows the bone every frame, and a
 * point is only LEFT BEHIND once the bone is `d` world units from the last one.
 * Sampled on the clock alone, a slowing hand leaves a knot of tiny segments
 * whose directions jitter, and a wide ribbon fans across them into a starburst;
 * a stepped path has no segment shorter than `d`. Ages stay true — each point
 * keeps the time it was left. Different steps are different anchors.
 */
export type EffectAnchor = { bone: string; trail: boolean; along?: number; step?: number }

/** One choice of an `enum` dial: its id, and a Chinese label after a `|`. */
export type EffectParamOption = { id: string; labelZh?: string }

/**
 * A knob an effect exposes, for a host to build a control from.
 *
 * `bool` and `enum` are one f32 in the shader like `float`: a switch reads 0 or
 * 1, a choice reads its option's index. They differ only in the control a host
 * draws — a switch, a list — which is the whole reason to declare them: a
 * slider from 0 to 3 that means "rain, dots, circuit, grid" is a dial nobody
 * can read.
 *
 * `label`/`labelZh` come from a note written `— English | 中文`. A note without
 * the `|` is only a note, as it always was.
 */
export type EffectParamDecl = {
  name: string
  kind: "float" | "color" | "vec3" | "bool" | "enum" | "int" | "point" | "bone" | "text" | "lag"
  /** Numbers for float/vec3/int/point/lag, 0 or 1 for bool, the option's index
   *  for enum, a bone's NAME for bone, the words for text; `#rrggbb` for a
   *  colour, which the host converts. */
  value: number | [number, number, number] | string
  /** lag only: the float dial it trails, how many seconds it holds after that
   *  dial falls, and how much it then drains per second. */
  source?: string
  hold?: number
  rate?: number
  /** float and int only, and only when the author gave a range. */
  min?: number
  max?: number
  /** enum only: the choices, in index order. */
  options?: EffectParamOption[]
  label?: string
  labelZh?: string
}

export type EffectDirectives = {
  /** Bones this effect follows, in declaration order — slot 0 is the first.
   *  `along` (model units, absent = 0) moves the point down the bone's own
   *  axis, its rest tail direction posed with it: see EffectAnchor. */
  anchors: EffectAnchor[]
  params: EffectParamDecl[]
  /** Field layer: 0 full, 1 half. Full unless `#halfres` says otherwise. */
  fieldLayer: 0 | 1
  /** The field layer composites additively rather than over. */
  additiveLayer: boolean
  /** Particle blend, which is a different axis from the field layer's. */
  /** `cutout` is alpha WITH DEPTH: the pipeline writes depth and turns the
   *  fragment's alpha into MSAA sample coverage, so a blade of grass behind
   *  another is rejected by the depth test instead of blended under it. What
   *  every real grass renderer does, and the only thing that bounds a dense
   *  lawn's cost by the pixels it covers rather than by how deep it stacks. */
  particleBlend: "alpha" | "additive" | "cutout"
  /** How RIBBONS land, a separate axis from the particles': additive unless
   *  the file says `#blend over`. Ribbons ignored #blend until that keyword,
   *  and every shipped ribbon was tuned additive — so the default stays, and
   *  `over` is the opt-in. The same line sets particles to plain alpha, which
   *  already IS premultiplied over for them. */
  trailBlend: "additive" | "over"
  /** `#depth always`: the particles are drawn over the scene, not depth
   *  tested — a game glow its material draws with ZTest Always (a moon's halo
   *  in front of the sky dome it sits behind). Depth tested otherwise. */
  depthAlways: boolean
  particles: number
  lights: number
  grid: number
  /** `#points <prefix>`: every bone on every model whose name starts with it,
   *  as rzPoint(i) in the particle stages. Null when the file declares none. */
  points: string | null
  /**
   * `#textures N` (1-8): the particle shading reads N pictures the HOST hands
   * over with the install (setEffects' `textures`), as rzTexture(i, uv) — uv
   * (0,0) at the image's top-left, repeating. A game's own splash or spray is a
   * picture on a card, and drawn procedurally it can only ever be a guess at
   * it; this is how a converted stage's particles carry the real one. The
   * other modules an effect is spliced into get the names as stubs returning
   * zero. 0 when undeclared.
   */
  textures: number
  bloom: boolean
  /** This effect takes the cast apart — the host reads the timing. */
  dissolve: boolean
  /** `#dissolve parts`: it takes apart only the materials the host named as
   *  each model's effect parts (Engine.setEffectParts) — her clothes — and
   *  leaves the rest of her whole. */
  dissolveParts: boolean
  /** `#ground #rrggbb [noise]`: how this effect DRESSES THE FLOOR while it is
   *  installed — a colour as linear RGB, and the strength of the ground's own
   *  grain (0 flat, 1 strong), which is what keeps soil from being a swatch.
   *  A lawn wants earth under it, and the earth has to be the engine's own
   *  ground rather than a layer painted over the frame: the ground is geometry
   *  in the scene pass, so a shadow lands on it and it tone-maps with
   *  everything else. The scene's own floor returns when the effect goes.
   *  Null when the file declares none. */
  ground: { color: [number, number, number]; noise: number } | null
  /**
   * This effect IS a mirror: a plane in the scene showing a true reflection of
   * it, folded and re-rendered by the engine.
   *
   * A mount with no shader, and the second of them — `#lights` was the first.
   * The reasoning is identical: a planar reflection re-renders every model from
   * a folded camera, which is a PASS, and no mount is a pass. So the effect
   * declares the mirror and the engine reflects, exactly as a lighting rig
   * declares lamps and the engine shades.
   *
   * The plane comes from the effect's own `#param` dials, by name — see the
   * engine's MIRROR_DIALS. That is what makes it an effect rather than a switch:
   * it publishes, forks, schedules and fades like every other one.
   */
  mirror: boolean
  /**
   * `#reflection [DIAL]`: this effect's field mounts READ the scene's
   * reflection in a level plane — water, a wet floor, ice — as
   * rzReflection(uv, blur). The plane's height is the named float dial, or 0
   * (the floor) with none. The same pass `#mirror` and a stage's mirror
   * material draw from, and for the same reason a directive: the fold is a
   * second render of the scene, which no mount can ask for from inside a
   * shader. Where `#mirror` IS the surface, this one only hands the picture
   * over and the effect paints its own. One plane at a time: a placed mirror
   * or a stage's mirror material keeps it, and rzReflection then reads empty.
   * Null without.
   */
  reflection: { height: string | null } | null
  /**
   * `#stepped`: the cast this effect is aimed at moves ON TWOS — its pose, and
   * its face, held for a few frames and then snapped to where it is now, the way
   * limited animation and stop-motion move. A mount with no shader, on
   * #mirror's footing: it changes WHEN a pose reaches the screen, which no
   * shader can. The rate comes from the effect's own FPS dial by name — see
   * the engine's STEPPED_DIALS.
   */
  stepped: boolean
  /**
   * `#xray X Y WIDTH HEIGHT` — a see-through window held in front of the
   * lens, as X-ray glasses are: a rectangle on the frame, four float dials in
   * fractions of the frame — X and Y its offset from the frame's centre (Y
   * up), WIDTH and HEIGHT its size. Behind it, the materials the host marks on the characters it is aimed
   * at (setXrayMaterials — their clothes) are not drawn, so what is under them
   * shows. Whole while the effect plays at all. Null without.
   */
  xray: { x: string; y: string; width: string; height: string } | null
  /**
   * `#font <css font, without the size> [tracking <em>]` — the face every
   * `#param text` dial of this effect is set in, e.g. `#font 500 Georgia, serif
   * tracking 0.12`. Null sets them in the platform's serif. A last word
   * `cells` sets every character in its own square, one em wide, side by side
   * (spaces dropped), so an effect can pick them out one at a time whatever
   * the script: rzTextCount_NAME() says how many. `size <px>` (32 to 512)
   * sets the rows that many texels tall instead of 96, for type drawn large:
   * it goes after `tracking` and before `cells`. `cells NAME ...` sets only
   * the named text dials in cells, each as wide as its row's widest character
   * (figures at even steps beside running text): rzTextCell_NAME(i, uv) reads
   * one, rzTextCellAspect_NAME() is its shape.
   */
  font: { css: string; tracking: number; cells?: boolean; cellsOf?: string[]; size?: number } | null
  /**
   * How long ONE firing of this effect lasts, in seconds. 0 = undeclared.
   *
   * An effect is one of two things, and only its author knows which. A HIT has
   * an arc — a circle flares, peaks and is gone — and its length is a fact
   * about it, the way a video clip's length is a fact about the file. An
   * AMBIENT effect (stars, fog, rain) has no length at all; it is a condition
   * the scene is in.
   *
   * Declaring it is what lets a host place the effect instead of making someone
   * construct it: dropping a hit on the timeline gives a strip already the
   * right size, and an effect that declares nothing spans the scene. Every
   * timeline works this way — a clip arrives at its own duration.
   */
  duration: number
}

/** Every directive, with how many words follow it. `rest` means free-form. */
const SPEC = {
  anchor: "rest",
  param: "rest",
  halfres: 0,
  layer: 1,
  blend: 1,
  depth: 1,
  particles: 1,
  lights: 1,
  grid: 1,
  points: 1,
  textures: 1,
  bloom: 0,
  dissolve: "rest",
  mirror: 0,
  reflection: "rest",
  stepped: 0,
  xray: 4,
  font: "rest",
  duration: 1,
  ground: "rest",
} as const

/** A line that declares something, and what it declares. Exported because an
 *  editor highlights by the same rule the parser reads by — a highlighter with
 *  its own idea of what counts is one that paints a line as configuration that
 *  the engine then ignores. */
export const DIRECTIVE_LINE = /^[ \t]*#([a-zA-Z]+)[ \t]*(.*)$/
const LINE = DIRECTIVE_LINE

/**
 * Split a directive's arguments from a trailing note.
 *
 * `#anchor 左手首 trail — her sword hand` is one line doing two jobs, and
 * refusing it is what made the old spelling dangerous: the note is the natural
 * thing to write, so it has to be the accepted thing to write.
 */
export const DIRECTIVE_NOTE = /(?:^|\s)(?:—|--|\/\/|#)\s/

/** The note after the arguments, or "" — see DIRECTIVE_NOTE. */
function noteOf(rest: string): string {
  const m = DIRECTIVE_NOTE.exec(rest)
  return m ? rest.slice(m.index + m[0].length).trim() : ""
}

/** A dial's labels from its note, when the note is written `English | 中文`. */
function labelsOf(rest: string): { label?: string; labelZh?: string } {
  const note = noteOf(rest)
  const bar = note.indexOf("|")
  if (bar < 0) return {}
  const label = note.slice(0, bar).trim()
  const labelZh = note.slice(bar + 1).trim()
  return { ...(label ? { label } : {}), ...(labelZh ? { labelZh } : {}) }
}

function argsOf(rest: string): string[] {
  // `^` as well as `\s`: the tag's own trailing space is eaten by LINE, so a
  // note can begin at the very first character — which is what
  // `#halfres — glyph edges` looks like by the time it reaches here.
  const note = rest.search(DIRECTIVE_NOTE)
  return (note >= 0 ? rest.slice(0, note) : rest).trim().split(/\s+/).filter(Boolean)
}

/** A number, or null. Empty is NULL, not zero: `Number("")` is 0, so a missing
 *  default silently became a real one — an author who wrote `#param float D`
 *  and meant to finish the line got a knob quietly pinned at zero. */
const num = (s: string | undefined): number | null => {
  if (!s || !s.trim()) return null
  const v = Number(s)
  return Number.isFinite(v) ? v : null
}

export type DirectiveResult = { directives: EffectDirectives; errors: string[] }

/** Read every declaration in a source. Errors name the line, one-based. */
export function parseDirectives(wgsl: string): DirectiveResult {
  const d: EffectDirectives = {
    anchors: [],
    params: [],
    // FULL unless asked otherwise — the default is what an author gets for
    // saying nothing, so it has to be the answer that cannot silently ruin an
    // effect. `#halfres` is a claim about being cheap, which is a claim only
    // the author can make.
    fieldLayer: 0,
    additiveLayer: false,
    particleBlend: "alpha",
    trailBlend: "additive",
    depthAlways: false,
    particles: 0,
    lights: 0,
    grid: 0,
    points: null,
    textures: 0,
    bloom: false,
    dissolve: false,
    dissolveParts: false,
    ground: null,
    mirror: false,
    reflection: null,
    stepped: false,
    xray: null,
    font: null,
    duration: 0,
  }
  const errors: string[] = []
  const lines = wgsl.split("\n")

  lines.forEach((line, i) => {
    const m = LINE.exec(line)
    if (!m) return
    const at = `line ${i + 1}`
    const tag = m[1].toLowerCase()
    if (!(tag in SPEC)) {
      errors.push(`${at}: #${m[1]} is not a directive. Known: ${Object.keys(SPEC).map((k) => `#${k}`).join(", ")}`)
      return
    }
    const args = argsOf(m[2])
    const want = SPEC[tag as keyof typeof SPEC]
    if (want !== "rest" && args.length !== want) {
      errors.push(`${at}: #${tag} takes ${want} argument${want === 1 ? "" : "s"}, got ${args.length}`)
      return
    }

    switch (tag) {
      case "anchor": {
        // <bone> [trail [step <d>]] [along <d>], in that order.
        const usage = `${at}: #anchor takes a bone name, optionally "trail" (and "step" with a distance), then optionally "along" and a distance`
        if (args.length < 1) {
          errors.push(usage)
          return
        }
        let k = 1
        const trail = args[k] === "trail"
        if (trail) k++
        let step: number | undefined
        if (trail && args[k] === "step") {
          const v = num(args[k + 1])
          if (v === null || v <= 0) {
            errors.push(`${at}: #anchor ... trail step needs a positive distance in world units, like "step 0.24"`)
            return
          }
          step = v
          k += 2
        }
        let along: number | undefined
        if (args[k] === "along") {
          const v = num(args[k + 1])
          if (v === null) {
            errors.push(`${at}: #anchor ... along needs a distance in model units, like "along 0.9"`)
            return
          }
          along = v
          k += 2
        }
        if (k !== args.length) {
          errors.push(usage)
          return
        }
        d.anchors.push({ bone: args[0], trail, ...(step ? { step } : {}), ...(along ? { along } : {}) })
        return
      }
      case "param": {
        const [kind, name, ...rest] = args
        if (!name || !/^[a-zA-Z_][a-zA-Z0-9_]*$/.test(name)) {
          errors.push(`${at}: #param needs a WGSL identifier for a name`)
          return
        }
        const labels = labelsOf(m[2])
        if (kind === "bool") {
          const v = rest[0]?.toLowerCase()
          const on = v === "true" || v === "1" || v === "on"
          const off = v === "false" || v === "0" || v === "off"
          if (rest.length !== 1 || (!on && !off)) {
            errors.push(`${at}: #param bool ${name} needs a default, true or false`)
            return
          }
          d.params.push({ name, kind: "bool", value: on ? 1 : 0, ...labels })
          return
        }
        if (kind === "int") {
          // A count: strands, rows, petals. One f32 in the shader like a
          // slider, but whole — the host steps it and a key never lands between.
          const v = num(rest[0])
          if (v === null || !Number.isInteger(v)) {
            errors.push(`${at}: #param int ${name} needs a whole-number default`)
            return
          }
          const lo = num(rest[1])
          const hi = num(rest[2])
          if ((rest[1] !== undefined) !== (rest[2] !== undefined) || (rest[1] !== undefined && (lo === null || hi === null))) {
            errors.push(`${at}: #param int ${name} takes both a min and a max, or neither`)
            return
          }
          d.params.push({ name, kind: "int", value: v, ...(lo !== null && hi !== null ? { min: lo, max: hi } : {}), ...labels })
          return
        }
        if (kind === "point") {
          // A place in the world, in world units — set by dragging it in the
          // scene, and able to follow a character. One vec3f in the shader.
          const v = rest.slice(0, 3).map(num)
          if (rest.length !== 3 || v.some((x) => x === null)) {
            errors.push(`${at}: #param point ${name} needs three numbers, a position like "0 10 0"`)
            return
          }
          d.params.push({ name, kind: "point", value: v as [number, number, number], ...labels })
          return
        }
        if (kind === "bone") {
          // A bone of a character, picked by the host: read as rzBone_NAME(),
          // a position, a forward and whether that rig has it. The default is
          // the bone's name; whose bone it is, the host decides.
          if (rest.length !== 1) {
            errors.push(`${at}: #param bone ${name} needs one bone name, like 右手首`)
            return
          }
          d.params.push({ name, kind: "bone", value: rest[0], ...labels })
          return
        }
        if (kind === "text") {
          // Words, set by the engine into a picture the field module reads
          // through rzText_NAME(uv). The default is the rest of the line up to
          // its note, spaces kept as one.
          d.params.push({ name, kind: "text", value: rest.join(" "), ...labels })
          return
        }
        if (kind === "lag") {
          // A float dial trailing another: what a game's health bar draws as
          // the chunk just lost. Derived by the engine, so a host draws no
          // control for it.
          const hold = num(rest[1])
          const rate = num(rest[2])
          if (rest.length !== 3 || !/^[a-zA-Z_][a-zA-Z0-9_]*$/.test(rest[0]) || hold === null || hold < 0 || rate === null || rate <= 0) {
            errors.push(`${at}: #param lag ${name} takes the dial it trails, a hold in seconds and a drain per second, like "HEALTH 0.8 0.6"`)
            return
          }
          d.params.push({ name, kind: "lag", value: 0, source: rest[0], hold, rate, ...labels })
          return
        }
        if (kind === "enum") {
          // Each choice is `id` or `id|中文`; a leading `*` marks the default,
          // else the first is.
          const options: EffectParamOption[] = []
          let value = 0
          for (const raw of rest) {
            const star = raw.startsWith("*")
            const [id, zh] = (star ? raw.slice(1) : raw).split("|")
            if (!id) {
              errors.push(`${at}: #param enum ${name} has an empty choice`)
              return
            }
            if (star) value = options.length
            options.push({ id, ...(zh ? { labelZh: zh } : {}) })
          }
          if (options.length < 2) {
            errors.push(`${at}: #param enum ${name} needs at least two choices, like "rain|数字雨 dots|点阵"`)
            return
          }
          d.params.push({ name, kind: "enum", value, options, ...labels })
          return
        }
        if (kind === "color") {
          if (!/^#[0-9a-fA-F]{6}$/.test(rest[0] ?? "")) {
            errors.push(`${at}: #param color ${name} needs a default like #3b82f6`)
            return
          }
          d.params.push({ name, kind: "color", value: rest[0], ...labels })
          return
        }
        if (kind === "vec3") {
          const v = rest.slice(0, 3).map(num)
          if (v.length !== 3 || v.some((x) => x === null)) {
            errors.push(`${at}: #param vec3 ${name} needs three numbers`)
            return
          }
          d.params.push({ name, kind: "vec3", value: v as [number, number, number], ...labels })
          return
        }
        if (kind === "float") {
          const v = num(rest[0])
          if (v === null) {
            errors.push(`${at}: #param float ${name} needs a default`)
            return
          }
          const lo = num(rest[1])
          const hi = num(rest[2])
          // A range is optional and all-or-nothing: half of one is a slider
          // with an end nobody chose.
          if ((rest[1] !== undefined) !== (rest[2] !== undefined) || (rest[1] !== undefined && (lo === null || hi === null))) {
            errors.push(`${at}: #param float ${name} takes both a min and a max, or neither`)
            return
          }
          d.params.push({ name, kind: "float", value: v, ...(lo !== null && hi !== null ? { min: lo, max: hi } : {}), ...labels })
          return
        }
        errors.push(`${at}: #param kind must be float, int, color, vec3, point, bone, bool, enum, text or lag`)
        return
      }
      case "halfres":
        d.fieldLayer = 1
        return
      case "layer":
        if (args[0] !== "additive") {
          errors.push(`${at}: #layer takes "additive" — over is the default`)
          return
        }
        d.additiveLayer = true
        return
      case "blend":
        // `over` is for ribbons: laid over the scene by their alpha instead of
        // added. For particles it is the default alpha, which is already over.
        if (args[0] === "over") {
          d.trailBlend = "over"
          d.particleBlend = "alpha"
          return
        }
        if (args[0] !== "additive" && args[0] !== "cutout") {
          errors.push(`${at}: #blend takes "additive", "cutout" or "over" — alpha is the default`)
          return
        }
        d.particleBlend = args[0]
        return
      case "bloom":
        d.bloom = true
        return
      case "depth":
        if (args[0] !== "always") {
          errors.push(`${at}: #depth takes "always" — depth tested is the default`)
          return
        }
        d.depthAlways = true
        return
      case "ground": {
        const m = /^#([0-9a-fA-F]{6})$/.exec(args[0] ?? "")
        const noise = args[1] === undefined ? 0 : num(args[1])
        if (!m || args.length > 2 || noise === null) {
          errors.push(`${at}: #ground takes a colour like #4b4026 and optionally a grain strength 0..1`)
          return
        }
        const v = parseInt(m[1], 16)
        // sRGB in the file, linear in the uniform — the same transfer the
        // ground's own colour goes through on the way in.
        const lin = (c: number) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4))
        d.ground = {
          color: [lin(((v >> 16) & 255) / 255), lin(((v >> 8) & 255) / 255), lin((v & 255) / 255)],
          noise: Math.min(Math.max(noise, 0), 1),
        }
        return
      }
      case "dissolve":
        if (args.length > 1 || (args.length === 1 && args[0] !== "parts")) {
          errors.push(`${at}: #dissolve takes nothing, or "parts" for only the materials the scene names`)
          return
        }
        d.dissolve = true
        d.dissolveParts = args[0] === "parts"
        return
      case "points":
        d.points = args[0]
        return
      case "textures": {
        const n = num(args[0])
        if (n === null || !Number.isInteger(n) || n < 1 || n > 8) {
          errors.push(`${at}: #textures takes a count from 1 to 8`)
          return
        }
        d.textures = n
        return
      }
      case "mirror":
        d.mirror = true
        return
      case "reflection":
        if (args.length > 1 || (args.length === 1 && !/^[A-Za-z_]\w*$/.test(args[0]))) {
          errors.push(`${at}: #reflection takes nothing (the floor), or the float dial that is the plane's height`)
          return
        }
        d.reflection = { height: args[0] ?? null }
        return
      case "stepped":
        d.stepped = true
        return
      case "xray":
        d.xray = { x: args[0], y: args[1], width: args[2], height: args[3] }
        return
      case "font": {
        const words = args.join(" ")
        // A last word "cells" sets each character in its own square.
        // Dial names after it keep the cells to those dials, fitted to their figures.
        const tail = /\s+cells((?:\s+[A-Za-z_]\w*)*)$/.exec(words)
        const cellsOf = tail?.[1].trim() ? tail[1].trim().split(/\s+/) : undefined
        const cells = tail !== null && !cellsOf
        // Before it, "size <px>": the rows' height in texels, for type drawn large.
        const m = /^(.*?)(?:\s+tracking\s+(-?[\d.]+))?(?:\s+size\s+(-?[\d.]+))?$/.exec(tail ? words.slice(0, tail.index) : words)
        const css = (m?.[1] ?? "").trim()
        const tracking = m?.[2] !== undefined ? num(m[2]) : 0
        const size = m?.[3] !== undefined ? num(m[3]) : undefined
        if (!css || tracking === null || size === null || (size !== undefined && (!Number.isInteger(size) || size < 32 || size > 512))) {
          errors.push(`${at}: #font takes a CSS font without its size, like "500 Georgia, serif", and optionally "tracking 0.1", "size 256" (the rows' height in texels, 32 to 512) and "cells" or "cells NAME ..."`)
          return
        }
        d.font = { css, tracking, ...(cells ? { cells } : {}), ...(cellsOf ? { cellsOf } : {}), ...(size !== undefined ? { size } : {}) }
        return
      }
      case "duration": {
        // SECONDS, like every other time a directive states (see #dissolve).
        // The document above works in frames and converts once; an author
        // writing a shader is thinking about how long a flare takes, not about
        // MMD's frame rate.
        const n = num(args[0])
        if (n === null || n <= 0) {
          errors.push(`${at}: #duration takes a length in seconds`)
          return
        }
        d.duration = n
        return
      }
      default: {
        // The three that take a count.
        const n = num(args[0])
        if (n === null || n < 0) {
          errors.push(`${at}: #${tag} takes a number`)
          return
        }
        if (tag === "particles") d.particles = n
        else if (tag === "lights") d.lights = n
        else if (tag === "grid") d.grid = n
        return
      }
    }
  })

  // #xray names four dials, which have to be there and be numbers.
  if (d.xray) {
    for (const name of [d.xray.x, d.xray.y, d.xray.width, d.xray.height]) {
      if (d.params.find((p) => p.name === name)?.kind !== "float") errors.push(`#xray: ${name} has to be a #param float`)
    }
  }

  // A lag trails a number that has to be there.
  for (const p of d.params) {
    if (p.kind !== "lag") continue
    const src = d.params.find((q) => q.name === p.source)
    if (src?.kind !== "float" && src?.kind !== "int") errors.push(`#param lag ${p.name}: ${p.source} has to be a #param float or int`)
  }

  // Duplicates are an author editing one line and forgetting another; last-wins
  // is a coin toss they never see resolved.
  const names = new Set<string>()
  for (const p of d.params) {
    if (names.has(p.name)) errors.push(`#param ${p.name} is declared twice`)
    names.add(p.name)
  }

  return { directives: d, errors }
}

/**
 * The source as the compiler should see it: every directive line blanked.
 *
 * Blanked rather than removed so line numbers survive — a diagnostic points at
 * the line the author is looking at, which is the whole reason the engine
 * rebases them in the first place.
 */
export function stripDirectives(wgsl: string): string {
  return wgsl
    .split("\n")
    .map((line) => (LINE.test(line) ? "" : line))
    .join("\n")
}
