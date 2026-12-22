// Style groups — the user-facing unit of material styling. A group binds a set of
// materials to a shader graph (pure shading) plus the engine-owned pass-integration axes
// (renderClass + alphaMode). Each material belongs to at most one group; grouped
// materials render via the group's compiled-graph pipeline, ungrouped ones fall back to
// the hand-written preset path. See docs/style-groups-spec.md.

import type { Diagnostic, ShaderGraph } from "./schema"
import type { AlphaMode, RenderClass, StyleBlend } from "./render-class"
import type { StyleSlot } from "./compile"

export type StyleGroup = {
  /** Stable, unique within a model; /^[a-z0-9_-]+$/. The engine keys installs by this. */
  id: string
  /** Human display name ("Skirt", "Visor"); host-owned, round-tripped, never interpreted
   *  by the engine. Defaults to `id`. */
  label?: string
  /** Material names in this group; each material is in AT MOST one group. */
  materials: string[]
  /** Pure shading (ShaderGraph has no `slot` — integration lives here on the group). */
  graph: ShaderGraph
  /** Pass-integration class: stencil/cull/draw-order. Default "auto". */
  renderClass?: RenderClass
  /** Alpha-handling axis, orthogonal to renderClass. Default "opaque". */
  alphaMode?: AlphaMode
  /**
   * How this group's colour meets what is already there. Default "over".
   *
   * "additive" is LIGHT rather than matter: the fragment is added to the frame
   * and its alpha is never read. A game's sky layers are painted this way — a
   * nebula and a starfield on cylinders round the scene, their alpha 0 across
   * the whole image because additive blending does not look at it. Laid over,
   * they are invisible.
   *
   * "multiply" is a FILTER: the frame behind is scaled by the surface's own
   * colour, faded by its alpha, and nothing is added — see `blendByMaterial`
   * for the eye shadow it exists for.
   */
  blend?: StyleBlend
  /**
   * `blend`, but PER MATERIAL — for a member that meets the frame unlike the
   * rest of its group.
   *
   * An eye shadow (目影) is an EYE part: it sits on the iris, stamps the same
   * stencil the see-through hair reads, and draws in the eye's order. What sets
   * it apart is only how it lands — the game multiplies it, a soft grey band
   * that darkens the top of the iris, where laid over it veils the eye white.
   * Keyed here it stays in the eye's group, shading on the eye's graph, and
   * draws through a pipeline of its own blend.
   *
   * A material with no entry takes `blend`.
   */
  blendByMaterial?: Record<string, StyleBlend>
  /**
   * Extra image maps for this group's shading, up to four.
   *
   * A PMX material carries exactly ONE image, and a Blender-authored look is
   * usually built on more than that — a lightmap encoding shadow thresholds and
   * specular masks in its channels, a ramp, a detail map. Those belong to the
   * LOOK rather than to the model, so they ride on the group: the same graph
   * applied to another character brings its own maps with it.
   *
   * Read by the `tex_image/0`…`tex_image/3` nodes, in order. A slot left empty
   * (or a graph reading past the end) samples 1×1 white, so a missing map is a
   * no-op rather than a failure.
   */
  images?: (GroupImage | GroupImageSource | null)[]
  /**
   * The same slots, but PER MATERIAL — for a group whose members each bring
   * their own maps.
   *
   * `images` belongs to the LOOK and is right when a look carries its own ramp
   * or detail map. A converted stage is the other case: twenty-seven props, one
   * shading model, and a different normal map on every one of them. Keyed here,
   * they share a pipeline and differ only in what the bind group points at —
   * the alternative is a group per material, which is a pipeline per material,
   * which is what cost a garden stage its frame rate.
   *
   * A material with no entry falls back to `images`, and then to 1×1 white.
   */
  imagesByMaterial?: Record<string, (GroupImage | GroupImageSource | null)[]>
  /**
   * The group's own dial values, by the graph's exposed param id: a number for
   * a float, `[r, g, b]` (linear) for a colour. The style twin of an effect's
   * `params`.
   *
   * They belong to the GROUP, not the graph. The graph stays the published one
   * (so a host can still recognise it by value), and two groups wearing it
   * differ only in what they turn: the hair and the coat on one Flat Colour,
   * each in its own colour. A param with no entry starts where the graph says
   * (its `default`, else its socket's literal), and an entry for a param the
   * graph does not expose, or of the wrong kind, is ignored.
   *
   * Written whenever the group is installed, recompiled or not, so they survive
   * a graph edit, a lamp change and a re-apply. `setStyleParam` keeps this
   * record current: `getStyleGroups` returns what is on screen.
   */
  params?: Record<string, StyleParamValue>
}

/** One style dial's value: a float, or a linear `[r, g, b]` colour. */
export type StyleParamValue = number | [number, number, number]

/** A colour dial's value: three finite numbers (a fourth, if sent, is ignored). */
export const isStyleColor = (v: unknown): v is [number, number, number] =>
  Array.isArray(v) && v.length >= 3 && v.slice(0, 3).every((x) => typeof x === "number" && Number.isFinite(x))

/** Two groups' dial records hold the same values. By key, not by JSON text: a
 *  host's record may come back from a store that reorders keys (Postgres
 *  jsonb), and the same dials in another order are not a change. */
export const sameStyleParams = (a?: Record<string, StyleParamValue>, b?: Record<string, StyleParamValue>): boolean => {
  const ka = Object.keys(a ?? {})
  if (ka.length !== Object.keys(b ?? {}).length) return false
  return ka.every((k) => {
    const x = a![k]
    const y = b?.[k]
    if (typeof x === "number" || typeof y === "number") return x === y
    return Array.isArray(x) && Array.isArray(y) && x.length === y.length && x.every((c, i) => c === y[i])
  })
}

export type GroupImageSource = ImageBitmap | HTMLImageElement | HTMLCanvasElement

/**
 * A group map, with the one thing the engine cannot infer from the pixels:
 * whether they are colour.
 *
 * A PMX texture is always colour, so material textures are uploaded sRGB
 * unconditionally. A group's maps are not — half of them are data whose channels
 * encode thresholds, masks and distances, and running those through an sRGB
 * decode bends every value. Blender asks the same question per image, and a
 * ported look carries whatever answer it was authored with.
 *
 * A bare source reads as data (`srgb: false`), because a map that is silently
 * mis-decoded as colour is the harder failure to see: it renders, just wrong.
 */
/**
 * `premultiplied` — whether the upload should multiply RGB by alpha.
 *
 * Blender premultiplies a straight-alpha image for rendering, so a transparent
 * pixel contributes nothing. A highlight texture is white everywhere with its
 * shape only in alpha, and without this it screens to a white card instead of
 * resolving to its shape. Left off for a channel-packed map, whose alpha is a
 * separate signal and would scale colour by something unrelated.
 *
 * It has to happen HERE rather than in the host's decode: copyExternalImageToTexture
 * converts to the destination's tagged alpha mode, so a premultiplied ImageBitmap
 * copied into an untagged texture is un-premultiplied again on the way in.
 */
export type GroupImage = {
  source: GroupImageSource
  srgb?: boolean
  premultiplied?: boolean
  /**
   * Give it a mip chain. For a map TILED across a surface — a relief map, a
   * water's ripples — whose far tiles otherwise shrink to a pixel each and
   * sample as noise that sparkles with every camera move. Off by default: a
   * ramp read at a computed coordinate would blur at its own terminator.
   */
  mipmaps?: boolean
}

export type GroupDiagnostic = { groupId: string; diagnostics: Diagnostic[]; ok: boolean }

export type ApplyStyleGroupsResult = {
  /** Every group compiled + swapped. */
  ok: boolean
  groups: GroupDiagnostic[]
  /** Names in a group that no model material matches (warning). */
  unknownMaterials: string[]
  /** Materials claimed by >1 group; the last group in array order wins (logged). */
  conflicts: string[]
}

export type ApplyStyleGroupResult = { ok: boolean; diagnostics: Diagnostic[]; slotMap: StyleSlot[] }
