// Words an effect is handed — `#param text NAME <default words>`.
//
// The engine sets every string an effect's text dials can show (each dial's
// value and every key on its track) into ONE picture per effect, a row a
// string, and a dial's slot in the params block holds the rect of the string it
// shows now. Changing the words, by hand or by a key, is a rect write; the
// picture is redrawn only when a string it has never held arrives.
//
// Canvas2D, as the lyric atlas: it sets every script the platform does, CJK
// included, which a glyph atlas cannot promise. The look — fill, edge, glow —
// is the author's, in WGSL, from the coverage rzText_NAME answers.
//
// CELLS. `#font ... cells` sets every dial's characters in em squares (a
// column of falling kana). `#font ... cells NAME ...` does it for the named
// dials only, and FITS the cell to the row's widest character: the figures of
// a clock beside a name set as running text, each read with rzTextCell_NAME.
//
// FIELD MODULE ONLY, where the picture is bound. Every other module the file is
// spliced into gets stubs answering zero, so one effect file compiles in every
// mount it has.

import type { LyricRect } from "./lyrics-api"

/** The font size the rows are set at, in texels, unless `#font ... size` asks
 *  for another. A boss's name drawn 60 pixels tall on a 4K frame is still
 *  minified from this; type that fills the frame asks for more. */
export const EFFECT_TEXT_PX = 96
const PAD = 8
const MAX_W = 4096
const MAX_H = 8192

export type EffectTextFont = { css: string; tracking: number; cells?: boolean; cellsOf?: string[]; size?: number } | null

/** A string set as a row of FITTED cells (`#font ... cells NAME`) is kept in
 *  the sheet under this mark before its words, so the same words in a plain
 *  dial are another row. */
export const EFFECT_TEXT_CELL_MARK = "\u0001"

/** Whether `#font ... cells NAME ...` names this dial. */
export function effectTextFitted(font: EffectTextFont, name: string): boolean {
  return font?.cellsOf?.includes(name) === true
}

/** The key a dial's words are kept under in the sheet. */
export function effectTextKey(font: EffectTextFont, name: string, words: string): string {
  return words && effectTextFitted(font, name) ? EFFECT_TEXT_CELL_MARK + words : words
}

/** The size a font's rows are set at: its own `size`, or the usual one. */
export function effectTextPx(font: EffectTextFont): number {
  return font?.size ?? EFFECT_TEXT_PX
}

/** The most characters a `cells` row holds: what fits the sheet at full size. */
export const EFFECT_TEXT_CELLS = Math.floor((MAX_W - PAD * 2) / EFFECT_TEXT_PX)

/** A `cells` row's characters: whole ones (an emoji, a letter with its marks),
 *  spaces dropped, no more than fit at `px` a cell. */
export function effectTextCells(s: string, px: number = EFFECT_TEXT_PX): string[] {
  const Seg = (Intl as { Segmenter?: new (l?: string, o?: { granularity: string }) => { segment(s: string): Iterable<{ segment: string }> } }).Segmenter
  const all = Seg ? Array.from(new Seg(undefined, { granularity: "grapheme" }).segment(s), (g) => g.segment) : Array.from(s)
  return all.filter((c) => c.trim().length > 0).slice(0, Math.floor((MAX_W - PAD * 2) / px))
}

/** The CSS font for a size: `#font`'s words with the size put where CSS wants
 *  it — after style, variant and weight, before the family. */
export function effectTextFont(font: EffectTextFont, px: number): string {
  const css = font?.css ?? "serif"
  const words = css.split(/\s+/)
  let k = 0
  while (k < words.length - 1 && /^(normal|italic|oblique|small-caps|bold|bolder|lighter|\d{3})$/i.test(words[k])) k++
  return [...words.slice(0, k), `${px}px`, words.slice(k).join(" ")].join(" ").trim()
}

type Ctx2D = CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D

function canvas2d(w: number, h: number): { canvas: HTMLCanvasElement | OffscreenCanvas; ctx: Ctx2D } | null {
  if (typeof OffscreenCanvas !== "undefined") {
    const canvas = new OffscreenCanvas(w, h)
    const ctx = canvas.getContext("2d")
    if (ctx) return { canvas, ctx }
  }
  if (typeof document === "undefined") return null
  const canvas = document.createElement("canvas")
  canvas.width = w
  canvas.height = h
  const ctx = canvas.getContext("2d")
  return ctx ? { canvas, ctx } : null
}

export type EffectTextSheet = {
  source: HTMLCanvasElement | OffscreenCanvas
  width: number
  height: number
  /** Where each string sits: u0, vTop, u1, vBottom, in 0..1. */
  rects: Map<string, LyricRect>
  /** How many cells each fitted row holds (keys carry EFFECT_TEXT_CELL_MARK). */
  counts: Map<string, number>
}

/**
 * Set `strings` into one sheet, a row each. Every row is the font's full box
 * (its ascent and descent, not the string's own ink), so two strings in one
 * face have one height and their aspects compare. A string too wide for the
 * sheet is set smaller in its own row rather than cut. Null without a canvas.
 *
 * A string that begins with EFFECT_TEXT_CELL_MARK is a row of FITTED cells:
 * each character centred in a cell as wide as the row's widest character, so
 * figures stand at even steps in the face's own spacing. Its rect is the cells
 * alone, edge to edge, without the row's side margins.
 */
export function rasterEffectText(strings: readonly string[], font: EffectTextFont): EffectTextSheet | null {
  const list = [...new Set(strings.filter((s) => s.length > 0))]
  const probe = canvas2d(1, 1)
  if (!probe) return null
  const FULL = effectTextPx(font)
  const css = effectTextFont(font, FULL)
  const tracking = (font?.tracking ?? 0) * FULL
  const setUp = (ctx: Ctx2D, px: number) => {
    ctx.font = px === FULL ? css : effectTextFont(font, px)
    if ("letterSpacing" in ctx) (ctx as { letterSpacing: string }).letterSpacing = `${(tracking * px) / FULL}px`
    ctx.textBaseline = "alphabetic"
    ctx.textAlign = "left"
  }
  setUp(probe.ctx, FULL)
  const box = probe.ctx.measureText("Hg国")
  const ascent = Math.ceil(box.fontBoundingBoxAscent || FULL * 0.9)
  const descent = Math.ceil(box.fontBoundingBoxDescent || FULL * 0.25)
  const rowH = ascent + descent + PAD * 2
  const cells = font?.cells === true
  const rows = list.map((s) => {
    if (s.startsWith(EFFECT_TEXT_CELL_MARK)) {
      if ("letterSpacing" in probe.ctx) (probe.ctx as { letterSpacing: string }).letterSpacing = "0px"
      const all = effectTextCells(s.slice(1), 1)
      const cw = Math.max(1, Math.ceil(Math.max(0, ...all.map((c) => probe.ctx.measureText(c).width))))
      setUp(probe.ctx, FULL)
      const chars = all.slice(0, Math.floor((MAX_W - PAD * 2) / cw))
      return { s, px: FULL, w: chars.length * cw + PAD * 2, fitted: { chars, cw } }
    }
    if (cells) return { s, px: FULL, w: effectTextCells(s, FULL).length * FULL + PAD * 2 }
    // Tracking adds after every glyph, the last one too; trim it off the box.
    const w = probe.ctx.measureText(s).width - tracking
    const px = w + PAD * 2 > MAX_W ? Math.floor((FULL * (MAX_W - PAD * 2)) / w) : FULL
    return { s, px, w: Math.min(MAX_W, Math.ceil((w * px) / FULL) + PAD * 2) }
  })
  const width = Math.max(1, ...rows.map((r) => r.w))
  const height = Math.max(1, Math.min(MAX_H, rows.length * rowH))
  const sheet = canvas2d(width, height)
  if (!sheet) return null
  const { ctx } = sheet
  ctx.clearRect(0, 0, width, height)
  ctx.fillStyle = "#ffffff"
  const rects = new Map<string, LyricRect>()
  const counts = new Map<string, number>()
  rows.forEach((r, i) => {
    const top = i * rowH
    if (top + rowH > height) return
    setUp(ctx, r.px)
    // A smaller row stays centred on the same baseline band.
    const base = top + rowH / 2 + ((ascent - descent) * r.px) / (2 * FULL)
    if ("fitted" in r && r.fitted) {
      const { chars, cw } = r.fitted
      if ("letterSpacing" in ctx) (ctx as { letterSpacing: string }).letterSpacing = "0px"
      ctx.textAlign = "center"
      chars.forEach((c, k) => ctx.fillText(c, PAD + (k + 0.5) * cw, base))
      rects.set(r.s, [PAD / width, top / height, (PAD + chars.length * cw) / width, (top + rowH) / height])
      counts.set(r.s, chars.length)
      return
    }
    if (cells) {
      // Each character centred in its own em square; a wide one is squeezed in.
      if ("letterSpacing" in ctx) (ctx as { letterSpacing: string }).letterSpacing = "0px"
      ctx.textAlign = "center"
      effectTextCells(r.s, FULL).forEach((c, k) => ctx.fillText(c, PAD + (k + 0.5) * FULL, base, FULL))
    } else ctx.fillText(r.s, PAD, base)
    rects.set(r.s, [0, top / height, r.w / width, (top + rowH) / height])
  })
  return { source: sheet.canvas, width, height, rects, counts }
}

/**
 * rzText_NAME(uv), rzTextAspect_NAME() and rzTextCount_NAME() for each text dial. uv runs 0..1
 * across the string's own box, y up, like rzLyricText; the answer is glyph
 * coverage. textureSampleLevel, so it is legal after any branch.
 */
export function effectTextWgsl(
  names: readonly string[],
  real: boolean,
  binding: number,
  sampler: string,
  px: number = EFFECT_TEXT_PX,
  fitted: readonly string[] = [],
): string {
  if (names.length === 0) return ""
  if (!real) {
    return names
      .map(
        (n) =>
          `fn rzText_${n}(uv: vec2f) -> f32 { return 0.0; }\nfn rzTextAspect_${n}() -> f32 { return 1.0; }\nfn rzTextCount_${n}() -> f32 { return 0.0; }\n` +
          (fitted.includes(n) ? `fn rzTextCell_${n}(i: i32, uv: vec2f) -> f32 { return 0.0; }\nfn rzTextCellAspect_${n}() -> f32 { return 1.0; }\n` : ""),
      )
      .join("")
  }
  return (
    /* wgsl */ `
@group(0) @binding(${binding}) var _rzEffectText: texture_2d<f32>;

fn _rzTextAt(r: vec4f, uv: vec2f) -> f32 {
  if (r.z <= r.x || uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) { return 0.0; }
  let at = vec2f(mix(r.x, r.z, uv.x), mix(r.w, r.y, uv.y));
  return textureSampleLevel(_rzEffectText, ${sampler}, at, 0.0).r;
}

fn _rzTextAspect(r: vec4f) -> f32 {
  let h = r.w - r.y;
  if (h <= 0.0) { return 1.0; }
  let dim = vec2f(textureDimensions(_rzEffectText));
  return ((r.z - r.x) * dim.x) / (h * dim.y);
}

// With "#font ... cells": how many squares the row holds, each ${px} texels
// wide inside a ${PAD}-texel margin.
fn _rzTextCount(r: vec4f) -> f32 {
  let w = (r.z - r.x) * f32(textureDimensions(_rzEffectText).x);
  return max(round((w - ${PAD * 2}.0) / ${px}.0), 0.0);
}
` +
    names
      .map((n) =>
        fitted.includes(n)
          ? // "#font ... cells NAME": the row is fitted cells edge to edge. One
            // cell over its own box, the cell's width over its height, and the
            // count the engine wrote beside the rect.
            `fn rzText_${n}(uv: vec2f) -> f32 { return _rzTextAt(params.${n}, uv); }\nfn rzTextAspect_${n}() -> f32 { return _rzTextAspect(params.${n}); }\nfn rzTextCount_${n}() -> f32 { return params.${n}__n; }\n` +
            `fn rzTextCell_${n}(i: i32, uv: vec2f) -> f32 {\n  let n = params.${n}__n;\n  if (i < 0 || f32(i) >= n || uv.x < 0.0 || uv.x > 1.0) { return 0.0; }\n  return _rzTextAt(params.${n}, vec2f((f32(i) + uv.x) / n, uv.y));\n}\n` +
            `fn rzTextCellAspect_${n}() -> f32 { return _rzTextAspect(params.${n}) / max(params.${n}__n, 1.0); }\n`
          : `fn rzText_${n}(uv: vec2f) -> f32 { return _rzTextAt(params.${n}, uv); }\nfn rzTextAspect_${n}() -> f32 { return _rzTextAspect(params.${n}); }\nfn rzTextCount_${n}() -> f32 { return _rzTextCount(params.${n}); }\n`,
      )
      .join("")
  )
}
