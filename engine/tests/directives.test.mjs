// One parser for everything an effect declares. Run: npm test.
//
// The old spelling put these in comments and anchored every parser to
// end-of-line, so a note on the same line silently unmade the directive: three
// shipped effects ran at half resolution and a fourth stopped being additive,
// with nothing failing and nothing reported. These tests pin the two properties
// that make that impossible now — a trailing note is ACCEPTED, and anything
// unrecognised is an ERROR rather than a shrug.

import { test } from "node:test"
import assert from "node:assert/strict"
import { readFileSync, readdirSync } from "node:fs"
import { dirname, join } from "node:path"
import { fileURLToPath } from "node:url"
import { parseDirectives, stripDirectives } from "../dist/shaders/directives.js"

const ok = (src) => {
  const r = parseDirectives(src)
  assert.deepEqual(r.errors, [], "expected no errors")
  return r.directives
}

test("a trailing note does not unmake the directive", () => {
  // The exact line that cost the Lyrics effect its resolution.
  const d = ok("#halfres — glyph edges are sub-pixel detail\n")
  assert.equal(d.fieldLayer, 1)
  assert.equal(ok("#anchor 左手首 trail — her sword hand\n").anchors[0].bone, "左手首")
  assert.equal(ok("#anchor 左手首 trail // the one that swings\n").anchors[0].trail, true)
})

test("full resolution is what an author gets for saying nothing", () => {
  // The default has to be the answer that cannot silently ruin an effect;
  // claiming to be cheap is a claim only the author can make.
  assert.equal(ok("fn background() {}\n").fieldLayer, 0)
  assert.equal(ok("#halfres\n").fieldLayer, 1)
})

test("an unknown directive is an error, not a shrug", () => {
  // The property `// @` could never have: a comment starting with @ is a
  // legitimate thing to write, so it could only ever be warned about.
  const r = parseDirectives("#fulres\n")
  assert.equal(r.errors.length, 1)
  assert.match(r.errors[0], /line 1/)
  assert.match(r.errors[0], /#fulres is not a directive/)
})

test("wrong arity is named, with its line", () => {
  for (const [src, re] of [
    ["\n\n#lights\n", /line 3.*takes 1 argument/],
    ["#layer over\n", /#layer takes "additive"/],
    ["#anchor\n", /a bone name/],
    ["#param float\n", /WGSL identifier/],
    ["#param float D\n", /needs a default/],
    ["#param float D 1 0\n", /both a min and a max/],
    ["#param color C red\n", /like #3b82f6/],
    ["#param vec3 W 0 1\n", /three numbers/],
    ["#param list B 1\n", /float, int, color, vec3, point, bone, bool, enum, text or lag/],
  ]) {
    const r = parseDirectives(src)
    assert.equal(r.errors.length, 1, `expected one error for ${JSON.stringify(src)}`)
    assert.match(r.errors[0], re)
  }
})

test("params parse with and without a range", () => {
  const d = ok("#param float DENSITY 1.15 0 4\n#param color TINT #3b82f6\n#param vec3 WIND 0 1 0\n")
  assert.deepEqual(d.params, [
    { name: "DENSITY", kind: "float", value: 1.15, min: 0, max: 4 },
    { name: "TINT", kind: "color", value: "#3b82f6" },
    { name: "WIND", kind: "vec3", value: [0, 1, 0] },
  ])
  assert.deepEqual(ok("#param float G 2\n").params[0], { name: "G", kind: "float", value: 2 })
})

test("a name declared twice is caught", () => {
  // An author editing one line and forgetting the other; last-wins is a coin
  // toss they never see resolved.
  const r = parseDirectives("#param float D 1\n#param float D 2\n")
  assert.match(r.errors[0], /declared twice/)
})

test("stripping preserves line numbers", () => {
  // Diagnostics are rebased to the author's source, so a directive must leave
  // an empty line rather than closing the gap.
  const src = "#halfres\nfn a() {}\n#bloom\nfn b() {}\n"
  const out = stripDirectives(src)
  assert.equal(out.split("\n").length, src.split("\n").length)
  assert.equal(out.split("\n")[1], "fn a() {}")
  assert.equal(out.split("\n")[3], "fn b() {}")
  assert.doesNotMatch(out, /#/)
})

test("every directive the engine knows round-trips", () => {
  const d = ok(
    [
      "#halfres",
      "#layer additive",
      "#blend additive",
      "#particles 7000",
      "#lights 3",
      "#grid 256",
      "#bloom",
      "#dissolve",
      "#mirror",
      "#anchor 頭",
      "#anchor 左手首 trail",
    ].join("\n"),
  )
  assert.equal(d.fieldLayer, 1)
  assert.equal(d.additiveLayer, true)
  assert.equal(d.particleBlend, "additive")
  assert.equal(d.particles, 7000)
  assert.equal(d.lights, 3)
  assert.equal(d.grid, 256)
  assert.equal(d.bloom, true)
  assert.equal(d.dissolve, true)
  assert.equal(d.mirror, true)
  assert.deepEqual(d.anchors, [
    { bone: "頭", trail: false },
    { bone: "左手首", trail: true },
  ])
})

test("#reflection names the dial that is the plane's height, or nothing for the floor", () => {
  assert.equal(ok("#particles 10").reflection, null)
  assert.deepEqual(ok("#reflection").reflection, { height: null })
  assert.deepEqual(ok("#param float HEIGHT 0 0 20\n#reflection HEIGHT").reflection, { height: "HEIGHT" })
  assert.match(parseDirectives("#reflection 4").errors[0], /#reflection takes/)
  assert.equal(parseDirectives("#reflection A B").errors.length, 1)
})

test("saying nothing is not a mirror", () => {
  // The flag directives all default false, and this is the one whose default
  // costs a whole extra render of the scene if it ever slipped to true.
  assert.equal(ok("#particles 10").mirror, false)
})

test("every directive the shipped effects use is one the parser knows", () => {
  // The vocabulary and the library have to agree, and an unknown directive is
  // now an ERROR — so a fixture using one the parser dropped is a scene that
  // refuses to install, not a property quietly missing.
  const dir = join(dirname(fileURLToPath(import.meta.url)), "fixtures")
  for (const f of readdirSync(dir).filter((n) => n.endsWith(".wgsl"))) {
    const r = parseDirectives(readFileSync(join(dir, f), "utf8"))
    assert.deepEqual(r.errors, [], `${f} declares something the parser rejects`)
  }
})

test("an effect can declare how long ONE firing lasts", () => {
  // A hit has an arc and its length is a fact about it, the way a video clip's
  // length is a fact about the file. Declaring it is what lets a host PLACE the
  // effect rather than make someone construct it.
  assert.equal(parseDirectives("#duration 3.5").directives.duration, 3.5)
  // Undeclared means ambient — stars, fog, rain. Not a length of zero: a
  // condition the scene is in, which a host spans across the whole scene.
  assert.equal(parseDirectives("// nothing").directives.duration, 0)
  // Prose mentioning one must not declare anything, the #anchor rule.
  assert.equal(parseDirectives("// runs #duration 4 or so").directives.duration, 0)
  // Zero and negative are rejected rather than silently taken: a strip of no
  // length plays nothing, and an author who typed it meant something else.
  assert.equal(parseDirectives("#duration 0").errors.length, 1)
  assert.equal(parseDirectives("#duration -2").errors.length, 1)
  assert.equal(parseDirectives("#duration").errors.length, 1)
  // A trailing note, the rule every directive follows.
  assert.equal(parseDirectives("#duration 2.5 — the whole flare").directives.duration, 2.5)
})

test("an install reports the effect's own declarations back", () => {
  // The host builds its controls and places its strip from what the INSTALL
  // returned, not from its own second parse of the same source — two readers of
  // one declaration is how they come to disagree, which is the trap the `// @`
  // era cost this project once already. So `params` and `duration` are siblings
  // on EffectResult, and neither may be the one you have to go and re-derive.
  const src = readFileSync(new URL("../src/engine.ts", import.meta.url), "utf8")
  const at = src.indexOf("export type EffectResult")
  const type = src.slice(at, src.indexOf("\n}", at))
  assert.match(type, /params: EffectParamDecl\[\]/)
  assert.match(type, /duration: number/)
  // Every early return has to carry them too, or a failed install is a
  // different shape from a successful one and a caller has to test for it.
  assert.doesNotMatch(src, /mounts: noMounts, params: \[\] \}/)
})

test("#anchor takes a point along the bone, after the trail word", () => {
  // Threads that leave the knuckles, not the wrist: model units down the
  // bone's own axis. Absent means the joint, and the field is left off.
  assert.deepEqual(ok("#anchor 右手首 trail along 0.909 — the knuckle line\n").anchors, [
    { bone: "右手首", trail: true, along: 0.909 },
  ])
  assert.deepEqual(ok("#anchor 頭 along 1.5\n").anchors, [{ bone: "頭", trail: false, along: 1.5 }])
  assert.deepEqual(ok("#anchor 左手首 trail\n").anchors, [{ bone: "左手首", trail: true }])
  for (const src of ["#anchor 右手首 along\n", "#anchor 右手首 along far\n", "#anchor 右手首 along 1 trail\n", "#anchor 右手首 trial\n"]) {
    assert.equal(parseDirectives(src).errors.length, 1, `expected one error for ${JSON.stringify(src)}`)
  }
})

test("ribbons stay additive unless the file says #blend over", () => {
  // Every shipped ribbon was tuned additive while #blend did not reach them,
  // so the default cannot move; `over` is the opt-in, and for the particles in
  // the same file it is the alpha they already had.
  assert.equal(ok("fn trailWidth() {}\n").trailBlend, "additive")
  assert.equal(ok("#blend additive\n").trailBlend, "additive")
  const d = ok("#blend over\n")
  assert.equal(d.trailBlend, "over")
  assert.equal(d.particleBlend, "alpha")
})

test("a switch and a list are dials too, one f32 each", () => {
  // A switch reads 0 or 1; a list reads its choice's index, the starred one
  // first, else the first. Both stay plain numbers in the shader.
  const d = ok("#param bool RING true — angel ring | 天使环\n#param enum PATTERN rain|数字雨 *dots|点阵 grid\n")
  assert.deepEqual(d.params[0], { name: "RING", kind: "bool", value: 1, label: "angel ring", labelZh: "天使环" })
  assert.equal(d.params[1].kind, "enum")
  assert.equal(d.params[1].value, 1)
  assert.deepEqual(d.params[1].options, [{ id: "rain", labelZh: "数字雨" }, { id: "dots", labelZh: "点阵" }, { id: "grid" }])
  assert.equal(ok("#param bool OFF false\n").params[0].value, 0)
  for (const src of ["#param bool A\n", "#param bool A maybe\n", "#param enum B only\n"]) {
    assert.equal(parseDirectives(src).errors.length, 1, `expected one error for ${JSON.stringify(src)}`)
  }
})

test("a note is a label only when it is written English | 中文", () => {
  // Shipped effects carry long notes on their dials; those stay notes.
  const plain = ok("#param float WIDTH 3 1 30 — line thickness, pixels of a 1440-line frame\n").params[0]
  assert.equal(plain.label, undefined)
  const both = ok("#param float SPEED 1 0 4 — speed | 速度\n").params[0]
  assert.equal(both.label, "speed")
  assert.equal(both.labelZh, "速度")
})

test("a whole number, a place and a bone are dials too", () => {
  const d = ok("#param int COUNT 6 1 12 — chains | 链条数\n#param point AT 0 10 -2\n#param bone FROM 右手首\n").params
  assert.deepEqual(d[0], { name: "COUNT", kind: "int", value: 6, min: 1, max: 12, label: "chains", labelZh: "链条数" })
  assert.deepEqual(d[1], { name: "AT", kind: "point", value: [0, 10, -2] })
  assert.deepEqual(d[2], { name: "FROM", kind: "bone", value: "右手首" })
  for (const src of ["#param int N 1.5\n", "#param int N 2 1\n", "#param point P 0 1\n", "#param bone B\n", "#param bone B 左 右\n"]) {
    assert.equal(parseDirectives(src).errors.length, 1, `expected one error for ${JSON.stringify(src)}`)
  }
})

test("a text dial takes the rest of its line as words, its note apart", () => {
  const d = ok("#param text NAME Malenia, Blade of Miquella — Name | 名字\n")
  assert.deepEqual(d.params[0], { name: "NAME", kind: "text", value: "Malenia, Blade of Miquella", label: "Name", labelZh: "名字" })
  assert.equal(ok("#param text EMPTY\n").params[0].value, "")
})

test("a lag names the float it trails, a hold and a drain", () => {
  const d = ok("#param float HEALTH 1 0 1\n#param lag CHUNK HEALTH 0.8 0.6\n")
  assert.deepEqual(d.params[1], { name: "CHUNK", kind: "lag", value: 0, source: "HEALTH", hold: 0.8, rate: 0.6 })
  assert.match(parseDirectives("#param lag CHUNK NOPE 0.8 0.6\n").errors[0], /NOPE has to be a #param float/)
  assert.equal(parseDirectives("#param float H 1\n#param lag C H 0.8\n").errors.length, 1)
  assert.equal(parseDirectives("#param float H 1\n#param lag C H 0.8 0\n").errors.length, 1)
})

test("#font is a CSS font without its size, with an optional tracking", () => {
  assert.deepEqual(ok('#font 500 "Times New Roman", serif tracking 0.12\n').font, { css: '500 "Times New Roman", serif', tracking: 0.12 })
  assert.deepEqual(ok("#font serif — the face\n").font, { css: "serif", tracking: 0 })
  assert.equal(ok("").font, null)
})

test("#font size sets the rows' height, after tracking and before cells", () => {
  assert.deepEqual(ok("#font bold Arial, sans-serif size 320\n").font, { css: "bold Arial, sans-serif", tracking: 0, size: 320 })
  assert.deepEqual(ok("#font serif tracking -0.02 size 256 cells\n").font, { css: "serif", tracking: -0.02, cells: true, size: 256 })
  assert.match(parseDirectives("#font serif size 9000\n").errors[0], /size 256/)
  assert.match(parseDirectives("#font serif size 100.5\n").errors[0], /size 256/)
})

test("#font cells NAME keeps the cells to the named dials", () => {
  assert.deepEqual(ok("#font 600 Arial, sans-serif size 128 cells DIGITS\n").font, { css: "600 Arial, sans-serif", tracking: 0, cellsOf: ["DIGITS"], size: 128 })
  assert.deepEqual(ok("#font serif tracking 0.1 cells _A _B\n").font, { css: "serif", tracking: 0.1, cellsOf: ["_A", "_B"] })
  assert.deepEqual(ok("#font serif cells\n").font, { css: "serif", tracking: 0, cells: true })
})
