// Material parameters over time. Run: npm test.
//
// The sampler is pure and lives alone precisely so it can be tested here:
// everything else in the feature needs a GPU. What is checked is the part with
// edge cases — the ends, one key, keys at the same instant, mixed types — and
// the property the whole design rests on, that the value is a function of the
// scene clock and nothing else.

import { test } from "node:test"
import assert from "node:assert/strict"
import { paramChanged, sampleParamTrack } from "../dist/param-track.js"

const K = (t, v) => ({ t, v })

test("between keys it interpolates linearly", () => {
  const keys = [K(0, 0), K(2, 10)]
  assert.equal(sampleParamTrack(keys, 0), 0)
  assert.equal(sampleParamTrack(keys, 1), 5)
  assert.equal(sampleParamTrack(keys, 1.5), 7.5)
  assert.equal(sampleParamTrack(keys, 2), 10)
})

test("outside the track it HOLDS, never extrapolates", () => {
  // A parameter that ran off its keys and kept going would leave the scene
  // somewhere its author never described. The last key is the last thing said.
  const keys = [K(1, 4), K(3, 8)]
  assert.equal(sampleParamTrack(keys, -100), 4)
  assert.equal(sampleParamTrack(keys, 0.99), 4)
  assert.equal(sampleParamTrack(keys, 3.01), 8)
  assert.equal(sampleParamTrack(keys, 1e6), 8)
})

test("one key is a constant, and no keys is nothing at all", () => {
  assert.equal(sampleParamTrack([K(5, 3)], 0), 3)
  assert.equal(sampleParamTrack([K(5, 3)], 1e6), 3)
  // null, not 0: "this track says nothing" and "this track says zero" are
  // different, and the caller writes a uniform on one and not the other.
  assert.equal(sampleParamTrack([], 0), null)
})

test("two keys at the same instant are a STEP, later wins", () => {
  // The span is zero there. Dividing by it would put a NaN in a uniform every
  // frame, which is the kind of thing that shows up as one wrong material.
  const keys = [K(0, 0), K(1, 1), K(1, 9), K(2, 10)]
  assert.equal(sampleParamTrack(keys, 0.5), 0.5)
  assert.equal(sampleParamTrack(keys, 1), 9, "at the instant itself, the later key")
  assert.equal(sampleParamTrack(keys, 1.5), 9.5, "and the next segment starts from it")
  for (const t of [0, 0.5, 1, 1.5, 2]) assert.ok(Number.isFinite(sampleParamTrack(keys, t)))
})

test("vectors interpolate componentwise", () => {
  const keys = [K(0, [0, 10, 100]), K(1, [1, 20, 300])]
  assert.deepEqual(sampleParamTrack(keys, 0.5), [0.5, 15, 200])
  assert.deepEqual(sampleParamTrack(keys, 0), [0, 10, 100])
  assert.deepEqual(sampleParamTrack(keys, 1), [1, 20, 300])
})

test("a scalar and a vector in one track holds rather than guessing", () => {
  // An authoring mistake. Inventing a conversion would produce a plausible
  // wrong value; holding the segment's start produces an obvious one.
  const keys = [K(0, 1), K(1, [5, 5, 5])]
  assert.equal(sampleParamTrack(keys, 0.5), 1)
})

test("the value depends on the clock and nothing else", () => {
  // The property an offline export rests on: stepped at any rate, in any order,
  // the same time gives the same value. Anything reading wall time or holding
  // state between calls would fail this.
  const keys = [K(0, 0), K(1, 3), K(2.5, -2), K(4, 8)]
  const forward = []
  for (let t = 0; t <= 4.0001; t += 0.25) forward.push(sampleParamTrack(keys, t))
  const shuffled = [3.25, 0.5, 4, 1.75, 0].map((t) => sampleParamTrack(keys, t))
  const again = []
  for (let t = 0; t <= 4.0001; t += 0.25) again.push(sampleParamTrack(keys, t))
  assert.deepEqual(again, forward, "same clock, same values, on a second pass")
  assert.deepEqual(shuffled, [3.25, 0.5, 4, 1.75, 0].map((t) => sampleParamTrack(keys, t)))
})

test("binary search finds the right segment in a long track", () => {
  // Sorted keys are searched, not scanned, so a thousand-key track costs what a
  // four-key one does. A wrong midpoint shows up as a value from the wrong
  // segment, which is what this catches.
  const keys = Array.from({ length: 1000 }, (_, i) => K(i, i))
  for (const t of [0, 1, 499.5, 500, 998.25, 999]) {
    assert.equal(sampleParamTrack(keys, t), t, `at t=${t}`)
  }
})

test("paramChanged is what stops a still scene writing every frame", () => {
  assert.equal(paramChanged(1, 1), false)
  assert.equal(paramChanged(1, 1.0000001), true)
  assert.equal(paramChanged([1, 2, 3], [1, 2, 3]), false)
  assert.equal(paramChanged([1, 2, 3], [1, 2, 4]), true)
  // A first sample always writes: there is nothing on the GPU to compare to.
  assert.equal(paramChanged(0, null), true)
  assert.equal(paramChanged(null, null), false)
})

// ── The lifecycle half, checked against the SOURCE ──
//
// These two are interactions with the style-group install path, not properties
// of the sampler, and both are invisible to the pure tests above. Neither can
// run headlessly — writing a uniform needs a device — so what is pinned is that
// the engine still does the two things that make a track survive an edit.

import { readFileSync } from "node:fs"
import { fileURLToPath } from "node:url"
import { dirname, join } from "node:path"

const engine = readFileSync(join(dirname(fileURLToPath(import.meta.url)), "../src/engine.ts"), "utf8")

test("a group recompile makes its tracks restate themselves", () => {
  // writeGroupDefaults runs on EVERY install, reused buffer or not, so a graph
  // edit overwrites whatever a track had driven in. A track only writes when
  // its value changes, so without this a flat track never writes again and the
  // parameter sits at its default — silently, and only after an unrelated edit.
  const at = engine.indexOf("this.writeGroupDefaults(uniformBuffer, group, result.slotMap)")
  assert.ok(at > 0, "writeGroupDefaults call not found — this test went blind")
  const after = engine.slice(at, at + 600)
  assert.match(after, /this\.invalidateParamTracks\(inst\.name, group\.id\)/, "defaults must invalidate the tracks that drive this group")
})

test("a track that failed to write tries again", () => {
  // writeStyleParam refuses when the group is gone or mid-recompile. Recording
  // that value as written would retire the track permanently instead of letting
  // it resume when the group comes back. (Not setStyleParam: that refuses any
  // param a track owns, so a track writing through it would never land.)
  const at = engine.indexOf("private evaluateParamTracks()")
  const body = engine.slice(at, engine.indexOf("\n  }", at))
  assert.match(body, /if \(this\.writeStyleParam\([^)]*\)\) track\.last = v/, "last must be recorded only on a successful write")
  assert.doesNotMatch(body, /this\.setStyleParam\(/, "a track must not write through the public dial, which refuses tracked params")
})

test("a key's ease shapes the way into it; hold steps", () => {
  // Hold: the previous value until this key, then this one.
  const held = [{ t: 0, v: 0 }, { t: 2, v: 10, e: "hold" }]
  assert.equal(sampleParamTrack(held, 1.99), 0)
  assert.equal(sampleParamTrack(held, 2), 10)
  // Ease: smoothstep — the middle is still the middle, the ends move slower.
  const eased = [{ t: 0, v: 0 }, { t: 2, v: 10, e: "ease" }]
  assert.equal(sampleParamTrack(eased, 1), 5)
  assert.ok(sampleParamTrack(eased, 0.5) < 2.5, "slower than linear leaving the first key")
  // Absent is linear, as every material track was written.
  assert.equal(sampleParamTrack([K(0, 0), K(2, 10)], 0.5), 2.5)
})

test("a key's bezier shapes the way into it, as a VMD curve does", () => {
  // A straight bezier is linear; an ease-in holds back early.
  const straight = [{ t: 0, v: 0 }, { t: 1, v: 10, b: [0.25, 0.25, 0.75, 0.75] }]
  assert.ok(Math.abs(sampleParamTrack(straight, 0.5) - 5) < 0.05)
  const easeIn = [{ t: 0, v: 0 }, { t: 1, v: 10, b: [0.5, 0, 1, 1] }]
  assert.ok(sampleParamTrack(easeIn, 0.25) < 2.5)
  // A hold wins over a curve on the same key.
  assert.equal(sampleParamTrack([{ t: 0, v: 0 }, { t: 1, v: 10, e: "hold", b: [0.5, 0, 1, 1] }], 0.9), 0)
})

test("an effect's keyed influence is the level its strips ramp toward", () => {
  // A fade is keys on the influence, sampled on the transport: the schedule
  // must read the track's level, with and without strips, never the plain one.
  const at = engine.indexOf("private evaluateEffectSchedules()")
  const body = engine.slice(at, engine.indexOf("\n  }\n", at))
  assert.match(body, /sampleParamTrack\(fx\.influenceTrack, transport\)/)
  assert.match(body, /fx\.weight = level/)
  assert.match(body, /effectState\(fx\.window, level, transport\)/)
})

// ── A group's own dial values (StyleGroup.params) ──
//
// The style twin of an effect's params: two groups on one published graph,
// each turned its own way. The record check is pure; the install half is
// pinned against the source, as above.

import { isStyleColor, sameStyleParams } from "../dist/graph/style-group.js"

const method = (sig) => {
  const at = engine.indexOf(sig)
  assert.ok(at > 0, `${sig} not found — this test went blind`)
  return engine.slice(at, engine.indexOf("\n  }\n", at))
}

test("a colour dial is three finite numbers", () => {
  assert.ok(isStyleColor([1, 0.5, 0]))
  assert.ok(isStyleColor([1, 0.5, 0, 1]), "a fourth is ignored, not refused")
  assert.ok(!isStyleColor(0.5))
  assert.ok(!isStyleColor([1, 2]))
  assert.ok(!isStyleColor([1, NaN, 0]))
  assert.ok(!isStyleColor([1, "0", 0]))
  assert.ok(!isStyleColor(undefined))
})

test("the same dials in another key order are not a change", () => {
  // A host's record may come back from jsonb with its keys reordered.
  assert.ok(sameStyleParams({ a: 1, b: [1, 2, 3] }, { b: [1, 2, 3], a: 1 }))
  assert.ok(sameStyleParams(undefined, {}))
  assert.ok(!sameStyleParams({ a: 1 }, { a: 2 }))
  assert.ok(!sameStyleParams({ a: [1, 2, 3] }, { a: [1, 2, 4] }))
  assert.ok(!sameStyleParams({ a: 1 }, { a: [1, 1, 1] }))
  assert.ok(!sameStyleParams({ a: 1 }, { a: 1, b: 2 }))
  assert.ok(!sameStyleParams({ a: 1 }, undefined))
})

test("a group's own value wins over the graph's start, when it is of the param's kind", () => {
  const body = method("private writeGroupDefaults(")
  assert.match(body, /const own = group\.params\?\.\[param\.id\]/)
  // Wrong kind (a number on a colour, an array on a float) or not finite falls
  // back to the graph, never into the uniform.
  assert.match(body, /styleSlot\.kind === "float" \? typeof own === "number" && Number\.isFinite\(own\) : isStyleColor\(own\)/)
  assert.match(body, /const start = fits \? own : paramStart\(group\.graph, param\)/)
})

test("setStyleParam refuses a dial a track owns, and keeps what it writes", () => {
  const body = method("  setStyleParam(modelName: string")
  // The same key setStyleParamTrack stores under.
  assert.match(engine, /setStyleParamTrack\([^)]*\)[^{]*\{\s*const id = `\$\{modelName\}\\u0000\$\{groupId\}\\u0000\$\{paramId\}`/)
  assert.match(body, /if \(this\.paramTracks\.has\(`\$\{modelName\}\\u0000\$\{groupId\}\\u0000\$\{paramId\}`\)\) return false/)
  assert.match(body, /if \(!this\.writeStyleParam\(modelName, groupId, paramId, value\)\) return false/)
  // Kept as a copy on the install's group, so a recompile writes it again and
  // getStyleGroups reports it — never by mutating the host's object.
  assert.match(body, /install\.group = \{ \.\.\.install\.group, params: \{ \.\.\.install\.group\.params, \[paramId\]: kept \} \}/)
  const write = method("private writeStyleParam(")
  assert.match(write, /typeof value !== "number" \|\| !Number\.isFinite\(value\)/)
  assert.match(write, /if \(!isStyleColor\(value\)\) return false/)
})

test("a re-apply with new dials rewrites them without a recompile", () => {
  // The signature leaves params out (a dial is a uniform write), so the reuse
  // path must write them itself, then let tracks restate over them.
  const at = engine.indexOf("if (existing && existing.signature === signature)")
  assert.ok(at > 0, "reuse path not found — this test went blind")
  const body = engine.slice(at, engine.indexOf("return { ok: true", at))
  assert.match(body, /const dialsMoved = !sameStyleParams\(existing\.group\.params, group\.params\)/)
  assert.match(body, /if \(dialsMoved\) \{\s*this\.writeGroupDefaults\(existing\.uniformBuffer, group, existing\.slotMap\)\s*this\.invalidateParamTracks\(inst\.name, group\.id\)/)
})
