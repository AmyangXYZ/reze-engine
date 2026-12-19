// Taking the cast apart: the cycle an effect declares, and when it runs. Run: npm test.
//
// The body's dissolve is not drawn by the effect — the material shell throws the
// model away — so the effect declares the timing and the engine performs it. What
// this pins is WHEN: an effect with clips vanishes on each clip and stands whole
// between them, and one without keeps the repeating cycle it always had.

import { test } from "node:test"
import assert from "node:assert/strict"
import { readFileSync } from "node:fs"
import {
  DISSOLVE_PARAMS,
  dissolveConstants,
  dissolveCycleOf,
  sampleDissolveCycle,
  scheduledDissolve,
} from "../dist/effect-schedule.js"

const near = (got, want, what) => assert.ok(Math.abs(got - want) < 1e-9, `${what}: ${got} != ${want}`)
// Teleportation's own numbers.
const TIMINGS = { apart: 0.5, gone: 0.65, back: 0.35, whole: 3 }
const CYCLE = dissolveCycleOf(TIMINGS)

test("the four durations become four moments, and the cycle starts whole", () => {
  assert.deepEqual(CYCLE, { period: 4.5, breakAt: 3, hiddenAt: 3.5, backAt: 4.15, doneAt: 4.5 })
  assert.equal(dissolveCycleOf({ apart: 0, gone: 0, back: 0, whole: 0 }), null, "nothing is not a cycle")
})

test("a source's constants are read, and a dial of the same name replaces them", () => {
  const wgsl = [
    "const DISSOLVE_APART = 0.50;   // she comes apart",
    "const DISSOLVE_GONE = 0.65;",
    "const DISSOLVE_BACK = 0.35;",
    "const DISSOLVE_WHOLE = 3.00;",
  ].join("\n")
  assert.deepEqual(dissolveConstants(wgsl), TIMINGS)
  // An effect that declares them as dials writes no constants at all.
  assert.deepEqual(dissolveConstants("#param float DISSOLVE_APART 0.5 0.05 3"), { apart: 0, gone: 0, back: 0, whole: 0 })
  assert.deepEqual(
    DISSOLVE_PARAMS.map(([k, name]) => [k, name]),
    [
      ["apart", "DISSOLVE_APART"],
      ["gone", "DISSOLVE_GONE"],
      ["back", "DISSOLVE_BACK"],
      ["whole", "DISSOLVE_WHOLE"],
    ],
  )
})

test("the cycle is whole, then goes, then comes back", () => {
  near(sampleDissolveCycle(CYCLE, 0), 1, "standing there")
  near(sampleDissolveCycle(CYCLE, 3), 1, "the departure begins whole")
  near(sampleDissolveCycle(CYCLE, 3.25), 0.5, "halfway apart")
  near(sampleDissolveCycle(CYCLE, 3.6), 0, "gone")
  near(sampleDissolveCycle(CYCLE, 4.325), 0.5, "halfway back")
  near(sampleDissolveCycle(CYCLE, 4.5), 1, "whole again, and the next turn begins")
  near(sampleDissolveCycle(CYCLE, 7.5), 1, "one period on, the same place")
  near(sampleDissolveCycle(CYCLE, 7.75), 0.5, "and the same departure")
})

test("outside every clip she is whole", () => {
  const lane = [{ start: 10, end: 14.5 }]
  near(scheduledDissolve(lane, CYCLE, 0), 1, "before")
  near(scheduledDissolve(lane, CYCLE, 9.99), 1, "just before")
  near(scheduledDissolve(lane, CYCLE, 20), 1, "after")
  near(scheduledDissolve([], CYCLE, 12), 1, "no lane at all")
})

test("a clip opens on the departure, so the motes fall inside it", () => {
  const lane = [{ start: 10, end: 14.5 }]
  near(scheduledDissolve(lane, CYCLE, 10), 1, "whole at the clip's first frame")
  near(scheduledDissolve(lane, CYCLE, 10.25), 0.5, "coming apart a quarter second in")
  near(scheduledDissolve(lane, CYCLE, 10.6), 0, "gone")
  near(scheduledDissolve(lane, CYCLE, 11.325), 0.5, "coming back")
  near(scheduledDissolve(lane, CYCLE, 11.5), 1, "whole again, well inside the clip")
})

test("a second clip is a second teleport, and a long one repeats", () => {
  const two = [
    { start: 10, end: 14.5 },
    { start: 30, end: 34.5 },
  ]
  near(scheduledDissolve(two, CYCLE, 30.25), 0.5, "the second clip departs at its own start")
  near(scheduledDissolve(two, CYCLE, 25), 1, "and she is whole in between")
  // An open clip runs on: the cycle repeats every period from its start.
  const open = [{ start: 10 }]
  near(scheduledDissolve(open, CYCLE, 10.25), 0.5, "first turn")
  near(scheduledDissolve(open, CYCLE, 14.75), 0.5, "one period later")
})

test("the engine evaluates dissolves before the cast is written", () => {
  const src = readFileSync(new URL("../src/engine.ts", import.meta.url), "utf8")
  const body = src.replace(/\/\/[^\n]*/g, "")
  const at = body.indexOf("this.evaluateDissolves()")
  assert.ok(at > 0, "the frame must evaluate dissolves")
  assert.ok(body.indexOf("this.updateCameraUniforms()", at) > at, "and do it before the cast is written")
  // The effect's own cycle: its dials where it declares them, its clips when it has them.
  const fn = src.slice(src.indexOf("private evaluateDissolves"), src.indexOf("\n  }", src.indexOf("private evaluateDissolves")))
  assert.match(fn, /scheduledDissolve\(fx\.window, cycle, transport\)/)
  assert.match(fn, /sampleDissolveCycle\(cycle, cycle\.once \? this\.sceneClock - fx\.epochScene : this\.sceneClock\)/)
  assert.match(src, /const slot = fx\.paramLayout\.get\(name\)\n\s*if \(slot\) t\[key\] = Math\.max\(0, fx\.paramsData\[slot\.offset\]\)/)
  assert.match(src, /dissolve: d\.dissolve \? dissolveConstants\(authored\) : null/)
})

test("a one-shot dissolve goes once and stays gone", () => {
  // `const DISSOLVE_ONCE = 1`: she is whole for the wait, comes apart, and is
  // not brought back, however long the clock runs on.
  assert.equal(dissolveConstants("const DISSOLVE_APART = 0.5;\nconst DISSOLVE_ONCE = 1;").once, true)
  assert.equal(dissolveConstants("const DISSOLVE_APART = 0.5;").once, undefined)
  const once = dissolveCycleOf({ ...TIMINGS, once: true })
  near(sampleDissolveCycle(once, 0), 1, "standing there")
  near(sampleDissolveCycle(once, 3.25), 0.5, "halfway apart")
  near(sampleDissolveCycle(once, 3.6), 0, "gone")
  near(sampleDissolveCycle(once, 4.4), 0, "not coming back")
  near(sampleDissolveCycle(once, 400), 0, "nor on any later turn")
  // On a clip she goes at its start, stays gone to its end, and is whole outside it.
  const windows = [{ start: 10, end: 30 }]
  near(scheduledDissolve(windows, once, 10.25), 0.5, "the clip opens on the departure")
  near(scheduledDissolve(windows, once, 29), 0, "gone for the rest of the clip")
  near(scheduledDissolve(windows, once, 31), 1, "whole once the clip is over")
})

test("an effect can ask to come apart in patches", () => {
  // `const DISSOLVE_PATCHES = 1` picks the patch pattern for its subjects; the
  // materials carry it as 2 added to what is left, read back by every pass.
  assert.equal(dissolveConstants("const DISSOLVE_APART = 0.5;\nconst DISSOLVE_PATCHES = 1;").patches, true)
  assert.equal(dissolveConstants("const DISSOLVE_APART = 0.5;").patches, undefined)
  const engine = readFileSync(new URL("../src/engine.ts", import.meta.url), "utf8")
  assert.match(engine, /this\.setModelDissolve\(name, v, inPatches\.has\(name\), sweeps\.get\(name\) \?\? 0\)/)
  assert.match(engine, /return left \+ \(inst\.dissolvePatches \? 2 : 0\)/)
  const common = readFileSync(new URL("../src/shaders/materials/common.ts", import.meta.url), "utf8")
  assert.match(common, /if \(d >= 1\.5\) \{ return rz_dissolve_patches\(restPos\) - \(d - 2\.0\); \}/)
})

test("an effect can ask for a sweep: a front that crosses her from one side", () => {
  // `const DISSOLVE_SWEEP = 1..6` (or a dial of that name, an enum in the same
  // order): top, bottom, her left, her right, front, back go first. The
  // material float then carries where the front stands along that axis.
  assert.equal(dissolveConstants("const DISSOLVE_APART = 2;\nconst DISSOLVE_SWEEP = 2;").sweep, 2)
  assert.equal(dissolveConstants("const DISSOLVE_APART = 2;").sweep, undefined)
  const engine = readFileSync(new URL("../src/engine.ts", import.meta.url), "utf8")
  assert.match(engine, /return 1000 \* k \+ 500 \+ Math\.max\(-400, Math\.min\(400, front\)\)/)
  assert.match(engine, /if \(left >= 0\.9995\) return 1\n/, "whole is plain 1 whichever way she goes")
  const common = readFileSync(new URL("../src/shaders/materials/common.ts", import.meta.url), "utf8")
  assert.match(common, /return \(rz_dissolve_sweep\(restPos, i32\(k\)\) - \(d - 1000\.0 \* k - 500\.0\)\) \/ select\(8\.0, 2\.5, k > 6\.5\);/)
  // The axis table is written twice, in the shader and where the front is placed.
  assert.match(common, /if \(k == 2\) \{ return vec3f\(0\.0, -1\.0, 0\.0\); \}/)
  assert.match(engine, /const sign = side === 1 \|\| side === 3 \|\| side === 6 \? 1 : -1/)
})

test("an effect can take only her parts: #dissolve parts, by a torn edge, in its own colour", async () => {
  const { parseDirectives } = await import("../dist/shaders/directives.js")
  assert.equal(parseDirectives("#dissolve\n").directives.dissolveParts, false)
  const d = parseDirectives("#dissolve parts\n")
  assert.equal(d.directives.dissolve, true)
  assert.equal(d.directives.dissolveParts, true)
  assert.ok(parseDirectives("#dissolve clothes\n").errors.length > 0)
  assert.equal(dissolveConstants("const DISSOLVE_APART = 2;\nconst DISSOLVE_EDGE = 1;").edge, true)
  assert.equal(dissolveConstants("const DISSOLVE_APART = 2;").edge, undefined)
  const engine = readFileSync(new URL("../src/engine.ts", import.meta.url), "utf8")
  // The parts' float wins only where it is the further gone, in the buffers and
  // in a morphing material's base copy alike.
  assert.match(engine, /if \(inst\.partsDissolve < own && inst\.effectParts\.has\(name\)\) return this\.encodeDissolve\(inst, inst\.partsDissolve, true\)/)
  assert.match(engine, /t\.base\[15\] = this\.materialDissolveValue\(inst, t\.materialName\)/)
  // The burn colour rides the xray block's spare row, which the window's own
  // write must put back.
  assert.match(engine, /inst\.objectLight\.set\(burn, 104\)/)
  const common = readFileSync(new URL("../src/shaders/materials/common.ts", import.meta.url), "utf8")
  assert.match(common, /fn rz_dissolve_edge\(d: f32\) -> bool \{\s*return d >= 6950\.0;/)
  const slots = readFileSync(new URL("../src/graph/slots.ts", import.meta.url), "utf8")
  assert.match(slots, /select\(RZ_BURN_COLOR, objectLight\.xray\[1\]\.rgb, objectLight\.xray\[1\]\.w > 0\.5\)/)
})
