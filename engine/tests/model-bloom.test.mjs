// A model left out of the bloom. Run: npm test.
//
// The bloom prefilter multiplies every pixel by the aux mask's .r. A model's
// surfaces and outlines write its ObjectLight's bloom.x there, 1 unless the host
// turned it off, so one character can stop glowing while the scene keeps its
// bloom.

import { test } from "node:test"
import assert from "node:assert/strict"
import { readFileSync } from "node:fs"

const src = (p) => readFileSync(new URL(`../src/${p}`, import.meta.url), "utf8")
const engine = src("engine.ts")

test("every model starts in the bloom", () => {
  // 720: the lights, the jelly eyes and bloom (100), the see-through window (to
  // 180), each material's rendering layers (512), then the eyes (28).
  assert.match(engine, /const objectLight = new Float32Array\(720\)\n\s+objectLight\[96\] = 1\n/)
})

test("setModelBloom writes the slot the shaders read", () => {
  const setter = engine.slice(engine.indexOf("setModelBloom(name: string, on: boolean)"))
  assert.match(setter.slice(0, 400), /inst\.objectLight\[96\] = on \? 1 : 0/)
  assert.match(setter.slice(0, 400), /writeBuffer\(inst\.lightBuffer, 96 \* 4, inst\.objectLight, 96, 1\)/)
  assert.match(
    src("shaders/materials/common.ts"),
    /jelly: array<vec4f, 12>, bloom: f32, hairOverEyes: f32, rim: f32, _pad: f32, xray:/,
    "bloom follows the 48 jelly words, then the hair over the eyes and the rim, in one vec4's room",
  )
})

test("the hair over the eyes is drawn for both buckets, each in its own phase", () => {
  // Hair with soft edges sorts transparent; it skips the eyes all the same, so
  // without its own pass the eyes showed through it clear and the dial did nothing.
  const opaque = engine.slice(engine.indexOf("private renderModelOpaquePhase("))
  assert.match(opaque.slice(0, 3000), /this\.drawHairOverEyes\(pass, inst, view, "opaque"\)/)
  const transparent = engine.slice(engine.indexOf("private renderModelTransparentPhase("))
  assert.match(transparent.slice(0, 2000), /this\.drawHairOverEyes\(pass, inst, view, "transparent"\)/)
  const draw = engine.slice(engine.indexOf("private drawHairOverEyes("))
  assert.match(draw.slice(0, 1000), /if \(draw\.type !== type\) continue/)
})

test("setModelHairOverEyes writes the word after bloom, which the over-eyes pass reads", () => {
  const setter = engine.slice(engine.indexOf("setModelHairOverEyes(modelName: string, opacity: number)"))
  assert.match(setter.slice(0, 500), /inst\.objectLight\[97\] = /)
  assert.match(setter.slice(0, 500), /writeBuffer\(inst\.lightBuffer, 97 \* 4, inst\.objectLight, 97, 1\)/)
  assert.match(engine, /objectLight\[97\] = HAIR_OVER_EYES_DEFAULT/)
  assert.match(src("graph/slots.ts"), /if \(IS_OVER_EYES\) \{ outAlpha = \$\{alphaBase\} \* objectLight\.hairOverEyes; \}/)
})

test("surfaces and outlines write the model's bloom as the mask", () => {
  const slots = src("graph/slots.ts")
  assert.equal(slots.match(/out\.mask = vec4f\(objectLight\.bloom, 1\.0, rz_aux_mark\(\), out\.color\.a\);/g)?.length, 2)
  assert.doesNotMatch(slots, /out\.mask = vec4f\(1\.0,/)
  const outline = src("shaders/passes/outline.ts")
  assert.match(outline, /@group\(1\) @binding\(1\) var<uniform> objectLight: ObjectLight;/)
  assert.match(outline, /out\.mask = vec4f\(objectLight\.bloom, 1\.0, 0\.0, out\.color\.a\);/)
})

test("one ObjectLight declaration for every pass", () => {
  for (const p of ["shaders/materials/common.ts", "shaders/passes/shadow.ts", "shaders/passes/outline.ts"]) {
    assert.doesNotMatch(src(p), /^struct ObjectLight \{/m, p)
  }
})
