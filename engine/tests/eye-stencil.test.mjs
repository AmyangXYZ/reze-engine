import test from "node:test"
import assert from "node:assert/strict"
import { EYE_STENCIL_REFERENCE as REF, NO_EYE_BIT, onEyeBit } from "../dist/eye-stencil.js"

const face = (compare, passOp = "keep") => ({ compare, failOp: "keep", depthFailOp: "keep", passOp })
const state = (compare, passOp, write) => ({
  format: "depth24plus-stencil8",
  depthWriteEnabled: true,
  depthCompare: "less",
  stencilFront: face(compare, passOp),
  stencilBack: face(compare, passOp),
  stencilReadMask: 0xff,
  stencilWriteMask: write,
})
const eye = state("always", "replace", 0xff)
const hair = state("not-equal", "keep", 0)
const over = state("equal", "keep", 0)

/** What the GPU does with one fragment: [drawn, the stencil after]. */
function draw(ds, value) {
  const { compare, passOp } = ds.stencilFront
  const a = REF & ds.stencilReadMask
  const b = value & ds.stencilReadMask
  const pass = compare === "always" || (compare === "equal" ? a === b : a !== b)
  const next = pass && passOp === "replace" ? (value & ~ds.stencilWriteMask) | (REF & ds.stencilWriteMask) : value
  return [pass, next & 0xff]
}

test("hair makes way for its own eyes and covers every other character's", () => {
  for (let a = 0; a < 8; a++) {
    const [, stamped] = draw(onEyeBit(eye, a), 0)
    for (let b = 0; b < 8; b++) {
      assert.equal(draw(onEyeBit(hair, b), stamped)[0], a !== b, `hair ${b} over eyes ${a}`)
      assert.equal(draw(onEyeBit(over, b), stamped)[0], a === b, `faint hair ${b} over eyes ${a}`)
    }
  }
})

test("an eye drawn over another's keeps both stamps", () => {
  const [, both] = draw(onEyeBit(eye, 3), draw(onEyeBit(eye, 0), 0)[1])
  for (const bit of [0, 3]) assert.equal(draw(onEyeBit(hair, bit), both)[0], false)
  assert.equal(draw(onEyeBit(hair, 1), both)[0], true)
})

test("a model with no stamp draws everywhere and writes nothing", () => {
  for (const ds of [eye, hair]) assert.deepEqual(draw(onEyeBit(ds, NO_EYE_BIT), 0xff), [true, 0xff])
  assert.deepEqual(draw(onEyeBit(eye, NO_EYE_BIT), 0), [true, 0])
})

test("a pipeline without a stencil is left alone", () => {
  const plain = { format: "depth24plus-stencil8", depthWriteEnabled: true, depthCompare: "less" }
  assert.equal(onEyeBit(plain, 2), plain)
})
