// Cloth on a body that turns. Run: npm test.
//
// A skirt hangs off a pole that spins at two turns a second. What this pins:
// the skirt goes round with the pole and swings out from it. A particle's
// motion is damped toward the skeleton's motion where the particle is, the
// turn about its place included; damped toward its place's motion alone, the
// skirt trails the turn, winds round the pole and is drawn in onto it.

import { test } from "node:test"
import assert from "node:assert/strict"

const { ClothSim } = await import(process.env.CLOTH ?? "../dist/cloth.js")

const AROUND = 48
const ROWS = 48
const STEP = 0.1
const R = 0.8

// The pole: radius 0.5 about Y. The skirt: a tube round it, its top two rows
// on the pole's skin (they ride it), the rest hanging 0.3 off it.
function build() {
  const V = []
  const T = []
  const ring = (r, y, nx) => {
    for (let i = 0; i < AROUND; i++) {
      const a = (i / AROUND) * Math.PI * 2
      V.push(r * Math.cos(a), y, r * Math.sin(a), nx * Math.cos(a), 0, nx * Math.sin(a), 0, 0)
    }
  }
  const tube = (base, rows) => {
    for (let j = 0; j + 1 < rows; j++)
      for (let i = 0; i < AROUND; i++) {
        const a = base + j * AROUND + i
        const b = base + j * AROUND + ((i + 1) % AROUND)
        T.push(a, b, a + AROUND, b, b + AROUND, a + AROUND)
      }
  }
  for (let j = 0; j < 70; j++) ring(0.5, 4 - j * 0.1, 1)
  tube(0, 70)
  const bodyTris = T.length
  const base = V.length / 8
  for (let j = 0; j < ROWS; j++) ring(j < 2 ? 0.54 : R, 3 - j * STEP, 1)
  tube(base, ROWS)
  const count = V.length / 8
  const weights = new Uint8Array(count * 4)
  for (let v = 0; v < count; v++) weights[v * 4] = 255
  const sim = new ClothSim({
    vertices: Float32Array.from(V),
    indices: Uint32Array.from(T),
    cloth: [bodyTris, T.length - bodyTris],
    colliders: [[0, bodyTris]],
    joints: new Uint16Array(count * 4),
    weights,
    dynamicBones: new Set(),
    parents: [-1],
  })
  return sim
}

test("a skirt on a spinning body goes round with it and swings out", () => {
  const sim = build()
  const P = sim.particleCount
  assert.equal(P, AROUND * ROWS)
  const turned = (a) => Float32Array.from([Math.cos(a), 0, -Math.sin(a), 0, 0, 1, 0, 0, Math.sin(a), 0, Math.cos(a), 0, 0, 0, 0, 1])
  sim.reset(turned(0))
  for (let f = 1; f <= 60; f++) sim.step(1 / 60, turned(0))
  // the hem: the last row. How far out it is, and how far round from its place
  const hem = () => {
    let out = 0
    let round = 0
    for (let p = P - AROUND; p < P; p++) {
      const x = sim.x[p * 3], z = sim.x[p * 3 + 2]
      const tx = sim.target1[p * 3], tz = sim.target1[p * 3 + 2]
      out += Math.hypot(x, z) / AROUND
      round += Math.atan2(tx * z - tz * x, tx * x + tz * z) / AROUND
    }
    return { out, round: (round * 180) / Math.PI }
  }
  const still = hem()
  let a = 0
  let least = Infinity
  let behind = 0
  for (let f = 1; f <= 90; f++) {
    a += (12 * Math.PI) / 180
    sim.step(1 / 60, turned(a))
    if (f <= 30) continue
    const h = hem()
    least = Math.min(least, h.out)
    behind = Math.max(behind, Math.abs(h.round))
  }
  // against its place's motion alone the hem is drawn in by a sixth and trails nearly half a turn
  assert.ok(least > still.out, `the hem swings out: ${least.toFixed(2)} from the axis, ${still.out.toFixed(2)} hanging still`)
  assert.ok(behind < 20, `the hem goes round with the body: ${behind.toFixed(0)} degrees behind its place`)
})
