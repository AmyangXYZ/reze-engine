// Cloth in a gap of the body. Run: npm test.
//
// Under an arm the cloth lies between two surfaces of the body that face each
// other a centimetre or two apart: the inner arm and the side of the chest
// (the inside of a bent elbow is the same). Kept to the nearest surface alone,
// the cloth is pushed out of one and into the other. What this pins: a
// particle between two walls that face each other keeps out of both, in the
// middle when the gap is narrower than the cloth on both sides; and the two
// sides of a thin solid (a finger), which face away from each other, are not a
// gap: cloth on one side is not pushed through to the other.

import { test } from "node:test"
import assert from "node:assert/strict"
import { ClothSim } from "../dist/cloth.js"

// a grid of quads in the plane x = x0 over y, z, `n` × `m` points `h` apart,
// facing +x (or -x when `back`)
function wall(V, T, x0, y0, z0, n, m, h, back, xAt) {
  const base = V.length / 8
  for (let j = 0; j < m; j++)
    for (let i = 0; i < n; i++) V.push(xAt ? xAt(i, j) : x0, y0 - j * h, z0 + i * h, back ? -1 : 1, 0, 0, 0, 0)
  for (let j = 0; j + 1 < m; j++)
    for (let i = 0; i + 1 < n; i++) {
      const a = base + j * n + i
      // (a, a+1, a+n) faces +x: z along the rows, y down them
      if (back) T.push(a, a + n, a + 1, a + 1, a + n, a + n + 1)
      else T.push(a, a + 1, a + n, a + 1, a + n + 1, a + n)
    }
  return [base, V.length / 8]
}

const THICK = 0.05

// The chest: a wall at x 0 facing +x, on bone 0. The arm: a wall at x `G`
// facing it, on bone 1. A cloth strip rides the chest at its top and hangs
// free in the gap below, `at` off the chest.
function build(G, at) {
  const V = []
  const T = []
  wall(V, T, 0, 3, -1.5, 16, 31, 0.2, false)
  const [armA, armB] = wall(V, T, G, 3, -1.5, 16, 31, 0.2, true)
  const bodyTris = T.length
  const cloth0 = T.length
  wall(V, T, 0, 2, -0.6, 7, 16, 0.2, false, (i, j) => (j < 2 ? 0.04 : at))
  const count = V.length / 8
  const joints = new Uint16Array(count * 4)
  const weights = new Uint8Array(count * 4)
  for (let v = 0; v < count; v++) {
    weights[v * 4] = 255
    if (v >= armA && v < armB) joints[v * 4] = 1
  }
  const sim = new ClothSim(
    {
      vertices: Float32Array.from(V),
      indices: Uint32Array.from(T),
      cloth: [cloth0, T.length - cloth0],
      colliders: [[0, bodyTris]],
      joints,
      weights,
      dynamicBones: new Set(),
      parents: [-1, 0],
    },
    { thickness: THICK },
  )
  return sim
}

const skinFor = (armX) => Float32Array.from([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, armX, 0, 0, 1])

// the free particles: those hanging in the gap, not riding the chest
const free = (sim) => [...Array(sim.particleCount).keys()].filter((p) => sim.maxDist[p] > 0)

test("cloth between two walls that face each other keeps out of both as the gap closes", () => {
  const G = 0.6
  const sim = build(G, 0.3)
  sim.reset(skinFor(0))
  const ps = free(sim)
  assert.ok(ps.length > 20, "most of the strip hangs free")
  // the arm comes in to the chest until the gap is wide enough for the cloth on both sides
  const end = 0.15
  for (let f = 1; f <= 120; f++) {
    const armX = -(G - end) * Math.min(1, f / 90)
    sim.step(1 / 60, skinFor(armX))
    const wallX = G + armX
    for (const p of ps) {
      const x = sim.x[p * 3]
      assert.ok(x > -0.0125 && x < wallX + 0.0125, `frame ${f}: particle ${p} at x ${x.toFixed(3)} is between the chest (0) and the arm (${wallX.toFixed(3)})`)
    }
  }
})

test("in a gap narrower than the cloth on both sides, the cloth lies in the middle, in neither wall", () => {
  const G = 0.6
  const sim = build(G, 0.3)
  sim.reset(skinFor(0))
  const ps = free(sim)
  // closed to 3 mm, less than the cloth's thickness off either wall
  const end = 0.025
  for (let f = 1; f <= 150; f++) sim.step(1 / 60, skinFor(-(G - end) * Math.min(1, f / 120)))
  let between = 0
  for (const p of ps) if (sim.x[p * 3] > -0.005 && sim.x[p * 3] < end + 0.005) between++
  assert.ok(between >= ps.length * 0.95, `${between} of ${ps.length} free particles lie in the 3 mm gap`)
})

test("the two sides of a thin solid are not a gap: cloth on one side stays on it", () => {
  // a plate 1.5 cm thick, its front facing +x at x 0 and its back facing -x
  // at x -0.1875; the cloth hangs in front of it, 3 mm off
  const V = []
  const T = []
  wall(V, T, 0, 3, -1.5, 16, 31, 0.2, false)
  wall(V, T, -0.1875, 3, -1.5, 16, 31, 0.2, true)
  const bodyTris = T.length
  const cloth0 = T.length
  wall(V, T, 0, 2, -0.6, 7, 16, 0.2, false, (i, j) => (j < 2 ? 0.04 : 0.3))
  const count = V.length / 8
  const sim = new ClothSim(
    {
      vertices: Float32Array.from(V),
      indices: Uint32Array.from(T),
      cloth: [cloth0, T.length - cloth0],
      colliders: [[0, bodyTris]],
      joints: new Uint16Array(count * 4),
      weights: new Uint8Array(count * 4).map((_, i) => (i % 4 === 0 ? 255 : 0)),
      dynamicBones: new Set(),
      parents: [-1],
    },
    { thickness: THICK },
  )
  const skin = Float32Array.from([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])
  sim.reset(skin)
  const ps = free(sim)
  for (let f = 1; f <= 120; f++) {
    // the plate swings toward the cloth and back
    skin[12] = Math.sin(f / 10) * 0.2
    sim.step(1 / 60, skin)
    for (const p of ps) assert.ok(sim.x[p * 3] > skin[12] - 0.0125, `frame ${f}: particle ${p} stays in front of the plate`)
  }
})
