// A pocket on its panel. Run: npm test.
//
// A cloth tool's welded export joins a pocket to the panel it is sewn onto: the
// panel runs on whole under it and the pocket's sewn rim shares the panel's
// edges, three triangles to an edge. Left to itself the panel pushes out
// between the pocket's particles and the two crumple through each other; the
// sheet quilts each of the pocket's particles to the panel triangle under it.
// What this pins: the pocket is found by its seam and quilted, it keeps its
// place on the panel while the body moves, and cloth over cloth with no seam
// between them (a pocket laid on, not sewn) is not quilted.

import { test } from "node:test"
import assert from "node:assert/strict"
import { ClothSim } from "../dist/cloth.js"

/** How far the panel hangs in front of the body. */
const Z = 1

// a grid of quads in the plane z, rows down from y0, `n` × `m` points `h` apart
function grid(V, T, x0, y0, z, n, m, h, zAt) {
  const base = V.length / 8
  for (let j = 0; j < m; j++)
    for (let i = 0; i < n; i++) V.push(x0 + i * h, y0 - j * h, zAt ? zAt(i, j) : z, 0, 0, 1, 0, 0)
  for (let j = 0; j + 1 < m; j++)
    for (let i = 0; i + 1 < n; i++) {
      const a = base + j * n + i
      T.push(a, a + 1, a + n, a + 1, a + n + 1, a + n)
    }
}

function build({ pocket, welded = true }) {
  const V = []
  const T = []
  // the body: a wall at z 0, behind everything
  grid(V, T, -3, 3, 0, 31, 31, 0.2)
  const bodyTris = T.length
  // the panel: hung from its top row on the body, the rest 8 cm in front of it
  const cloth0 = T.length
  grid(V, T, -2, 2, 0, 21, 21, 0.2, (i, j) => Math.min(Z, 0.05 + j * 0.3))
  // the pocket: its rim on the panel's points along its left side and its
  // bottom, sewn there, its middle standing 2 cm off the panel, its top and
  // right open. Not welded, its rim stands a millimetre off the panel.
  const rim = welded ? Z : Z + 0.0125
  if (pocket) grid(V, T, -1, 1, 0, 6, 6, 0.2, (i, j) => (i === 0 || j === 5 ? rim : Z + 0.16))
  const count = V.length / 8
  const joints = new Uint16Array(count * 4)
  const weights = new Uint8Array(count * 4)
  for (let v = 0; v < count; v++) weights[v * 4] = 255
  const sim = new ClothSim({
    vertices: Float32Array.from(V),
    indices: Uint32Array.from(T),
    cloth: [cloth0, T.length - cloth0],
    colliders: [[0, bodyTris]],
    joints,
    weights,
    dynamicBones: new Set(),
    parents: [-1],
  })
  return { sim, V, count }
}

const particleAt = (sim, x, y, z) => {
  let best = -1
  let d = Infinity
  for (let p = 0; p < sim.particleCount; p++) {
    const e = (sim.x[p * 3] - x) ** 2 + (sim.x[p * 3 + 1] - y) ** 2 + (sim.x[p * 3 + 2] - z) ** 2
    if (e < d) { d = e; best = p }
  }
  return best
}
// how far a particle is off the plane of the panel triangle it keeps to, along its normal
function side(sim, p) {
  const [a, b, c] = [0, 1, 2].map((k) => sim.layerTri[p * 3 + k] * 3)
  const x = sim.x
  const u = [0, 1, 2].map((k) => x[b + k] - x[a + k])
  const v = [0, 1, 2].map((k) => x[c + k] - x[a + k])
  const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
  const l = Math.hypot(...n)
  return ((x[p * 3] - x[a]) * n[0] + (x[p * 3 + 1] - x[a + 1]) * n[1] + (x[p * 3 + 2] - x[a + 2]) * n[2]) / l
}
const identity = () => Float32Array.from([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])

test("a pocket welded on its panel is quilted to it, its middle to the triangle under it", () => {
  const plain = build({ pocket: false }).sim
  const { sim } = build({ pocket: true })
  sim.reset(identity())
  plain.reset(identity())
  const mid = particleAt(sim, -0.6, 0.6, Z + 0.16)
  assert.ok(Math.abs(sim.x[mid * 3 + 2] - (Z + 0.16)) < 1e-6, "the pocket's middle is where it was made")
  // its layer triangle is the panel's, under it
  const t = [0, 1, 2].map((k) => sim.layerTri[mid * 3 + k])
  assert.ok(t[0] >= 0, "the pocket's middle keeps to its side of the panel")
  for (const q of t) assert.ok(Math.abs(sim.x[q * 3 + 2] - Z) < 1e-6, "the triangle under it is the panel's")
  // and it is tied to that triangle's corners
  const tied = new Set()
  for (let c = 0; c < sim.stretchCount; c++) {
    if (sim.conA[c] === mid) tied.add(sim.conB[c])
    if (sim.conB[c] === mid) tied.add(sim.conA[c])
  }
  for (const q of t) assert.ok(tied.has(q), "an edge runs from the pocket to each corner of the panel triangle under it")
  assert.ok(sim.stretchCount > plain.stretchCount + 16, "the pocket's particles are quilted")
})

test("a quilted pocket stays on the outside of its panel as the body swings", () => {
  const { sim } = build({ pocket: true })
  const skin = identity()
  sim.reset(skin)
  const mids = [particleAt(sim, -0.6, 0.6, Z + 0.16), particleAt(sim, -0.4, 0.4, Z + 0.16), particleAt(sim, -0.2, 0.2, Z + 0.16)]
  const rest = new Map(mids.map((p) => [p, side(sim, p)]))
  for (let f = 1; f <= 120; f++) {
    // the body swings up and down and side to side
    skin[12] = Math.sin(f / 9) * 0.6
    skin[13] = Math.sin(f / 5) * 0.4
    sim.step(1 / 60, skin)
    for (const p of mids) assert.ok(side(sim, p) * rest.get(p) > 0, `frame ${f}: the pocket is on its side of the panel`)
  }
})

test("a pocket laid on its panel, not sewn, is not quilted", () => {
  const { sim } = build({ pocket: true, welded: false })
  sim.reset(identity())
  const mid = particleAt(sim, -0.6, 0.6, Z + 0.16)
  const tied = new Set()
  for (let c = 0; c < sim.stretchCount; c++) {
    if (sim.conA[c] === mid) tied.add(sim.conB[c])
    if (sim.conB[c] === mid) tied.add(sim.conA[c])
  }
  for (const q of tied) assert.ok(Math.abs(sim.x[q * 3 + 2] - Z) > 0.05, "nothing ties the pocket's middle to the panel")
})
