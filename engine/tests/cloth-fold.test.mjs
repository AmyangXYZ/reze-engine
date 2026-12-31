// Cloth folded over itself. Run: npm test.
//
// A pleat is one piece of cloth folded twice, its three faces lying a few
// millimetres apart. What this pins: shaken, no face passes through another.
// Each side of two faces keeps off the other, the particle and the triangle it
// lies over parting between them; a rule that only the outer face kept would
// let the inner one walk through.

import { test } from "node:test"
import assert from "node:assert/strict"
import { ClothSim } from "../dist/cloth.js"

const H = 0.1
const GAP = 0.04

// The chest: a wall at x 0 facing +x. The cloth: a strip hanging off it,
// folded as a Z down its whole length. Across the strip the columns run along
// z out to 1, back to 0.4 a gap further from the wall, and out again to 1.4
// another gap further.
function build() {
  const V = []
  const T = []
  const n = 16
  const m = 31
  for (let j = 0; j < m; j++) for (let i = 0; i < n; i++) V.push(0, 3 - j * 0.2, -1.5 + i * 0.2, 1, 0, 0, 0, 0)
  for (let j = 0; j + 1 < m; j++)
    for (let i = 0; i + 1 < n; i++) {
      const a = j * n + i
      T.push(a, a + 1, a + n, a + 1, a + n + 1, a + n)
    }
  const bodyTris = T.length
  const cols = []
  // (a column on a fold line is of both the faces it joins: -1)
  for (let k = 0; k <= 10; k++) cols.push([0, k * H, k === 10 ? -1 : 0])
  for (let k = 0; k <= 6; k++) cols.push([GAP, 1 - k * H, k === 0 || k === 6 ? -1 : 1])
  for (let k = 0; k <= 10; k++) cols.push([2 * GAP, 0.4 + k * H, k === 0 ? -1 : 2])
  const rows = 16
  const base = V.length / 8
  const face = []
  for (let j = 0; j < rows; j++)
    for (const [dx, z, f] of cols) {
      // the top two rows lie on the wall and ride it, the rest hangs off it
      V.push((j < 2 ? 0.04 : 0.3) + dx, 2 - j * H, z - 0.7, 1, 0, 0, 0, 0)
      face.push(f)
    }
  const C = cols.length
  for (let j = 0; j + 1 < rows; j++)
    for (let i = 0; i + 1 < C; i++) {
      const a = base + j * C + i
      T.push(a, a + 1, a + C, a + 1, a + C + 1, a + C)
    }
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
  return { sim, face }
}

// how far particle p is off triangle t's plane, and whether it is over the triangle
function over(X, tris, p, t) {
  const a = tris[t] * 3, b = tris[t + 1] * 3, c = tris[t + 2] * 3
  const u = [X[b] - X[a], X[b + 1] - X[a + 1], X[b + 2] - X[a + 2]]
  const v = [X[c] - X[a], X[c + 1] - X[a + 1], X[c + 2] - X[a + 2]]
  const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
  const nl = Math.hypot(...n)
  const m = [X[p * 3] - X[a], X[p * 3 + 1] - X[a + 1], X[p * 3 + 2] - X[a + 2]]
  const d = (m[0] * n[0] + m[1] * n[1] + m[2] * n[2]) / nl
  const q = m.map((x, k) => x - (d * n[k]) / nl)
  const d00 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2], d01 = u[0] * v[0] + u[1] * v[1] + u[2] * v[2], d11 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2]
  const d20 = q[0] * u[0] + q[1] * u[1] + q[2] * u[2], d21 = q[0] * v[0] + q[1] * v[1] + q[2] * v[2]
  const den = d00 * d11 - d01 * d01
  const s = (d11 * d20 - d01 * d21) / den, w = (d00 * d21 - d01 * d20) / den
  return { d, inside: s >= 0 && w >= 0 && s + w <= 1 }
}

test("a pleat shaken on the body does not pass through itself", () => {
  const { sim, face } = build()
  const tris = sim.tris
  const P = sim.particleCount
  // each face's particles: the cloth's vertices are its particles, in order
  assert.equal(P, face.length)
  const skin = (x, z) => Float32Array.from([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, 0, z, 1])
  sim.reset(skin(0, 0))
  // at rest: the triangle of another face each free particle lies over, and its side of it
  const pairs = []
  const X0 = sim.x.slice()
  for (let p = 0; p < P; p++) {
    if (sim.maxDist[p] === 0 || face[p] < 0) continue
    let best = 2.5 * GAP
    let found = null
    for (let t = 0; t < tris.length; t += 3) {
      // a triangle of another face: none of its corners on this one, a fold line's taken with the face beside it
      const fs = [tris[t], tris[t + 1], tris[t + 2]].map((q) => face[q]).filter((x) => x >= 0)
      if (!fs.length || fs.includes(face[p])) continue
      const o = over(X0, tris, p, t)
      if (o.inside && Math.abs(o.d) < best) {
        best = Math.abs(o.d)
        found = [p, t, Math.sign(o.d)]
      }
    }
    if (found) pairs.push(found)
  }
  assert.ok(pairs.length > 100, `the pleat's faces lie over each other: ${pairs.length} pairs`)
  let through = 0
  let frames = 0
  for (let f = 1; f <= 240; f++) {
    // swung along the fold and pressed toward the wall and away
    sim.step(1 / 60, skin(0.15 * Math.sin(f * 0.5), 0.6 * Math.sin(f * 0.25)))
    if (f <= 30) continue
    frames++
    for (const [p, t, side] of pairs) {
      const o = over(sim.x, tris, p, t)
      if (o.inside && Math.abs(o.d) < 2.5 * GAP && Math.sign(o.d) !== side) through++
    }
  }
  // the one-sided rule let about three a frame through
  assert.ok(through / frames < 0.5, `${(through / frames).toFixed(1)} particles a frame through another face, of ${pairs.length}`)
})
