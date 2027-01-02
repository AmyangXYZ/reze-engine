// Cloth that meets cloth while it moves. Run: npm test.
//
// A flap sewn to the floor beside a panel, modelled leaning up over it, is let
// go and falls flat onto it. At rest only the flap's lower rows lie near the
// panel, so the static layer rule holds only those: what keeps the rest of the
// flap off the panel is found each frame, and its side comes from the rest
// shape. Nothing of the flap lay near the panel's far part; the panel learns
// which side the flap belongs on from the part it did lie over, along its own
// cloth. What this pins: the flap comes to rest on the side of the panel it
// came from, off it by the gap; it does not pass through to the body under it.

import { test } from "node:test"
import assert from "node:assert/strict"
import { ClothSim } from "../dist/cloth.js"

const H = 0.1
// how far over the floor the panel lies: further than the cloth's thickness, so
// a flap that passed through it would rest under it
const PANEL = 0.09
const LEAN = Math.PI / 4

// a grid of quads facing +y, `n` along x and `m` along z, each vertex placed by `at(i, j)`
function sheet(V, T, n, m, at) {
  const base = V.length / 8
  for (let j = 0; j < m; j++) for (let i = 0; i < n; i++) V.push(...at(i, j), 0, 1, 0, 0, 0)
  for (let j = 0; j + 1 < m; j++)
    for (let i = 0; i + 1 < n; i++) {
      const a = base + j * n + i
      T.push(a, a + n, a + 1, a + 1, a + n, a + n + 1)
    }
  return [base, V.length / 8]
}

// The body: a floor at y 0 facing up. The panel lies on it from x 0 to 1.5 and
// rides it. The flap's first two rows lie on the floor beside the panel, and
// the rest rises over it at 45°: let go, it falls onto it.
function build() {
  const V = []
  const T = []
  sheet(V, T, 21, 16, (i, j) => [-1 + i * 0.2, 0, -1.5 + j * 0.2])
  const bodyTris = T.length
  const [panelA, panelB] = sheet(V, T, 16, 15, (i, j) => [i * H, PANEL, -0.7 + j * H])
  const [flapA, flapB] = sheet(V, T, 14, 9, (i, j) =>
    i < 2 ? [-0.15 + i * H, 0.04, -0.4 + j * H] : [-0.05 + (i - 1) * H * Math.cos(LEAN), 0.04 + (i - 1) * H * Math.sin(LEAN), -0.4 + j * H],
  )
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
  return { sim, panel: [panelA - panelA, panelB - panelA], flap: [flapA - panelA, flapB - panelA] }
}

test("a flap that falls onto a panel rests on it, not through it", () => {
  const { sim, panel, flap } = build()
  // the cloth's vertices are its particles, in order
  assert.equal(sim.particleCount, flap[1])
  for (let p = panel[0]; p < panel[1]; p++) assert.equal(sim.maxDist[p], 0, "the panel rides the floor")
  const skin = Float32Array.from([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])
  sim.reset(skin)
  for (let f = 1; f <= 240; f++) sim.step(1 / 60, skin)
  // the flap's particles that lie on the panel's far part, more than 3 cm off it at rest
  let over = 0
  let nearest = Infinity
  for (let p = flap[0]; p < flap[1]; p++) {
    const x = sim.x[p * 3]
    const z = sim.x[p * 3 + 2]
    if (sim.maxDist[p] === 0 || x < 0.4 || x > 1.5 - H || Math.abs(z) > 0.7 - H) continue
    over++
    nearest = Math.min(nearest, sim.x[p * 3 + 1] - PANEL)
  }
  assert.ok(over > 30, `the flap lies over the panel: ${over} particles`)
  assert.ok(nearest > 0.015, `the flap keeps off the panel: its nearest particle is ${nearest.toFixed(3)} over it`)
})
