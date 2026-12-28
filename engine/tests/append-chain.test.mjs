// A bone that inherits from a bone that itself inherits. Run: npm test.
//
// PMX lets a bone take a share of another bone's rotation (its append parent).
// Leg rigs chain it: the knee's helper bones follow ひざD, and ひざD has no
// pose of its own, it only follows ひざ. MMD passes the INHERITED amount down
// such a chain. The engine read the middle bone's own keyed rotation, which is
// nothing, so the helpers never turned and the skinned shin stayed straight
// under a bent knee. That is the report this came from.

import { test } from "node:test"
import assert from "node:assert/strict"

const { Model } = await import("../dist/model.js")
const { Quat } = await import("../dist/math.js")

function rig(bones) {
  const vertexData = new Float32Array([
    -1, -1, 0, 0, 0, 1, 0, 1,
     1, -1, 0, 0, 0, 1, 1, 1,
     1,  1, 0, 0, 0, 1, 1, 0,
    -1,  1, 0, 0, 0, 1, 0, 0,
  ])
  const indexData = new Uint32Array([0, 1, 2, 0, 2, 3])
  const material = {
    name: "m", diffuse: [1, 1, 1, 1], specular: [0, 0, 0], ambient: [0, 0, 0], shininess: 0,
    diffuseTextureIndex: -1, normalTextureIndex: -1, sphereTextureIndex: -1, sphereMode: 0,
    toonTextureIndex: -1, sharedToon: false, edgeFlag: 0, edgeColor: [0, 0, 0, 1], edgeSize: 0,
    vertexCount: 6,
  }
  const inverseBindMatrices = new Float32Array(bones.length * 16)
  const list = bones.map((b, i) => {
    inverseBindMatrices.set([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -b.at[0], -b.at[1], -b.at[2], 1], i * 16)
    const at = b.parent >= 0 ? b.at.map((v, k) => v - bones[b.parent].at[k]) : b.at
    const bone = { name: b.name, parentIndex: b.parent, bindTranslation: at, children: [] }
    if (b.append !== undefined) Object.assign(bone, { appendParentIndex: b.append, appendRatio: b.ratio ?? 1, appendRotate: true })
    return bone
  })
  const joints = new Uint16Array(16)
  const weights = new Uint8Array(16)
  for (let i = 0; i < 4; i++) weights[i * 4] = 255
  return new Model(vertexData, indexData, [], [material], { bones: list, inverseBindMatrices }, { joints, weights }, { morphs: [] })
}

const pos = (model, bone) => {
  const p = model.getBoneWorldPosition(bone)
  // + 0: a rounded -0.0001 is -0, which deepEqual tells from 0.
  return [p.x, p.y, p.z].map((v) => Math.round(v * 1e3) / 1e3 + 0)
}
const aboutX = (a) => new Quat(Math.sin(a / 2), 0, 0, Math.cos(a / 2))

// The knee's turn split over two helpers (0.6 + 0.4), both following ひざD.
const leg = () => rig([
  { name: "足", parent: -1, at: [0, 10, 0] },
  { name: "ひざ", parent: 0, at: [0, 5, 0] },
  { name: "足首", parent: 1, at: [0, 0, 0] },
  { name: "ひざD", parent: 0, at: [0, 5, 0], append: 1 },
  { name: "ひざD1", parent: 0, at: [0, 5, 0], append: 3, ratio: 0.6 },
  { name: "ひざD2", parent: 4, at: [0, 5, 0], append: 3, ratio: 0.4 },
  { name: "足首D", parent: 5, at: [0, 0, 0] },
])

test("helpers that follow an inheriting bone take what it inherited", () => {
  const m = leg()
  m.rotateBones({ ひざ: aboutX(-Math.PI / 2) })
  m.update(0, false)
  assert.notDeepEqual(pos(m, "足首"), [0, 0, 0])
  assert.deepEqual(pos(m, "足首D"), pos(m, "足首"))
})

test("the middle bone's own key is not passed down, only what it inherited", () => {
  const m = leg()
  m.rotateBones({ ひざD: aboutX(-Math.PI / 2) })
  m.update(0, false)
  assert.deepEqual(pos(m, "足首D"), [0, 0, 0])
})

test("one step of inheritance still reads the parent's own rotation", () => {
  const m = rig([
    { name: "足", parent: -1, at: [0, 10, 0] },
    { name: "ひざ", parent: 0, at: [0, 5, 0] },
    { name: "足首", parent: 1, at: [0, 0, 0] },
    { name: "ひざD", parent: 0, at: [0, 5, 0], append: 1 },
    { name: "足首D", parent: 3, at: [0, 0, 0] },
  ])
  m.rotateBones({ ひざ: aboutX(-Math.PI / 2) })
  m.update(0, false)
  assert.deepEqual(pos(m, "足首D"), pos(m, "足首"))
})

// Finger grip helpers follow at 1.1 to 1.3 and wing rigs at 2: MMD turns them
// past the bone they follow. The ratio was clamped to 1 for rotation.
test("a ratio above 1 turns the bone further than the one it follows", () => {
  const m = rig([
    { name: "元", parent: -1, at: [0, 0, 0] },
    { name: "先", parent: 0, at: [0, 1, 0] },
    { name: "倍", parent: -1, at: [0, 0, 0], append: 0, ratio: 2 },
    { name: "倍先", parent: 2, at: [0, 1, 0] },
  ])
  m.rotateBones({ 元: aboutX(Math.PI / 4) })
  m.update(0, false)
  assert.deepEqual(pos(m, "先"), [0, 0.707, 0.707])
  assert.deepEqual(pos(m, "倍先"), [0, 0, 1])
})
