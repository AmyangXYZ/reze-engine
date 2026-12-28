// Who decides which IK chains run (Model.setIkMode). Run: npm test.
//
// A motion baked out of Blender keys the legs bone by bone and writes no IK
// records. Left to the solver the foot returns to where 足ＩＫ rests and the
// baked knee is thrown away; auto reads that the chain is posed by hand.

import { test } from "node:test"
import assert from "node:assert/strict"

const { Model } = await import("../dist/model.js")
const { Quat, Vec3 } = await import("../dist/math.js")

function leg() {
  const bones = [
    { name: "足", parent: -1, at: [0, 10, 0] },
    { name: "ひざ", parent: 0, at: [0, 5, 0.2] },
    { name: "足首", parent: 1, at: [0, 0, 0] },
    { name: "足ＩＫ", parent: -1, at: [0, 0, 0] },
  ]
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
    return { name: b.name, parentIndex: b.parent, bindTranslation: at, children: [] }
  })
  Object.assign(list[3], {
    ikTargetIndex: 2, ikIteration: 40, ikLimitAngle: 2,
    ikLinks: [{ boneIndex: 1, hasLimit: false }, { boneIndex: 0, hasLimit: false }],
  })
  const joints = new Uint16Array(16)
  const weights = new Uint8Array(16)
  for (let i = 0; i < 4; i++) weights[i * 4] = 255
  return new Model(vertexData, indexData, [], [material], { bones: list, inverseBindMatrices }, { joints, weights }, { morphs: [] })
}

const LINEAR = { rotation: [{ x: 20, y: 20 }, { x: 107, y: 107 }], translationX: [{ x: 20, y: 20 }, { x: 107, y: 107 }], translationY: [{ x: 20, y: 20 }, { x: 107, y: 107 }], translationZ: [{ x: 20, y: 20 }, { x: 107, y: 107 }] }
const key = (boneName, rotation, translation = new Vec3(0, 0, 0)) => ({ boneName, frame: 0, rotation, translation, interpolation: LINEAR })
const bend = new Quat(Math.sin(0.5), 0, 0, Math.cos(0.5))

/** How far the ankle sits from its rest place once `clip` is posed. */
function ankleOff(mode, clip) {
  const model = leg()
  model.setIkMode(mode)
  model.loadClip("c", clip)
  model.show("c")
  model.update(0, true)
  const p = model.getBoneWorldPosition("足首")
  return Math.hypot(p.x, p.y, p.z)
}

const baked = () => ({ boneTracks: new Map([["足", [key("足", bend)]]]), morphTracks: new Map(), frameCount: 0 })

test("auto leaves a chain the motion keys by hand", () => {
  assert.ok(ankleOff("auto", baked()) > 1, "the baked thigh carries the ankle off its rest place")
})

test("on solves it back to the IK bone", () => {
  assert.ok(ankleOff("on", baked()) < 0.2, "the solver returns the ankle to 足ＩＫ")
})

test("off solves nothing, a moved IK bone included", () => {
  const clip = { boneTracks: new Map([["足ＩＫ", [key("足ＩＫ", new Quat(0, 0, 0, 1), new Vec3(0, 3, 0))]]]), morphTracks: new Map(), frameCount: 0 }
  assert.ok(ankleOff("off", clip) < 1e-3, "the ankle stays at rest")
  const p = ankleOff("auto", clip)
  assert.ok(Math.abs(p - 3) < 0.3, `auto follows the keyed IK bone (ankle ${p.toFixed(2)} from rest)`)
})

test("auto keeps the solver when the motion moves the IK bone and keys the knee too", () => {
  const clip = baked()
  clip.boneTracks.set("足ＩＫ", [key("足ＩＫ", new Quat(0, 0, 0, 1), new Vec3(0, 3, 0))])
  const p = ankleOff("auto", clip)
  assert.ok(Math.abs(p - 3) < 0.3, `the ankle is on the IK bone (${p.toFixed(2)} from rest)`)
})

test("the motion's own IK records stand in auto, and on overrides them", () => {
  const clip = { boneTracks: new Map([["足ＩＫ", [key("足ＩＫ", new Quat(0, 0, 0, 1), new Vec3(0, 3, 0))]]]), morphTracks: new Map(), ikTracks: new Map([["足ＩＫ", [{ frame: 0, enabled: false }]]]), frameCount: 0 }
  assert.ok(ankleOff("auto", clip) < 1e-3, "switched off by the file")
  assert.ok(Math.abs(ankleOff("on", clip) - 3) < 0.3, "on runs it anyway")
})
