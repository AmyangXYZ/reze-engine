// Lamps on bones (SceneLight.attach). Run: npm test.
//
// The matrix half runs for real against a hand-built rig: a lamp at the bone's
// origin lands where the camera follow puts that bone, an offset turns with
// the bone, and world → bone → world is exact, so attaching and detaching
// never moves a lamp. The Engine half needs a GPU, so its contract is checked
// against the SOURCE: setLights keeps the list it was given, and the frame
// rewrites the lamps after the pose while any rides a bone.

import { test } from "node:test"
import assert from "node:assert/strict"
import { readFileSync } from "node:fs"
import { fileURLToPath } from "node:url"
import { dirname, join } from "node:path"

const here = dirname(fileURLToPath(import.meta.url))
const { Model } = await import("../dist/model.js")
const { Mat4, Quat, Vec3 } = await import("../dist/math.js")
const { boneToWorld, placeLight } = await import("../dist/light-attach.js")
const engine = readFileSync(join(here, "../src/engine.ts"), "utf8")

/** A two-bone rig over one quad (Model refuses an empty skeleton). */
function rig() {
  const bones = [
    { name: "センター", parent: -1, at: [0, 1, 0] },
    { name: "右手首", parent: 0, at: [1, 2, 0] },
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
  const joints = new Uint16Array(16)
  const weights = new Uint8Array(16)
  for (let i = 0; i < 4; i++) weights[i * 4] = 255
  return new Model(vertexData, indexData, [], [material], { bones: list, inverseBindMatrices }, { joints, weights }, { morphs: [] })
}

/** The rig turned a quarter about Y by its root (a pose), and placed in the
 *  scene: moved, turned an eighth about Y, scaled by 2. */
function posed() {
  const m = rig()
  const pose = new Float32Array(16)
  const q = Quat.fromEuler(0, Math.PI / 2, 0)
  Mat4.fromPositionRotationScaleInto(0, 0, 0, q.x, q.y, q.z, q.w, 1, pose)
  m.setRootParent(pose)
  m.setPosition(new Vec3(3, 0, -1))
  m.setRotation(Quat.fromEuler(0, Math.PI / 4, 0))
  m.setScale(2)
  m.update(0)
  return m
}

const near = (a, b, msg) => {
  for (const k of ["x", "y", "z"]) assert.ok(Math.abs(a[k] - b[k]) < 1e-4, `${msg}: ${k} ${a[k]} vs ${b[k]}`)
}

const toWorld = (m, bone) => boneToWorld(m.getRootMatrix(), m.getBoneWorldMatrix(bone), new Float32Array(16))

test("a lamp at a bone's origin sits where the camera follow puts that bone", () => {
  const m = posed()
  // renderWithDelta's follow: bone position × scale, turned by the model, + its position
  const b = m.getBoneWorldPosition("右手首")
  b.setXYZ(b.x * m.scale, b.y * m.scale, b.z * m.scale)
  Quat.rotateVecInto(m.rotation, b, b)
  const follow = { x: b.x + m.position.x, y: b.y + m.position.y, z: b.z + m.position.z }
  const lamp = placeLight({ position: { x: 0, y: 0, z: 0 }, color: { x: 1, y: 1, z: 1 } }, toWorld(m, "右手首"))
  near(lamp.position, follow, "position")
})

test("an offset, an aim and a tube turn with the bone", () => {
  const m = posed()
  const w = toWorld(m, "右手首")
  // Bone turned 90° about Y, model 45° about Y: +X in bone space faces 135°
  // about Y in the world, scaled by 2 as a point offset and a tube.
  const c = Math.cos((3 * Math.PI) / 4), s = Math.sin((3 * Math.PI) / 4)
  const origin = placeLight({ position: { x: 0, y: 0, z: 0 } }, w).position
  const lamp = placeLight({ position: { x: 1, y: 0, z: 0 }, aim: { x: 1, y: 0, z: 0 }, tube: { x: 1, y: 0, z: 0 } }, w)
  near({ x: lamp.position.x - origin.x, y: lamp.position.y - origin.y, z: lamp.position.z - origin.z }, { x: 2 * c, y: 0, z: -2 * s }, "offset")
  near(lamp.tube, { x: 2 * c, y: 0, z: -2 * s }, "tube")
  const len = Math.hypot(lamp.aim.x, lamp.aim.y, lamp.aim.z)
  near({ x: lamp.aim.x / len, y: lamp.aim.y / len, z: lamp.aim.z / len }, { x: c, y: 0, z: -s }, "aim")
})

test("world → bone → world is exact: attaching and detaching never moves a lamp", () => {
  const m = posed()
  const w = toWorld(m, "右手首")
  const inv = new Float32Array(16)
  assert.ok(Mat4.inverseInto(w, inv))
  const world = { position: { x: 0.5, y: 14, z: -3 }, aim: { x: 0.2, y: -1, z: 0.4 }, tube: { x: 0, y: 0, z: 1.5 }, color: { x: 1, y: 0.5, z: 0.2 }, intensity: 3, angle: 40 }
  const onBone = placeLight(world, inv)
  const back = placeLight(onBone, w)
  near(back.position, world.position, "position")
  near(back.aim, world.aim, "aim")
  near(back.tube, world.tube, "tube")
  assert.equal(back.intensity, 3)
  assert.equal(back.angle, 40)
  assert.deepEqual(back.color, world.color)
})

test("a lamp without aim or tube gains neither", () => {
  const lamp = placeLight({ position: { x: 1, y: 2, z: 3 } }, Mat4.identity().values)
  assert.equal("aim" in lamp, false)
  assert.equal("tube" in lamp, false)
})

test("setLights keeps the list it was given and writes lamps resolved to the world", () => {
  const body = engine.match(/\n  setLights\([\s\S]*?\n  \}\n/)[0]
  assert.match(body, /this\.sceneLights = lights/)
  assert.match(body, /this\.writeLights\(/)
  assert.match(body, /lightInWorld/)
})

test("the frame rewrites attached lamps after the models are posed", () => {
  const frame = engine.match(/private renderWithDelta\([\s\S]*?\n  \}\n/)[0]
  const pose = frame.indexOf("this.updateInstances(deltaTime)")
  const lamps = frame.indexOf("if (this.lightsAttached && this.sceneLights) this.writeLights(")
  assert.ok(pose >= 0 && lamps > pose, "attached lamps resolve after updateInstances")
})

test("a lamp whose model or bone is not there stays at its stored values", () => {
  const fn = engine.match(/\n  lightInWorld\([\s\S]*?\n  \}\n/)[0]
  assert.match(fn, /if \(!m\) return light/)
  const mat = engine.match(/\n  private lightMatrix\([\s\S]*?\n  \}\n/)[0]
  assert.match(mat, /if \(!inst \|\| !bone\) return null/)
})
