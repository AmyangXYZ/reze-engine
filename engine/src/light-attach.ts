/**
 * A lamp carried by a bone. While attached, its `position`, `aim` and `tube`
 * are in the bone's space, and the bone's model placement goes on top:
 * world = root (position · rotation · scale) × bone world × local — the
 * composition the camera follow uses for a bone's point. The functions here
 * are the matrix half, free of any GPU, so a test can run them.
 */

type XYZ = { x: number; y: number; z: number }

/** The bone a lamp rides: a model key and a bone on its rig. */
export type LightAttach = { model: string; bone: string }

/** The placed parts of a lamp: a point and two directions. */
type Placed = { position: XYZ; aim?: XYZ; tube?: XYZ }

/** `root × bone` into `out` (column-major 4×4s): bone space to world. */
export function boneToWorld(root: ArrayLike<number>, bone: ArrayLike<number>, out: Float32Array): Float32Array {
  for (let c = 0; c < 4; c++) {
    const b0 = bone[c * 4], b1 = bone[c * 4 + 1], b2 = bone[c * 4 + 2], b3 = bone[c * 4 + 3]
    for (let r = 0; r < 4; r++) out[c * 4 + r] = root[r] * b0 + root[4 + r] * b1 + root[8 + r] * b2 + root[12 + r] * b3
  }
  return out
}

const point = (m: ArrayLike<number>, v: XYZ): XYZ => ({
  x: m[0] * v.x + m[4] * v.y + m[8] * v.z + m[12],
  y: m[1] * v.x + m[5] * v.y + m[9] * v.z + m[13],
  z: m[2] * v.x + m[6] * v.y + m[10] * v.z + m[14],
})

const direction = (m: ArrayLike<number>, v: XYZ): XYZ => ({
  x: m[0] * v.x + m[4] * v.y + m[8] * v.z,
  y: m[1] * v.x + m[5] * v.y + m[9] * v.z,
  z: m[2] * v.x + m[6] * v.y + m[10] * v.z,
})

/**
 * The lamp carried through `m`: its position as a point, its aim and tube as
 * directions (the tube keeps its length through the model's scale, so a tube
 * on a doubled figure is twice as long). Every other field is copied as is.
 */
export function placeLight<L extends Placed>(light: L, m: ArrayLike<number>): L {
  const out: L = { ...light, position: point(m, light.position) }
  if (light.aim) out.aim = direction(m, light.aim)
  if (light.tube) out.tube = direction(m, light.tube)
  return out
}
