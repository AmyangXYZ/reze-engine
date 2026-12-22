// The mirror camera, as arithmetic — pure and headlessly testable, the
// shadow-cascades precedent.
//
// A planar reflection is not a second camera aimed by hand; it is the SAME
// camera with the world reflected about the mirror's plane. Fold the reflection
// into the view matrix and everything downstream is untouched: world positions
// stay TRUE world positions, so sun, shadows and positional lights evaluate at
// the unmirrored point — which is exactly what a mirror shows, an object lit
// as it is, seen from a mirrored eye. The only other value that must mirror is
// the eye itself, because specular reads the view direction from it.
//
// The plane is carried as (n, d) with n a UNIT normal and the surface at
// n·p + d = 0 — general from the start, because a mirror standing on the floor
// is the ordinary case and a floor is only the one plane that happens to be
// horizontal. The ground is (0, 1, 0, 0).
//
// WINDING: a reflection has determinant -1, so triangle orientation flips, and
// any pipeline that culls a face culls the WRONG one in the mirror pass.
//
// This note used to claim every scene-pass pipeline culls "none". That was
// never true, and each exception cost a round of "the mirror looks broken":
//
//   ground   culls "back"  -> the floor vanished whole, and with it the grid
//                             and the received shadow, since the shadow is a
//                             layer of the ground shader
//   outline  culls "back"  -> no ink line on the reflection at all
//   eye      culls "front" -> the back of the eyeball kept, its front discarded
//
// All three now build a mirror twin with the cull answered (the ground goes to
// "none", the outline to "front", the eye to "back"). Anything ADDED to the
// scene pass with a cullMode must do the same — grep cullMode in engine.ts,
// which is the whole list.

/**
 * The debug view: the reflection target drawn over the finished frame — the
 * only way to SEE whether the mirror pass is right before anything consumes
 * it, the same instrument discipline as setIdDebug. The target is HDR linear;
 * a Reinhard fold plus a square-root keeps highlights readable without
 * involving the real view transform, which a diagnostic does not need.
 */
export const REFLECTION_DEBUG_WGSL = /* wgsl */ `
@group(0) @binding(0) var t: texture_2d<f32>;
@group(0) @binding(1) var s: sampler;

struct VSOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f, };

@vertex fn vs(@builtin(vertex_index) i: u32) -> VSOut {
  var out: VSOut;
  let x = f32(i32(i / 2u) * 4 - 1);
  let y = f32(i32(i % 2u) * 4 - 1);
  out.pos = vec4f(x, y, 0.0, 1.0);
  out.uv = vec2f(x * 0.5 + 0.5, 0.5 - y * 0.5);
  return out;
}

@fragment fn fs(in: VSOut) -> @location(0) vec4f {
  let c = textureSample(t, s, in.uv).rgb;
  return vec4f(sqrt(c / (vec3f(1.0) + c)), 1.0);
}
`

/**
 * A plane as the mirror wants it: 4 numbers, (nx, ny, nz, d), surface at
 * n·p + d = 0.
 *
 * Written into a caller-owned array rather than returned, because the engine
 * holds one per mirror and rebuilds it whenever the mirror moves — which is
 * every frame a gizmo is being dragged.
 *
 * `n` is normalized here rather than trusted: it arrives from a rotated quad's
 * basis, and a scale baked into that basis would otherwise scale `d` against
 * it and put the plane somewhere else entirely.
 */
export function planeFromPointNormal(
  px: number, py: number, pz: number,
  nx: number, ny: number, nz: number,
  out: Float32Array,
): Float32Array {
  const len = Math.hypot(nx, ny, nz) || 1
  const x = nx / len
  const y = ny / len
  const z = nz / len
  out[0] = x
  out[1] = y
  out[2] = z
  // d places the plane through the point: n·p + d = 0.
  out[3] = -(x * px + y * py + z * pz)
  return out
}

/**
 * The Householder reflection about (n, d), column-major.
 *
 *   p' = p - 2 (n·p + d) n
 */
export function reflectionAboutPlane(plane: ArrayLike<number>, out?: Float32Array): Float32Array {
  const nx = plane[0], ny = plane[1], nz = plane[2], d = plane[3]
  const m = out ?? new Float32Array(16)
  m[0] = 1 - 2 * nx * nx
  m[1] = -2 * ny * nx
  m[2] = -2 * nz * nx
  m[3] = 0
  m[4] = -2 * nx * ny
  m[5] = 1 - 2 * ny * ny
  m[6] = -2 * nz * ny
  m[7] = 0
  m[8] = -2 * nx * nz
  m[9] = -2 * ny * nz
  m[10] = 1 - 2 * nz * nz
  m[11] = 0
  m[12] = -2 * d * nx
  m[13] = -2 * d * ny
  m[14] = -2 * d * nz
  m[15] = 1
  return m
}

/** Scratch for the product below — this module is called once per mirror per
 *  frame and allocating a matrix each time is a garbage-collector visit for
 *  nothing. */
const R = new Float32Array(16)

/**
 * Fill a camera-uniform block for the mirror pass from the live one.
 *
 * Layout is the material CameraUniforms: view at 0, projection at 16, eye at
 * 32, render-target height at 35 — the same 36 floats the main camera writes,
 * copied rather than re-derived so the two cannot disagree about anything but
 * the reflection.
 *
 * view' = view × R (column-vector convention, matching `projection * view *
 * pos` in the vertex shaders); projection unchanged; eye reflected.
 */
export function buildMirrorCamera(
  camera: Float32Array,
  plane: ArrayLike<number>,
  out: Float32Array,
): Float32Array {
  reflectionAboutPlane(plane, R)
  // view × R, column-major: out.col_j = Σ_k view.col_k · R[j*4 + k].
  for (let j = 0; j < 4; j++) {
    const b0 = R[j * 4 + 0], b1 = R[j * 4 + 1], b2 = R[j * 4 + 2], b3 = R[j * 4 + 3]
    for (let r = 0; r < 4; r++) {
      out[j * 4 + r] =
        camera[0 + r] * b0 + camera[4 + r] * b1 + camera[8 + r] * b2 + camera[12 + r] * b3
    }
  }
  for (let i = 16; i < 32; i++) out[i] = camera[i]
  // The eye through the same reflection, so specular reads the mirrored view
  // direction. Written from the plane directly rather than through R: it is one
  // dot product, and going via the matrix would round-trip it through nine
  // multiplies to reach the same number.
  const nx = plane[0], ny = plane[1], nz = plane[2], d = plane[3]
  const t = 2 * (nx * camera[32] + ny * camera[33] + nz * camera[34] + d)
  out[32] = camera[32] - t * nx
  out[33] = camera[33] - t * ny
  out[34] = camera[34] - t * nz
  out[35] = camera[35]
  // The clock, unfolded: a mirrored draw of an animated material must be at the
  // same instant as the one it reflects, or the ripples disagree across the pane.
  out[36] = camera[36]
  return out
}

/**
 * Bring a mirror camera's NEAR PLANE onto the mirror, so the pass draws only
 * what stands on the viewer's side of it.
 *
 * A floor has nothing under it; a lake does — its bed, the feet of its rocks,
 * the piles of a pier — and from the folded camera those are NEARER than what
 * the water reflects, so they drew over it. Every pipeline in the pass would
 * need a clip of its own, the depth prepass included; the projection is the
 * one place they all pass through (Lengyel's oblique frustum).
 *
 * `block` is the mirror's camera uniform (view at 0, projection at 16,
 * column-major). `plane` is the world plane (normal, offset) and `side` the
 * sign of the real eye's side of it; `lift` moves the cut that far behind the
 * mirror, so what stands exactly in it is kept. Depth in the pass is then
 * measured from the mirror: right for its own depth test, and for nothing
 * that linearises it with the main projection's pair.
 */
export function clipMirrorCameraAtPlane(
  block: Float32Array,
  plane: ArrayLike<number>,
  side: number,
  lift: number,
  reversedZ: boolean,
): void {
  const v = block
  const nx = plane[0] * side, ny = plane[1] * side, nz = plane[2] * side
  const d = plane[3] * side + lift
  // The plane in the mirror camera's view space: its normal through the view's
  // rotation (orthonormal, a reflection included), its offset from a point of it.
  const cx = v[0] * nx + v[4] * ny + v[8] * nz
  const cy = v[1] * nx + v[5] * ny + v[9] * nz
  const cz = v[2] * nx + v[6] * ny + v[10] * nz
  const px = -d * nx, py = -d * ny, pz = -d * nz
  const vx = v[0] * px + v[4] * py + v[8] * pz + v[12]
  const vy = v[1] * px + v[5] * py + v[9] * pz + v[13]
  const vz = v[2] * px + v[6] * py + v[10] * pz + v[14]
  const cw = -(cx * vx + cy * vy + cz * vz)
  // The camera must be behind the cut, or there is no frustum to keep.
  if (!(cw < 0)) return
  const P = 16
  const m0 = v[P + 0], m5 = v[P + 5], m10 = v[P + 10], m14 = v[P + 14], m11 = v[P + 11]
  if (!(Math.abs(m0) > 1e-9) || !(Math.abs(m5) > 1e-9) || !(Math.abs(m11) > 1e-9)) return
  // The far plane's corner on the plane's side: where z_clip meets its far
  // value (w, or 0 in reversed depth) along the frustum's edge.
  const k = reversedZ ? 0 : 1
  const fwd = Math.sign(m11)
  const t = -m14 / (fwd * (m10 - k * m11))
  if (!(t > 0) || !Number.isFinite(t)) return
  const qx = (Math.sign(cx) * t) / m0
  const qy = (Math.sign(cy) * t) / m5
  const qz = fwd * t
  const cq = cx * qx + cy * qy + cz * qz + cw
  if (!(Math.abs(cq) > 1e-9)) return
  const a = (m11 * qz) / cq
  // Row 2 (z_clip): the near plane IS the cut. z ≥ 0 keeps a·C·p ≥ 0; in
  // reversed depth z ≤ w does, so the row is w's own minus it.
  const r = [a * cx, a * cy, a * cz, a * cw]
  if (reversedZ) {
    v[P + 2] = v[P + 3] - r[0]
    v[P + 6] = v[P + 7] - r[1]
    v[P + 10] = v[P + 11] - r[2]
    v[P + 14] = v[P + 15] - r[3]
  } else {
    v[P + 2] = r[0]
    v[P + 6] = r[1]
    v[P + 10] = r[2]
    v[P + 14] = r[3]
  }
}
