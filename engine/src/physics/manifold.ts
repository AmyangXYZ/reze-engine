// Persistent contact manifolds — the cache that makes warm starting possible.
//
// Bullet 2.75 keeps a btPersistentManifold per body pair holding up to 4 points,
// each carrying the impulse it converged to last step. At setup the solver seeds
// each row with `cp.m_appliedImpulse * m_warmstartingFactor` (0.85) and applies
// it immediately, so a resting stack starts the substep already holding roughly
// the load it needs instead of rediscovering it from zero every time.
//
// That is not a nicety here: penetration recovery rides in the contact velocity
// row as a Baumgarte term, and a row rebuilt from zero each substep overshoots
// it. Warm starting on its own was measured WORSE on this engine — but that was
// against a solver with no bias term and a position-correction pass, which is a
// different system. The two are one design in Bullet and are ported as one.
//
// Points are matched by proximity in each body's own local frame, which is what
// btPersistentManifold does — a world-space match would drift with the body.

const MAX_POINTS = 4
/** Match radius, in model units. Bullet's gContactBreakingThreshold is 0.02;
 *  ours is the contact margin, so a point that merely slid along a face is
 *  still recognised as the same point rather than dropped and rebuilt. */
const MATCH_DIST_SQ = 0.04 * 0.04

import type { Contact } from "./contact"

// One cached point is M_STRIDE doubles in `ManifoldCache.points`. Doubles, not
// floats: the impulses are read back into the solver's rows as they were
// stored.
/** Contact point in each body's local frame (lever arms are world-space and
 *  rotate with the body, so they cannot be compared across substeps). */
const M_LA = 0 // 3
const M_LB = 3 // 3
export const M_NORMAL_IMPULSE = 6
export const M_FRICTION_IMPULSE_1 = 7
export const M_FRICTION_IMPULSE_2 = 8
/** Substeps this point has survived — Bullet disables restitution past
 *  m_restingContactRestitutionThreshold (2) so resting contacts stop bouncing. */
export const M_AGE = 9
const M_STRIDE = 10

/** A pair's manifold is a slot: MAX_POINTS points side by side, the first
 *  `counts[slot]` of them live. Slots are recycled as pairs come and go, so a
 *  substep in steady state allocates nothing. */
export class ManifoldCache {
  /** Pair key → slot. */
  private pairs = new Map<number, number>()
  private capacity = 0
  points = new Float64Array(0)
  private counts = new Uint8Array(0)
  /** Marks points seen this substep; unseen ones are dropped. */
  private seen = new Uint8Array(0)
  /** Marks slots stored into this substep; untouched pairs are dropped. */
  private touched = new Uint8Array(0)
  private keys = new Int32Array(0)
  /** Slots in use, packed, and the free ones as a stack. */
  private active = new Int32Array(0)
  private activeCount = 0
  private free = new Int32Array(0)
  private freeCount = 0

  private static key(a: number, b: number): number {
    return a < b ? a * 65536 + b : b * 65536 + a
  }

  private grow(): void {
    const old = this.capacity
    const cap = old === 0 ? 64 : old * 2
    const points = new Float64Array(cap * MAX_POINTS * M_STRIDE)
    points.set(this.points)
    this.points = points
    const counts = new Uint8Array(cap); counts.set(this.counts); this.counts = counts
    const seen = new Uint8Array(cap * MAX_POINTS); seen.set(this.seen); this.seen = seen
    const touched = new Uint8Array(cap); touched.set(this.touched); this.touched = touched
    const keys = new Int32Array(cap); keys.set(this.keys); this.keys = keys
    const active = new Int32Array(cap); active.set(this.active); this.active = active
    const free = new Int32Array(cap)
    // Every old slot is in use when this runs; the new ones go on the stack,
    // lowest on top.
    for (let s = cap - 1; s >= old; s--) free[this.freeCount++] = s
    this.free = free
    this.capacity = cap
  }

  /** Look up what this contact point (`local`, in body A's frame) converged to
   *  last substep: its offset into `points`, or -1 when it is new. */
  find(a: number, b: number, local: Float32Array): number {
    const slot = this.pairs.get(ManifoldCache.key(a, b))
    if (slot === undefined) return -1
    const P = this.points
    const lax = local[0], lay = local[1], laz = local[2]
    const base = slot * MAX_POINTS * M_STRIDE
    const n = this.counts[slot]
    let best = -1
    // `+`: a module constant arrives boxed, and a running minimum seeded with
    // it would be boxed again at every improvement.
    let bestD = +MATCH_DIST_SQ
    for (let i = 0; i < n; i++) {
      const o = base + i * M_STRIDE
      const dx = P[o + M_LA] - lax, dy = P[o + M_LA + 1] - lay, dz = P[o + M_LA + 2] - laz
      const d = dx * dx + dy * dy + dz * dz
      if (d < bestD) { bestD = d; best = o }
    }
    return best
  }

  /** Record what this contact's rows converged to, at its point in each body's
   *  local frame, for the next substep to start from. */
  store(c: Contact, la: Float32Array, lb: Float32Array): void {
    const k = ManifoldCache.key(c.bodyA, c.bodyB)
    let slot = this.pairs.get(k)
    if (slot === undefined) {
      if (this.freeCount === 0) this.grow()
      slot = this.free[--this.freeCount]
      this.pairs.set(k, slot)
      this.keys[slot] = k
      this.counts[slot] = 0
      this.active[this.activeCount++] = slot
    }
    this.touched[slot] = 1
    const P = this.points
    const lax = la[0], lay = la[1], laz = la[2]
    const base = slot * MAX_POINTS * M_STRIDE
    const n = this.counts[slot]
    // Replace the nearest existing point, else append; past MAX_POINTS drop the
    // shallowest-held one so the manifold keeps the load-bearing corners.
    let best = -1
    let bestD = +MATCH_DIST_SQ
    for (let i = 0; i < n; i++) {
      const o = base + i * M_STRIDE
      const dx = P[o + M_LA] - lax, dy = P[o + M_LA + 1] - lay, dz = P[o + M_LA + 2] - laz
      const d = dx * dx + dy * dy + dz * dz
      if (d < bestD) { bestD = d; best = i }
    }
    if (best < 0) {
      if (n < MAX_POINTS) {
        best = n
        this.counts[slot] = n + 1
      } else {
        // btPersistentManifold::sortCachedPoints — when a 5th point arrives, drop
        // whichever of the 5 leaves the largest quadrilateral. Area is what keeps
        // a resting box from pivoting; dropping the shallowest instead can leave
        // four nearly-collinear points that pin position but not orientation.
        best = worstAreaIndex(P, base, lax, lay, laz)
      }
    }
    const o = base + best * M_STRIDE
    P[o + M_LA] = lax; P[o + M_LA + 1] = lay; P[o + M_LA + 2] = laz
    P[o + M_LB] = lb[0]; P[o + M_LB + 1] = lb[1]; P[o + M_LB + 2] = lb[2]
    P[o + M_NORMAL_IMPULSE] = c.appliedNormalImpulse
    P[o + M_FRICTION_IMPULSE_1] = c.appliedFrictionImpulse1
    P[o + M_FRICTION_IMPULSE_2] = c.appliedFrictionImpulse2
    P[o + M_AGE] = c.age
    this.seen[slot * MAX_POINTS + best] = 1
  }

  /** Drop every point not re-seen this substep, and every pair left empty.
   *  Without this a separated pair keeps handing back a stale impulse. */
  endStep(): void {
    const P = this.points
    const seen = this.seen
    const active = this.active
    for (let ai = 0; ai < this.activeCount; ) {
      const slot = active[ai]
      let w = 0
      if (this.touched[slot] === 1) {
        this.touched[slot] = 0
        const base = slot * MAX_POINTS * M_STRIDE
        const s0 = slot * MAX_POINTS
        const n = this.counts[slot]
        for (let i = 0; i < n; i++) {
          if (seen[s0 + i] === 0) continue
          seen[s0 + i] = 0
          if (w !== i) {
            const src = base + i * M_STRIDE, dst = base + w * M_STRIDE
            for (let f = 0; f < M_STRIDE; f++) P[dst + f] = P[src + f]
          }
          w++
        }
        this.counts[slot] = w
      }
      if (w === 0) {
        this.pairs.delete(this.keys[slot])
        this.free[this.freeCount++] = slot
        active[ai] = active[--this.activeCount]
        continue
      }
      ai++
    }
  }

  clear(): void {
    if (this.activeCount === 0) return
    this.pairs.clear()
    this.seen.fill(0)
    this.touched.fill(0)
    this.activeCount = 0
    this.freeCount = 0
    for (let s = this.capacity - 1; s >= 0; s--) this.free[this.freeCount++] = s
  }
}


/** Which of the 4 cached points (at `base` in `P`) to replace so the surviving
 *  quad keeps the most area once the new point joins it. */
function worstAreaIndex(P: Float64Array, base: number, nx: number, ny: number, nz: number): number {
  let bestIdx = 0
  let bestArea = -1
  for (let drop = 0; drop < MAX_POINTS; drop++) {
    // The quad is: the new point plus the three survivors, in order.
    const s0 = base + (drop === 0 ? 1 : 0) * M_STRIDE
    const s1 = base + (drop <= 1 ? 2 : 1) * M_STRIDE
    const s2 = base + (drop === 3 ? 2 : 3) * M_STRIDE
    // |d0 × d1| over the diagonals — Bullet's area proxy.
    const d0x = nx - P[s1 + M_LA], d0y = ny - P[s1 + M_LA + 1], d0z = nz - P[s1 + M_LA + 2]
    const d1x = P[s0 + M_LA] - P[s2 + M_LA], d1y = P[s0 + M_LA + 1] - P[s2 + M_LA + 1], d1z = P[s0 + M_LA + 2] - P[s2 + M_LA + 2]
    const cx = d0y * d1z - d0z * d1y
    const cy = d0z * d1x - d0x * d1z
    const cz = d0x * d1y - d0y * d1x
    const area = cx * cx + cy * cy + cz * cz
    if (area > bestArea) { bestArea = area; bestIdx = drop }
  }
  return bestIdx
}
