// Cloth: one material of a model simulated as a sheet over the posed body.
//
// The sheet is the material's vertices welded by position into particles, held
// to its rest shape by distance constraints along and across its edges (XPBD,
// small substeps). Each particle has a PLACE and a DRIVE toward it, from how the
// garment sits there. Cloth that hugs the body rides the body's surface: it is
// bound to the point of the skin under it and keeps its offset from it, so it
// cannot sink in. Cloth that stands off the body is free, its place where its
// own bone weights put it, and between the two the place and the pull blend. Freedom, how far a particle may leave its place,
// grows along the cloth from the part that follows. The body is the model's
// own collider materials, skinned each frame, and a particle stays on the
// outer side of the nearest point of that surface.
//
// The result goes back into the model's vertex data in BIND space (the posed
// position through the inverse of the vertex's own skin blend), so the vertex
// shader's skinning lands it where the simulation put it and every pass draws
// it with no change.

export interface ClothOptions {
  /** Solver steps per sixtieth of a second: the step is that long whatever the frame rate. */
  substeps: number
  /** Bend compliance: 0 is a board, larger folds more easily. */
  bend: number
  /** Stretch compliance: 0 is inextensible. */
  stretch: number
  /** Internal damping, 0..1: neighbours settle toward one velocity. */
  damping: number
  /** How much of its motion against the skeleton's a particle keeps each substep, 0..1. */
  follow: number
  /** Friction against the body, 0..1. */
  friction: number
  /** Distance the cloth keeps off the body, in model units. */
  thickness: number
  /** Freedom per unit of cloth between a particle and the attached part. */
  freedom: number
  /** Cloth within this distance of the body hugs it: it follows the skeleton. */
  tight: number
  /** Cloth this far off the body is loose: the skeleton does not pull it. Between the two the pull fades. */
  loose: number
  /** Gravity along Y, in model units per second squared. */
  gravity: number
  /** Whether the body pushes the cloth out: 0 switches collision off. */
  collision: number
  /** How far cloth that hugs the body gives when squeezed, 0 (buckles like loose cloth) to 1 (slackens freely). */
  slack: number
}

export const CLOTH_DEFAULTS: ClothOptions = {
  substeps: 12,
  bend: 1e-5,
  stretch: 5e-7,
  damping: 0.2,
  follow: 0.97,
  friction: 0.5,
  thickness: 0.05,
  freedom: 1,
  tight: 0.1,
  loose: 0.45,
  gravity: -98,
  collision: 1,
  slack: 0.95,
}

export interface ClothSource {
  /** The model's vertex data in bind pose: 8 floats a vertex (position, normal, uv). */
  vertices: Float32Array
  indices: Uint32Array
  /** The cloth's runs of the index buffer: one material's, or several that make one sheet. */
  cloth: readonly [start: number, count: number] | readonly (readonly [start: number, count: number])[]
  /** The runs of the materials the cloth lies on. */
  colliders: readonly (readonly [start: number, count: number])[]
  /** Four bone indices a vertex. */
  joints: Uint16Array
  /** Four weights a vertex, 0..255. */
  weights: Uint8Array
  /** Bones that physics moves: cloth weighted to them is what the rig left free. */
  dynamicBones: ReadonlySet<number>
  /** Each bone's parent, -1 for a root. */
  parents: Int32Array | readonly number[]
}

const STRIDE = 8
export const REACH = 0.9
export const DEEP = 0.25
export const VEL_DAMP = 0.995
/** A frame longer than this is not simulated across. */
export const MAX_DT = 1 / 10
/** A pose that moves the sheet this far in one frame is a cut, not motion. */
export const JUMP = 3
/** The most a thick garment's two sheets are apart: 8 mm. */
const THICK_REACH = 0.1
/** How near the sheet a loose piece is to go with it: 1.6 cm. */
const FOLLOW_REACH = 0.2
/** Body vertices spread evenly over the surface: where a particle's search for the surface restarts. */
export const MARKS = 96
/** The most a frame simulates, in sixtieths of a second: a slower frame's cloth runs slow. */
export const MAX_STEPS = 2

export class ClothSim {
  readonly options: ClothOptions
  /** Runs of consecutive vertex indices the cloth owns: [first, count] pairs. */
  readonly runs: number[] = []
  readonly particleCount: number

  private readonly joints: Uint16Array
  private readonly weights: Uint8Array
  private readonly bind: Float32Array

  // render vertices and the particle each one is
  private readonly verts: Int32Array
  private readonly vertParticle: Int32Array
  /** How far along its particle's normal each vertex is drawn: the outer sheet of a thick garment. */
  private readonly lift: Float32Array
  /** A loose piece's particles: the three sheet particles each is drawn from (-1: its own place), */
  private readonly followTri: Int32Array
  /** and where against them, five numbers a particle: see followSheet. */
  private readonly followW: Float32Array
  private readonly rep: Int32Array
  private readonly tris: Int32Array
  private readonly normalSign: number

  // constraints, stretch first then bend
  private conA: Int32Array
  private conB: Int32Array
  private conLen: Float64Array
  private stretchCount: number
  /** Stretch edges for the internal damping: all of them, attached ends included. */
  private readonly edgeA: Int32Array
  private readonly edgeB: Int32Array
  private frame = 0
  private readonly adjCount: Float32Array

  private readonly maxDist: Float64Array
  /** 0..1 pull toward the skeleton's place per frame; 1 is a particle that rides it. */
  private readonly drive: Float32Array
  private readonly driveStep: Float32Array
  private driveSteps = 0

  // particle state
  private readonly x: Float64Array
  private readonly prev: Float64Array
  private readonly vel: Float64Array
  private readonly target0: Float64Array
  private readonly target1: Float64Array
  private readonly tgt: Float64Array
  private readonly visc: Float64Array
  private readonly nor: Float64Array
  private started = false
  private clock = 0

  // the body
  private readonly cRep: Int32Array
  private readonly cTris: Int32Array
  private readonly vtStart: Int32Array
  private readonly vtList: Int32Array
  private sPos: Float64Array
  private sNor: Float64Array
  private sPos0: Float64Array
  private sNor0: Float64Array
  private readonly near: Int32Array
  private readonly near0: Int32Array
  /** MARKS body vertices, each the farthest from those before it. */
  private readonly marks: Uint32Array
  private readonly planeA: Float64Array
  private readonly planeB: Float64Array
  private readonly plane: Float64Array
  private readonly planeV: Float64Array
  private readonly hasPlane: Uint8Array
  private havePrevBody = false
  // each particle's binding to the body's surface at rest: the triangle, the
  // point on it, and the offset from that point in the surface's own frame
  private readonly bindTri: Int32Array
  private readonly bindW: Float32Array
  private readonly bindOff: Float32Array
  private readonly bary = new Float64Array(3)

  constructor(src: ClothSource, options: Partial<ClothOptions> = {}) {
    this.options = { ...CLOTH_DEFAULTS, ...options }
    const { vertices, indices, joints, weights } = src
    this.joints = joints
    this.weights = weights
    this.bind = vertices.slice()
    const bind = this.bind

    // ── particles: the material's vertices welded by position ──
    // one material's run of the index buffer, or several: together they are one sheet
    const ranges = (typeof src.cloth[0] === "number" ? [src.cloth] : src.cloth) as readonly (readonly [number, number])[]
    const seen = new Map<number, number>()
    const weld = new Map<string, number>()
    const verts: number[] = []
    const vertParticle: number[] = []
    const rep: number[] = []
    for (const [cStart, cCount] of ranges)
     for (let i = cStart; i < cStart + cCount; i++) {
      const v = indices[i]
      if (seen.has(v)) continue
      const k = `${bind[v * STRIDE].toFixed(4)},${bind[v * STRIDE + 1].toFixed(4)},${bind[v * STRIDE + 2].toFixed(4)}`
      let p = weld.get(k)
      if (p === undefined) {
        p = rep.length
        weld.set(k, p)
        rep.push(v)
      }
      seen.set(v, p)
      verts.push(v)
      vertParticle.push(p)
    }
    // A garment exported with thickness is two sheets a hair apart, joined at
    // the hems. The inner one is simulated; the outer one's vertices take the
    // inner particle across from them, and are drawn that far off it.
    const lift = new Float32Array(verts.length)
    const outerVert = new Set<number>()
    /** Inner particles with an outer vertex across from them. */
    const led = new Set<number>()
    {
      const twin = outerLayer(bind, rep, verts, vertParticle, indices, ranges, src.colliders)
      if (twin) {
        const renumber = new Int32Array(rep.length).fill(-1)
        const kept: number[] = []
        for (let q = 0; q < rep.length; q++) if (twin.leader[q] < 0) { renumber[q] = kept.length; kept.push(rep[q]) }
        for (let i = 0; i < verts.length; i++) {
          const q = vertParticle[i]
          const lead = twin.leader[q]
          if (lead >= 0) lift[i] = twin.lift[q]
          vertParticle[i] = renumber[lead >= 0 ? lead : q]
          seen.set(verts[i], vertParticle[i])
          if (lift[i] !== 0) {
            outerVert.add(verts[i])
            led.add(vertParticle[i])
          }
        }
        rep.length = kept.length
        for (let q = 0; q < kept.length; q++) rep[q] = kept[q]
      }
    }
    this.lift = lift
    const P = rep.length
    this.particleCount = P
    this.verts = Int32Array.from(verts)
    this.vertParticle = Int32Array.from(vertParticle)
    this.rep = Int32Array.from(rep)
    const sorted = [...verts].sort((a, b) => a - b)
    for (let i = 0; i < sorted.length; ) {
      let j = i
      while (j + 1 < sorted.length && sorted[j + 1] === sorted[j] + 1) j++
      this.runs.push(sorted[i], j - i + 1)
      i = j + 1
    }

    // The inner sheet of a thick garment: what its led particles reach through
    // triangles with no outer corner. Trim sewn only to the outside is past it.
    const group = Int32Array.from({ length: P }, (_, p) => p)
    const root = (p: number) => {
      while (group[p] !== p) p = group[p] = group[group[p]]
      return p
    }
    if (led.size)
      for (const [cStart, cCount] of ranges)
        for (let i = cStart; i + 2 < cStart + cCount; i += 3) {
          if (outerVert.has(indices[i]) || outerVert.has(indices[i + 1]) || outerVert.has(indices[i + 2])) continue
          const a = root(seen.get(indices[i])!)
          group[root(seen.get(indices[i + 1])!)] = a
          group[root(seen.get(indices[i + 2])!)] = a
        }
    const innerRoots = new Set<number>()
    for (const p of led) innerRoots.add(root(p))
    const inner = (p: number) => innerRoots.has(root(p))
    const tris: number[] = []
    for (const [cStart, cCount] of ranges)
     for (let i = cStart; i + 2 < cStart + cCount; i += 3) {
      const a = seen.get(indices[i])!
      const b = seen.get(indices[i + 1])!
      const c = seen.get(indices[i + 2])!
      // The outer sheet's triangles, and the hems joining it to the inner one,
      // are drawn only. One that joins it to something else (trim sewn on the
      // outside) is the sheet's: its outer corners are the particles across.
      const oa = outerVert.has(indices[i])
      const ob = outerVert.has(indices[i + 1])
      const oc = outerVert.has(indices[i + 2])
      if ((oa || ob || oc) && (oa || inner(a)) && (ob || inner(b)) && (oc || inner(c))) continue
      if (a !== b && b !== c && a !== c) tris.push(a, b, c)
    }
    this.tris = Int32Array.from(tris)

    const rest = new Float64Array(P * 3)
    for (let p = 0; p < P; p++) for (let k = 0; k < 3; k++) rest[p * 3 + k] = bind[rep[p] * STRIDE + k]
    const dist = (a: number, b: number) => Math.hypot(rest[a * 3] - rest[b * 3], rest[a * 3 + 1] - rest[b * 3 + 1], rest[a * 3 + 2] - rest[b * 3 + 2])

    // ── constraints: every edge, and across every edge shared by two triangles ──
    const edgeOpp = new Map<number, number[]>()
    for (let t = 0; t < tris.length; t += 3)
      for (let e = 0; e < 3; e++) {
        const a = tris[t + e]
        const b = tris[t + ((e + 1) % 3)]
        const k = a < b ? a * P + b : b * P + a
        let list = edgeOpp.get(k)
        if (!list) edgeOpp.set(k, (list = []))
        list.push(tris[t + ((e + 2) % 3)])
      }
    const sA: number[] = []
    const sB: number[] = []
    const bA: number[] = []
    const bB: number[] = []
    for (const [k, opp] of edgeOpp) {
      sA.push(Math.floor(k / P))
      sB.push(k % P)
      if (opp.length === 2 && opp[0] !== opp[1]) {
        bA.push(opp[0])
        bB.push(opp[1])
      }
    }
    this.stretchCount = sA.length
    this.conA = Int32Array.from([...sA, ...bA])
    this.conB = Int32Array.from([...sB, ...bB])
    this.conLen = new Float64Array(this.conA.length)
    for (let i = 0; i < this.conA.length; i++) this.conLen[i] = dist(this.conA[i], this.conB[i])
    this.edgeA = Int32Array.from(sA)
    this.edgeB = Int32Array.from(sB)
    this.adjCount = new Float32Array(P)
    for (let i = 0; i < this.stretchCount; i++) {
      this.adjCount[this.conA[i]]++
      this.adjCount[this.conB[i]]++
    }

    // which side the material's own normals take the triangles' to be
    {
      const n = new Float64Array(P * 3)
      this.triangleNormals(rest, n)
      let dot = 0
      for (let i = 0; i < verts.length; i++) {
        if (lift[i] !== 0) continue
        const v = verts[i] * STRIDE
        const p = vertParticle[i] * 3
        dot += n[p] * bind[v + 3] + n[p + 1] * bind[v + 4] + n[p + 2] * bind[v + 5]
      }
      this.normalSign = dot < 0 ? -1 : 1
    }

    // ── the body: the collider materials' vertices, welded ──
    const cWeld = new Map<string, number>()
    const cIdx = new Map<number, number>()
    const cRep: number[] = []
    const cTris: number[] = []
    for (const [start, count] of src.colliders) {
      for (let i = start; i + 2 < start + count; i += 3) {
        const t: number[] = []
        for (let e = 0; e < 3; e++) {
          const v = indices[i + e]
          let c = cIdx.get(v)
          if (c === undefined) {
            const k = `${bind[v * STRIDE].toFixed(4)},${bind[v * STRIDE + 1].toFixed(4)},${bind[v * STRIDE + 2].toFixed(4)}`
            c = cWeld.get(k)
            if (c === undefined) {
              c = cRep.length
              cWeld.set(k, c)
              cRep.push(v)
            }
            cIdx.set(v, c)
          }
          t.push(c)
        }
        if (t[0] !== t[1] && t[1] !== t[2] && t[0] !== t[2]) cTris.push(t[0], t[1], t[2])
      }
    }
    const S = cRep.length
    this.cRep = Int32Array.from(cRep)
    this.cTris = Int32Array.from(cTris)
    this.vtStart = new Int32Array(S + 1)
    for (let t = 0; t < cTris.length; t++) this.vtStart[cTris[t] + 1]++
    for (let i = 0; i < S; i++) this.vtStart[i + 1] += this.vtStart[i]
    this.vtList = new Int32Array(cTris.length)
    {
      const fill = new Int32Array(S)
      for (let t = 0; t < cTris.length; t += 3)
        for (let e = 0; e < 3; e++) {
          const v = cTris[t + e]
          this.vtList[this.vtStart[v] + fill[v]++] = t
        }
    }
    this.sPos = new Float64Array(S * 3)
    this.sNor = new Float64Array(S * 3)
    this.sPos0 = new Float64Array(S * 3)
    this.sNor0 = new Float64Array(S * 3)

    // ── how far each particle sits off the body at rest, and the body vertex nearest it ──
    const off = new Float64Array(P)
    this.near0 = new Int32Array(P).fill(-1)
    const rest0 = new Float64Array(S * 3)
    for (let i = 0; i < S; i++) for (let k = 0; k < 3; k++) rest0[i * 3 + k] = bind[cRep[i] * STRIDE + k]
    this.marks = new Uint32Array(MARKS)
    {
      const far = new Float64Array(S).fill(Infinity)
      let at = 0
      for (let m = 0; m < MARKS; m++) {
        this.marks[m] = at
        const a = cRep[at] * STRIDE
        let next = at
        let most = 0
        for (let i = 0; i < S; i++) {
          const v = cRep[i] * STRIDE
          const d = (bind[v] - bind[a]) ** 2 + (bind[v + 1] - bind[a + 1]) ** 2 + (bind[v + 2] - bind[a + 2]) ** 2
          if (d < far[i]) far[i] = d
          if (far[i] > most) {
            most = far[i]
            next = i
          }
        }
        at = next
      }
    }
    const restN = new Float64Array(S * 3)
    this.surfaceNormals(rest0, restN)
    this.bindTri = new Int32Array(P).fill(-1)
    this.bindW = new Float32Array(P * 3)
    this.bindOff = new Float32Array(P * 3)
    const frame = new Float64Array(12)
    // the body's vertices in a grid, so the nearest is found ring by ring
    const CELL = 0.5
    const bodyCell = (i: number, j: number, k: number) => (Math.imul(i, 73856093) ^ Math.imul(j, 19349663) ^ Math.imul(k, 83492791)) | 0
    const bodyGrid = new Map<number, number[]>()
    for (let i = 0; i < S; i++) {
      const key = bodyCell(Math.floor(rest0[i * 3] / CELL), Math.floor(rest0[i * 3 + 1] / CELL), Math.floor(rest0[i * 3 + 2] / CELL))
      let list = bodyGrid.get(key)
      if (!list) bodyGrid.set(key, (list = []))
      list.push(i)
    }
    for (let p = 0; p < P; p++) {
      let best = Infinity
      let bi = -1
      const px = rest[p * 3]
      const py = rest[p * 3 + 1]
      const pz = rest[p * 3 + 2]
      const ci = Math.floor(px / CELL)
      const cj = Math.floor(py / CELL)
      const ck = Math.floor(pz / CELL)
      // Ring r holds nothing nearer than (r - 1) cells, so the search ends
      // once the best found is nearer than the next ring can be.
      for (let r = 0; r <= 48 && (bi < 0 || best > ((r - 1) * CELL) ** 2); r++)
        for (let i = -r; i <= r; i++)
          for (let j = -r; j <= r; j++) {
            const edge = Math.abs(i) === r || Math.abs(j) === r
            for (let k = -r; k <= r; k += edge || r === 0 ? 1 : 2 * r) {
              const list = bodyGrid.get(bodyCell(ci + i, cj + j, ck + k))
              if (!list) continue
              for (const q of list) {
                const d = (rest0[q * 3] - px) ** 2 + (rest0[q * 3 + 1] - py) ** 2 + (rest0[q * 3 + 2] - pz) ** 2
                if (d < best || (d === best && q < bi)) {
                  best = d
                  bi = q
                }
              }
            }
          }
      if (bi < 0)
        for (let i = 0; i < S; i++) {
          const d = (rest0[i * 3] - px) ** 2 + (rest0[i * 3 + 1] - py) ** 2 + (rest0[i * 3 + 2] - pz) ** 2
          if (d < best) {
            best = d
            bi = i
          }
        }
      this.near0[p] = bi
      // to the surface itself: the nearest point of the triangles at that vertex
      for (let j = this.vtStart[bi]; j < this.vtStart[bi + 1]; j++) {
        const tri = this.vtList[j]
        let d = 0
        this.closest(rest0, cTris[tri] * 3, cTris[tri + 1] * 3, cTris[tri + 2] * 3, px, py, pz)
        for (let k = 0; k < 3; k++) {
          const q = rest0[cTris[tri] * 3 + k] * this.bary[0] + rest0[cTris[tri + 1] * 3 + k] * this.bary[1] + rest0[cTris[tri + 2] * 3 + k] * this.bary[2]
          d += (q - rest[p * 3 + k]) ** 2
        }
        if (d < best) {
          best = d
          this.bindTri[p] = tri
          for (let k = 0; k < 3; k++) this.bindW[p * 3 + k] = this.bary[k]
        }
      }
      off[p] = Math.sqrt(best)
      if (this.bindTri[p] >= 0) {
        this.surfaceFrame(rest0, restN, this.bindTri[p], this.bindW, p * 3, frame)
        const dx = px - frame[0]
        const dy = py - frame[1]
        const dz = pz - frame[2]
        for (let k = 0; k < 3; k++) this.bindOff[p * 3 + k] = dx * frame[3 + k * 3] + dy * frame[4 + k * 3] + dz * frame[5 + k * 3]
      }
    }
    this.near = this.near0.slice()

    // ── what is attached ──
    // A garment rigged the MMD way says it itself: its vertices on physics bones
    // are free and the rest is attached. Otherwise the part lying tightest on
    // the body is attached.
    // A physics bone the body is weighted to as well is flesh, and cloth lying
    // on it is not thereby free.
    const flesh = new Set<number>()
    for (let i = 0; i < S; i++) for (let k = 0; k < 4; k++) if (weights[cRep[i] * 4 + k]) flesh.add(joints[cRep[i] * 4 + k])
    const physW = new Float64Array(P)
    for (let p = 0; p < P; p++) {
      const v = rep[p]
      for (let k = 0; k < 4; k++) {
        const j = joints[v * 4 + k]
        if (src.dynamicBones.has(j) && !flesh.has(j)) physW[p] += weights[v * 4 + k] / 255
      }
    }
    let onPhysics = 0
    for (let p = 0; p < P; p++) if (physW[p] > 0.5) onPhysics++
    this.drive = new Float32Array(P)
    this.driveStep = new Float32Array(P)
    if (onPhysics > P * 0.05) {
      for (let p = 0; p < P; p++) this.drive[p] = physW[p] > 0.05 ? 0 : 1
    } else {
      // smoothed along the cloth, so the part that follows is whole regions
      const nb: number[][] = Array.from({ length: P }, () => [])
      for (let i = 0; i < this.stretchCount; i++) {
        nb[this.conA[i]].push(this.conB[i])
        nb[this.conB[i]].push(this.conA[i])
      }
      const next = new Float64Array(P)
      for (let it = 0; it < 6; it++) {
        for (let p = 0; p < P; p++) {
          let t = off[p]
          for (const q of nb[p]) t += off[q]
          next[p] = t / (nb[p].length + 1)
        }
        off.set(next)
      }
      // Hugging is close AND lying along the surface. Cloth that bridges a
      // hollow (across the gap between the thighs, under an arm) is near skin
      // that faces another way, and it is free to span it.
      const cn = new Float64Array(P * 3)
      this.triangleNormals(rest, cn)
      const along = new Float64Array(P)
      for (let p = 0; p < P; p++) {
        if (this.bindTri[p] < 0) continue
        this.surfaceFrame(rest0, restN, this.bindTri[p], this.bindW, p * 3, frame)
        const l = Math.hypot(cn[p * 3], cn[p * 3 + 1], cn[p * 3 + 2]) || 1
        along[p] = Math.abs(cn[p * 3] * frame[3] + cn[p * 3 + 1] * frame[4] + cn[p * 3 + 2] * frame[5]) / l
      }
      for (let it = 0; it < 3; it++) {
        for (let p = 0; p < P; p++) {
          let t = along[p]
          for (const q of nb[p]) t += along[q]
          next[p] = t / (nb[p].length + 1)
        }
        along.set(next)
      }
      const { tight, loose } = this.options
      for (let p = 0; p < P; p++) {
        const u = Math.min(1, Math.max(0, (off[p] - tight) / Math.max(loose - tight, 1e-6)))
        const a = Math.min(1, Math.max(0, (along[p] - 0.75) / 0.2))
        this.drive[p] = (1 - u * u * (3 - 2 * u)) * a * a * (3 - 2 * a)
      }

      // Cloth around ONE limb rides it: a sleeve, a trouser leg, the trunk's own
      // cover. Cloth around TWO limbs at once is a skirt: it cannot ride both,
      // since they move against each other, so it is free and slides over them,
      // hung from the cloth above.
      //
      // A trunk bone is one with two or more child branches the body is
      // weighted to; a limb is a branch below the trunk, named by its top bone.
      const nBones = src.parents.length
      const bodyWeighted = new Uint8Array(nBones)
      for (let i = 0; i < S; i++) for (let k = 0; k < 4; k++) if (weights[cRep[i] * 4 + k] > 25) bodyWeighted[joints[cRep[i] * 4 + k]] = 1
      const subtree = new Uint8Array(nBones)
      for (let b = 0; b < nBones; b++) {
        if (!bodyWeighted[b]) continue
        for (let a = b; a >= 0 && !subtree[a]; a = src.parents[a]) subtree[a] = 1
      }
      const branches = new Uint8Array(nBones)
      for (let b = 0; b < nBones; b++) if (subtree[b] && src.parents[b] >= 0 && branches[src.parents[b]] < 2) branches[src.parents[b]]++
      const isTrunk = new Uint8Array(nBones)
      for (let b = 0; b < nBones; b++) {
        if (branches[b] < 2) continue
        for (let a = b; a >= 0 && !isTrunk[a]; a = src.parents[a]) isTrunk[a] = 1
      }
      const limbOf = new Int32Array(nBones).fill(-1)
      for (let b = 0; b < nBones; b++) {
        if (isTrunk[b]) continue
        let top = b
        while (src.parents[top] >= 0 && !isTrunk[src.parents[top]]) top = src.parents[top]
        limbOf[b] = top
      }
      // the limb each particle's bound point of the body belongs to, -1 on the trunk
      const limb = new Int32Array(P).fill(-1)
      const vote = new Map<number, number>()
      for (let p = 0; p < P; p++) {
        const tri = this.bindTri[p]
        if (tri < 0) continue
        vote.clear()
        for (let e = 0; e < 3; e++) {
          const v = cRep[cTris[tri + e]]
          for (let k = 0; k < 4; k++) {
            const w = weights[v * 4 + k] * this.bindW[p * 3 + e]
            if (w > 0) vote.set(joints[v * 4 + k], (vote.get(joints[v * 4 + k]) ?? 0) + w)
          }
        }
        let best = -1
        let bw = 0
        for (const [b, w] of vote) if (w > bw) { bw = w; best = b }
        if (best >= 0) limb[p] = limbOf[best]
      }
      // pieces of limb-bound cloth, joined along its edges; one holding two limbs is a skirt
      const piece = new Int32Array(P).fill(-1)
      for (let seed = 0; seed < P; seed++) {
        if (limb[seed] < 0 || piece[seed] >= 0) continue
        const members = [seed]
        piece[seed] = seed
        let two = false
        for (let i = 0; i < members.length; i++) {
          const p = members[i]
          if (limb[p] !== limb[seed]) two = true
          for (const q of nb[p]) if (limb[q] >= 0 && piece[q] < 0) { piece[q] = seed; members.push(q) }
        }
        if (two) for (const p of members) this.drive[p] = 0
      }
    }
    const isAttached = new Uint8Array(P)
    let riding = 0
    for (let p = 0; p < P; p++) if (this.drive[p] >= 0.999) { isAttached[p] = 1; riding++ }
    // a garment that hugs the body nowhere still hangs from somewhere: its nearest twentieth
    if (!riding) {
      const order = Float64Array.from(off).sort()
      const at = order[Math.min(P - 1, Math.floor(P * 0.05))]
      for (let p = 0; p < P; p++) if (off[p] <= at) { isAttached[p] = 1; this.drive[p] = 1 }
    }
    // freedom: the path along the cloth from the part that rides the skeleton
    const path = new Float64Array(P).fill(Infinity)
    for (let p = 0; p < P; p++) if (isAttached[p]) path[p] = 0
    for (let changed = true; changed; ) {
      changed = false
      for (let i = 0; i < this.stretchCount; i++) {
        const a = this.conA[i]
        const b = this.conB[i]
        const len = this.conLen[i]
        if (path[a] + len < path[b] - 1e-9) {
          path[b] = path[a] + len
          changed = true
        }
        if (path[b] + len < path[a] - 1e-9) {
          path[a] = path[b] + len
          changed = true
        }
      }
    }
    this.maxDist = new Float64Array(P)
    for (let p = 0; p < P; p++) this.maxDist[p] = Number.isFinite(path[p]) ? this.options.freedom * path[p] : 0

    // Loose pieces: stitching, bows and trim that are their own meshes, joined
    // to nothing that rides the body. One that touches the sheet goes with it:
    // each of its particles is drawn from the sheet triangle nearest it.
    {
      const follow = followSheet(rest, this.tris, path)
      this.followTri = follow.tri
      this.followW = follow.w
    }

    // a constraint between two attached particles has nothing to move
    {
      const keep: number[] = []
      for (let c = 0; c < this.conA.length; c++) if (this.maxDist[this.conA[c]] !== 0 || this.maxDist[this.conB[c]] !== 0) keep.push(c)
      let stretch = 0
      for (const c of keep) if (c < this.stretchCount) stretch++
      this.conA = Int32Array.from(keep, (c) => this.conA[c])
      this.conB = Int32Array.from(keep, (c) => this.conB[c])
      this.conLen = Float64Array.from(keep, (c) => this.conLen[c])
      this.stretchCount = stretch
    }

    this.x = new Float64Array(P * 3)
    this.prev = new Float64Array(P * 3)
    this.vel = new Float64Array(P * 3)
    this.target0 = new Float64Array(P * 3)
    this.target1 = new Float64Array(P * 3)
    this.tgt = new Float64Array(P * 3)
    this.visc = new Float64Array(P * 3)
    this.nor = new Float64Array(P * 3)
    this.planeA = new Float64Array(P * 6)
    this.planeB = new Float64Array(P * 6)
    this.plane = new Float64Array(P * 6)
    this.planeV = new Float64Array(P * 3)
    this.hasPlane = new Uint8Array(P)
  }

  /** The sheet's tables, as built: what the compute solver (cloth-gpu.ts) is made from. */
  get tables() {
    return {
      bind: this.bind,
      joints: this.joints,
      weights: this.weights,
      verts: this.verts,
      vertParticle: this.vertParticle,
      lift: this.lift,
      followTri: this.followTri,
      followW: this.followW,
      rep: this.rep,
      tris: this.tris,
      normalSign: this.normalSign,
      conA: this.conA,
      conB: this.conB,
      conLen: this.conLen,
      stretchCount: this.stretchCount,
      edgeA: this.edgeA,
      edgeB: this.edgeB,
      adjCount: this.adjCount,
      maxDist: this.maxDist,
      drive: this.drive,
      cRep: this.cRep,
      cTris: this.cTris,
      vtStart: this.vtStart,
      vtList: this.vtList,
      near0: this.near0,
      marks: this.marks,
      bindTri: this.bindTri,
      bindW: this.bindW,
      bindOff: this.bindOff,
    }
  }

  /** How the sheet is divided: particles that ride the skeleton, are pulled toward it, or are free. */
  get info(): { particles: number; riding: number; driven: number; free: number } {
    let riding = 0
    let driven = 0
    let free = 0
    for (let p = 0; p < this.particleCount; p++) {
      if (this.maxDist[p] === 0) riding++
      else if (this.drive[p] > 0.001) driven++
      else free++
    }
    return { particles: this.particleCount, riding, driven, free }
  }

  /** Where the skeleton puts a vertex: its bind position through its skin blend. */
  private skinPoint(skin: Float32Array, v: number, out: Float64Array, o: number): void {
    const b = this.bind
    const px = b[v * STRIDE]
    const py = b[v * STRIDE + 1]
    const pz = b[v * STRIDE + 2]
    let x = 0
    let y = 0
    let z = 0
    for (let k = 0; k < 4; k++) {
      const wi = this.weights[v * 4 + k]
      if (!wi) continue
      const w = wi / 255
      const m = this.joints[v * 4 + k] * 16
      x += (skin[m] * px + skin[m + 4] * py + skin[m + 8] * pz + skin[m + 12]) * w
      y += (skin[m + 1] * px + skin[m + 5] * py + skin[m + 9] * pz + skin[m + 13]) * w
      z += (skin[m + 2] * px + skin[m + 6] * py + skin[m + 10] * pz + skin[m + 14]) * w
    }
    out[o] = x
    out[o + 1] = y
    out[o + 2] = z
  }

  private triangleNormals(pos: Float64Array, out: Float64Array): void {
    out.fill(0)
    const t = this.tris
    for (let i = 0; i < t.length; i += 3) {
      const a = t[i] * 3
      const b = t[i + 1] * 3
      const c = t[i + 2] * 3
      const ux = pos[b] - pos[a]
      const uy = pos[b + 1] - pos[a + 1]
      const uz = pos[b + 2] - pos[a + 2]
      const vx = pos[c] - pos[a]
      const vy = pos[c + 1] - pos[a + 1]
      const vz = pos[c + 2] - pos[a + 2]
      const nx = uy * vz - uz * vy
      const ny = uz * vx - ux * vz
      const nz = ux * vy - uy * vx
      out[a] += nx; out[a + 1] += ny; out[a + 2] += nz
      out[b] += nx; out[b + 1] += ny; out[b + 2] += nz
      out[c] += nx; out[c + 1] += ny; out[c + 2] += nz
    }
  }

  /** Vertex normals of the body's surface at `pos`. */
  private surfaceNormals(pos: Float64Array, out: Float64Array): void {
    out.fill(0)
    const t = this.cTris
    for (let i = 0; i < t.length; i += 3) {
      const a = t[i] * 3
      const b = t[i + 1] * 3
      const c = t[i + 2] * 3
      const ux = pos[b] - pos[a]
      const uy = pos[b + 1] - pos[a + 1]
      const uz = pos[b + 2] - pos[a + 2]
      const vx = pos[c] - pos[a]
      const vy = pos[c + 1] - pos[a + 1]
      const vz = pos[c + 2] - pos[a + 2]
      const nx = uy * vz - uz * vy
      const ny = uz * vx - ux * vz
      const nz = ux * vy - uy * vx
      out[a] += nx; out[a + 1] += ny; out[a + 2] += nz
      out[b] += nx; out[b + 1] += ny; out[b + 2] += nz
      out[c] += nx; out[c + 1] += ny; out[c + 2] += nz
    }
    for (let i = 0; i < out.length; i += 3) {
      const l = Math.hypot(out[i], out[i + 1], out[i + 2]) || 1
      out[i] /= l
      out[i + 1] /= l
      out[i + 2] /= l
    }
  }

  /**
   * The surface's frame at a bound point: into `f` the point (0..2), then the
   * normal, a tangent along the triangle's first edge, and their cross (3..11).
   */
  private surfaceFrame(pos: Float64Array, nor: Float64Array, tri: number, w: Float32Array, wo: number, f: Float64Array): void {
    const t = this.cTris
    const a = t[tri] * 3
    const b = t[tri + 1] * 3
    const c = t[tri + 2] * 3
    const w0 = w[wo]
    const w1 = w[wo + 1]
    const w2 = w[wo + 2]
    let nx = nor[a] * w0 + nor[b] * w1 + nor[c] * w2
    let ny = nor[a + 1] * w0 + nor[b + 1] * w1 + nor[c + 1] * w2
    let nz = nor[a + 2] * w0 + nor[b + 2] * w1 + nor[c + 2] * w2
    let l = Math.hypot(nx, ny, nz) || 1
    nx /= l; ny /= l; nz /= l
    let tx = pos[b] - pos[a]
    let ty = pos[b + 1] - pos[a + 1]
    let tz = pos[b + 2] - pos[a + 2]
    const d = tx * nx + ty * ny + tz * nz
    tx -= nx * d; ty -= ny * d; tz -= nz * d
    l = Math.hypot(tx, ty, tz) || 1
    tx /= l; ty /= l; tz /= l
    f[0] = pos[a] * w0 + pos[b] * w1 + pos[c] * w2
    f[1] = pos[a + 1] * w0 + pos[b + 1] * w1 + pos[c + 1] * w2
    f[2] = pos[a + 2] * w0 + pos[b + 2] * w1 + pos[c + 2] * w2
    f[3] = nx; f[4] = ny; f[5] = nz
    f[6] = tx; f[7] = ty; f[8] = tz
    f[9] = ny * tz - nz * ty
    f[10] = nz * tx - nx * tz
    f[11] = nx * ty - ny * tx
  }
  private readonly frameScratch = new Float64Array(12)

  /**
   * Every particle's place at this pose, into `out`: on the body's surface by
   * its binding, where its own bone weights put it, or between, by its drive.
   * The body must be posed first.
   */
  private places(skin: Float32Array, out: Float64Array): void {
    const P = this.particleCount
    const f = this.frameScratch
    const off = this.bindOff
    for (let p = 0; p < P; p++) {
      const i = p * 3
      const k = this.drive[p]
      if (k < 0.999 || this.bindTri[p] < 0) this.skinPoint(skin, this.rep[p], out, i)
      if (k <= 0.001 || this.bindTri[p] < 0) continue
      this.surfaceFrame(this.sPos, this.sNor, this.bindTri[p], this.bindW, i, f)
      const sx = f[0] + f[3] * off[i] + f[6] * off[i + 1] + f[9] * off[i + 2]
      const sy = f[1] + f[4] * off[i] + f[7] * off[i + 1] + f[10] * off[i + 2]
      const sz = f[2] + f[5] * off[i] + f[8] * off[i + 1] + f[11] * off[i + 2]
      if (k >= 0.999) {
        out[i] = sx
        out[i + 1] = sy
        out[i + 2] = sz
      } else {
        out[i] += (sx - out[i]) * k
        out[i + 1] += (sy - out[i + 1]) * k
        out[i + 2] += (sz - out[i + 2]) * k
      }
    }
  }

  /** The body where this pose puts it; the last pose's is kept beside it. */
  private poseBody(skin: Float32Array): void {
    const p0 = this.sPos0
    const n0 = this.sNor0
    this.sPos0 = this.sPos
    this.sNor0 = this.sNor
    this.sPos = p0
    this.sNor = n0
    const sPos = this.sPos
    const sNor = this.sNor
    const S = this.cRep.length
    for (let i = 0; i < S; i++) this.skinPoint(skin, this.cRep[i], sPos, i * 3)
    sNor.fill(0)
    const t = this.cTris
    for (let i = 0; i < t.length; i += 3) {
      const a = t[i] * 3
      const b = t[i + 1] * 3
      const c = t[i + 2] * 3
      const ux = sPos[b] - sPos[a]
      const uy = sPos[b + 1] - sPos[a + 1]
      const uz = sPos[b + 2] - sPos[a + 2]
      const vx = sPos[c] - sPos[a]
      const vy = sPos[c + 1] - sPos[a + 1]
      const vz = sPos[c + 2] - sPos[a + 2]
      const nx = uy * vz - uz * vy
      const ny = uz * vx - ux * vz
      const nz = ux * vy - uy * vx
      sNor[a] += nx; sNor[a + 1] += ny; sNor[a + 2] += nz
      sNor[b] += nx; sNor[b + 1] += ny; sNor[b + 2] += nz
      sNor[c] += nx; sNor[c + 1] += ny; sNor[c + 2] += nz
    }
    for (let i = 0; i < S; i++) {
      const l = Math.hypot(sNor[i * 3], sNor[i * 3 + 1], sNor[i * 3 + 2]) || 1
      sNor[i * 3] /= l
      sNor[i * 3 + 1] /= l
      sNor[i * 3 + 2] /= l
    }
  }

  /** Walk from a body vertex to the one nearest the point, along the surface. */
  private walk(from: number, px: number, py: number, pz: number): number {
    const sPos = this.sPos
    const t = this.cTris
    let cur = from
    let best = (sPos[cur * 3] - px) ** 2 + (sPos[cur * 3 + 1] - py) ** 2 + (sPos[cur * 3 + 2] - pz) ** 2
    for (let step = 0; step < 24; step++) {
      let next = cur
      for (let j = this.vtStart[cur]; j < this.vtStart[cur + 1]; j++) {
        const tri = this.vtList[j]
        for (let e = 0; e < 3; e++) {
          const v = t[tri + e]
          if (v === cur) continue
          const d = (sPos[v * 3] - px) ** 2 + (sPos[v * 3 + 1] - py) ** 2 + (sPos[v * 3 + 2] - pz) ** 2
          if (d < best) {
            best = d
            next = v
          }
        }
      }
      if (next === cur) break
      cur = next
    }
    this.walkDist = best
    return cur
  }
  private walkDist = 0

  /** Closest point of triangle abc to p, as weights (Ericson). */
  private closest(P3: Float64Array, a: number, b: number, c: number, px: number, py: number, pz: number): void {
    const o = this.bary
    const abx = P3[b] - P3[a], aby = P3[b + 1] - P3[a + 1], abz = P3[b + 2] - P3[a + 2]
    const acx = P3[c] - P3[a], acy = P3[c + 1] - P3[a + 1], acz = P3[c + 2] - P3[a + 2]
    const apx = px - P3[a], apy = py - P3[a + 1], apz = pz - P3[a + 2]
    const d1 = abx * apx + aby * apy + abz * apz
    const d2 = acx * apx + acy * apy + acz * apz
    if (d1 <= 0 && d2 <= 0) { o[0] = 1; o[1] = 0; o[2] = 0; return }
    const bpx = px - P3[b], bpy = py - P3[b + 1], bpz = pz - P3[b + 2]
    const d3 = abx * bpx + aby * bpy + abz * bpz
    const d4 = acx * bpx + acy * bpy + acz * bpz
    if (d3 >= 0 && d4 <= d3) { o[0] = 0; o[1] = 1; o[2] = 0; return }
    const vc = d1 * d4 - d3 * d2
    if (vc <= 0 && d1 >= 0 && d3 <= 0) { const v = d1 / (d1 - d3); o[0] = 1 - v; o[1] = v; o[2] = 0; return }
    const cpx = px - P3[c], cpy = py - P3[c + 1], cpz = pz - P3[c + 2]
    const d5 = abx * cpx + aby * cpy + abz * cpz
    const d6 = acx * cpx + acy * cpy + acz * cpz
    if (d6 >= 0 && d5 <= d6) { o[0] = 0; o[1] = 0; o[2] = 1; return }
    const vb = d5 * d2 - d1 * d6
    if (vb <= 0 && d2 >= 0 && d6 <= 0) { const w = d2 / (d2 - d6); o[0] = 1 - w; o[1] = 0; o[2] = w; return }
    const va = d3 * d6 - d5 * d4
    if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) { const w = (d4 - d3) / (d4 - d3 + (d5 - d6)); o[0] = 0; o[1] = 1 - w; o[2] = w; return }
    const den = 1 / (va + vb + vc)
    o[1] = vb * den
    o[2] = vc * den
    o[0] = 1 - o[1] - o[2]
  }

  /**
   * For each particle, the point of the body's surface nearest it and the
   * surface's normal there, at this pose (B) and through the same triangle at
   * the last one (A).
   */
  private findPlanes(): void {
    const P = this.particleCount
    const x = this.x
    const sPos = this.sPos
    const t = this.cTris
    const o = this.bary
    const R2 = REACH * REACH
    for (let p = 0; p < P; p++) {
      // a particle that rides the surface never meets it
      if (this.maxDist[p] === 0) {
        this.hasPlane[p] = 0
        continue
      }
      const px = x[p * 3]
      const py = x[p * 3 + 1]
      const pz = x[p * 3 + 2]
      // from where it was last frame, and from the nearest mark: the nearer
      // wins, so a particle caught on the wrong limb finds the right one
      let bi = this.walk(this.near[p], px, py, pz)
      let bd = this.walkDist
      let mark = 0
      let md = Infinity
      for (let m = 0; m < MARKS; m++) {
        const v = this.marks[m] * 3
        const d = (sPos[v] - px) ** 2 + (sPos[v + 1] - py) ** 2 + (sPos[v + 2] - pz) ** 2
        if (d < md) {
          md = d
          mark = this.marks[m]
        }
      }
      const alt = this.walk(mark, px, py, pz)
      if (this.walkDist < bd) {
        bi = alt
        bd = this.walkDist
      }
      this.near[p] = bi
      if (bd > R2) {
        this.hasPlane[p] = 0
        continue
      }
      let best = Infinity
      let bt = -1
      let w0 = 0
      let w1 = 0
      let w2 = 0
      for (let j = this.vtStart[bi]; j < this.vtStart[bi + 1]; j++) {
        const tri = this.vtList[j]
        const a = t[tri] * 3
        const b = t[tri + 1] * 3
        const c = t[tri + 2] * 3
        this.closest(sPos, a, b, c, px, py, pz)
        const qx = sPos[a] * o[0] + sPos[b] * o[1] + sPos[c] * o[2]
        const qy = sPos[a + 1] * o[0] + sPos[b + 1] * o[1] + sPos[c + 1] * o[2]
        const qz = sPos[a + 2] * o[0] + sPos[b + 2] * o[1] + sPos[c + 2] * o[2]
        const d = (qx - px) ** 2 + (qy - py) ** 2 + (qz - pz) ** 2
        if (d < best) {
          best = d
          bt = tri
          w0 = o[0]
          w1 = o[1]
          w2 = o[2]
        }
      }
      if (bt < 0) {
        this.hasPlane[p] = 0
        continue
      }
      this.hasPlane[p] = 1
      const a = t[bt] * 3
      const b = t[bt + 1] * 3
      const c = t[bt + 2] * 3
      const q = p * 6
      this.planeOf(this.planeB, q, this.sPos, this.sNor, a, b, c, w0, w1, w2)
      this.planeOf(this.planeA, q, this.sPos0, this.sNor0, a, b, c, w0, w1, w2)
    }
  }

  private planeOf(dst: Float64Array, q: number, PS: Float64Array, NS: Float64Array, a: number, b: number, c: number, w0: number, w1: number, w2: number): void {
    for (let k = 0; k < 3; k++) {
      dst[q + k] = PS[a + k] * w0 + PS[b + k] * w1 + PS[c + k] * w2
      dst[q + 3 + k] = NS[a + k] * w0 + NS[b + k] * w1 + NS[c + k] * w2
    }
    const l = Math.hypot(dst[q + 3], dst[q + 4], dst[q + 5]) || 1
    dst[q + 3] /= l
    dst[q + 4] /= l
    dst[q + 5] /= l
  }

  /** Keep every particle on the outer side of its plane, and drag it with the body. */
  private collide(): void {
    const P = this.particleCount
    const x = this.x
    const prev = this.prev
    const plane = this.plane
    const pv = this.planeV
    const thick = this.options.thickness
    const friction = this.havePrevBody ? this.options.friction : 0
    const maxDist = this.maxDist
    for (let p = 0; p < P; p++) {
      if (!this.hasPlane[p] || maxDist[p] === 0) continue
      const q = p * 6
      const i = p * 3
      const nx = plane[q + 3]
      const ny = plane[q + 4]
      const nz = plane[q + 5]
      const d = (x[i] - plane[q]) * nx + (x[i + 1] - plane[q + 1]) * ny + (x[i + 2] - plane[q + 2]) * nz
      // deeper than DEEP under the plane is another surface's far side
      if (d >= thick || d <= -DEEP) continue
      const s = thick - d
      x[i] += nx * s
      x[i + 1] += ny * s
      x[i + 2] += nz * s
      if (friction > 0) {
        let rx = x[i] - prev[i] - pv[i]
        let ry = x[i + 1] - prev[i + 1] - pv[i + 1]
        let rz = x[i + 2] - prev[i + 2] - pv[i + 2]
        const rn = rx * nx + ry * ny + rz * nz
        rx -= rn * nx
        ry -= rn * ny
        rz -= rn * nz
        x[i] -= rx * friction
        x[i + 1] -= ry * friction
        x[i + 2] -= rz * friction
      }
    }
  }

  /** The sheet where the skeleton has it, at rest. */
  reset(skin: Float32Array): void {
    this.poseBody(skin)
    this.places(skin, this.target1)
    this.target0.set(this.target1)
    this.x.set(this.target1)
    this.vel.fill(0)
    this.near.set(this.near0)
    this.havePrevBody = false
    this.started = true
  }

  /** One frame: the pose in `skin`, `dt` seconds after the last. */
  step(dt: number, skin: Float32Array): void {
    const P = this.particleCount
    if (!this.started) {
      this.reset(skin)
      return
    }
    const { x, prev, vel, target0, target1, tgt, maxDist } = this
    this.poseBody(skin)
    this.places(skin, target1)
    let moved = 0
    for (let i = 0; i < P * 3; i++) {
      const d = Math.abs(target1[i] - target0[i])
      if (d > moved) moved = d
    }
    // A cut: the sheet starts again where the skeleton has it.
    if (moved > JUMP) {
      this.reset(skin)
      return
    }
    // A pose changed while time stands still, or a frame too long to simulate
    // across: the sheet is carried with the skeleton, keeping its shape on it.
    // The solver's step is fixed, so the cloth is the same cloth at any frame
    // rate: a frame runs as many steps as its time holds, the rest kept for the next.
    const perSixtieth = Math.max(1, Math.round(this.options.substeps))
    const h = 1 / 60 / perSixtieth
    let N = 0
    if (dt > 1e-6 && dt <= MAX_DT) {
      this.clock += dt
      N = Math.round(this.clock / h)
      if (N > perSixtieth * MAX_STEPS) {
        N = perSixtieth * MAX_STEPS
        this.clock = 0
      } else this.clock -= N * h
    }
    if (N < 1) {
      if (moved > 1e-6) {
        for (let i = 0; i < P * 3; i++) x[i] += target1[i] - target0[i]
        target0.set(target1)
        this.havePrevBody = false
      }
      return
    }
    this.frame++
    this.findPlanes()
    const collides = this.options.collision > 0

    const o = this.options
    const h2 = h * h
    if (this.driveSteps !== perSixtieth) {
      for (let p = 0; p < P; p++) this.driveStep[p] = 1 - Math.pow(1 - this.drive[p], 1 / perSixtieth)
      this.driveSteps = perSixtieth
    }
    const driveStep = this.driveStep
    const drive = this.drive
    const stretchW = o.stretch / h2
    const bendW = o.bend / h2
    const { conA, conB, conLen, stretchCount, plane, planeA, planeB, planeV, visc } = this
    const C = conA.length
    for (let s = 1; s <= N; s++) {
      const u = s / N
      for (let i = 0; i < P * 3; i++) tgt[i] = target0[i] + (target1[i] - target0[i]) * u
      // the body where it is at this point of the frame, and how far it moves a substep
      if (this.havePrevBody) {
        for (let p = 0; p < P; p++) {
          if (!this.hasPlane[p]) continue
          const q = p * 6
          for (let k = 0; k < 6; k++) plane[q + k] = planeA[q + k] + (planeB[q + k] - planeA[q + k]) * u
          const l = Math.hypot(plane[q + 3], plane[q + 4], plane[q + 5]) || 1
          plane[q + 3] /= l
          plane[q + 4] /= l
          plane[q + 5] /= l
          for (let k = 0; k < 3; k++) planeV[p * 3 + k] = (planeB[q + k] - planeA[q + k]) / N
        }
      } else plane.set(planeB)

      prev.set(x)
      const gh = o.gravity * h
      for (let p = 0; p < P; p++) {
        const i = p * 3
        const md = maxDist[p]
        if (md === 0) {
          x[i] = tgt[i]
          x[i + 1] = tgt[i + 1]
          x[i + 2] = tgt[i + 2]
          continue
        }
        vel[i + 1] += gh
        x[i] += vel[i] * h
        x[i + 1] += vel[i + 1] * h
        x[i + 2] += vel[i + 2] * h
        // toward where the skeleton puts it, by its drive
        const kd = driveStep[p]
        if (kd > 0) {
          x[i] += (tgt[i] - x[i]) * kd
          x[i + 1] += (tgt[i + 1] - x[i + 1]) * kd
          x[i + 2] += (tgt[i + 2] - x[i + 2]) * kd
        }
        // and no further from it than its freedom
        const dx = x[i] - tgt[i]
        const dy = x[i + 1] - tgt[i + 1]
        const dz = x[i + 2] - tgt[i + 2]
        const d2 = dx * dx + dy * dy + dz * dz
        if (d2 > md * md) {
          const k = md / Math.sqrt(d2)
          x[i] = tgt[i] + dx * k
          x[i + 1] = tgt[i + 1] + dy * k
          x[i + 2] = tgt[i + 2] + dz * k
        }
      }
      if (collides) this.collide()
      for (let c = 0; c < C; c++) {
        const a = conA[c]
        const b = conB[c]
        const wa = maxDist[a] === 0 ? 0 : 1
        const wb = maxDist[b] === 0 ? 0 : 1
        if (wa + wb === 0) continue
        const ia = a * 3
        const ib = b * 3
        const dx = x[ib] - x[ia]
        const dy = x[ib + 1] - x[ia + 1]
        const dz = x[ib + 2] - x[ia + 2]
        const d = Math.sqrt(dx * dx + dy * dy + dz * dz)
        if (d < 1e-9) continue
        let lam = (d - conLen[c]) / (wa + wb + (c < stretchCount ? stretchW : bendW)) / d
        // Cloth that hugs the body is worn stretched over it: squeezed, it slackens
        // where loose cloth would buckle into a fold.
        if (lam < 0) lam *= 1 - o.slack * Math.max(drive[a], drive[b])
        if (wa) {
          x[ia] += dx * lam
          x[ia + 1] += dy * lam
          x[ia + 2] += dz * lam
        }
        if (wb) {
          x[ib] -= dx * lam
          x[ib + 1] -= dy * lam
          x[ib + 2] -= dz * lam
        }
      }
      if (collides) this.collide()

      const invH = 1 / h
      const invDt = 1 / (N * h)
      const follow = o.follow
      for (let i = 0; i < P * 3; i++) {
        const vt = (target1[i] - target0[i]) * invDt
        vel[i] = vt + ((x[i] - prev[i]) * invH * VEL_DAMP - vt) * follow
      }
      if (o.damping > 0) {
        visc.fill(0)
        const { edgeA, edgeB } = this
        for (let c = 0; c < edgeA.length; c++) {
          const ia = edgeA[c] * 3
          const ib = edgeB[c] * 3
          for (let k = 0; k < 3; k++) {
            const d = vel[ib + k] - vel[ia + k]
            visc[ia + k] += d
            visc[ib + k] -= d
          }
        }
        for (let p = 0; p < P; p++) {
          if (maxDist[p] === 0) continue
          const k = o.damping / (this.adjCount[p] || 1)
          vel[p * 3] += visc[p * 3] * k
          vel[p * 3 + 1] += visc[p * 3 + 1] * k
          vel[p * 3 + 2] += visc[p * 3 + 2] * k
        }
      }
    }
    target0.set(target1)
    this.havePrevBody = true
  }

  /**
   * The sheet into vertex data: each cloth vertex's position and normal in bind
   * space under the pose in `skin`. `out` is the model's vertex array (8 floats
   * a vertex); `base`, when given, is its morph base (5 floats a vertex).
   */
  write(skin: Float32Array, out: Float32Array, base?: Float32Array): void {
    if (!this.started) return
    const nor = this.nor
    this.triangleNormals(this.x, nor)
    const x = this.x
    const sign = this.normalSign
    const n = this.verts.length
    for (let i = 0; i < n; i++) {
      const v = this.verts[i]
      const p = this.vertParticle[i] * 3
      // the vertex's skin blend
      let m00 = 0, m01 = 0, m02 = 0, m10 = 0, m11 = 0, m12 = 0, m20 = 0, m21 = 0, m22 = 0, tx = 0, ty = 0, tz = 0
      for (let k = 0; k < 4; k++) {
        const wi = this.weights[v * 4 + k]
        if (!wi) continue
        const w = wi / 255
        const m = this.joints[v * 4 + k] * 16
        m00 += skin[m] * w; m10 += skin[m + 1] * w; m20 += skin[m + 2] * w
        m01 += skin[m + 4] * w; m11 += skin[m + 5] * w; m21 += skin[m + 6] * w
        m02 += skin[m + 8] * w; m12 += skin[m + 9] * w; m22 += skin[m + 10] * w
        tx += skin[m + 12] * w; ty += skin[m + 13] * w; tz += skin[m + 14] * w
      }
      // its inverse
      const c00 = m11 * m22 - m12 * m21
      const c01 = m02 * m21 - m01 * m22
      const c02 = m01 * m12 - m02 * m11
      const det = m00 * c00 + m10 * c01 + m20 * c02
      if (Math.abs(det) < 1e-12) continue
      const id = 1 / det
      const i00 = c00 * id, i01 = c01 * id, i02 = c02 * id
      const i10 = (m12 * m20 - m10 * m22) * id, i11 = (m00 * m22 - m02 * m20) * id, i12 = (m02 * m10 - m00 * m12) * id
      const i20 = (m10 * m21 - m11 * m20) * id, i21 = (m01 * m20 - m00 * m21) * id, i22 = (m00 * m11 - m01 * m10) * id
      // the outer sheet of a thick garment: off its particle, along the normal
      const up = this.lift[i]
      const nl = up !== 0 ? up / (Math.hypot(nor[p], nor[p + 1], nor[p + 2]) || 1) : 0
      let wx = x[p] + nor[p] * nl
      let wy = x[p + 1] + nor[p + 1] * nl
      let wz = x[p + 2] + nor[p + 2] * nl
      // a loose piece's vertex: off the sheet triangle it goes with
      const fa = this.followTri[p]
      if (fa >= 0) {
        const a = fa * 3
        const b = this.followTri[p + 1] * 3
        const c = this.followTri[p + 2] * 3
        const fw = (p / 3) * 5
        const ux = x[b] - x[a], uy = x[b + 1] - x[a + 1], uz = x[b + 2] - x[a + 2]
        const vx = x[c] - x[a], vy = x[c + 1] - x[a + 1], vz = x[c + 2] - x[a + 2]
        let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx
        const nl2 = Math.hypot(nx, ny, nz) || 1
        const ul = Math.hypot(ux, uy, uz) || 1
        nx /= nl2; ny /= nl2; nz /= nl2
        const ex = ux / ul, ey = uy / ul, ez = uz / ul
        const gx = ny * ez - nz * ey, gy = nz * ex - nx * ez, gz = nx * ey - ny * ex
        const fu = this.followW[fw], fv = this.followW[fw + 1]
        const ot = this.followW[fw + 2], ob = this.followW[fw + 3], on = this.followW[fw + 4]
        wx = x[a] + ux * fu + vx * fv + ex * ot + gx * ob + nx * on
        wy = x[a + 1] + uy * fu + vy * fv + ey * ot + gy * ob + ny * on
        wz = x[a + 2] + uz * fu + vz * fv + ez * ot + gz * ob + nz * on
      }
      const px = wx - tx
      const py = wy - ty
      const pz = wz - tz
      const bx = i00 * px + i01 * py + i02 * pz
      const by = i10 * px + i11 * py + i12 * pz
      const bz = i20 * px + i21 * py + i22 * pz
      let nx = i00 * nor[p] + i01 * nor[p + 1] + i02 * nor[p + 2]
      let ny = i10 * nor[p] + i11 * nor[p + 1] + i12 * nor[p + 2]
      let nz = i20 * nor[p] + i21 * nor[p + 1] + i22 * nor[p + 2]
      const l = (up !== 0 ? -sign : sign) / (Math.hypot(nx, ny, nz) || 1)
      nx *= l
      ny *= l
      nz *= l
      const o = v * STRIDE
      out[o] = bx; out[o + 1] = by; out[o + 2] = bz
      // a loose piece keeps its own normals: it is a shape of its own, not the sheet's surface
      if (fa < 0) {
        out[o + 3] = nx; out[o + 4] = ny; out[o + 5] = nz
      }
      if (base) {
        base[v * 5] = bx
        base[v * 5 + 1] = by
        base[v * 5 + 2] = bz
      }
    }
  }

  /** The cloth's vertices as they were bound, back into vertex data. */
  restore(out: Float32Array, base?: Float32Array): void {
    for (let i = 0; i < this.verts.length; i++) {
      const v = this.verts[i]
      for (let k = 0; k < 6; k++) out[v * STRIDE + k] = this.bind[v * STRIDE + k]
      if (base) for (let k = 0; k < 3; k++) base[v * 5 + k] = this.bind[v * STRIDE + k]
    }
  }
}

/**
 * The outer sheet of a garment exported with thickness: for each welded
 * particle, the inner particle it lies across from (`leader`, -1 for a
 * particle that is simulated) and how far along that one's normal it sits.
 * Null for a single sheet.
 */
function outerLayer(
  bind: Float32Array,
  rep: number[],
  verts: number[],
  vertParticle: number[],
  indices: Uint32Array | Uint16Array | ArrayLike<number>,
  ranges: readonly (readonly [number, number])[],
  colliders: readonly (readonly [number, number])[],
): { leader: Int32Array; lift: Float32Array } | null {
  const P = rep.length
  const of = new Map<number, number>()
  for (let i = 0; i < verts.length; i++) of.set(verts[i], vertParticle[i])
  const pos = new Float64Array(P * 3)
  for (let p = 0; p < P; p++) for (let k = 0; k < 3; k++) pos[p * 3 + k] = bind[rep[p] * STRIDE + k]
  const nor = new Float64Array(P * 3)
  const edges = new Set<number>()
  for (const [cStart, cCount] of ranges)
   for (let i = cStart; i + 2 < cStart + cCount; i += 3) {
    const a = of.get(indices[i])!
    const b = of.get(indices[i + 1])!
    const c = of.get(indices[i + 2])!
    if (a === b || b === c || a === c) continue
    const ux = pos[b * 3] - pos[a * 3], uy = pos[b * 3 + 1] - pos[a * 3 + 1], uz = pos[b * 3 + 2] - pos[a * 3 + 2]
    const vx = pos[c * 3] - pos[a * 3], vy = pos[c * 3 + 1] - pos[a * 3 + 1], vz = pos[c * 3 + 2] - pos[a * 3 + 2]
    const n = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx]
    for (const q of [a, b, c]) for (let k = 0; k < 3; k++) nor[q * 3 + k] += n[k]
    edges.add(a < b ? a * P + b : b * P + a)
    edges.add(b < c ? b * P + c : c * P + b)
    edges.add(a < c ? a * P + c : c * P + a)
  }
  for (let p = 0; p < P; p++) {
    const l = Math.hypot(nor[p * 3], nor[p * 3 + 1], nor[p * 3 + 2]) || 1
    for (let k = 0; k < 3; k++) nor[p * 3 + k] /= l
  }
  // the garment's pieces: particles joined by edges
  const piece = Int32Array.from({ length: P }, (_, p) => p)
  const pieceOf = (p: number) => {
    while (piece[p] !== p) p = piece[p] = piece[piece[p]]
    return p
  }
  for (const k of edges) piece[pieceOf(Math.floor(k / P))] = pieceOf(k % P)
  // each particle's nearest one straight across from it, facing the other way
  const cell = (x: number, y: number, z: number) =>
    (Math.imul(Math.floor(x / THICK_REACH), 73856093) ^ Math.imul(Math.floor(y / THICK_REACH), 19349663) ^ Math.imul(Math.floor(z / THICK_REACH), 83492791)) | 0
  const grid = new Map<number, number[]>()
  for (let p = 0; p < P; p++) {
    const k = cell(pos[p * 3], pos[p * 3 + 1], pos[p * 3 + 2])
    let list = grid.get(k)
    if (!list) grid.set(k, (list = []))
    list.push(p)
  }
  // `facing`: only one whose normal is opposite and that lies straight across;
  // without it, the nearest of `among` in reach
  const nearest = (p: number, facing: boolean, among?: (q: number) => boolean): number => {
    const x = pos[p * 3], y = pos[p * 3 + 1], z = pos[p * 3 + 2]
    let best = THICK_REACH * THICK_REACH
    let found = -1
    for (let dx = -1; dx <= 1; dx++)
      for (let dy = -1; dy <= 1; dy++)
        for (let dz = -1; dz <= 1; dz++) {
          const list = grid.get(cell(x + dx * THICK_REACH, y + dy * THICK_REACH, z + dz * THICK_REACH))
          if (!list) continue
          for (const q of list) {
            if (q === p) continue
            const ex = pos[q * 3] - x, ey = pos[q * 3 + 1] - y, ez = pos[q * 3 + 2] - z
            const d2 = ex * ex + ey * ey + ez * ez
            if (d2 >= best || d2 < 1e-10) continue
            if (among && !among(q)) continue
            if (facing) {
              if (nor[p * 3] * nor[q * 3] + nor[p * 3 + 1] * nor[q * 3 + 1] + nor[p * 3 + 2] * nor[q * 3 + 2] > -0.5) continue
              // across, on either side: which way a piece's triangles wind says nothing of in and out
              const along = ex * nor[p * 3] + ey * nor[p * 3 + 1] + ez * nor[p * 3 + 2]
              if (along * along < d2 * 0.8) continue
            }
            best = d2
            found = q
          }
        }
    return found
  }
  // Piece by piece (a garment's panels are thick, its stitching and trim are
  // not): a piece is thick when most of a sample of it has a twin, and a piece
  // that is not costs no more than its sample.
  const members = new Map<number, number[]>()
  for (let p = 0; p < P; p++) {
    const r = pieceOf(p)
    let list = members.get(r)
    if (!list) members.set(r, (list = []))
    list.push(p)
  }
  // a twin is of the same piece: stitching lying on a panel is not its other side
  const pieceId = Int32Array.from({ length: P }, (_, p) => pieceOf(p))
  const twin = (p: number) => {
    const r = pieceId[p]
    const same = (q: number) => pieceId[q] === r
    const q = nearest(p, true, same)
    return q >= 0 && nearest(q, true, same) === p ? q : -1
  }
  const behind = new Int32Array(P).fill(-1)
  let any = false
  for (const list of members.values()) {
    if (list.length < 16) continue
    const stride = Math.max(1, Math.floor(list.length / 300))
    let tried = 0
    let hit = 0
    for (let i = 0; i < list.length; i += stride) {
      tried++
      if (twin(list[i]) >= 0) hit++
    }
    if (hit < tried * 0.7) continue
    let paired = 0
    for (const p of list) if ((behind[p] = twin(p)) >= 0) paired++
    if (paired < list.length * 0.7) for (const p of list) behind[p] = -1
    else any = true
  }
  if (!any) return null
  // a twin in a piece that is not thick is no twin
  for (let p = 0; p < P; p++) if (behind[p] >= 0 && behind[behind[p]] !== p) behind[p] = -1
  // The sheets: particles joined by an edge whose twins are joined too (a hem's
  // edges cross between the sheets, and their twins are not).
  const adj: number[][] = Array.from({ length: P }, () => [])
  for (const k of edges) {
    const a = Math.floor(k / P)
    const b = k % P
    const ta = behind[a]
    const tb = behind[b]
    if (ta < 0 || tb < 0 || ta === b) continue
    if (!edges.has(ta < tb ? ta * P + tb : tb * P + ta)) continue
    adj[a].push(b)
    adj[b].push(a)
  }
  const sheet = new Int32Array(P).fill(-1)
  const sheets: number[][] = []
  for (let p = 0; p < P; p++) {
    if (behind[p] < 0 || sheet[p] >= 0) continue
    const members = [p]
    sheet[p] = sheets.length
    for (let h = 0; h < members.length; h++)
      for (const q of adj[members[h]])
        if (sheet[q] < 0) {
          sheet[q] = sheets.length
          members.push(q)
        }
    sheets.push(members)
  }
  // Of each sheet and the one across from it, the one nearer the body is inner.
  const body: number[] = []
  {
    const taken = new Set<number>()
    for (const [start, count] of colliders) for (let i = start; i < start + count; i++) taken.add(indices[i])
    const stride = Math.max(1, Math.floor(taken.size / 4000))
    let i = 0
    for (const v of taken) if (i++ % stride === 0) body.push(bind[v * STRIDE], bind[v * STRIDE + 1], bind[v * STRIDE + 2])
  }
  const off = (p: number) => {
    let best = Infinity
    for (let i = 0; i < body.length; i += 3) {
      const d = (body[i] - pos[p * 3]) ** 2 + (body[i + 1] - pos[p * 3 + 1]) ** 2 + (body[i + 2] - pos[p * 3 + 2]) ** 2
      if (d < best) best = d
    }
    return best
  }
  const leader = new Int32Array(P).fill(-1)
  const lift = new Float32Array(P)
  const decided = new Int8Array(sheets.length)
  for (let s = 0; s < sheets.length; s++) {
    if (decided[s]) continue
    const members = sheets[s]
    const across = sheet[behind[members[0]]]
    if (across === s) continue
    // a vote of up to 64 pairs along the sheet
    let inner = 0
    const stride = Math.max(1, Math.floor(members.length / 64))
    for (let i = 0; i < members.length; i += stride) inner += off(members[i]) <= off(behind[members[i]]) ? 1 : -1
    decided[s] = inner >= 0 ? 1 : -1
    decided[across] = inner >= 0 ? -1 : 1
  }
  const follow = (p: number, q: number) => {
    leader[p] = q
    lift[p] = (pos[p * 3] - pos[q * 3]) * nor[q * 3] + (pos[p * 3 + 1] - pos[q * 3 + 1]) * nor[q * 3 + 1] + (pos[p * 3 + 2] - pos[q * 3 + 2]) * nor[q * 3 + 2]
    if (lift[p] === 0) lift[p] = -1e-6
  }
  const outer = (p: number) => behind[p] >= 0 && decided[sheet[p]] === -1
  const inner = (p: number) => behind[p] >= 0 && decided[sheet[p]] === 1
  for (let p = 0; p < P; p++) if (outer(p) && inner(behind[p])) follow(p, behind[p])
  // A particle with no twin (a sharp fold, a corner of a hem) that sits among
  // the outer sheet's goes with the nearest inner one.
  const beside: number[][] = Array.from({ length: P }, () => [])
  for (const k of edges) {
    beside[Math.floor(k / P)].push(k % P)
    beside[k % P].push(Math.floor(k / P))
  }
  for (let p = 0; p < P; p++) {
    if (behind[p] >= 0) continue
    let out = 0
    let within = 0
    for (const q of beside[p]) {
      if (outer(q)) out++
      else if (inner(q)) within++
    }
    if (out <= within) continue
    const q = nearest(p, false, inner)
    if (q >= 0) follow(p, q)
  }
  return { leader, lift }
}

/**
 * What a garment's loose pieces go with. A piece is loose when nothing of it
 * rides the body (`path` infinite all over it); one with a particle within
 * FOLLOW_REACH of the rest of the sheet follows it. For each such particle:
 * the sheet triangle nearest it (`tri`, three particles, -1 for a particle
 * that keeps its own place) and its place against that triangle (`w`, five
 * numbers: the triangle's point nearest it along the two edges from the first
 * corner, then the offset from that point along the first edge, across it and
 * off the plane).
 */
function followSheet(rest: Float64Array, tris: Int32Array, path: Float64Array): { tri: Int32Array; w: Float32Array } {
  const P = path.length
  const tri = new Int32Array(P * 3).fill(-1)
  const w = new Float32Array(P * 5)
  // pieces, by the triangles' edges
  const piece = Int32Array.from({ length: P }, (_, p) => p)
  const pieceOf = (p: number) => {
    while (piece[p] !== p) p = piece[p] = piece[piece[p]]
    return p
  }
  for (let t = 0; t < tris.length; t += 3) {
    const a = pieceOf(tris[t])
    piece[pieceOf(tris[t + 1])] = a
    piece[pieceOf(tris[t + 2])] = a
  }
  const held = new Uint8Array(P)
  for (let p = 0; p < P; p++) if (Number.isFinite(path[p])) held[pieceOf(p)] = 1
  let loose = 0
  for (let p = 0; p < P; p++) if (!held[pieceOf(p)]) loose++
  if (!loose || loose === P) return { tri, w }

  // the held sheet's triangles, in a grid by where they reach
  const cellOf = (x: number, y: number, z: number) =>
    (Math.imul(Math.floor(x / FOLLOW_REACH), 73856093) ^ Math.imul(Math.floor(y / FOLLOW_REACH), 19349663) ^ Math.imul(Math.floor(z / FOLLOW_REACH), 83492791)) | 0
  const grid = new Map<number, number[]>()
  for (let t = 0; t < tris.length; t += 3) {
    if (!held[pieceOf(tris[t])]) continue
    const a = tris[t] * 3, b = tris[t + 1] * 3, c = tris[t + 2] * 3
    const lo = [0, 1, 2].map((k) => Math.floor(Math.min(rest[a + k], rest[b + k], rest[c + k]) / FOLLOW_REACH))
    const hi = [0, 1, 2].map((k) => Math.floor(Math.max(rest[a + k], rest[b + k], rest[c + k]) / FOLLOW_REACH))
    for (let i = lo[0]; i <= hi[0]; i++)
      for (let j = lo[1]; j <= hi[1]; j++)
        for (let k = lo[2]; k <= hi[2]; k++) {
          const key = (Math.imul(i, 73856093) ^ Math.imul(j, 19349663) ^ Math.imul(k, 83492791)) | 0
          let list = grid.get(key)
          if (!list) grid.set(key, (list = []))
          list.push(t)
        }
  }
  // squared distance from a point to a triangle (Ericson, Real-Time Collision Detection 5.1.5)
  let atU = 0
  let atV = 0
  const distance2 = (px: number, py: number, pz: number, t: number): number => {
    const a = tris[t] * 3, b = tris[t + 1] * 3, c = tris[t + 2] * 3
    const abx = rest[b] - rest[a], aby = rest[b + 1] - rest[a + 1], abz = rest[b + 2] - rest[a + 2]
    const acx = rest[c] - rest[a], acy = rest[c + 1] - rest[a + 1], acz = rest[c + 2] - rest[a + 2]
    const apx = px - rest[a], apy = py - rest[a + 1], apz = pz - rest[a + 2]
    const d1 = abx * apx + aby * apy + abz * apz
    const d2 = acx * apx + acy * apy + acz * apz
    let u = 0
    let v = 0
    if (d1 <= 0 && d2 <= 0) {
      // at a
    } else {
      const bpx = px - rest[b], bpy = py - rest[b + 1], bpz = pz - rest[b + 2]
      const d3 = abx * bpx + aby * bpy + abz * bpz
      const d4 = acx * bpx + acy * bpy + acz * bpz
      const cpx = px - rest[c], cpy = py - rest[c + 1], cpz = pz - rest[c + 2]
      const d5 = abx * cpx + aby * cpy + abz * cpz
      const d6 = acx * cpx + acy * cpy + acz * cpz
      const vc = d1 * d4 - d3 * d2
      const vb = d5 * d2 - d1 * d6
      const va = d3 * d6 - d5 * d4
      if (d3 >= 0 && d4 <= d3) u = 1
      else if (vc <= 0 && d1 >= 0 && d3 <= 0) u = d1 / (d1 - d3)
      else if (d6 >= 0 && d5 <= d6) v = 1
      else if (vb <= 0 && d2 >= 0 && d6 <= 0) v = d2 / (d2 - d6)
      else if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
        v = (d4 - d3) / (d4 - d3 + (d5 - d6))
        u = 1 - v
      } else {
        const den = 1 / (va + vb + vc)
        u = vb * den
        v = vc * den
      }
    }
    atU = u
    atV = v
    const ex = apx - abx * u - acx * v, ey = apy - aby * u - acy * v, ez = apz - abz * u - acz * v
    return ex * ex + ey * ey + ez * ez
  }
  // the held triangle nearest a point, among the cells within `r` of its own
  const nearestIn = (p: number, r: number): number => {
    const x = rest[p * 3], y = rest[p * 3 + 1], z = rest[p * 3 + 2]
    let best = (r * FOLLOW_REACH) ** 2
    let found = -1
    for (let dx = -r; dx <= r; dx++)
      for (let dy = -r; dy <= r; dy++)
        for (let dz = -r; dz <= r; dz++) {
          const list = grid.get(cellOf(x + dx * FOLLOW_REACH, y + dy * FOLLOW_REACH, z + dz * FOLLOW_REACH))
          if (!list) continue
          for (const t of list) {
            const d = distance2(x, y, z, t)
            if (d < best) {
              best = d
              found = t
            }
          }
        }
    return found
  }
  // each loose particle's nearest held triangle within reach
  const near = new Int32Array(P).fill(-1)
  const touches = new Uint8Array(P)
  for (let p = 0; p < P; p++) {
    if (held[pieceOf(p)]) continue
    near[p] = nearestIn(p, 1)
    if (near[p] >= 0) touches[pieceOf(p)] = 1
  }
  // the rest of a touching piece (a bow's loops): its nearest triangle a little further off
  for (let p = 0; p < P; p++) {
    if (near[p] >= 0 || !touches[pieceOf(p)]) continue
    for (let r = 2; r <= 6 && near[p] < 0; r += 2) near[p] = nearestIn(p, r)
  }
  // and past that, the triangle of the nearest particle that has one
  const beside: number[][] = Array.from({ length: P }, () => [])
  for (let t = 0; t < tris.length; t += 3) {
    if (!touches[pieceOf(tris[t])]) continue
    for (let e = 0; e < 3; e++) beside[tris[t + e]].push(tris[t + ((e + 1) % 3)], tris[t + ((e + 2) % 3)])
  }
  const queue: number[] = []
  for (let p = 0; p < P; p++) if (near[p] >= 0) queue.push(p)
  for (let i = 0; i < queue.length; i++)
    for (const q of beside[queue[i]])
      if (near[q] < 0) {
        near[q] = near[queue[i]]
        queue.push(q)
      }
  // Its place against the triangle: the point of the triangle nearest it, and
  // from there an offset in the triangle's own frame (along its first edge,
  // across it, and off its plane), which turns with the triangle and is not
  // stretched by a thin one.
  for (let p = 0; p < P; p++) {
    const t = near[p]
    if (t < 0 || !touches[pieceOf(p)]) continue
    const a = tris[t] * 3, b = tris[t + 1] * 3, c = tris[t + 2] * 3
    const ux = rest[b] - rest[a], uy = rest[b + 1] - rest[a + 1], uz = rest[b + 2] - rest[a + 2]
    const vx = rest[c] - rest[a], vy = rest[c + 1] - rest[a + 1], vz = rest[c + 2] - rest[a + 2]
    let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx
    const nl = Math.hypot(nx, ny, nz)
    const ul = Math.hypot(ux, uy, uz)
    if (nl < 1e-12 || ul < 1e-9) continue
    nx /= nl; ny /= nl; nz /= nl
    const tx = ux / ul, ty = uy / ul, tz = uz / ul
    const bx = ny * tz - nz * ty, by = nz * tx - nx * tz, bz = nx * ty - ny * tx
    distance2(rest[p * 3], rest[p * 3 + 1], rest[p * 3 + 2], t)
    const dx = rest[p * 3] - (rest[a] + ux * atU + vx * atV)
    const dy = rest[p * 3 + 1] - (rest[a + 1] + uy * atU + vy * atV)
    const dz = rest[p * 3 + 2] - (rest[a + 2] + uz * atU + vz * atV)
    tri[p * 3] = tris[t]
    tri[p * 3 + 1] = tris[t + 1]
    tri[p * 3 + 2] = tris[t + 2]
    w[p * 5] = atU
    w[p * 5 + 1] = atV
    w[p * 5 + 2] = dx * tx + dy * ty + dz * tz
    w[p * 5 + 3] = dx * bx + dy * by + dz * bz
    w[p * 5 + 4] = dx * nx + dy * ny + dz * nz
  }
  return { tri, w }
}

/** A built sheet as plain data: what the GPU solver is made from, and what a worker hands back. */
export type ClothSheet = {
  tables: ClothSim["tables"]
  options: ClothOptions
  particleCount: number
  info: ClothSim["info"]
  /** The sheet's vertices as runs of the vertex buffer: first, count, first, count… */
  runs: number[]
}

export function sheetOf(sim: ClothSim): ClothSheet {
  return { tables: sim.tables, options: sim.options, particleCount: sim.particleCount, info: sim.info, runs: sim.runs }
}

/** A sheet's vertices back where the model has them. `out` is the vertex array, `base` its morph base. */
export function restoreSheet(sheet: ClothSheet, out: Float32Array, base?: Float32Array): void {
  const { verts, bind } = sheet.tables
  for (let i = 0; i < verts.length; i++) {
    const v = verts[i]
    for (let k = 0; k < 6; k++) out[v * STRIDE + k] = bind[v * STRIDE + k]
    if (base) for (let k = 0; k < 3; k++) base[v * 5 + k] = bind[v * STRIDE + k]
  }
}

/**
 * The sheet of `src`, built in a worker so the page keeps drawing. Where a
 * worker cannot start, it is built here.
 */
export function buildSheet(src: ClothSource, options?: Partial<ClothOptions>): Promise<ClothSheet> {
  return new Promise((resolve) => {
    const here = (why: unknown) => {
      console.warn("[cloth] built on the main thread:", why)
      resolve(sheetOf(new ClothSim(src, options)))
    }
    let worker: Worker
    try {
      worker = new Worker(new URL("./cloth-worker.js", import.meta.url), { type: "module" })
    } catch (e) {
      here(e)
      return
    }
    worker.onmessage = (e: MessageEvent<ClothSheet>) => {
      worker.terminate()
      resolve(e.data)
    }
    worker.onerror = (e) => {
      worker.terminate()
      here(e.message)
    }
    worker.postMessage({ src, options })
  })
}
