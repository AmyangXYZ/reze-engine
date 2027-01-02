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
/** How near its own piece a particle lies to be a layer over it, a fold: 1 cm. */
const LAYER = 0.125
/** How near a piece no triangle joins it to a particle lies to be a layer over it: 3 cm. */
const LAYER_APART = 0.375
/** The most a layer keeps off the one under it: 2 mm. */
export const LAYER_GAP = 0.025
/** How near a cloth triangle a particle comes to be kept off it while it moves: 8 mm. */
export const CONTACT_REACH = 0.1
/** The triangles a particle is kept off at once. */
export const CONTACTS = 2
/** How far past a triangle's edges a particle still lies over it, in the triangle's own weights. */
export const CONTACT_RIM = 0.15
/** How near a triangle a particle lay at rest for the side it lay on to be its side of it: 3 cm. */
export const CONTACT_REST = 0.375
/**
 * Cloth is a fold over a particle when the way to it along the cloth is more than this many times the way straight
 * across. Round a right-angle bend the way along is at most 1.41 times the way across: beyond that the cloth has
 * turned back on itself.
 */
const FOLD = 1.5
/** How far over the panel under it a patch's particle may lie to be quilted to it: 3 cm (patches). */
const PATCH = 0.375
/** How squarely the panel under a patch lies toward the body: cos 45°. */
const PATCH_TOWARD = 0.7
/** How much of a region lies over its panel to be a patch on it. */
const PATCH_SHARE = 0.6
/** How near two pieces' rims are where they are sewn: 2 mm. */
/** How far across a gap the facing wall may be: 3 cm. */
export const WALL_REACH = 0.375
/** A wall faces against the nearest surface when their normals meet at more than about 107°. */
export const WALL_FACING = -0.3
const SEW = 0.025
/** The most a loose piece measures any way to go with the sheet as one shape: 4 cm. */
const RIGID_SIZE = 0.5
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
  /** By particle: the triangle of another piece it lies over (three particles, -1 none). */
  private layerTri: Int32Array
  /** By particle: the least it keeps off that triangle, signed by its side, and how far along it the rule holds, squared. */
  private layerGap: Float32Array
  /** The particles where the model has them. */
  private readonly rest: Float64Array
  /** The grid the sheet's triangles are found in each frame: how wide a cell is. */
  private readonly contactCell: number
  private readonly contactGrid = new Map<number, number[]>()
  /** By particle: the triangles it is kept off this frame (offsets into `tris`, -1 none), nearest first, */
  private readonly contactTri: Int32Array
  /** and the gap it keeps off each, signed by its side. */
  private readonly contactGap: Float32Array
  /** By particle: its piece, the cloth triangles join it to. */
  private readonly piece: Int32Array
  private readonly pieceCount: number
  /** By triangle and piece: the side of the triangle that piece lies on, +1 or -1, 0 unknown. */
  private readonly pieceSide: Int8Array
  private readonly rep: Int32Array
  private readonly tris: Int32Array
  private readonly normalSign: number

  // constraints, stretch first then bend
  private conA: Int32Array
  private conB: Int32Array
  private conLen: Float64Array
  /** A bend constraint's hinge, its ends ordered so the far corner is on the positive side at rest (-1: none). */
  private hingeA!: Int32Array
  private hingeB!: Int32Array
  /** The length across a bend's hinge folded the other way, reached through flat. */
  private conMirror!: Float64Array
  private stretchCount: number
  /** Stretch edges for the internal damping: all of them, attached ends included. */
  private edgeA: Int32Array
  private edgeB: Int32Array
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
  /** How the skeleton turns what is around each particle: its weighted bones' 3x3, last pose and this. */
  private readonly lin0: Float64Array
  private readonly lin1: Float64Array
  /** The turn from the last pose to this one, as a rotation vector: axis times angle. */
  private readonly turn: Float64Array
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
  // the wall across a gap from the nearest surface, facing it (an arm and the
  // side it hangs by): the same four as the plane above, and the cloth's
  // thickness each side when the gap is narrower than twice it
  private readonly planeA2: Float64Array
  private readonly planeB2: Float64Array
  private readonly plane2: Float64Array
  private readonly planeV2: Float64Array
  private readonly hasPlane2: Uint8Array
  private readonly near2: Int32Array
  private readonly gapThick: Float64Array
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
    /** The inner sides of the thick pieces, by particle. */
    const innerSide = new Set<number>()
    {
      const twin = outerLayer(bind, rep, verts, vertParticle, indices, ranges, src.colliders)
      if (twin) {
        const renumber = new Int32Array(rep.length).fill(-1)
        const kept: number[] = []
        for (let q = 0; q < rep.length; q++)
          if (twin.leader[q] < 0) {
            renumber[q] = kept.length
            if (twin.side[q] > 0) innerSide.add(kept.length)
            kept.push(rep[q])
          }
        for (let i = 0; i < verts.length; i++) {
          const q = vertParticle[i]
          const lead = twin.leader[q]
          if (lead >= 0) lift[i] = twin.lift[q]
          vertParticle[i] = renumber[lead >= 0 ? lead : q]
          seen.set(verts[i], vertParticle[i])
          if (lift[i] !== 0) {
            outerVert.add(verts[i])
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
      if ((oa || ob || oc) && (oa || innerSide.has(a)) && (ob || innerSide.has(b)) && (oc || innerSide.has(c))) continue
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
    const spread = () => {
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
    }
    spread()
    // Seams: a garment's panels come as meshes of their own, sewn rim to rim
    // with the rims a hair apart and their points not matching. Where two
    // pieces that each ride the body somewhere lie that close, a rim particle
    // is sewn onto the other piece: an edge to each corner of the triangle it
    // lies on. Trim that rides nowhere goes with the sheet.
    const sewn = stitches(rest, this.tris, edgeOpp, (q) => Number.isFinite(path[q]))
    {
      if (sewn.a.length) {
        const n = this.stretchCount
        const { a, b } = sewn
        this.conA = Int32Array.from([...this.conA.subarray(0, n), ...a, ...this.conA.subarray(n)])
        this.conB = Int32Array.from([...this.conB.subarray(0, n), ...b, ...this.conB.subarray(n)])
        this.conLen = Float64Array.from([...this.conLen.subarray(0, n), ...sewn.len, ...this.conLen.subarray(n)])
        this.stretchCount = n + a.length
        this.edgeA = Int32Array.from([...this.edgeA, ...a])
        this.edgeB = Int32Array.from([...this.edgeB, ...b])
        for (let i = 0; i < a.length; i++) {
          this.adjCount[a[i]]++
          this.adjCount[b[i]]++
        }
        spread()
      }
    }
    // Patches: a pocket welded onto the panel it lies on, quilted to it (patches)
    const patch = patches(rest, this.tris, edgeOpp, (q) => Number.isFinite(path[q]), (q, k) => (this.near0[q] < 0 ? NaN : rest0[this.near0[q] * 3 + k]))
    if (patch.a.length) {
      const n = this.stretchCount
      const { a, b } = patch
      this.conA = Int32Array.from([...this.conA.subarray(0, n), ...a, ...this.conA.subarray(n)])
      this.conB = Int32Array.from([...this.conB.subarray(0, n), ...b, ...this.conB.subarray(n)])
      this.conLen = Float64Array.from([...this.conLen.subarray(0, n), ...patch.len, ...this.conLen.subarray(n)])
      this.stretchCount = n + a.length
      this.edgeA = Int32Array.from([...this.edgeA, ...a])
      this.edgeB = Int32Array.from([...this.edgeB, ...b])
      for (let i = 0; i < a.length; i++) {
        this.adjCount[a[i]]++
        this.adjCount[b[i]]++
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
      const lay = layers(rest, this.tris, (q) => Number.isFinite(path[q]) && follow.tri[q * 3] < 0, sewn, patch.tri)
      this.layerTri = lay.tri
      this.layerGap = lay.gap
    }
    // Cloth met while it moves: found each frame (findContacts), its sides from the rest shape
    this.rest = rest
    this.contactCell = contactCellOf(rest, this.tris)
    this.contactTri = new Int32Array(P * CONTACTS).fill(-1)
    this.contactGap = new Float32Array(P * CONTACTS)
    {
      const sides = pieceSides(rest, this.tris)
      this.piece = sides.piece
      this.pieceCount = sides.count
      this.pieceSide = sides.side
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
    // A fold has a side. The length across a hinge (one triangle's far corner
    // to the other's) is the same for a fold and for its mirror image, so on
    // its own it holds a fold either way up. Each bend constraint is given its
    // hinge, the side its far corner is on at rest, and the length across the
    // mirror image reached THROUGH flat: as much past the flat length as the
    // rest length is short of it. Folded the wrong way, the hinge is held to
    // that, which opens it back to flat, and past flat it is its own fold again.
    {
      const C = this.conA.length
      this.hingeA = new Int32Array(C).fill(-1)
      this.hingeB = new Int32Array(C)
      this.conMirror = new Float64Array(C)
      const hingeOf = new Map<number, number>()
      for (const [k, opp] of edgeOpp) if (opp.length === 2 && opp[0] !== opp[1]) hingeOf.set(opp[0] < opp[1] ? opp[0] * P + opp[1] : opp[1] * P + opp[0], k)
      for (let c = this.stretchCount; c < C; c++) {
        const p = this.conA[c], q = this.conB[c]
        const k = hingeOf.get(p < q ? p * P + q : q * P + p)
        if (k === undefined) continue
        const a = Math.floor(k / P), b = k % P
        const ex = rest[b * 3] - rest[a * 3], ey = rest[b * 3 + 1] - rest[a * 3 + 1], ez = rest[b * 3 + 2] - rest[a * 3 + 2]
        const el = Math.hypot(ex, ey, ez)
        if (el < 1e-9) continue
        const px = rest[p * 3] - rest[a * 3], py = rest[p * 3 + 1] - rest[a * 3 + 1], pz = rest[p * 3 + 2] - rest[a * 3 + 2]
        const qx = rest[q * 3] - rest[a * 3], qy = rest[q * 3 + 1] - rest[a * 3 + 1], qz = rest[q * 3 + 2] - rest[a * 3 + 2]
        // along the hinge and off it, each corner: laid flat they are on opposite sides of it
        const sp = (px * ex + py * ey + pz * ez) / el, sq = (qx * ex + qy * ey + qz * ez) / el
        const hp = Math.sqrt(Math.max(0, px * px + py * py + pz * pz - sp * sp)), hq = Math.sqrt(Math.max(0, qx * qx + qy * qy + qz * qz - sq * sq))
        const flat = Math.hypot(sp - sq, hp + hq)
        const side = (ey * pz - ez * py) * qx + (ez * px - ex * pz) * qy + (ex * py - ey * px) * qz
        if (side === 0) continue
        // the hinge's ends in the order that puts the far corner on the positive side
        this.hingeA[c] = side > 0 ? a : b
        this.hingeB[c] = side > 0 ? b : a
        this.conMirror[c] = 2 * flat - this.conLen[c]
      }
    }

    this.x = new Float64Array(P * 3)
    this.prev = new Float64Array(P * 3)
    this.vel = new Float64Array(P * 3)
    this.target0 = new Float64Array(P * 3)
    this.target1 = new Float64Array(P * 3)
    this.lin0 = new Float64Array(P * 9)
    this.lin1 = new Float64Array(P * 9)
    this.turn = new Float64Array(P * 3)
    this.tgt = new Float64Array(P * 3)
    this.visc = new Float64Array(P * 3)
    this.nor = new Float64Array(P * 3)
    this.planeA = new Float64Array(P * 6)
    this.planeB = new Float64Array(P * 6)
    this.plane = new Float64Array(P * 6)
    this.planeV = new Float64Array(P * 3)
    this.hasPlane = new Uint8Array(P)
    this.planeA2 = new Float64Array(P * 6)
    this.planeB2 = new Float64Array(P * 6)
    this.plane2 = new Float64Array(P * 6)
    this.planeV2 = new Float64Array(P * 3)
    this.hasPlane2 = new Uint8Array(P)
    this.near2 = this.near0.slice()
    this.gapThick = new Float64Array(P)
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
      layerTri: this.layerTri,
      layerGap: this.layerGap,
      contactCell: this.contactCell,
      piece: this.piece,
      pieceCount: this.pieceCount,
      pieceSide: this.pieceSide,
      rep: this.rep,
      tris: this.tris,
      normalSign: this.normalSign,
      conA: this.conA,
      conB: this.conB,
      conLen: this.conLen,
      stretchCount: this.stretchCount,
      hingeA: this.hingeA,
      hingeB: this.hingeB,
      conMirror: this.conMirror,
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

  /** The 3x3 of every particle's weighted bones in this pose, column major. */
  private turns(skin: Float32Array, out: Float64Array): void {
    out.fill(0)
    for (let p = 0; p < this.particleCount; p++) {
      const v = this.rep[p]
      const o = p * 9
      for (let k = 0; k < 4; k++) {
        const wi = this.weights[v * 4 + k]
        if (!wi) continue
        const w = wi / 255
        const m = this.joints[v * 4 + k] * 16
        for (let c = 0; c < 3; c++) for (let r = 0; r < 3; r++) out[o + c * 3 + r] += skin[m + c * 4 + r] * w
      }
    }
  }

  /**
   * The skeleton's turn around each particle between the two poses: the
   * rotation in `lin1 * inverse(lin0)`, as axis times angle (its skew half,
   * which is the sine of the angle: a frame turns far less than a right angle).
   */
  private findTurns(): void {
    const { lin0: a, lin1: b, turn } = this
    for (let p = 0; p < this.particleCount; p++) {
      const m = p * 9
      // inverse(a)'s rows are the cross products of a's columns over its determinant
      const ax = a[m], ay = a[m + 1], az = a[m + 2]
      const bx = a[m + 3], by = a[m + 4], bz = a[m + 5]
      const cx = a[m + 6], cy = a[m + 7], cz = a[m + 8]
      const r0x = by * cz - bz * cy, r0y = bz * cx - bx * cz, r0z = bx * cy - by * cx
      const r1x = cy * az - cz * ay, r1y = cz * ax - cx * az, r1z = cx * ay - cy * ax
      const r2x = ay * bz - az * by, r2y = az * bx - ax * bz, r2z = ax * by - ay * bx
      const det = ax * r0x + ay * r0y + az * r0z
      if (Math.abs(det) < 1e-9) {
        turn[p * 3] = turn[p * 3 + 1] = turn[p * 3 + 2] = 0
        continue
      }
      // M = b * inverse(a): M[r][c] = b col0[r] * r0[c] + b col1[r] * r1[c] + b col2[r] * r2[c]
      const M = (r: number, cX: number, cY: number, cZ: number) => b[m + r] * cX + b[m + 3 + r] * cY + b[m + 6 + r] * cZ
      const k = 0.5 / det
      turn[p * 3] = (M(2, r0y, r1y, r2y) - M(1, r0z, r1z, r2z)) * k
      turn[p * 3 + 1] = (M(0, r0z, r1z, r2z) - M(2, r0x, r1x, r2x)) * k
      turn[p * 3 + 2] = (M(1, r0x, r1x, r2x) - M(0, r0y, r1y, r2y)) * k
    }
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
      // one that rides the surface too: the skin under it can fold into the body
      // at a bent joint, and it is kept out at the end of the frame
      this.hasPlane2[p] = 0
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
      this.findWall(p, px, py, pz)
    }
  }

  /**
   * Across a gap from the nearest surface, the wall facing it: the inner arm
   * across from the side of the chest, the forearm across from the upper arm
   * in a bent elbow. Of the body's surface facing against the nearest one's
   * normal, the point nearest the particle, kept if the two face each other
   * (a gap) and not away from each other (the two sides of a finger, which are
   * a solid).
   */
  private findWall(p: number, px: number, py: number, pz: number): void {
    const sPos = this.sPos
    const sNor = this.sNor
    const t = this.cTris
    const o = this.bary
    const q = p * 6
    const B = this.planeB
    const n1x = B[q + 3], n1y = B[q + 4], n1z = B[q + 5]
    this.hasPlane2[p] = 0
    const facing = (v: number) => sNor[v * 3] * n1x + sNor[v * 3 + 1] * n1y + sNor[v * 3 + 2] * n1z < WALL_FACING
    // from last frame's wall, the place it lay over at rest and the nearest facing mark
    let bv = -1
    let bd = Infinity
    const tryFrom = (v: number) => {
      if (v < 0 || !facing(v)) return
      const w = this.walkFacing(v, px, py, pz, n1x, n1y, n1z)
      if (this.walkDist < bd) { bd = this.walkDist; bv = w }
    }
    tryFrom(this.near2[p])
    tryFrom(this.near0[p])
    let mark = -1
    let md = Infinity
    for (let m = 0; m < MARKS; m++) {
      const v = this.marks[m]
      if (!facing(v)) continue
      const d = (sPos[v * 3] - px) ** 2 + (sPos[v * 3 + 1] - py) ** 2 + (sPos[v * 3 + 2] - pz) ** 2
      if (d < md) { md = d; mark = v }
    }
    tryFrom(mark)
    if (bv < 0 || bd > WALL_REACH * WALL_REACH) return
    this.near2[p] = bv
    let best = Infinity
    let bt = -1
    let w0 = 0, w1 = 0, w2 = 0
    for (let j = this.vtStart[bv]; j < this.vtStart[bv + 1]; j++) {
      const tri = this.vtList[j]
      const a = t[tri] * 3
      const b = t[tri + 1] * 3
      const c = t[tri + 2] * 3
      this.closest(sPos, a, b, c, px, py, pz)
      const nx = sNor[a] * o[0] + sNor[b] * o[1] + sNor[c] * o[2]
      const ny = sNor[a + 1] * o[0] + sNor[b + 1] * o[1] + sNor[c + 1] * o[2]
      const nz = sNor[a + 2] * o[0] + sNor[b + 2] * o[1] + sNor[c + 2] * o[2]
      if (nx * n1x + ny * n1y + nz * n1z >= WALL_FACING * Math.hypot(nx, ny, nz)) continue
      const qx = sPos[a] * o[0] + sPos[b] * o[1] + sPos[c] * o[2]
      const qy = sPos[a + 1] * o[0] + sPos[b + 1] * o[1] + sPos[c + 1] * o[2]
      const qz = sPos[a + 2] * o[0] + sPos[b + 2] * o[1] + sPos[c + 2] * o[2]
      const d = (qx - px) ** 2 + (qy - py) ** 2 + (qz - pz) ** 2
      if (d < best) { best = d; bt = tri; w0 = o[0]; w1 = o[1]; w2 = o[2] }
    }
    if (bt < 0) return
    const a = t[bt] * 3
    const b = t[bt + 1] * 3
    const c = t[bt + 2] * 3
    const B2 = this.planeB2
    this.planeOf(B2, q, sPos, sNor, a, b, c, w0, w1, w2)
    // a gap: each wall faces the other
    const gx = B2[q] - B[q], gy = B2[q + 1] - B[q + 1], gz = B2[q + 2] - B[q + 2]
    const gap = gx * n1x + gy * n1y + gz * n1z
    const back = -(gx * B2[q + 3] + gy * B2[q + 4] + gz * B2[q + 5])
    if (gap <= 0 || back <= 0) return
    this.planeOf(this.planeA2, q, this.sPos0, this.sNor0, a, b, c, w0, w1, w2)
    this.hasPlane2[p] = 1
    // narrower than the cloth on both sides: it lies in the middle
    this.gapThick[p] = Math.min(this.options.thickness, Math.min(gap, back) / 2)
  }

  /** The walk, kept to the body's surface that faces against n. */
  private walkFacing(from: number, px: number, py: number, pz: number, nx: number, ny: number, nz: number): number {
    const sPos = this.sPos
    const sNor = this.sNor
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
          if (sNor[v * 3] * nx + sNor[v * 3 + 1] * ny + sNor[v * 3 + 2] * nz >= WALL_FACING) continue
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
    this.collideWith(this.plane, this.planeV, this.hasPlane)
    this.collideWith(this.plane2, this.planeV2, this.hasPlane2)
  }

  private collideWith(plane: Float64Array, pv: Float64Array, has: Uint8Array): void {
    const P = this.particleCount
    const x = this.x
    const prev = this.prev
    const friction = this.havePrevBody ? this.options.friction : 0
    const maxDist = this.maxDist
    for (let p = 0; p < P; p++) {
      if (!has[p] || maxDist[p] === 0) continue
      const thick = this.hasPlane2[p] ? this.gapThick[p] : this.options.thickness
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
  /**
   * Cloth met while it moves. Once a frame, each simulated particle finds the
   * nearest CONTACTS cloth triangles within CONTACT_REACH that it is no corner
   * of and that can say which side of them it belongs on (its layer triangle
   * has its own rule). The gap it keeps off each is half what the two had at
   * rest, and no more than LAYER_GAP: a crease's own neighbours and stacked
   * pleats are not forced apart. The side is fixed by the rest shape: the one
   * it lay on if it lay over that triangle within CONTACT_REST, else the side
   * its piece lies on (pieceSides). A triangle with no fixed side is not met:
   * a side taken from where the particle is now holds a crossing made last
   * frame, and tangles. One found on the far side of its fixed side is not met
   * either: the rest shape only refuses, it is free to come back by the
   * cloth's own forces, and dragging it through would throw it, and make a
   * crossing of a soft fold that is merely the other way in. Triangles are
   * looked up in a grid by their middles.
   */
  private findContacts(): void {
    const P = this.particleCount
    const { tris, x, rest, contactCell: cell, contactGrid: grid, contactTri, contactGap, layerTri: lt, piece, pieceCount: K, pieceSide } = this
    const M = CONTACTS
    grid.clear()
    const key = (i: number, j: number, k: number) => ((i + 1024) * 2048 + (j + 1024)) * 2048 + (k + 1024)
    for (let t = 0; t < tris.length; t += 3) {
      const a = tris[t] * 3, b = tris[t + 1] * 3, c = tris[t + 2] * 3
      const at = key(Math.floor((x[a] + x[b] + x[c]) / 3 / cell), Math.floor((x[a + 1] + x[b + 1] + x[c + 1]) / 3 / cell), Math.floor((x[a + 2] + x[b + 2] + x[c + 2]) / 3 / cell))
      const list = grid.get(at)
      if (list) list.push(t)
      else grid.set(at, [t])
    }
    const uv = new Float64Array(2)
    const reach2 = CONTACT_REACH * CONTACT_REACH
    const best = new Float64Array(M)
    contactTri.fill(-1)
    for (let p = 0; p < P; p++) {
      if (this.maxDist[p] === 0) continue
      const i = p * 3
      best.fill(Infinity)
      const ci = Math.floor(x[i] / cell), cj = Math.floor(x[i + 1] / cell), ck = Math.floor(x[i + 2] / cell)
      for (let gi = ci - 1; gi <= ci + 1; gi++)
        for (let gj = cj - 1; gj <= cj + 1; gj++)
          for (let gk = ck - 1; gk <= ck + 1; gk++) {
            const list = grid.get(key(gi, gj, gk))
            if (!list) continue
            for (const t of list) {
              const qa = tris[t], qb = tris[t + 1], qc = tris[t + 2]
              if (qa === p || qb === p || qc === p) continue
              if (lt[i] === qa && lt[i + 1] === qb && lt[i + 2] === qc) continue
              const a = qa * 3, b = qb * 3, c = qc * 3
              const d2 = nearOnTriangle(x, a, b, c, x[i], x[i + 1], x[i + 2], uv)
              if (d2 >= reach2 || d2 >= best[M - 1]) continue
              const r2 = nearOnTriangle(rest, a, b, c, rest[i], rest[i + 1], rest[i + 2], uv)
              const gap = Math.min(LAYER_GAP, Math.sqrt(r2) / 2)
              if (gap < 1e-4) continue
              let side = 0
              if (r2 < CONTACT_REST * CONTACT_REST) {
                const h0 = heightOver(rest, a, b, c, rest[i], rest[i + 1], rest[i + 2])
                if (h0 * h0 >= r2 * 0.5) side = h0 < 0 ? -1 : 1
              }
              if (side === 0) side = pieceSide[(t / 3) * K + piece[p]]
              if (side === 0) continue
              // on the far side of its side: never held there
              if ((heightOver(x, a, b, c, x[i], x[i + 1], x[i + 2]) < 0 ? -1 : 1) !== side) continue
              let s = M - 1
              for (; s > 0 && best[s - 1] > d2; s--) {
                best[s] = best[s - 1]
                contactTri[p * M + s] = contactTri[p * M + s - 1]
                contactGap[p * M + s] = contactGap[p * M + s - 1]
              }
              best[s] = d2
              contactTri[p * M + s] = t
              contactGap[p * M + s] = gap * side
            }
          }
    }
  }

  /**
   * Each contact, met as a layer is: a particle under its gap over a
   * triangle's plane, and over the triangle or a little past its edges, parts
   * from it, the particle one way and the triangle's corners the other, each by
   * its share. Cloth that rides the body does not move. Of the correction, what
   * stops the two closing this step is motion; the rest only puts them where
   * they should be, and is no one's speed: pressed together by the body, cloth
   * asked for a gap it cannot have would otherwise be thrown each step.
   */
  private solveContacts(): void {
    const P = this.particleCount
    const { tris, x, prev, contactTri, contactGap, maxDist } = this
    for (let p = 0; p < P; p++)
      for (let s = 0; s < CONTACTS; s++) {
        const t = contactTri[p * CONTACTS + s]
        if (t < 0) continue
        const a = tris[t] * 3, b = tris[t + 1] * 3, c = tris[t + 2] * 3
        const ux = x[b] - x[a], uy = x[b + 1] - x[a + 1], uz = x[b + 2] - x[a + 2]
        const vx = x[c] - x[a], vy = x[c + 1] - x[a + 1], vz = x[c + 2] - x[a + 2]
        let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx
        const nl = Math.hypot(nx, ny, nz)
        if (nl < 1e-12) continue
        nx /= nl; ny /= nl; nz /= nl
        const i = p * 3
        const px = x[i] - x[a], py = x[i + 1] - x[a + 1], pz = x[i + 2] - x[a + 2]
        const gap = contactGap[p * CONTACTS + s]
        const side = gap < 0 ? -1 : 1
        const up = (px * nx + py * ny + pz * nz) * side
        const need = Math.abs(gap)
        if (up >= need) continue
        // where it is over the triangle's plane, in the triangle's weights
        const qx = px - up * side * nx, qy = py - up * side * ny, qz = pz - up * side * nz
        const d00 = ux * ux + uy * uy + uz * uz, d01 = ux * vx + uy * vy + uz * vz, d11 = vx * vx + vy * vy + vz * vz
        const d20 = qx * ux + qy * uy + qz * uz, d21 = qx * vx + qy * vy + qz * vz
        const den = d00 * d11 - d01 * d01
        const wv = (d11 * d20 - d01 * d21) / den, ww = (d00 * d21 - d01 * d20) / den
        if (wv < -CONTACT_RIM || ww < -CONTACT_RIM || wv + ww > 1 + CONTACT_RIM) continue
        const wa = maxDist[a / 3] !== 0 ? 1 : 0
        const wb = maxDist[b / 3] !== 0 ? 1 : 0
        const wc = maxDist[c / 3] !== 0 ? 1 : 0
        const lack = need - up
        const push = (lack * side) / (1 + (wa + wb + wc) / 9)
        const back = push / 3
        // how far the two closed this step, the particle against the point of the triangle under it
        const wl = 1 - wv - ww
        const rx = x[i] - prev[i] - (x[a] - prev[a]) * wl - (x[b] - prev[b]) * wv - (x[c] - prev[c]) * ww
        const ry = x[i + 1] - prev[i + 1] - (x[a + 1] - prev[a + 1]) * wl - (x[b + 1] - prev[b + 1]) * wv - (x[c + 1] - prev[c + 1]) * ww
        const rz = x[i + 2] - prev[i + 2] - (x[a + 2] - prev[a + 2]) * wl - (x[b + 2] - prev[b + 2]) * wv - (x[c + 2] - prev[c + 2]) * ww
        const closing = Math.max(0, -(rx * nx + ry * ny + rz * nz) * side)
        if (closing < lack) {
          const still = 1 - closing / lack
          const sp = push * still, sb = back * still
          prev[i] += nx * sp; prev[i + 1] += ny * sp; prev[i + 2] += nz * sp
          if (wa) { prev[a] -= nx * sb; prev[a + 1] -= ny * sb; prev[a + 2] -= nz * sb }
          if (wb) { prev[b] -= nx * sb; prev[b + 1] -= ny * sb; prev[b + 2] -= nz * sb }
          if (wc) { prev[c] -= nx * sb; prev[c + 1] -= ny * sb; prev[c + 2] -= nz * sb }
        }
        x[i] += nx * push; x[i + 1] += ny * push; x[i + 2] += nz * push
        if (wa) { x[a] -= nx * back; x[a + 1] -= ny * back; x[a + 2] -= nz * back }
        if (wb) { x[b] -= nx * back; x[b + 1] -= ny * back; x[b + 2] -= nz * back }
        if (wc) { x[c] -= nx * back; x[c + 1] -= ny * back; x[c + 2] -= nz * back }
      }
  }

  reset(skin: Float32Array): void {
    this.poseBody(skin)
    this.places(skin, this.target1)
    this.turns(skin, this.lin0)
    this.target0.set(this.target1)
    this.x.set(this.target1)
    this.vel.fill(0)
    this.near.set(this.near0)
    this.near2.set(this.near0)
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
    this.turns(skin, this.lin1)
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
    this.findTurns()
    this.lin0.set(this.lin1)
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
    this.findContacts()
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
    const { conA, conB, conLen, stretchCount, plane, planeA, planeB, planeV, visc, hingeA, hingeB, conMirror } = this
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
        const { plane2, planeA2, planeB2, planeV2 } = this
        for (let p = 0; p < P; p++) {
          if (!this.hasPlane2[p]) continue
          const q = p * 6
          for (let k = 0; k < 6; k++) plane2[q + k] = planeA2[q + k] + (planeB2[q + k] - planeA2[q + k]) * u
          const l = Math.hypot(plane2[q + 3], plane2[q + 4], plane2[q + 5]) || 1
          plane2[q + 3] /= l
          plane2[q + 4] /= l
          plane2[q + 5] /= l
          for (let k = 0; k < 3; k++) planeV2[p * 3 + k] = (planeB2[q + k] - planeA2[q + k]) / N
        }
      } else {
        plane.set(planeB)
        this.plane2.set(this.planeB2)
      }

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
        let len = conLen[c]
        if (c >= stretchCount && hingeA[c] >= 0) {
          // a fold the wrong way up is held to its mirror length, which is past flat
          const ha = hingeA[c] * 3, hb = hingeB[c] * 3
          const ex = x[hb] - x[ha], ey = x[hb + 1] - x[ha + 1], ez = x[hb + 2] - x[ha + 2]
          const px = x[ia] - x[ha], py = x[ia + 1] - x[ha + 1], pz = x[ia + 2] - x[ha + 2]
          if ((ey * pz - ez * py) * (x[ib] - x[ha]) + (ez * px - ex * pz) * (x[ib + 1] - x[ha + 1]) + (ex * py - ey * px) * (x[ib + 2] - x[ha + 2]) < 0) len = conMirror[c]
        }
        let lam = (d - len) / (wa + wb + (c < stretchCount ? stretchW : bendW)) / d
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
      // layers, last, so nothing after them puts a particle back through:
      // a particle that lies over other cloth keeps to its side of it. The
      // two part between them, the particle one way and the triangle's corners
      // the other, each by its share: cloth that rides the body does not move.
      {
        const lt = this.layerTri
        const lg = this.layerGap
        for (let p = 0; p < P; p++) {
          const a = lt[p * 3] * 3
          if (a < 0) continue
          const b = lt[p * 3 + 1] * 3
          const c = lt[p * 3 + 2] * 3
          const ux = x[b] - x[a], uy = x[b + 1] - x[a + 1], uz = x[b + 2] - x[a + 2]
          const vx = x[c] - x[a], vy = x[c + 1] - x[a + 1], vz = x[c + 2] - x[a + 2]
          let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx
          const nl = Math.hypot(nx, ny, nz)
          if (nl < 1e-12) continue
          nx /= nl; ny /= nl; nz /= nl
          const i = p * 3
          const mx = x[i] - (x[a] + x[b] + x[c]) / 3, my = x[i + 1] - (x[a + 1] + x[b + 1] + x[c + 1]) / 3, mz = x[i + 2] - (x[a + 2] + x[b + 2] + x[c + 2]) / 3
          const side = lg[p * 2] < 0 ? -1 : 1
          const up = (mx * nx + my * ny + mz * nz) * side
          const need = Math.abs(lg[p * 2])
          if (up >= need) continue
          // far under it is through it, and a push back would be a throw
          if (up <= -DEEP) continue
          if (mx * mx + my * my + mz * mz - up * up > lg[p * 2 + 1]) continue
          // the height is over the triangle's middle, a third of each corner
          const wp = maxDist[p] !== 0 ? 1 : 0
          const wa = maxDist[a / 3] !== 0 ? 1 : 0
          const wb = maxDist[b / 3] !== 0 ? 1 : 0
          const wc = maxDist[c / 3] !== 0 ? 1 : 0
          const w = wp + (wa + wb + wc) / 9
          if (w === 0) continue
          const push = ((need - up) * side) / w
          x[i] += nx * push * wp
          x[i + 1] += ny * push * wp
          x[i + 2] += nz * push * wp
          const back = push / 3
          if (wa) { x[a] -= nx * back; x[a + 1] -= ny * back; x[a + 2] -= nz * back }
          if (wb) { x[b] -= nx * back; x[b + 1] -= ny * back; x[b + 2] -= nz * back }
          if (wc) { x[c] -= nx * back; x[c + 1] -= ny * back; x[c + 2] -= nz * back }
          // a long way back is put right, not thrown: of the correction only
          // the gap counts as motion, the rest is where the cloth already was
          const lack = need - up
          if (lack > LAYER_GAP) {
            const still = push * (1 - LAYER_GAP / lack)
            if (wp) { prev[i] += nx * still; prev[i + 1] += ny * still; prev[i + 2] += nz * still }
            const held = still / 3
            if (wa) { prev[a] -= nx * held; prev[a + 1] -= ny * held; prev[a + 2] -= nz * held }
            if (wb) { prev[b] -= nx * held; prev[b + 1] -= ny * held; prev[b + 2] -= nz * held }
            if (wc) { prev[c] -= nx * held; prev[c + 1] -= ny * held; prev[c + 2] -= nz * held }
          }
        }
      }
      this.solveContacts()

      const invH = 1 / h
      const invDt = 1 / (N * h)
      const follow = o.follow
      // What a particle's motion is measured against is the skeleton's motion
      // where the particle IS: its place's, and the turn of the skeleton about
      // that place carrying the particle's offset round with it. Against the
      // place's motion alone, cloth on a turning body trails the turn and winds in.
      const keep = follow * VEL_DAMP
      const { turn } = this
      for (let i = 0; i < P * 3; i += 3) {
        const dx = x[i] - tgt[i]
        const dy = x[i + 1] - tgt[i + 1]
        const dz = x[i + 2] - tgt[i + 2]
        const vx = (target1[i] - target0[i] + turn[i + 1] * dz - turn[i + 2] * dy) * invDt
        const vy = (target1[i + 1] - target0[i + 1] + turn[i + 2] * dx - turn[i] * dz) * invDt
        const vz = (target1[i + 2] - target0[i + 2] + turn[i] * dy - turn[i + 1] * dx) * invDt
        vel[i] = vx + ((x[i] - prev[i]) * invH - vx) * keep
        vel[i + 1] = vy + ((x[i + 1] - prev[i + 1]) * invH - vy) * keep
        vel[i + 2] = vz + ((x[i + 2] - prev[i + 2]) * invH - vz) * keep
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
    if (collides) this.ridersOut()
    target0.set(target1)
    this.havePrevBody = true
  }

  /**
   * Cloth that rides the skin is where the skin under it puts it, and where a
   * bent elbow or a lowered arm folds that skin into the body, so would it be:
   * at the end of the frame it is lifted back to the body's surface. It is
   * worn on the skin, so it is lifted to the surface and no further.
   */
  private ridersOut(): void {
    const x = this.x
    for (let p = 0; p < this.particleCount; p++) {
      if (this.maxDist[p] !== 0 || !this.hasPlane[p]) continue
      const i = p * 3
      const q = p * 6
      for (const [pl, has] of [[this.planeB, this.hasPlane], [this.planeB2, this.hasPlane2]] as const) {
        if (!has[p]) continue
        const d = (x[i] - pl[q]) * pl[q + 3] + (x[i + 1] - pl[q + 1]) * pl[q + 4] + (x[i + 2] - pl[q + 2]) * pl[q + 5]
        if (d >= 0 || d <= -DEEP) continue
        x[i] -= pl[q + 3] * d
        x[i + 1] -= pl[q + 4] * d
        x[i + 2] -= pl[q + 5] * d
      }
    }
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
 * particle that is simulated), how far along that one's normal it sits, and
 * each particle's `side` of its thick piece (1 inner, -1 outer, 0 for a
 * particle of no thick piece).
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
): { leader: Int32Array; lift: Float32Array; side: Int8Array } | null {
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
  const gap2 = (p: number, q: number) => (pos[p * 3] - pos[q * 3]) ** 2 + (pos[p * 3 + 1] - pos[q * 3 + 1]) ** 2 + (pos[p * 3 + 2] - pos[q * 3 + 2]) ** 2
  /** By piece: the square of twice its thickness. */
  const thick = new Map<number, number>()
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
    if (paired < list.length * 0.7) {
      for (const p of list) behind[p] = -1
      continue
    }
    any = true
    // The piece's thickness is one figure. A pair much further apart is two
    // layers of the garment lying on each other, not the two sides of one.
    const gaps: number[] = []
    for (const p of list) if (behind[p] >= 0) gaps.push(gap2(p, behind[p]))
    gaps.sort((a, b) => a - b)
    const most = gaps[gaps.length >> 1] * 4
    thick.set(pieceId[list[0]], most)
    for (const p of list) if (behind[p] >= 0 && gap2(p, behind[p]) > most) behind[p] = -1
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
  const beside: number[][] = Array.from({ length: P }, () => [])
  for (const k of edges) {
    beside[Math.floor(k / P)].push(k % P)
    beside[k % P].push(Math.floor(k / P))
  }
  // The largest sheets first, by which of the pair is nearer the body. A small
  // one (a strip along a hem, a patch on a tight curve) is on the side of the
  // decided sheets it is joined to: on its own it can lie either way, and one
  // put on the wrong side is cut from the cloth around it.
  const order = sheets.map((_, s) => s).sort((a, b) => sheets[b].length - sheets[a].length)
  for (const s of order) {
    if (decided[s]) continue
    const members = sheets[s]
    const across = sheet[behind[members[0]]]
    if (across === s) continue
    let inner = 0
    for (const [which, sign] of [[s, 1], [across, -1]] as const)
      for (const p of sheets[which])
        for (const q of beside[p]) {
          const other = sheet[q]
          if (other >= 0 && other !== s && other !== across) inner += decided[other] * sign
        }
    if (inner === 0) {
      // a vote of up to 64 pairs along the sheet
      const stride = Math.max(1, Math.floor(members.length / 64))
      for (let i = 0; i < members.length; i += stride) inner += off(members[i]) <= off(behind[members[i]]) ? 1 : -1
    }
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
  // A particle with no twin (a sharp fold, a tight curve, a corner of a hem)
  // is on the side its neighbours are on, the sides spreading from the pairs
  // until every such particle of a thick piece has one. One on the outer side
  // goes with the nearest inner particle; left alone it would be a particle
  // with no cloth around it, falling on its own.
  const side = new Int8Array(P)
  for (let p = 0; p < P; p++) side[p] = leader[p] >= 0 ? -1 : inner(p) ? 1 : 0
  let front: number[] = []
  // Only a particle of the double layer has a side: one with cloth of its
  // piece facing the other way within the piece's thickness. Trim sewn onto a
  // panel faces the way the panel does, and stays the sheet's own.
  const layered = (p: number): boolean => {
    const most = thick.get(pieceId[p])
    if (most === undefined) return false
    const q = nearest(
      p,
      false,
      (x) => x !== p && pieceId[x] === pieceId[p] && nor[p * 3] * nor[x * 3] + nor[p * 3 + 1] * nor[x * 3 + 1] + nor[p * 3 + 2] * nor[x * 3 + 2] < -0.3,
    )
    return q >= 0 && gap2(p, q) <= most
  }
  for (let p = 0; p < P; p++) if (side[p] === 0 && behind[p] < 0 && layered(p)) front.push(p)
  // What lies right across a particle, within its piece's thickness, says
  // most: an inner particle there puts it outside, an outer one inside. A
  // hem's rim is joined to both sheets, so its neighbours alone would not say.
  const acrossIs = (p: number, want: number): boolean => {
    const most = thick.get(pieceId[p]) ?? 0
    const q = nearest(p, false, (x) => side[x] === want && pieceId[x] === pieceId[p])
    return q >= 0 && gap2(p, q) <= most
  }
  while (front.length) {
    const next: number[] = []
    const got: number[] = []
    for (const p of front) {
      if (acrossIs(p, 1)) {
        got.push(-p - 1)
        continue
      }
      if (acrossIs(p, -1)) {
        got.push(p)
        continue
      }
      let out = 0
      let within = 0
      for (const q of beside[p]) {
        if (side[q] < 0) out++
        else if (side[q] > 0) within++
      }
      if (out === within) next.push(p)
      else got.push(out > within ? -p - 1 : p)
    }
    if (!got.length) break
    for (const g of got) side[g < 0 ? -g - 1 : g] = g < 0 ? -1 : 1
    front = next
  }
  const innerSide = (q: number) => side[q] > 0
  // An outer particle with no pair goes with what its outer neighbours go
  // with, spreading along the sheet: where a piece is folded on itself (a bow,
  // a knot) the nearest inner particle in space can be on another fold.
  let rim: number[] = []
  for (let p = 0; p < P; p++) if (side[p] < 0 && leader[p] < 0) rim.push(p)
  while (rim.length) {
    const next: number[] = []
    const got: [number, number][] = []
    for (const p of rim) {
      let best = -1
      let bestD = Infinity
      for (const q of beside[p]) {
        const l = leader[q]
        if (l < 0) continue
        const d = gap2(p, l)
        if (d < bestD) {
          bestD = d
          best = l
        }
      }
      if (best >= 0) got.push([p, best])
      else next.push(p)
    }
    if (!got.length) break
    for (const [p, q] of got) follow(p, q)
    rim = next
  }
  for (const p of rim) {
    const q = nearest(p, false, innerSide)
    if (q >= 0) follow(p, q)
  }
  // A fold holds when the outer sheet lies on the inner one edge for edge: the
  // particles two joined outer ones go with are joined too, or nearly. Where a
  // piece is folded on itself as close as it is thick (a bow, a knot), pairs
  // reach from one fold to another; such a piece stays as it was modelled, both
  // its sides simulated.
  const joined = (a: number, b: number): boolean => {
    if (a === b) return true
    for (const q of beside[a]) {
      if (q === b) return true
      for (const r of beside[q]) if (r === b) return true
    }
    return false
  }
  const release = (q: number) => {
    leader[q] = -1
    lift[q] = 0
    side[q] = 0
  }
  const edgesOf = new Map<number, [number, number]>()
  const torn = (a: number, b: number): boolean => {
    const la = leader[a]
    const lb = leader[b]
    // two outer particles, or an outer one and one of the inner sheet (a hem)
    if (la < 0 && lb < 0) return false
    if ((la < 0 && side[a] <= 0) || (lb < 0 && side[b] <= 0)) return false
    return !joined(la < 0 ? a : la, lb < 0 ? b : lb)
  }
  for (const k of edges) {
    const a = Math.floor(k / P)
    const b = k % P
    if (leader[a] < 0 && leader[b] < 0) continue
    const tally = edgesOf.get(pieceId[a]) ?? [0, 0]
    edgesOf.set(pieceId[a], tally)
    tally[0]++
    if (torn(a, b)) tally[1]++
  }
  const undone = new Set<number>()
  for (const [id, [all, bad]] of edgesOf) if (bad * 50 > all) undone.add(id)
  if (undone.size) for (let q = 0; q < P; q++) if (undone.has(pieceId[q])) release(q)
  // An outer particle is drawn straight off the one it goes with. One that sits
  // further to the side of it than the piece is thick would be drawn out of
  // place: it is simulated itself.
  for (let q = 0; q < P; q++) {
    const l = leader[q]
    if (l < 0) continue
    const most = thick.get(pieceId[q])
    if (most !== undefined && gap2(q, l) - lift[q] * lift[q] > most / 4) release(q)
  }
  // elsewhere the few that reach across are simulated themselves, sewn to the
  // sheet by their own edges
  for (let round = 0; round < 4; round++) {
    const free: number[] = []
    for (const k of edges) {
      const a = Math.floor(k / P)
      const b = k % P
      if (torn(a, b)) free.push(a, b)
    }
    if (!free.length) break
    for (const q of free) release(q)
  }
  return { leader, lift, side }
}

type Sewn = { a: number[]; b: number[]; len: number[]; on: Uint8Array; tri: Int32Array }

/**
 * The stitches of a garment's seams: edges `a`–`b` with their lengths, `on`
 * marking the particles sewn onto another piece and `tri` the triangle (an
 * offset into `tris`) of one sewn inside a triangle, -1 for the rest. A piece
 * is what the triangles join; a rim is an edge of one triangle, and every
 * particle of a piece with no rim counts as on one. A rim particle within SEW
 * of another piece's surface is joined to the corners of the triangle it lies
 * on: all three inside it, two along an edge, one at a corner. Only `held`
 * particles are sewn.
 */
function stitches(
  rest: Float64Array,
  tris: Int32Array,
  edgeOpp: Map<number, number[]>,
  held: (p: number) => boolean,
): Sewn {
  const P = rest.length / 3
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
  const onRim = new Uint8Array(P)
  const open = new Set<number>()
  let any = false
  for (const [k, opp] of edgeOpp) {
    if (opp.length !== 1) continue
    const a = Math.floor(k / P)
    open.add(pieceOf(a))
    if (!held(a)) continue
    onRim[a] = 1
    onRim[k % P] = 1
    any = true
  }
  // a closed shell (a thick panel both of whose sides are simulated) has no
  // rim: it is sewn wherever it lies against another piece
  for (let p = 0; p < P; p++)
    if (held(p) && !open.has(pieceOf(p))) {
      onRim[p] = 1
      any = true
    }
  const on = new Uint8Array(P)
  const tri = new Int32Array(P).fill(-1)
  if (!any) return { a: [], b: [], len: [], on, tri }
  // the cells rim particles are in, and the held triangles that reach them
  const CELL = 0.25
  const key = (i: number, j: number, k: number) => (Math.imul(i, 73856093) ^ Math.imul(j, 19349663) ^ Math.imul(k, 83492791)) | 0
  const grid = new Map<number, number[]>()
  for (let p = 0; p < P; p++) if (onRim[p]) grid.set(key(Math.floor(rest[p * 3] / CELL), Math.floor(rest[p * 3 + 1] / CELL), Math.floor(rest[p * 3 + 2] / CELL)), [])
  for (let t = 0; t < tris.length; t += 3) {
    if (!held(tris[t])) continue
    const a = tris[t] * 3, b = tris[t + 1] * 3, c = tris[t + 2] * 3
    const lo = [0, 1, 2].map((k) => Math.floor((Math.min(rest[a + k], rest[b + k], rest[c + k]) - SEW) / CELL))
    const hi = [0, 1, 2].map((k) => Math.floor((Math.max(rest[a + k], rest[b + k], rest[c + k]) + SEW) / CELL))
    for (let i = lo[0]; i <= hi[0]; i++)
      for (let j = lo[1]; j <= hi[1]; j++)
        for (let k = lo[2]; k <= hi[2]; k++) grid.get(key(i, j, k))?.push(t)
  }
  const uv = new Float64Array(2)
  const out = new Map<number, number>()
  for (let p = 0; p < P; p++) {
    if (!onRim[p]) continue
    const x = rest[p * 3], y = rest[p * 3 + 1], z = rest[p * 3 + 2]
    const mine = pieceOf(p)
    let best = SEW * SEW
    let found = -1
    let u = 0
    let v = 0
    for (const t of grid.get(key(Math.floor(x / CELL), Math.floor(y / CELL), Math.floor(z / CELL)))!) {
      if (pieceOf(tris[t]) === mine) continue
      const d = nearOnTriangle(rest, tris[t] * 3, tris[t + 1] * 3, tris[t + 2] * 3, x, y, z, uv)
      if (d < best) {
        best = d
        found = t
        u = uv[0]
        v = uv[1]
      }
    }
    if (found < 0) continue
    const share = [1 - u - v, u, v]
    let corners = 0
    for (let e = 0; e < 3; e++) {
      if (share[e] <= 0.001) continue
      corners++
      const q = tris[found + e]
      const k = p < q ? p * P + q : q * P + p
      if (edgeOpp.has(k)) continue
      out.set(k, Math.hypot(rest[q * 3] - x, rest[q * 3 + 1] - y, rest[q * 3 + 2] - z))
      on[p] = 1
    }
    if (on[p] && corners === 3) tri[p] = found
  }
  const a: number[] = []
  const b: number[] = []
  const len: number[] = []
  for (const [k, l] of out) {
    a.push(Math.floor(k / P))
    b.push(k % P)
    len.push(l)
  }
  return { a, b, len, on, tri }
}

/**
 * Patches. A cloth tool's welded export joins a pocket to the panel it is sewn
 * onto: the panel runs on whole under it, and along the pocket's seams an edge
 * is shared by three triangles or more, the panel's two and the pocket's.
 * Cut there, the piece falls into regions; the panel is the largest. A
 * smaller region whose particles mostly lie over another region of the piece,
 * within PATCH and toward the body, is a patch on it (a pocket, a front band,
 * a collar on the neck). Left alone its panel pushes out between its particles
 * and the two crumple through each other. Each of its particles is quilted to
 * the panel triangle under it: an edge to each corner, at its rest length, so
 * the patch keeps to the panel as it was made and the panel cannot bulge
 * through it without stretching them. A fold or pleat has no seam and is not
 * cut. `tri` gives each quilted particle its triangle (an offset into `tris`).
 */
function patches(
  rest: Float64Array,
  tris: Int32Array,
  edgeOpp: Map<number, number[]>,
  held: (p: number) => boolean,
  body: (p: number, k: number) => number,
): { a: number[]; b: number[]; len: number[]; tri: Int32Array } {
  const P = rest.length / 3
  const T = tris.length / 3
  const tri = new Int32Array(P).fill(-1)
  const none = { a: [], b: [], len: [], tri }
  let seams = 0
  for (const opp of edgeOpp.values()) if (opp.length > 2) seams++
  if (!seams) return none
  // regions: triangles joined across an edge of exactly two
  const region = Int32Array.from({ length: T }, (_, t) => t)
  const find = (t: number) => {
    while (region[t] !== t) t = region[t] = region[region[t]]
    return t
  }
  {
    const first = new Map<number, number>()
    for (let t = 0; t < T; t++)
      for (let e = 0; e < 3; e++) {
        const p = tris[t * 3 + e], q = tris[t * 3 + ((e + 1) % 3)]
        const k = p < q ? p * P + q : q * P + p
        if (edgeOpp.get(k)?.length !== 2) continue
        const o = first.get(k)
        if (o === undefined) first.set(k, t)
        else region[find(t)] = find(o)
      }
  }
  // the pieces regions belong to, and each piece's largest region: its panel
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
  const size = new Map<number, number>()
  for (let t = 0; t < T; t++) size.set(find(t), (size.get(find(t)) ?? 0) + 1)
  const panel = new Map<number, number>()
  for (const [r, n] of size) {
    const k = pieceOf(tris[r * 3])
    const at = panel.get(k)
    if (at === undefined || n > size.get(at)!) panel.set(k, r)
  }
  // each particle's regions: one, or several where it is on a seam
  const regionOf = new Int32Array(P).fill(-1)
  for (let t = 0; t < T; t++)
    for (let e = 0; e < 3; e++) {
      const p = tris[t * 3 + e]
      const r = find(t)
      regionOf[p] = regionOf[p] === -1 || regionOf[p] === r ? r : -2
    }
  // triangles in a grid, for the search under each particle
  const CELL = 0.25
  const key = (i: number, j: number, k: number) => (Math.imul(i, 73856093) ^ Math.imul(j, 19349663) ^ Math.imul(k, 83492791)) | 0
  const grid = new Map<number, number[]>()
  for (let p = 0; p < P; p++) {
    const r = regionOf[p]
    if (r < 0 || !held(p) || panel.get(pieceOf(p)) === r) continue
    grid.set(key(Math.floor(rest[p * 3] / CELL), Math.floor(rest[p * 3 + 1] / CELL), Math.floor(rest[p * 3 + 2] / CELL)), [])
  }
  if (!grid.size) return none
  for (let t = 0; t < tris.length; t += 3) {
    const a = tris[t] * 3, b = tris[t + 1] * 3, c = tris[t + 2] * 3
    const lo = [0, 1, 2].map((k) => Math.floor((Math.min(rest[a + k], rest[b + k], rest[c + k]) - PATCH) / CELL))
    const hi = [0, 1, 2].map((k) => Math.floor((Math.max(rest[a + k], rest[b + k], rest[c + k]) + PATCH) / CELL))
    for (let i = lo[0]; i <= hi[0]; i++)
      for (let j = lo[1]; j <= hi[1]; j++)
        for (let k = lo[2]; k <= hi[2]; k++) grid.get(key(i, j, k))?.push(t)
  }
  // the panel triangle under each particle of a smaller region
  const under = new Int32Array(P).fill(-1)
  const uv = new Float64Array(2)
  const tried = new Map<number, number>()
  const found = new Map<number, number>()
  for (let p = 0; p < P; p++) {
    const r = regionOf[p]
    if (r < 0 || !held(p) || panel.get(pieceOf(p)) === r) continue
    tried.set(r, (tried.get(r) ?? 0) + 1)
    const x = rest[p * 3], y = rest[p * 3 + 1], z = rest[p * 3 + 2]
    const bx = body(p, 0) - x, by = body(p, 1) - y, bz = body(p, 2) - z
    const bl = Math.hypot(bx, by, bz)
    if (!(bl > 1e-6)) continue
    const mine = pieceOf(p)
    let best = Math.min(PATCH * PATCH, bl * bl)
    for (const t of grid.get(key(Math.floor(x / CELL), Math.floor(y / CELL), Math.floor(z / CELL)))!) {
      if (find(t / 3) === r || pieceOf(tris[t]) !== mine) continue
      if (!held(tris[t]) && !held(tris[t + 1]) && !held(tris[t + 2])) continue
      const d = nearOnTriangle(rest, tris[t] * 3, tris[t + 1] * 3, tris[t + 2] * 3, x, y, z, uv)
      if (d >= best) continue
      const a = tris[t] * 3, b = tris[t + 1] * 3, c = tris[t + 2] * 3
      const qx = rest[a] + (rest[b] - rest[a]) * uv[0] + (rest[c] - rest[a]) * uv[1] - x
      const qy = rest[a + 1] + (rest[b + 1] - rest[a + 1]) * uv[0] + (rest[c + 1] - rest[a + 1]) * uv[1] - y
      const qz = rest[a + 2] + (rest[b + 2] - rest[a + 2]) * uv[0] + (rest[c + 2] - rest[a + 2]) * uv[1] - z
      const ql = Math.sqrt(d)
      // under it: toward the body, not beside it
      if (ql > 1e-9 && (qx * bx + qy * by + qz * bz) / (ql * bl) < PATCH_TOWARD) continue
      best = d
      under[p] = t
    }
    if (under[p] >= 0) found.set(r, (found.get(r) ?? 0) + 1)
  }
  // a region is a patch where most of it lies over its panel
  const out = new Map<number, number>()
  for (let p = 0; p < P; p++) {
    const t = under[p]
    if (t < 0) continue
    const r = regionOf[p]
    if ((found.get(r) ?? 0) < PATCH_SHARE * tried.get(r)!) continue
    // all three corners, even of a triangle it lies over at one corner: it
    // stands off the panel, so each edge has a length, and three hold it
    // where one would let it swing round the point
    for (let e = 0; e < 3; e++) {
      const q = tris[t + e]
      const k = p < q ? p * P + q : q * P + p
      if (edgeOpp.has(k)) continue
      out.set(k, Math.hypot(rest[q * 3] - rest[p * 3], rest[q * 3 + 1] - rest[p * 3 + 1], rest[q * 3 + 2] - rest[p * 3 + 2]))
    }
    tri[p] = t
  }
  const a: number[] = []
  const b: number[] = []
  const len: number[] = []
  for (const [k, l] of out) {
    a.push(Math.floor(k / P))
    b.push(k % P)
    len.push(l)
  }
  return { a, b, len, tri }
}

/**
 * Layers. A held particle that lies over other cloth is given the nearest
 * triangle it lies over, the side of it the particle is on, and the least gap
 * it keeps: half the gap it is modelled at, so the rule is at rest in the
 * modelled garment. The triangle is of the particle's own piece where the
 * piece lies over itself within LAYER (a pleat, a ruffle on the panel it is
 * gathered into), or of another piece, one no triangle joins it to, within
 * LAYER_APART: a skirt over the shorts under it. Its own piece is a fold, and
 * not the cloth around the particle, when the way to it along the cloth is
 * more than FOLD times the way straight across. The rule is mutual: each side
 * of two layers is given the other, and in the solver each goes its share of
 * the way. A particle sewn inside a triangle keeps to its side of that one,
 * and so does a patch's particle of the panel triangle it is quilted to
 * (`patch`, offsets into `tris`, -1 for none).
 */
function layers(rest: Float64Array, tris: Int32Array, held: (p: number) => boolean, sewn: Sewn, patch: Int32Array): { tri: Int32Array; gap: Float32Array } {
  const P = rest.length / 3
  const T = tris.length / 3
  const tri = new Int32Array(P * 3).fill(-1)
  const gap = new Float32Array(P * 2)
  // how far a particle is off a triangle's plane, on the side its normal faces
  const above = (p: number, t: number) => {
    const a = tris[t] * 3, b = tris[t + 1] * 3, c = tris[t + 2] * 3
    const ux = rest[b] - rest[a], uy = rest[b + 1] - rest[a + 1], uz = rest[b + 2] - rest[a + 2]
    const vx = rest[c] - rest[a], vy = rest[c + 1] - rest[a + 1], vz = rest[c + 2] - rest[a + 2]
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx
    const nl = Math.hypot(nx, ny, nz)
    if (nl < 1e-12) return 0
    const mx = rest[p * 3] - (rest[a] + rest[b] + rest[c]) / 3, my = rest[p * 3 + 1] - (rest[a + 1] + rest[b + 1] + rest[c + 1]) / 3, mz = rest[p * 3 + 2] - (rest[a + 2] + rest[b + 2] + rest[c + 2]) / 3
    return (mx * nx + my * ny + mz * nz) / nl
  }
  // Each triangle's middle and how far its corners are from it (what rules it
  // out before its nearest point is found), and its longer edge, squared: how
  // far beside it a particle may be and still lie over it.
  const mid = new Float64Array(T * 3)
  const round = new Float64Array(T)
  const wide = new Float64Array(T)
  for (let t = 0; t < tris.length; t += 3) {
    const a = tris[t] * 3, b = tris[t + 1] * 3, c = tris[t + 2] * 3
    let r = 0
    for (let k = 0; k < 3; k++) mid[t + k] = (rest[a + k] + rest[b + k] + rest[c + k]) / 3
    for (const q of [a, b, c]) r = Math.max(r, Math.hypot(rest[q] - mid[t], rest[q + 1] - mid[t + 1], rest[q + 2] - mid[t + 2]))
    round[t / 3] = r
    wide[t / 3] = Math.max((rest[b] - rest[a]) ** 2 + (rest[b + 1] - rest[a + 1]) ** 2 + (rest[b + 2] - rest[a + 2]) ** 2, (rest[c] - rest[a]) ** 2 + (rest[c + 1] - rest[a + 1]) ** 2 + (rest[c + 2] - rest[a + 2]) ** 2)
  }
  const give = (p: number, t: number, up: number) => {
    tri[p * 3] = tris[t]
    tri[p * 3 + 1] = tris[t + 1]
    tri[p * 3 + 2] = tris[t + 2]
    gap[p * 2] = Math.sign(up) * Math.min(Math.abs(up) * 0.5, LAYER_GAP)
    gap[p * 2 + 1] = 4 * wide[t / 3]
  }
  // each particle's neighbours, to tell the cloth around it from a layer
  const start = new Int32Array(P + 1)
  for (let i = 0; i < tris.length; i++) start[tris[i] + 1] += 2
  for (let p = 0; p < P; p++) start[p + 1] += start[p]
  const next = new Int32Array(start[P])
  {
    const at = start.slice(0, P)
    for (let t = 0; t < tris.length; t += 3)
      for (let e = 0; e < 3; e++) {
        const a = tris[t + e]
        next[at[a]++] = tris[t + ((e + 1) % 3)]
        next[at[a]++] = tris[t + ((e + 2) % 3)]
      }
  }
  // the piece each particle is of: what its triangles join it to
  const front: number[] = []
  const piece = new Int32Array(P).fill(-1)
  for (let p = 0; p < P; p++) {
    if (piece[p] >= 0) continue
    piece[p] = p
    front.length = 0
    front.push(p)
    for (let from = 0; from < front.length; from++)
      for (let j = start[front[from]]; j < start[front[from] + 1]; j++)
        if (piece[next[j]] < 0) {
          piece[next[j]] = p
          front.push(next[j])
        }
  }
  // The held triangles by the cells they reach: those within LAYER of a cell,
  // where a particle's own piece is looked for, and those within LAYER_APART,
  // where the other pieces are.
  const CELL = 0.25
  const key = (i: number, j: number, k: number) => (Math.imul(i, 73856093) ^ Math.imul(j, 19349663) ^ Math.imul(k, 83492791)) | 0
  const cellOf = (p: number) => key(Math.floor(rest[p * 3] / CELL), Math.floor(rest[p * 3 + 1] / CELL), Math.floor(rest[p * 3 + 2] / CELL))
  const within = (reach: number) => {
    const grid = new Map<number, number[]>()
    for (let p = 0; p < P; p++) if (held(p)) grid.set(cellOf(p), [])
    for (let t = 0; t < tris.length; t += 3) {
      if (!held(tris[t])) continue
      const a = tris[t] * 3, b = tris[t + 1] * 3, c = tris[t + 2] * 3
      const i0 = Math.floor((Math.min(rest[a], rest[b], rest[c]) - reach) / CELL), i1 = Math.floor((Math.max(rest[a], rest[b], rest[c]) + reach) / CELL)
      const j0 = Math.floor((Math.min(rest[a + 1], rest[b + 1], rest[c + 1]) - reach) / CELL), j1 = Math.floor((Math.max(rest[a + 1], rest[b + 1], rest[c + 1]) + reach) / CELL)
      const k0 = Math.floor((Math.min(rest[a + 2], rest[b + 2], rest[c + 2]) - reach) / CELL), k1 = Math.floor((Math.max(rest[a + 2], rest[b + 2], rest[c + 2]) + reach) / CELL)
      for (let i = i0; i <= i1; i++)
        for (let j = j0; j <= j1; j++)
          for (let k = k0; k <= k1; k++) grid.get(key(i, j, k))?.push(t)
    }
    return grid
  }
  const folds = within(LAYER)
  const apart = within(LAYER_APART)
  // along[q]: how far q is from the particle along the cloth, as far as a fold
  // within LAYER could be told from the cloth around it
  const along = new Float64Array(P).fill(Infinity)
  const far = LAYER * FOLD
  const uv = new Float64Array(2)
  for (let p = 0; p < P; p++) {
    if (!held(p)) continue
    if (sewn.on[p] || patch[p] >= 0) {
      const t = sewn.on[p] ? sewn.tri[p] : patch[p]
      const up = above(p, t)
      if (up !== 0) give(p, t, up)
      continue
    }
    const x = rest[p * 3], y = rest[p * 3 + 1], z = rest[p * 3 + 2]
    front.length = 0
    front.push(p)
    along[p] = 0
    for (let from = 0; from < front.length; from++) {
      const a = front[from]
      for (let j = start[a]; j < start[a + 1]; j++) {
        const q = next[j]
        const d = along[a] + Math.hypot(rest[q * 3] - rest[a * 3], rest[q * 3 + 1] - rest[a * 3 + 1], rest[q * 3 + 2] - rest[a * 3 + 2])
        if (d >= along[q] || d > far) continue
        // new, or reached by a shorter way: its neighbours again
        front.push(q)
        along[q] = d
      }
    }
    // the nearest found so far: its distance squared, the distance, the triangle
    let best = LAYER_APART * LAYER_APART
    let near = LAYER_APART
    let found = -1
    const mine = piece[p]
    const cell = cellOf(p)
    for (let own = 1; own >= 0; own--) {
      const reach = own ? LAYER : LAYER_APART
      for (const t of (own ? folds : apart).get(cell)!) {
        const ia = tris[t], ib = tris[t + 1], ic = tris[t + 2]
        if ((piece[ia] === mine) !== (own === 1)) continue
        // too far for any point of it to be nearer (a hair over, so none is lost to rounding)
        const r = Math.min(near, reach) * 1.000001 + round[t / 3]
        if ((mid[t] - x) ** 2 + (mid[t + 1] - y) ** 2 + (mid[t + 2] - z) ** 2 >= r * r) continue
        const d = nearOnTriangle(rest, ia * 3, ib * 3, ic * 3, x, y, z, uv)
        if (d >= reach * reach || d >= best) continue
        if (own) {
          const way = Math.min(along[ia], along[ib], along[ic])
          if (way * way <= FOLD * FOLD * d) continue
        }
        // lying over it: mostly off its plane, not beside it, and no further
        // beside it than its own edge is long. One it lies beside is passed
        // over, and the search goes on
        const up = above(p, t)
        if (up * up < d * 0.5 || d - up * up > wide[t / 3]) continue
        best = d
        near = Math.sqrt(d)
        found = t
      }
    }
    for (const q of front) along[q] = Infinity
    if (found < 0) continue
    const up = above(p, found)
    if (up !== 0) give(p, found, up)
  }
  return { tri, gap }
}

/**
 * The point of triangle a, b, c (offsets into `P3`) nearest a point: its
 * squared distance, with the point's weights on b and c left in `uv`
 * (Ericson, Real-Time Collision Detection 5.1.5).
 */
function nearOnTriangle(P3: Float64Array, a: number, b: number, c: number, px: number, py: number, pz: number, uv: Float64Array): number {
  const abx = P3[b] - P3[a], aby = P3[b + 1] - P3[a + 1], abz = P3[b + 2] - P3[a + 2]
  const acx = P3[c] - P3[a], acy = P3[c + 1] - P3[a + 1], acz = P3[c + 2] - P3[a + 2]
  const apx = px - P3[a], apy = py - P3[a + 1], apz = pz - P3[a + 2]
  const d1 = abx * apx + aby * apy + abz * apz
  const d2 = acx * apx + acy * apy + acz * apz
  let u = 0
  let v = 0
  if (!(d1 <= 0 && d2 <= 0)) {
    const bpx = px - P3[b], bpy = py - P3[b + 1], bpz = pz - P3[b + 2]
    const d3 = abx * bpx + aby * bpy + abz * bpz
    const d4 = acx * bpx + acy * bpy + acz * bpz
    const cpx = px - P3[c], cpy = py - P3[c + 1], cpz = pz - P3[c + 2]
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
      const den = va + vb + vc
      if (den !== 0) {
        u = vb / den
        v = vc / den
      }
    }
  }
  uv[0] = u
  uv[1] = v
  const ex = apx - abx * u - acx * v, ey = apy - aby * u - acy * v, ez = apz - abz * u - acz * v
  return ex * ex + ey * ey + ez * ez
}

/** A point's height over triangle a, b, c's plane (offsets into `P3`), signed by its winding. */
function heightOver(P3: Float64Array, a: number, b: number, c: number, px: number, py: number, pz: number): number {
  const ux = P3[b] - P3[a], uy = P3[b + 1] - P3[a + 1], uz = P3[b + 2] - P3[a + 2]
  const vx = P3[c] - P3[a], vy = P3[c + 1] - P3[a + 1], vz = P3[c + 2] - P3[a + 2]
  const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx
  const nl = Math.hypot(nx, ny, nz) || 1
  return ((px - P3[a]) * nx + (py - P3[a + 1]) * ny + (pz - P3[a + 2]) * nz) / nl
}

/**
 * How wide a cell of the contact grid is. A triangle is kept in the cell its
 * middle is in, and a particle looks in the cells round its own: so a cell is
 * as wide as a triangle reaches from its middle (all but the largest twentieth
 * of them) and the search.
 */
function contactCellOf(rest: Float64Array, tris: Int32Array): number {
  const reach: number[] = []
  for (let t = 0; t < tris.length; t += 3) {
    let far = 0
    for (let e = 0; e < 3; e++) {
      let d2 = 0
      for (let k = 0; k < 3; k++) d2 += (rest[tris[t + e] * 3 + k] - (rest[tris[t] * 3 + k] + rest[tris[t + 1] * 3 + k] + rest[tris[t + 2] * 3 + k]) / 3) ** 2
      far = Math.max(far, Math.sqrt(d2))
    }
    reach.push(far)
  }
  reach.sort((a, b) => a - b)
  return (reach.length ? reach[Math.floor(reach.length * 0.95)] : 0) + CONTACT_REACH
}

/**
 * Pieces, and which side of each triangle every other piece lies on. A piece
 * is what triangles join (`piece`, by particle; `count` of them). A triangle
 * that particles of another piece lay over at rest, within CONTACT_REST, has
 * that piece on their side of it if they all agree (`side`, by triangle and
 * piece: +1 or -1, 0 unknown or mixed). The answer then spreads along the
 * triangle's own piece to the triangles no particle of that piece lay over (a
 * skirt below the hem of the shorts under it), turned round wherever the cloth
 * faces the other way from the triangle it came from (a pleat's underlay).
 */
function pieceSides(rest: Float64Array, tris: Int32Array): { piece: Int32Array; count: number; side: Int8Array } {
  const P = rest.length / 3
  const T = tris.length / 3
  const par = Int32Array.from({ length: P }, (_, q) => q)
  const find = (q: number) => {
    while (par[q] !== q) q = par[q] = par[par[q]]
    return q
  }
  for (let t = 0; t < tris.length; t += 3) {
    const r = find(tris[t])
    par[find(tris[t + 1])] = r
    par[find(tris[t + 2])] = r
  }
  const id = new Map<number, number>()
  const piece = new Int32Array(P)
  for (let q = 0; q < P; q++) {
    const r = find(q)
    if (!id.has(r)) id.set(r, id.size)
    piece[q] = id.get(r)!
  }
  const K = id.size
  const side = new Int8Array(T * K)
  if (K < 2) return { piece, count: K, side }
  const R = CONTACT_REST
  const key = (i: number, j: number, k: number) => ((i + 1024) * 2048 + (j + 1024)) * 2048 + (k + 1024)
  const grid = new Map<number, number[]>()
  for (let q = 0; q < P; q++) {
    const at = key(Math.floor(rest[q * 3] / R), Math.floor(rest[q * 3 + 1] / R), Math.floor(rest[q * 3 + 2] / R))
    const list = grid.get(at)
    if (list) list.push(q)
    else grid.set(at, [q])
  }
  const uv = new Float64Array(2)
  const mixed = new Uint8Array(T * K)
  const nrm = new Float64Array(T * 3)
  for (let t = 0; t < T; t++) {
    const a = tris[t * 3] * 3, b = tris[t * 3 + 1] * 3, c = tris[t * 3 + 2] * 3
    const ux = rest[b] - rest[a], uy = rest[b + 1] - rest[a + 1], uz = rest[b + 2] - rest[a + 2]
    const vx = rest[c] - rest[a], vy = rest[c + 1] - rest[a + 1], vz = rest[c + 2] - rest[a + 2]
    nrm[t * 3] = uy * vz - uz * vy
    nrm[t * 3 + 1] = uz * vx - ux * vz
    nrm[t * 3 + 2] = ux * vy - uy * vx
    const own = piece[tris[t * 3]]
    const lo = (k: number) => Math.floor((Math.min(rest[a + k], rest[b + k], rest[c + k]) - R) / R)
    const hi = (k: number) => Math.floor((Math.max(rest[a + k], rest[b + k], rest[c + k]) + R) / R)
    for (let gi = lo(0); gi <= hi(0); gi++)
      for (let gj = lo(1); gj <= hi(1); gj++)
        for (let gk = lo(2); gk <= hi(2); gk++) {
          const list = grid.get(key(gi, gj, gk))
          if (!list) continue
          for (const q of list) {
            const g = piece[q]
            if (g === own || mixed[t * K + g]) continue
            const r2 = nearOnTriangle(rest, a, b, c, rest[q * 3], rest[q * 3 + 1], rest[q * 3 + 2], uv)
            if (r2 >= R * R) continue
            const h0 = heightOver(rest, a, b, c, rest[q * 3], rest[q * 3 + 1], rest[q * 3 + 2])
            // beside it, not over it
            if (h0 * h0 < r2 * 0.5) continue
            const sg = h0 < 0 ? -1 : 1
            if (side[t * K + g] === 0) side[t * K + g] = sg
            else if (side[t * K + g] !== sg) {
              side[t * K + g] = 0
              mixed[t * K + g] = 1
            }
          }
        }
  }
  // along the cloth, from the nearest triangle that knows
  const edge = new Map<number, number>()
  const adj = new Int32Array(T * 3).fill(-1)
  for (let t = 0; t < T; t++)
    for (let e = 0; e < 3; e++) {
      const u = tris[t * 3 + e], v = tris[t * 3 + ((e + 1) % 3)]
      const k = u < v ? u * P + v : v * P + u
      const o = edge.get(k)
      if (o === undefined) edge.set(k, t * 3 + e)
      else {
        adj[t * 3 + e] = Math.floor(o / 3)
        adj[o] = t
      }
    }
  const from = new Int32Array(T)
  for (let g = 0; g < K; g++) {
    const queue: number[] = []
    for (let t = 0; t < T; t++)
      if (side[t * K + g] !== 0) {
        queue.push(t)
        from[t] = t
      }
    for (let n = 0; n < queue.length; n++) {
      const t = queue[n]
      for (let e = 0; e < 3; e++) {
        const o = adj[t * 3 + e]
        if (o < 0 || side[o * K + g] !== 0 || mixed[o * K + g] || piece[tris[o * 3]] === g) continue
        const f = from[t]
        const dot = nrm[o * 3] * nrm[f * 3] + nrm[o * 3 + 1] * nrm[f * 3 + 1] + nrm[o * 3 + 2] * nrm[f * 3 + 2]
        if (dot === 0) continue
        side[o * K + g] = dot < 0 ? -side[f * K + g] : side[f * K + g]
        from[o] = f
        queue.push(o)
      }
    }
  }
  return { piece, count: K, side }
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
  // each loose particle's nearest held triangle within reach, and how far off it is
  const near = new Int32Array(P).fill(-1)
  const touches = new Uint8Array(P)
  for (let p = 0; p < P; p++) {
    if (held[pieceOf(p)]) continue
    near[p] = nearestIn(p, 1)
    if (near[p] >= 0) touches[pieceOf(p)] = 1
  }
  // the rest of a touching piece: its nearest triangle a little further off
  for (let p = 0; p < P; p++) {
    if (near[p] >= 0 || !touches[pieceOf(p)]) continue
    for (let r = 2; r <= 6 && near[p] < 0; r += 2) {
      near[p] = nearestIn(p, r)
    }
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
  // A small piece (a button, an eyelet, a buckle, one stitch) is a shape, and a
  // shape drawn from many triangles bends and splits as they turn. All of it
  // goes with one triangle: of the sheet most of it lies on, the one under its
  // middle.
  const host = new Map<number, { t: number; u: number; v: number }>()
  {
    const members = new Map<number, number[]>()
    for (let p = 0; p < P; p++) {
      const r = pieceOf(p)
      if (!touches[r] || near[p] < 0) continue
      let list = members.get(r)
      if (!list) members.set(r, (list = []))
      list.push(p)
    }
    for (const [r, list] of members) {
      const lo = [Infinity, Infinity, Infinity]
      const hi = [-Infinity, -Infinity, -Infinity]
      const mid = [0, 0, 0]
      for (const p of list)
        for (let k = 0; k < 3; k++) {
          const x = rest[p * 3 + k]
          if (x < lo[k]) lo[k] = x
          if (x > hi[k]) hi[k] = x
          mid[k] += x / list.length
        }
      if (hi[0] - lo[0] > RIGID_SIZE || hi[1] - lo[1] > RIGID_SIZE || hi[2] - lo[2] > RIGID_SIZE) continue
      const votes = new Map<number, number>()
      let sheet = -1
      for (const p of list) {
        const of = pieceOf(tris[near[p]])
        const n = (votes.get(of) ?? 0) + 1
        votes.set(of, n)
        if (sheet < 0 || n > votes.get(sheet)!) sheet = of
      }
      let best = Infinity
      let found = -1
      let u = 0
      let v = 0
      for (const p of list) {
        const t = near[p]
        if (pieceOf(tris[t]) !== sheet) continue
        const d = distance2(mid[0], mid[1], mid[2], t)
        if (d < best) {
          best = d
          found = t
          u = atU
          v = atV
        }
      }
      if (found >= 0) host.set(r, { t: found, u, v })
    }
  }
  // Its place against the triangle: the point of the triangle nearest it (for
  // a small piece, nearest its middle), and from there an offset in the
  // triangle's own frame (along its first edge, across it, and off its plane),
  // which turns with the triangle and is not stretched by a thin one.
  for (let p = 0; p < P; p++) {
    const whole = host.get(pieceOf(p))
    const t = whole ? whole.t : near[p]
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
    if (whole) {
      atU = whole.u
      atV = whole.v
    } else distance2(rest[p * 3], rest[p * 3 + 1], rest[p * 3 + 2], t)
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

