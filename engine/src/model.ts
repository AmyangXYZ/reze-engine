import { Mat4, Quat, Vec3, easeInOut, scratchMat4Values, scratchQuat } from "./math"
import { Engine } from "./engine"
import { joinAssetPath, type AssetReader } from "./asset-reader"
import { Rigidbody, Joint } from "./physics"
import { IKSolverSystem } from "./ik-solver"
import { buildOutlineVertices } from "./outline-normals"
import { VMDLoader, type VMDKeyFrame } from "./vmd-loader"
import { VMDWriter, type VmdTrackSelection } from "./vmd-writer"
import {
  AnimationClip,
  AnimationPlayOptions,
  AnimationProgress,
  AnimationState,
  BlendEntry,
  BoneInterpolation,
  BoneKeyframe,
  FPS,
  IkKeyframe,
  MorphKeyframe,
  interpolateControlPoints,
  retiredMorphs,
  rawInterpolationToBoneInterpolation,
} from "./animation"

const VERTEX_STRIDE = 8

// Animation-sampling scratch (applyPoseFromClip → convertVMDTranslationToLocal). These
// run sequentially and are not reentrant with the world-matrix scratch in math.ts, so
// plain module singletons are safe and let the per-bone sample path allocate nothing.
const _animSlerp = new Quat(0, 0, 0, 1)
const _animInterpT = new Vec3(0, 0, 0)
const _convOut = new Vec3(0, 0, 0)
const _convMat = new Float32Array(16)
// Scratch for the eye solve — see solveEyes.
const _eyeHx = new Vec3(0, 0, 0)
const _eyeHy = new Vec3(0, 0, 0)
const _eyeHz = new Vec3(0, 0, 0)
const _eyeDir = new Vec3(0, 0, 0)
const _eyeGaze = new Vec3(0, 0, 0)
/** The bones the eye solve writes: 両目 held at identity, 左目/右目 turned. */
const EYE_BONES = ["両目", "左目", "右目"] as const
/** Rest forward of an eye — MMD models face -Z. */
const _eyeFwd = new Vec3(0, 0, -1)
const _eyeQuat = Quat.identity()
const _eyeOwn = Quat.identity()
const smooth01 = (a: number, b: number, x: number): number => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)))
  return t * t * (3 - 2 * t)
}
/** VRM's range map: `inMax` degrees of target offset onto `out` degrees of eye,
 *  linearly — a look-at that never saturates. */
const rangeMap = (v: number, inMax: number, out: number): number =>
  (Math.min(Math.abs(v), inMax) / inMax) * out * Math.sign(v)

// ─── Head on a target (see Model.setHeadTracking) ───
/** How far the turn reaches from the motion's own facing, in degrees:
 *  sideways, up, down — soft limits, eased into rather than hit. */
const HEAD_YAW_MAX = 60
const HEAD_UP_MAX = 50
const HEAD_DOWN_MAX = 50
/** How much of the way to the target the turn goes. A person's head takes
 *  most of a look and leaves the rest to the eyes, and what it leaves keeps
 *  some of the motion's own head movement in: a head locked on is a turret. */
const HEAD_SHARE = 0.75
/** Up and down go further: a look up or down the head barely made read as
 *  no look at all. */
const HEAD_PITCH_SHARE = 1
/** Past this many degrees off her facing the target is behind her, and the
 *  head holds the turn it had rather than chasing round over a shoulder. */
const HEAD_GIVE_UP = 115
/** How fast the look follows the target, 1/s: an exponential ease on the
 *  point looked at, answering at once and settling in about a quarter second. */
const HEAD_FOLLOW = 12
/** How fast the turn fades in and out (switched, or letting go behind her), 1/s. */
const HEAD_FADE = 6
/** The turn down the chain: upper chest, neck, then the head with the rest.
 *  The chest only turns sideways: a chest that tips with a look leans her
 *  back. */
const CHEST_SHARE = 0.1
const NECK_SHARE = 0.35
/** A soft limit: slope 1 through zero, easing into ±max with no kink. */
const softLimit = (x: number, max: number): number => max * Math.tanh(x / max)
const _headHx = new Vec3(0, 0, 0)
const _headHy = new Vec3(0, 0, 0)
const _headHz = new Vec3(0, 0, 0)
const _headDir = new Vec3(0, 0, 0)
const _headAim = new Vec3(0, 0, 0)
const _headQ = Quat.identity()
const _headW = Quat.identity()
const _headWi = Quat.identity()
const _headTurn = Quat.identity()
const _headNeck = Quat.identity()
const _headP = Quat.identity()
const _headPi = Quat.identity()
const _headDone = Quat.identity()

// ─── Auto blink (see Model.setAutoBlink) ───
/** Morphs that close both eyes, in order of preference. */
const BLINK_BOTH = ["まばたき", "blink", "Blink", "eye_close", "Fcl_EYE_Close"]
/** Left and right pairs, for a model without one. ウィンク２ is the plain
 *  closed eye; ウィンク often comes with a smile, so it is the last resort. */
const BLINK_PAIRS: [string, string][] = [
  ["ウィンク２", "ウィンク２右"],
  ["ｳｨﾝｸ２", "ｳｨﾝｸ２右"],
  ["blink_L", "blink_R"],
  ["Fcl_EYE_Close_L", "Fcl_EYE_Close_R"],
  ["ウィンク", "ウィンク右"],
  ["ｳｨﾝｸ", "ｳｨﾝｸ右"],
  ["wink", "wink_R"],
  ["Wink", "Wink_R"],
]
/** A blink's shape at speed 1, seconds — about 0.33 s in all, the 6–8 frames
 *  an anime blink runs at 24 fps. Measured blinks close in 75–100 ms, rest shut
 *  10–50 ms and open about twice as slowly, quick at first and then settling
 *  (the lid lifts against the orbit's pull), so the close is short and the
 *  open long with a tail. A symmetric ease reads mechanical. */
const BLINK_CLOSE = 0.09
const BLINK_HOLD = 0.04
const BLINK_OPEN = 0.2
/** How often a blink is doubled, how soon the second follows (start to start,
 *  at speed 1) and how much quicker both blinks of the pair run. A double is a
 *  flutter: two quick blinks with a glimpse of open eye between, about half a
 *  second in all. Two ordinary blinks 0.6 s apart read as just two blinks, and
 *  at 15% one came every half minute, so nobody saw it. At 1.8x a blink takes
 *  0.18 s, which leaves the eyes open about 0.12 s before the second. */
const BLINK_DOUBLE = 0.3
const BLINK_DOUBLE_GAP = 0.3
const BLINK_DOUBLE_PACE = 1.8

/** What setAutoBlink asks for. */
export interface AutoBlinkOptions {
  /** The average gap between blinks, seconds; each gap is drawn from half to
   *  one and a half times it. 1–10, default 4. */
  interval?: number
  /** How fast one blink is: 2 takes half as long. 0.5–2, default 1. */
  speed?: number
  /** Whether a blink is now and then followed straight by a second. Default true. */
  double?: boolean
}
/** A fixed value in 0..1 for an integer — the same sequence every take. */
const blinkHash = (n: number): number => {
  let h = Math.imul(n ^ 0x9e3779b9, 0x85ebca6b)
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35)
  h ^= h >>> 16
  return (h >>> 0) / 4294967296
}
const blinkGap = (n: number, interval: number): number => interval * (0.5 + blinkHash(n))
/** How shut the eyes are t seconds into a blink at speed 1. The close is a
 *  quick smooth drop; the open leaves fast and settles slowly (a cubic ease-out,
 *  most of the lift in the first third and the rest a long approach to open). */
const blinkCurve = (t: number): number => {
  if (t < 0) return 0
  if (t < BLINK_CLOSE) {
    const x = t / BLINK_CLOSE
    return x * x * (3 - 2 * x)
  }
  t -= BLINK_CLOSE
  if (t < BLINK_HOLD) return 1
  t -= BLINK_HOLD
  if (t < BLINK_OPEN) {
    const x = 1 - t / BLINK_OPEN
    return x * x * x
  }
  return 0
}

/** What setEyeTracking asks for. */
export interface EyeTrackingOptions {
  /** 0..1 — how much of the solved gaze replaces the motion's own. Default 1. */
  strength?: number
  /** Degrees of yaw the eye reaches with the camera 75° to the side. The
   *  vertical reaches a fraction of it. Default 20. */
  range?: number
}

/** What setHeadTracking asks for. */
export interface HeadTrackingOptions {
  /** 0..1 — how much of the turn toward the target the head and neck take.
   *  Default 1. */
  strength?: number
}

// Scratch for the post-physics append recovery — see applyPhysicsAppend.
const _appendBasisX = new Vec3(0, 0, 0)
const _appendBasisY = new Vec3(0, 0, 0)
const _appendBasisZ = new Vec3(0, 0, 0)
// Blend-path scratch: per-entry sample target and the crossfade's two fixed entries.
const _blendQ = new Quat(0, 0, 0, 1)
const _blendT = new Vec3(0, 0, 0)

// Bone-morph scratch: the weighted rotation, slerped out of identity.
const _boneMorphQ = new Quat(0, 0, 0, 1)
const _boneMorphIdentity = new Quat(0, 0, 0, 1)
export interface ClipEventInfo {
  clip: string
  /** The registered event time, seconds. */
  time: number
  /** The clip's blend weight at the moment of firing. */
  weight: number
}

/** A clip's authored horizontal root path, lifted off センター by
 *  Model.extractRootMotion: per-key offsets from the FIRST key, raw clip
 *  units, clip space (rest facing -Z). `frames` are VMD frames (30fps). */
export interface RootMotionProfile {
  frames: number[]
  x: number[]
  z: number[]
}

const _fadeEntries: BlendEntry[] = [
  { name: "", time: 0, weight: 0 },
  { name: "", time: 0, weight: 0 },
]

export interface Texture {
  path: string
  name: string
}

/**
 * Tells apart materials a file named alike. Every material of a shared name
 * gets a numbered one, `体.001`, `体.002`… in file order, and keeps the file's
 * name as `sourceName`; the bare shared name is then no material's, which is
 * what lets a document written before this be read: there a shared name meant
 * all of them (Model.expandMaterialNames). A number already taken by another
 * material is skipped. Names in place, and the same list back.
 */
export function uniqueMaterialNames<T extends { name: string; sourceName?: string }>(materials: T[]): T[] {
  const count = new Map<string, number>()
  for (const m of materials) count.set(m.name, (count.get(m.name) ?? 0) + 1)
  if (![...count.values()].some((n) => n > 1)) return materials
  const taken = new Set(materials.map((m) => m.name))
  const next = new Map<string, number>()
  for (const m of materials) {
    if ((count.get(m.name) ?? 0) < 2) continue
    const base = m.name
    let n = next.get(base) ?? 1
    let name = `${base}.${String(n).padStart(3, "0")}`
    while (taken.has(name)) name = `${base}.${String(++n).padStart(3, "0")}`
    next.set(base, n + 1)
    taken.add(name)
    m.sourceName = base
    m.name = name
  }
  return materials
}

export interface Material {
  /** Unique within its model. A file may give several materials one name (PMX
   *  allows it, and split meshes export that way): each of those is told apart
   *  as `name.001`, `name.002`… in file order (uniqueMaterialNames), so a name
   *  always means one material. */
  name: string
  /** The name the file gave it, when it shared that name with others. */
  sourceName?: string
  diffuse: [number, number, number, number]
  specular: [number, number, number]
  ambient: [number, number, number]
  shininess: number
  diffuseTextureIndex: number
  normalTextureIndex: number
  sphereTextureIndex: number
  sphereMode: number
  toonTextureIndex: number
  // True when toonTextureIndex refers to the shared toon set (toon01–10)
  // instead of the model's texture table.
  sharedToon: boolean
  edgeFlag: number
  edgeColor: [number, number, number, number]
  edgeSize: number
  vertexCount: number
  /**
   * The PMX material's free-text memo.
   *
   * MMD shows it in the material panel and nothing reads it, which makes it the
   * one place a converter can say what a material WAS without inventing a
   * sidecar. A stage ported out of a game engine writes its source shader here
   * — `SimPipeline/Scene/Ripplet`, `SimPipeline/PBR/Glass` — so a host can give
   * the pool the water look by what it is rather than by hoping its name
   * contains "water". Empty on a hand-authored model, which reads as no claim.
   */
  memo: string
}

export interface Bone {
  name: string
  parentIndex: number // -1 if no parent
  bindTranslation: [number, number, number]
  children: number[] // child bone indices (built on skeleton creation)
  appendParentIndex?: number // index of the bone to inherit from
  appendRatio?: number // 0..1
  appendRotate?: boolean
  appendMove?: boolean
  /** 軸制限: this bone rotates ONLY about this axis (the twist bones use it). */
  fixedAxis?: [number, number, number]
  /** Where the bone's tail sits at rest, as an offset from its head — the
   *  direction a PMX editor draws it pointing. PMX states it either as that
   *  offset or as another bone to point at; both arrive here as the offset.
   *  An effect reading named points takes it as the point's length and way. */
  tail?: [number, number, number]
  /** 変形階層: MMD poses whole layers in order, not bones in array order.
   *  Parsed but not yet honoured — distinct from Model's `deformOrder`, which is
   *  this engine's parent-before-child traversal. */
  deformLayer?: number
  ikTargetIndex?: number // IK target bone index (if this bone is an IK effector)
  ikIteration?: number // IK iteration count
  ikLimitAngle?: number // IK rotation constraint (radians)
  ikLinks?: IKLink[] // IK chain links
}

// IK link with angle constraints
export interface IKLink {
  boneIndex: number
  hasLimit: boolean
  minAngle?: Vec3 // Minimum Euler angles (radians)
  maxAngle?: Vec3 // Maximum Euler angles (radians)
}

// IK solver definition
export interface IKSolver {
  index: number
  ikBoneIndex: number // Effector bone (the bone that should reach the target)
  targetBoneIndex: number // Target bone
  iterationCount: number
  limitAngle: number // Max rotation per iteration (radians)
  links: IKLink[] // Chain bones from effector to root
}

// IK chain info per bone (runtime state)
/**
 * Who decides which IK chains run.
 *
 * - `auto`: the motion. Its IK records, frame by frame; a motion with none
 *   keeps every chain but the ones it poses bone by bone.
 * - `on`: every chain, whatever the motion says.
 * - `off`: none.
 */
export type IkMode = "auto" | "on" | "off"

/** |w| of a turn under two degrees: a key at rest, for the IK reading. */
const IK_REST_W = Math.cos((1 * Math.PI) / 180)

export interface IKChainInfo {
  ikRotation: Quat // Accumulated IK rotation
  localRotation: Quat // Cached local rotation before IK
}

export interface Skeleton {
  bones: Bone[]
  inverseBindMatrices: Float32Array // One inverse-bind matrix per bone (column-major mat4, 16 floats per bone)
}

export interface Skinning {
  joints: Uint16Array // length = vertexCount * 4, bone indices per vertex
  weights: Uint8Array // UNORM8, length = vertexCount * 4, sums ~ 255 per-vertex
}

// Vertex morph offset data
export interface VertexMorphOffset {
  vertexIndex: number
  positionOffset: [number, number, number]
}

// Group morph reference (for type 0)
export interface GroupMorphReference {
  morphIndex: number
  ratio: number
}

// Bone morph offset data (type 2). A stage's doors, platforms and hatches are
// posed with these — there is no VMD to drive them, so the weight IS the pose.
export interface BoneMorphOffset {
  boneIndex: number
  translation: [number, number, number]
  /** Rotation quaternion (x, y, z, w). */
  rotation: [number, number, number, number]
}

/** PMX material-morph blend mode. Multiply lerps toward base*morph; add offsets from base. */
export const MATERIAL_MORPH_MULTIPLY = 0
export const MATERIAL_MORPH_ADD = 1

// Material morph offset data (type 8). Stage artists ship colour and on/off
// switches this way: alpha to 0 hides a part, a diffuse tint recolours a set.
export interface MaterialMorphOffset {
  /** -1 targets EVERY material in the model, per the PMX spec. */
  materialIndex: number
  /** MATERIAL_MORPH_MULTIPLY | MATERIAL_MORPH_ADD */
  offsetType: number
  diffuse: [number, number, number, number]
  specular: [number, number, number]
  shininess: number
  ambient: [number, number, number]
  edgeColor: [number, number, number, number]
  edgeSize: number
  textureCoeff: [number, number, number, number]
  sphereCoeff: [number, number, number, number]
  toonCoeff: [number, number, number, number]
}

// UV morph offset data (types 3–7). Type 3 is the base UV channel; 4–7 are the
// additional UV channels, which this engine does not carry — kept so the panel
// can tell "unsupported" from "absent".
export interface UvMorphOffset {
  vertexIndex: number
  /** (u, v, z, w) — only u/v apply to the base channel. */
  offset: [number, number, number, number]
}

// Morph definition
export interface Morph {
  name: string
  /** 0=group, 1=vertex, 2=bone, 3–7=UV, 8=material, 9=flip, 10=impulse. */
  type: number
  vertexOffsets: VertexMorphOffset[] // Only for type 1 (vertex morph)
  groupReferences?: GroupMorphReference[] // Only for type 0 (group morph)
  boneOffsets?: BoneMorphOffset[] // Only for type 2
  materialOffsets?: MaterialMorphOffset[] // Only for type 8
  uvOffsets?: UvMorphOffset[] // Only for types 3–7
}

export interface Morphing {
  morphs: Morph[]
}

// CSR inversion of vertex-morph offsets for the GPU compute pass (built once at load).
interface MorphComputeData {
  /** vertexCount * 5: each vertex's rest position (xyz) and UV (uv). */
  base: Float32Array
  rowStart: Uint32Array // vertexCount + 1 (prefix offsets into the entry arrays)
  colMorph: Uint32Array // entryCount (morph index per entry)
  /** entryCount * 5: a position offset (xyz) and a UV offset (uv) per entry —
   *  a vertex morph's carries no UV, a UV morph's no position. */
  colOffset: Float32Array
  morphCount: number
  vertexCount: number
  entryCount: number
}

// Runtime skeleton pose state (updated each frame)
interface SkeletonRuntime {
  nameIndex: Record<string, number> // Cached lookup: bone name -> bone index (built on initialization)
  localRotations: Quat[] // quat per bone
  localTranslations: Vec3[] // vec3 per bone
  worldMatrices: Mat4[] // mat4 per bone
  ikChainInfo?: IKChainInfo[] // IK chain info per bone (only for IK chain bones)
  ikSolvers?: IKSolver[] // All IK solvers in the model
}

// Runtime morph state
interface MorphRuntime {
  nameIndex: Record<string, number> // Cached lookup: morph name -> morph index
  weights: Float32Array // One weight per morph (0.0 to 1.0)
}

// Tween state - combines rotation, translation, and morph tweens
// All tweens share the same time reference to avoid conflicts
interface TweenState {
  // Bone rotation tweens
  rotActive: Uint8Array // 0/1 per bone
  rotStartQuat: Quat[]
  rotTargetQuat: Quat[]
  rotStartTimeMs: Float32Array // one float per bone (ms)
  rotDurationMs: Float32Array // one float per bone (ms)

  // Bone translation tweens
  transActive: Uint8Array // 0/1 per bone
  transStartVec: Vec3[] // vec3 per bone (x,y,z)
  transTargetVec: Vec3[] // vec3 per bone (x,y,z)
  transStartTimeMs: Float32Array // one float per bone (ms)
  transDurationMs: Float32Array // one float per bone (ms)

  // Morph weight tweens
  morphActive: Uint8Array // 0/1 per morph
  morphStartWeight: Float32Array // one float per morph
  morphTargetWeight: Float32Array // one float per morph
  morphStartTimeMs: Float32Array // one float per morph (ms)
  morphDurationMs: Float32Array // one float per morph (ms)
}

export class Model {
  private _name: string = ""

  get name(): string {
    return this._name
  }

  setName(value: string): void {
    this._name = value
  }

  // Root transform public API. Instant setters — no tween baked in; wrap in
  // your own lerp if you need smoothing. Changes are applied on the next
  // getSkinMatrices() call (once per frame during rendering).
  get position(): Vec3 {
    return this._position
  }

  get rotation(): Quat {
    return this._rotation
  }

  /** Uniform scale (default 1). Used to fit a stage.pmx to the character. */
  get scale(): number {
    return this._scale
  }

  /** Whether the HOST shows this model — what setVisible last said. A playing
   *  motion can hide her on top of this (see `drawn`), and never writes here,
   *  so the host's own switch reads back exactly as it set it. */
  get visible(): boolean {
    return this._visible
  }

  /** Whether this model renders this frame: the host shows her and the motion
   *  has not hidden her. Hidden models skip the main, shadow and pick passes;
   *  physics keeps running so they resume consistently. */
  get drawn(): boolean {
    return this._visible && !this.motionHidden
  }

  /** Whether the playing motion has her hidden right now (VMD's 表示 flag). */
  get hiddenByMotion(): boolean {
    return this.motionHidden
  }

  setPosition(position: Vec3): void {
    this._position.set(position)
    this.rootMatrixDirty = true
  }

  setRotation(rotation: Quat): void {
    this._rotation.set(rotation)
    this.rootMatrixDirty = true
  }

  setScale(scale: number): void {
    this._scale = scale
    this.rootMatrixDirty = true
  }

  setVisible(visible: boolean): void {
    this._visible = visible
  }

  /** Hang the rig's root bones from `matrix` (model space, column-major 16
   *  floats), or from nothing. The engine drives this every frame for an
   *  attached model; the matrix is read at the next world pass, not copied. */
  setRootParent(matrix: Float32Array | null): void {
    this.rootParent = matrix
    if (matrix) {
      const root = this.skeleton.bones.find((b) => b.parentIndex < 0)
      this.primaryRootBind = root ? [root.bindTranslation[0], root.bindTranslation[1], root.bindTranslation[2]] : [0, 0, 0]
    }
  }

  getRootParent(): Float32Array | null {
    return this.rootParent
  }

  /** The placement matrix (position · rotation · scale) the skin bake composes
   *  onto every bone. Rebuilt lazily, the way getSkinMatrices does it. */
  getRootMatrix(): Float32Array {
    this.refreshRootMatrix()
    return this.rootMatrixValues
  }

  private refreshRootMatrix(): void {
    if (!this.rootMatrixDirty) return
    const p = this._position, r = this._rotation, s = this._scale
    Mat4.fromPositionRotationScaleInto(p.x, p.y, p.z, r.x, r.y, r.z, r.w, s, this.rootMatrixValues)
    this.rootIsIdentity =
      p.x === 0 && p.y === 0 && p.z === 0 &&
      r.x === 0 && r.y === 0 && r.z === 0 && r.w === 1 && s === 1
    this.rootMatrixDirty = false
  }

  private vertexData: Float32Array<ArrayBuffer>
  private baseVertexData: Float32Array<ArrayBuffer> // Original vertex data before morphing
  private vertexCount: number
  private indexData: Uint32Array<ArrayBuffer>

  // Morph state reused across frames (S1) + partial vertex-upload range tracking (S2, CPU path).
  private morphEffectiveWeights?: Float32Array
  private morphPrevMinVert = -1 // vertices touched by last applyMorphs (reset to base this pass)
  private morphPrevMaxVert = -1
  private morphPendingMinVert = -1 // accumulated range awaiting a GPU upload
  private morphPendingMaxVert = -1
  private morphUploadFull = true // first upload after load pushes the whole buffer once
  // GPU morph path: when enabled (engine set up the compute buffers), applyMorphs only
  // resolves effective weights and flags them dirty — the compute pass does the vertex work.
  private gpuMorphEnabled = false
  private morphWeightsDirty = false
  private textures: Texture[] = []
  private materials: Material[] = []
  // Static skeleton/skinning (not necessarily serialized yet)
  private skeleton: Skeleton
  private skinning: Skinning

  // Static morph data (from PMX)
  private morphing: Morphing

  // Physics data from PMX
  private rigidbodies: Rigidbody[] = []
  private joints: Joint[] = []

  // Non-fatal problems collected while parsing the PMX (see PmxLoader.warn).
  private loadWarnings: string[] = []

  // Runtime skeleton pose state (updated each frame)
  private runtimeSkeleton!: SkeletonRuntime

  // Runtime morph state
  private runtimeMorph!: MorphRuntime
  private morphsDirty: boolean = false // Flag indicating if morphs need to be applied

  // Bone morphs (type 2), flattened once at load so the per-frame pass is a
  // straight walk with no allocation. Empty for models without them, which is
  // most characters — a stage's doors and platforms are the common case.
  private boneMorphPlan: { morphIndex: number; boneIndex: number; translation: Vec3; rotation: Quat }[] = []
  // Bones any bone morph touches, plus their locals as they were BEFORE the last
  // application. A pose source rewrites the locals it owns every frame, but a
  // stage usually has no clip at all — nothing would reset these, and the offset
  // would compound frame after frame into a slow drift.
  private boneMorphBones: number[] = []
  private boneMorphRestoreR: Quat[] = []
  private boneMorphRestoreT: Vec3[] = []
  private boneMorphApplied = false
  /** A full pose pass has run, so the world matrices are real. See isIdle. */
  private posedOnce = false
  // Set whenever effective weights change, for material/UV consumers that live
  // outside this class. Vertex morphs use morphWeightsDirty (GPU) instead.
  private auxMorphDirty = true

  // Root transform — model's placement in world space, independent of bones.
  // Folded into skin matrices (see getSkinMatrices) so every pass (main VS,
  // shadow VS, any future skinned pass) sees it without per-shader plumbing.
  // Skip-when-identity flag avoids the extra mat mul per bone when unused.
  private _position: Vec3 = Vec3.zeros()
  private _rotation: Quat = Quat.identity()
  private _scale: number = 1
  private _visible: boolean = true
  /** The playing clip's display flag at the current frame — see `drawn`. */
  private motionHidden = false
  private rootMatrixValues: Float32Array = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1])
  private rootMatrixDirty: boolean = false
  private rootIsIdentity: boolean = true
  /** What every parentless bone hangs from — MMD's 外部親 (outside parent).
   *  Model space, so the pose pipeline, IK and physics all see it: a prop bound
   *  to a hand is moved by its BONES, and gravity keeps pointing down while the
   *  hand tilts. Null is the ordinary rig, rooted at the model's own origin.
   *  Written per frame by the engine from the parent's posed bone; see
   *  Engine.setModelParent. */
  private rootParent: Float32Array | null = null
  /** The bind position of the PRIMARY root — the first parentless bone, 全ての親
   *  by convention. Under a root parent that bone sits exactly ON the parent
   *  bone, as MMD's 外部親 does, so its bind position is taken off every root's
   *  local matrix: the primary lands at the parent, the other roots keep their
   *  layout relative to it. Without this the MODEL ORIGIN went to the parent
   *  bone, and a prop rigged with its one bone at the mesh's centre hung that
   *  far away from the hand. */
  private primaryRootBind: [number, number, number] = [0, 0, 0]

  // Cached skin matrices array to avoid allocations in getSkinMatrices
  private skinMatricesArray?: Float32Array

  // Static bone traversal order (parents before children), precomputed once at load.
  // computeWorldMatrices replays this flat instead of recursing with a per-call
  // visited-array + closure. Order depends only on parentIndex (static), so this
  // reproduces the old recursion's finishing order exactly. See buildDeformOrder.
  private deformOrder!: Int32Array
  /** 1 where the simulation overwrites the bone's world matrix. See setPhysicsDrivenBones. */
  private physicsDriven: Uint8Array | null = null
  /** Bones to recompute after a step, in deform order — null when no rig needs it. */
  private physicsAppendOrder: Int32Array | null = null
  /** Simulated bones something inherits from; their local rotation is recovered. */
  private physicsAppendSources: Int32Array | null = null
  /** Recovered post-step local rotations, kept OUT of localRotations on purpose. */
  private appendRotOverride: Quat[] | null = null
  private appendRotOverrideSet: Uint8Array | null = null
  /** What each bone INHERITED last time it was posed: the rotation (xyzw) and
   *  the move (xyz) its append parent gave it, after the ratio. A bone that
   *  inherits from a bone that itself inherits takes this amount, as MMD does,
   *  and not that bone's own keyed pose: a knee bend spread over helper bones
   *  that follow ひざD, which only follows ひざ, reached none of them. */
  private appendRotOut!: Float64Array
  private appendMoveOut!: Float64Array
  /** 1 where the bone's append parent itself inherits a rotation / a move. */
  private appendRotChained!: Uint8Array
  private appendMoveChained!: Uint8Array
  /** The eye bones while the gaze pass runs: it writes the gaze into their own
   *  rotation, so a bone inheriting from them reads that and not the amount. */
  private appendOwnA = -1
  private appendOwnB = -1

  // Bind-pose absolute (world) position per bone, xyz packed. Static (bindTranslation
  // accumulated down the hierarchy). Precomputed once so convertVMDTranslationToLocal
  // stops re-deriving it recursively (with per-ancestor allocations) every frame.
  private bindWorldPos!: Float32Array

  private tweenState!: TweenState
  private tweenTimeMs: number = 0 // Time tracking for tweens (milliseconds)

  // Animation: state and multiple slots (idle, walk, attack, etc.); commit/rollback for action-game style
  private readonly animationState = new AnimationState()
  private boneTrackIndices: Map<string, number> = new Map()
  private morphTrackIndices: Map<string, number> = new Map()
  private lastAppliedClip: AnimationClip | null = null

  // One-shot action layer: plays a clip ONCE over whatever else drives the pose
  // (locomotion blend, a playing clip, a crossfade, or rest), with fade-in/out
  // envelopes — the background keeps advancing and is what the fade-out returns to.
  private oneShot: {
    name: string
    time: number
    duration: number
    fadeIn: number
    fadeOut: number
    cancelW: number
    cancelling: boolean
    onEnd: (() => void) | null
  } | null = null
  private readonly oneShotEntries: BlendEntry[] = []
  /** Time-triggered clip callbacks (footsteps, skill timing). Fired by every
   *  playback path when a clip's cursor crosses the event time with weight. */
  private readonly clipEvents = new Map<string, { time: number; minWeight: number; callback: (e: ClipEventInfo) => void }[]>()
  private readonly entryEventPrev = new WeakMap<BlendEntry, { name: string; time: number }>()

  // Blended pose: declarative N-clip mix (setBlendPose) or a running crossfade.
  // Cursor caches are per clip so sampling several clips in one frame doesn't
  // thrash the single-clip caches above; WeakMap so removed clips can collect.
  private blendEntries: BlendEntry[] | null = null
  private crossfade: { fromName: string | null; fromFrame: number; fromLoop: boolean; elapsed: number; duration: number } | null = null
  private readonly blendBoneCursors = new WeakMap<AnimationClip, Map<string, number>>()
  private readonly blendMorphCursors = new WeakMap<AnimationClip, Map<string, number>>()
  // Per-bone accumulators (lazy — sized to the skeleton on first blend). Generation
  // marks avoid a clear pass: a slot is live this frame only when gen matches.
  private blendRotAcc: Quat[] | null = null
  private blendTransAcc: Vec3[] | null = null
  private blendWeightAcc: Float32Array | null = null
  private blendBoneGen: Int32Array | null = null
  private blendMorphAcc: Float32Array | null = null
  private blendMorphGen: Int32Array | null = null
  private blendGenCounter = 0

  private assetReader: AssetReader | null = null
  private assetBasePath = ""

  /** Called by Engine when registering the model; enables loadVmd to resolve relative paths for folder uploads. */
  setAssetContext(reader: AssetReader, basePath: string): void {
    this.assetReader = reader
    this.assetBasePath = basePath
  }

  constructor(
    vertexData: Float32Array<ArrayBuffer>,
    indexData: Uint32Array<ArrayBuffer>,
    textures: Texture[],
    materials: Material[],
    skeleton: Skeleton,
    skinning: Skinning,
    morphing: Morphing,
    rigidbodies: Rigidbody[] = [],
    joints: Joint[] = [],
    loadWarnings: string[] = [],
    edgeScales: Float32Array | null = null,
    additionalUvs: Float32Array[] = []
  ) {
    this.edgeScales = edgeScales
    this.additionalUvs = additionalUvs
    // Store base vertex data (original positions before morphing)
    this.baseVertexData = new Float32Array(vertexData)
    this.vertexData = vertexData
    this.vertexCount = vertexData.length / VERTEX_STRIDE
    this.indexData = indexData
    this.textures = textures
    this.materials = uniqueMaterialNames(materials)
    this.skeleton = skeleton
    this.skinning = skinning
    this.morphing = morphing
    this.rigidbodies = rigidbodies
    this.joints = joints
    this.loadWarnings = loadWarnings

    if (this.skeleton.bones.length == 0) {
      throw new Error("Model has no bones")
    }

    this.initializeRuntimeSkeleton()
    this.initializeRuntimeMorph()
    this.initializeTweenBuffers()
    this.applyMorphs()
  }

  /** 軸制限 bones and their normalised axes — see applyFixedAxes. */
  private fixedAxisBones: { index: number; x: number; y: number; z: number }[] = []

  private initializeRuntimeSkeleton(): void {
    const boneCount = this.skeleton.bones.length

    // Pre-allocate object arrays for skeletal pose
    const localRotations: Quat[] = new Array(boneCount)
    const localTranslations: Vec3[] = new Array(boneCount)
    const worldMatrices: Mat4[] = new Array(boneCount)
    for (let i = 0; i < boneCount; i++) {
      localRotations[i] = Quat.identity()
      localTranslations[i] = Vec3.zeros()
      worldMatrices[i] = Mat4.identity()
    }

    // 軸制限 bones, gathered once and normalised. A standard rig has four —
    // the two arm twists and the two wrist twists — so this is a four-element
    // walk per pose rather than a branch on every bone.
    this.fixedAxisBones = []
    for (let i = 0; i < boneCount; i++) {
      const a = this.skeleton.bones[i].fixedAxis
      if (!a) continue
      const len = Math.hypot(a[0], a[1], a[2])
      if (len < 1e-8) continue
      this.fixedAxisBones.push({ index: i, x: a[0] / len, y: a[1] / len, z: a[2] / len })
    }

    this.runtimeSkeleton = {
      localRotations,
      localTranslations,
      worldMatrices,
      nameIndex: this.skeleton.bones.reduce((acc, bone, index) => {
        acc[bone.name] = index
        return acc
      }, {} as Record<string, number>),
    }

    // Initialize IK runtime state
    this.initializeIKRuntime()
  }

  private initializeIKRuntime(): void {
    const boneCount = this.skeleton.bones.length
    const bones = this.skeleton.bones

    // Initialize IK chain info for all bones (will be populated for IK chain bones)
    const ikChainInfo: IKChainInfo[] = new Array(boneCount)
    for (let i = 0; i < boneCount; i++) {
      ikChainInfo[i] = {
        ikRotation: Quat.identity(),
        localRotation: Quat.identity(),
      }
    }

    // Build IK solvers from bone data
    const ikSolvers: IKSolver[] = []
    let solverIndex = 0

    for (let i = 0; i < boneCount; i++) {
      const bone = bones[i]
      if (bone.ikTargetIndex !== undefined && bone.ikLinks && bone.ikLinks.length > 0) {
        const solver: IKSolver = {
          index: solverIndex++,
          ikBoneIndex: i,
          targetBoneIndex: bone.ikTargetIndex,
          iterationCount: bone.ikIteration ?? 1,
          limitAngle: bone.ikLimitAngle ?? Math.PI,
          links: bone.ikLinks,
        }
        ikSolvers.push(solver)
      }
    }

    this.runtimeSkeleton.ikChainInfo = ikChainInfo
    this.runtimeSkeleton.ikSolvers = ikSolvers

    this.buildDeformOrder()
  }

  // Precompute the bone order that computeWorldMatrices iterates every frame: every
  // bone appears after its parent. This is the exact finishing order the previous
  // recursive computeWorld() produced (walk up the not-yet-emitted ancestor chain,
  // then emit it top-down; ties broken by ascending index) — so behavior is identical,
  // minus the per-frame closure + visited-array allocation and the recursion overhead.
  private buildDeformOrder(): void {
    const bones = this.skeleton.bones
    const n = bones.length
    const order = new Int32Array(n)
    const done = new Uint8Array(n)
    const stack: number[] = []
    let k = 0
    for (let i = 0; i < n; i++) {
      if (done[i]) continue
      stack.length = 0
      let cur = i
      // Collect the chain of not-yet-emitted ancestors up to the root (or a done one).
      while (cur >= 0 && cur < n && !done[cur]) {
        stack.push(cur)
        cur = bones[cur].parentIndex
      }
      // Emit from the topmost ancestor down so parents precede children.
      for (let s = stack.length - 1; s >= 0; s--) {
        const b = stack[s]
        done[b] = 1
        order[k++] = b
      }
    }
    this.deformOrder = order

    this.appendRotOut = new Float64Array(n * 4)
    for (let i = 0; i < n; i++) this.appendRotOut[i * 4 + 3] = 1
    this.appendMoveOut = new Float64Array(n * 3)
    this.appendRotChained = new Uint8Array(n)
    this.appendMoveChained = new Uint8Array(n)
    for (let i = 0; i < n; i++) {
      const ap = bones[i].appendParentIndex
      if (ap === undefined || ap < 0 || ap >= n || ap === i) continue
      const pp = bones[ap].appendParentIndex
      if (pp === undefined || pp < 0 || pp >= n) continue
      if (bones[ap].appendRotate) this.appendRotChained[i] = 1
      if (bones[ap].appendMove) this.appendMoveChained[i] = 1
    }

    // The loader leaves `children` empty and says the skeleton build fills it.
    // Nothing did, so every bone read as a leaf — which is what a bone overlay
    // asks first, and why one drew 147 disconnected stubs instead of a rig.
    for (let i = 0; i < n; i++) bones[i].children.length = 0
    for (let i = 0; i < n; i++) {
      const p = bones[i].parentIndex
      if (p >= 0 && p < n) bones[p].children.push(i)
    }

    // Accumulate bind-pose world positions in the same parent-before-child order and
    // with the same add order as the old recursive computeBindPoseWorldPosition, so the
    // downstream arithmetic stays bit-identical.
    const bindWorld = new Float32Array(n * 3)
    for (let idx = 0; idx < n; idx++) {
      const i = order[idx]
      const bt = bones[i].bindTranslation
      const p = bones[i].parentIndex
      if (p >= 0 && p < n) {
        bindWorld[i * 3 + 0] = bindWorld[p * 3 + 0] + bt[0]
        bindWorld[i * 3 + 1] = bindWorld[p * 3 + 1] + bt[1]
        bindWorld[i * 3 + 2] = bindWorld[p * 3 + 2] + bt[2]
      } else {
        bindWorld[i * 3 + 0] = bt[0]
        bindWorld[i * 3 + 1] = bt[1]
        bindWorld[i * 3 + 2] = bt[2]
      }
    }
    this.bindWorldPos = bindWorld
  }

  private initializeTweenBuffers(): void {
    const boneCount = this.skeleton.bones.length
    const morphCount = this.morphing.morphs.length

    // Pre-allocate Quat and Vec3 arrays to avoid reallocation during tweens
    const rotStartQuat: Quat[] = new Array(boneCount)
    const rotTargetQuat: Quat[] = new Array(boneCount)
    const transStartVec: Vec3[] = new Array(boneCount)
    const transTargetVec: Vec3[] = new Array(boneCount)
    for (let i = 0; i < boneCount; i++) {
      rotStartQuat[i] = Quat.identity()
      rotTargetQuat[i] = Quat.identity()
      transStartVec[i] = Vec3.zeros()
      transTargetVec[i] = Vec3.zeros()
    }

    this.tweenState = {
      // Bone rotation tweens
      rotActive: new Uint8Array(boneCount),
      rotStartQuat,
      rotTargetQuat,
      rotStartTimeMs: new Float32Array(boneCount),
      rotDurationMs: new Float32Array(boneCount),

      // Bone translation tweens
      transActive: new Uint8Array(boneCount),
      transStartVec,
      transTargetVec,
      transStartTimeMs: new Float32Array(boneCount),
      transDurationMs: new Float32Array(boneCount),

      // Morph weight tweens
      morphActive: new Uint8Array(morphCount),
      morphStartWeight: new Float32Array(morphCount),
      morphTargetWeight: new Float32Array(morphCount),
      morphStartTimeMs: new Float32Array(morphCount),
      morphDurationMs: new Float32Array(morphCount),
    }
  }

  private initializeRuntimeMorph(): void {
    const morphCount = this.morphing.morphs.length
    this.runtimeMorph = {
      nameIndex: this.morphing.morphs.reduce((acc, morph, index) => {
        acc[morph.name] = index
        return acc
      }, {} as Record<string, number>),
      weights: new Float32Array(morphCount),
    }
    const boneCount = this.skeleton.bones.length
    this.boneMorphPlan = []
    for (let i = 0; i < morphCount; i++) {
      const morph = this.morphing.morphs[i]
      if (morph.type !== 2 || !morph.boneOffsets) continue
      for (const off of morph.boneOffsets) {
        if (off.boneIndex < 0 || off.boneIndex >= boneCount) continue
        this.boneMorphPlan.push({
          morphIndex: i,
          boneIndex: off.boneIndex,
          translation: new Vec3(off.translation[0], off.translation[1], off.translation[2]),
          rotation: new Quat(off.rotation[0], off.rotation[1], off.rotation[2], off.rotation[3]),
        })
      }
    }
    const touched = new Set(this.boneMorphPlan.map((e) => e.boneIndex))
    this.boneMorphBones = [...touched]
    this.boneMorphRestoreR = this.boneMorphBones.map(() => Quat.identity())
    this.boneMorphRestoreT = this.boneMorphBones.map(() => Vec3.zeros())
    this.boneMorphApplied = false
  }

  /**
   * Bone morphs (type 2) compose over whatever the pose sources produced, the
   * same way boneRotationOffsets do — they are an offset on the animated local
   * transform, not a replacement for it. Re-applied every frame because each
   * pose source rewrites the locals it touches.
   *
   * Stages are the reason this exists: a door or a lift is rigged as a bone
   * morph and there is no VMD anywhere that drives it.
   */
  /**
   * Take the last frame's bone-morph offsets back off, before any pose source
   * runs.
   *
   * This cannot live at the top of applyBoneMorphs, which is where it used to
   * be. A pose source writes only the bones its clip keys, and it writes them
   * from the clip — so restoring afterwards overwrote the freshly animated pose
   * with a snapshot taken a frame earlier, and the re-snapshot immediately
   * below then saved that same stale value again. The result was not a drift or
   * a lag: every bone any bone morph touched stayed pinned to the first frame
   * the model was posed at, permanently, and at ANY weight — the restore ran
   * over the touched set before the weight test, so a morph sitting at 0 froze
   * its bones just as hard as one at 1.
   *
   * It reads as "the arms don't animate" because arms are what these morphs
   * touch: character models routinely ship T-Pose / A-Pose / ShouderBlend /
   * ElbowBlend adjusters on 腕 and ひじ, and nothing else in the rig is a
   * comparably popular bone-morph target.
   */
  private undoBoneMorphs(): void {
    if (!this.boneMorphApplied) return
    for (let i = 0; i < this.boneMorphBones.length; i++) {
      const b = this.boneMorphBones[i]
      this.runtimeSkeleton.localRotations[b].set(this.boneMorphRestoreR[i])
      this.runtimeSkeleton.localTranslations[b].set(this.boneMorphRestoreT[i])
    }
    this.boneMorphApplied = false
  }

  private applyBoneMorphs(): void {
    if (this.boneMorphPlan.length === 0) return

    // Snapshot the pose as the sources left it, so undoBoneMorphs can hand these
    // bones back unmorphed at the top of the next frame. The two halves are a
    // pair: without the undo a stage — which has no clip to rewrite its bones —
    // would compound the same offset every frame.
    for (let i = 0; i < this.boneMorphBones.length; i++) {
      const b = this.boneMorphBones[i]
      this.boneMorphRestoreR[i].set(this.runtimeSkeleton.localRotations[b])
      this.boneMorphRestoreT[i].set(this.runtimeSkeleton.localTranslations[b])
    }
    this.boneMorphApplied = true

    const weights = this.getEffectiveMorphWeights()
    for (const entry of this.boneMorphPlan) {
      const w = weights[entry.morphIndex]
      if (w < 0.0001) continue
      const t = this.runtimeSkeleton.localTranslations[entry.boneIndex]
      t.x += entry.translation.x * w
      t.y += entry.translation.y * w
      t.z += entry.translation.z * w
      // Scale the rotation by weight the way MMD does — slerp out of identity,
      // then compose. Multiplying components would not stay a unit quaternion.
      const r = this.runtimeSkeleton.localRotations[entry.boneIndex]
      Quat.slerpInto(_boneMorphIdentity, entry.rotation, w, _boneMorphQ)
      Quat.multiplyInto(r, _boneMorphQ, r)
    }
  }

  /** True (once) when effective morph weights changed — the engine re-derives
   *  material-morph uniforms from it. Separate from the GPU vertex path's flag
   *  so both can consume the same change. */
  consumeAuxMorphDirty(): boolean {
    const d = this.auxMorphDirty
    this.auxMorphDirty = false
    return d
  }

  /**
   * Morph indices this model can actually act on, so a UI never offers a control
   * that moves nothing.
   *
   * Driven directly: vertex (1), bone (2), material (8). Excluded: UV (3–7),
   * which are parsed and kept but not yet applied; flip (9) and impulse (10),
   * which are PMX 2.1 and would need the rigidbody solver.
   *
   * A group morph (0) is only as alive as what it points at — one referencing
   * nothing but UV morphs is just as dead as the UV morphs themselves, so it is
   * resolved rather than assumed.
   */
  getSupportedMorphIndices(): number[] {
    const morphs = this.morphing.morphs
    const drivable = (t: number) => t === 1 || t === 2 || t === 8
    // Groups can reference groups, so walk with a seen-set rather than recursing.
    const resolves = (start: number): boolean => {
      const seen = new Set<number>()
      const stack = [start]
      while (stack.length > 0) {
        const i = stack.pop()!
        if (seen.has(i) || i < 0 || i >= morphs.length) continue
        seen.add(i)
        const m = morphs[i]
        if (drivable(m.type)) return true
        if (m.type === 0 && m.groupReferences) {
          for (const ref of m.groupReferences) stack.push(ref.morphIndex)
        }
      }
      return false
    }
    const out: number[] = []
    for (let i = 0; i < morphs.length; i++) {
      const t = morphs[i].type
      if (drivable(t) || (t === 0 && resolves(i))) out.push(i)
    }
    return out
  }

  // Tween update - processes all tweens together with a single time reference
  // This avoids conflicts and ensures consistent timing across all tween types
  // Returns true if morph weights changed (needed for vertex buffer updates)
  private updateTweens(): boolean {
    const state = this.tweenState
    const now = this.tweenTimeMs // Single time reference for all tweens
    let morphChanged = false

    // Update bone rotation tweens
    const rotations = this.runtimeSkeleton.localRotations
    const boneCount = this.skeleton.bones.length
    for (let i = 0; i < boneCount; i++) {
      if (state.rotActive[i] !== 1) continue

      const startMs = state.rotStartTimeMs[i]
      const durMs = Math.max(1, state.rotDurationMs[i])
      const t = Math.max(0, Math.min(1, (now - startMs) / durMs))
      const e = t // Linear interpolation

      const result = Quat.slerp(state.rotStartQuat[i], state.rotTargetQuat[i], e)
      rotations[i].set(result)

      if (t >= 1) {
        state.rotActive[i] = 0
      }
    }

    // Update bone translation tweens
    const translations = this.runtimeSkeleton.localTranslations
    for (let i = 0; i < boneCount; i++) {
      if (state.transActive[i] !== 1) continue

      const startMs = state.transStartTimeMs[i]
      const durMs = Math.max(1, state.transDurationMs[i])
      const t = Math.max(0, Math.min(1, (now - startMs) / durMs))
      const e = t // Linear interpolation

      const startVec = state.transStartVec[i]
      const targetVec = state.transTargetVec[i]
      translations[i].x = startVec.x + (targetVec.x - startVec.x) * e
      translations[i].y = startVec.y + (targetVec.y - startVec.y) * e
      translations[i].z = startVec.z + (targetVec.z - startVec.z) * e

      if (t >= 1) {
        state.transActive[i] = 0
      }
    }

    // Update morph weight tweens
    const weights = this.runtimeMorph.weights
    const morphCount = this.morphing.morphs.length
    for (let i = 0; i < morphCount; i++) {
      if (state.morphActive[i] !== 1) continue

      const startMs = state.morphStartTimeMs[i]
      const durMs = Math.max(1, state.morphDurationMs[i])
      const t = Math.max(0, Math.min(1, (now - startMs) / durMs))
      const e = t // Linear interpolation

      const oldWeight = weights[i]
      weights[i] = state.morphStartWeight[i] + (state.morphTargetWeight[i] - state.morphStartWeight[i]) * e

      // Check if weight actually changed (accounting for floating point precision)
      if (Math.abs(weights[i] - oldWeight) > 1e-6) {
        morphChanged = true
      }

      if (t >= 1) {
        weights[i] = state.morphTargetWeight[i]
        state.morphActive[i] = 0
        // Check if final weight is different from old weight
        if (Math.abs(weights[i] - oldWeight) > 1e-6) {
          morphChanged = true
        }
      }
    }

    return morphChanged
  }

  getVertices(): Float32Array<ArrayBuffer> {
    return this.vertexData
  }

  /** PMX per-vertex edge scale, when the source had one. */
  private edgeScales: Float32Array | null = null
  private additionalUvs: Float32Array[]

  /** A PMX additional UV channel (1–4) as loaded, four floats a vertex — or
   *  null when the file has fewer. Its morphs (types 4–7) are in getMorphing(),
   *  with uvOffsets; the engine applies neither, a native look reads both. The
   *  base UV's own morphs (type 3) the engine does apply, with the vertex
   *  morphs. */
  getAdditionalUv(channel: number): Float32Array | null {
    return this.additionalUvs[channel - 1] ?? null
  }
  private outlineVertices: Float32Array<ArrayBuffer> | null = null

  /**
   * The outline hull's own vertex stream: per vertex, the smoothed rest-pose
   * normal (xyz) and the PMX edge scale (w). See outline-normals.ts. Built on
   * first ask — only models with an edge-flagged material ever ask.
   */
  getOutlineVertices(): Float32Array<ArrayBuffer> {
    this.outlineVertices ??= buildOutlineVertices(this.baseVertexData, VERTEX_STRIDE, this.indexData, this.edgeScales ?? undefined)
    return this.outlineVertices
  }

  getTextures(): Texture[] {
    return this.textures
  }

  /**
   * Material names as a document saved them, as this model has them now. A name
   * several materials shared in the file (each is now `name.001`…) stands for
   * all of them, which is what it meant when it was saved; any other name is
   * itself. No name twice.
   */
  expandMaterialNames(names: readonly string[]): string[] {
    const own = new Set(this.materials.map((m) => m.name))
    const out = new Set<string>()
    for (const name of names) {
      if (own.has(name)) out.add(name)
      else {
        const shared = this.materials.filter((m) => m.sourceName === name)
        if (shared.length) for (const m of shared) out.add(m.name)
        else out.add(name)
      }
    }
    return [...out]
  }

  getMaterials(): Material[] {
    return this.materials
  }

  getIndices(): Uint32Array<ArrayBuffer> {
    return this.indexData
  }

  /**
   * Bind-pose geometry for design-layer consumers — the cast swatch's
   * area-weighted colour extraction is the first. Positions and UVs are fresh
   * copies deinterleaved from the RETAINED vertex data (base, pre-morph: the
   * caller wants the model's shape, not whatever morph is live this frame), so
   * callers may mutate them freely. Indices are the live buffer, same contract
   * as getIndices — read-only. Per-material triangle ranges come from
   * getMaterials(): each material's vertexCount is its consecutive index run.
   */
  getGeometry(): { positions: Float32Array; uvs: Float32Array; indices: Uint32Array } {
    const count = this.vertexCount
    const positions = new Float32Array(count * 3)
    const uvs = new Float32Array(count * 2)
    const src = this.baseVertexData
    for (let i = 0; i < count; i++) {
      const vi = i * 8
      positions[i * 3] = src[vi]
      positions[i * 3 + 1] = src[vi + 1]
      positions[i * 3 + 2] = src[vi + 2]
      uvs[i * 2] = src[vi + 6]
      uvs[i * 2 + 1] = src[vi + 7]
    }
    return { positions, uvs, indices: this.indexData }
  }

  getSkeleton(): Skeleton {
    return this.skeleton
  }

  /**
   * Overwrites BASE (pre-morph) positions in place — a permanent geometry
   * edit (a bone scale's own vertex half), not a transient morph. Only the
   * CPU copy: the caller (Engine.setVertexPositions) owns pushing the same
   * change to whichever GPU buffer(s) actually feed the render this frame.
   */
  setVertexPositions(updates: readonly { index: number; position: readonly [number, number, number] }[]): void {
    for (const { index, position } of updates) {
      if (index < 0 || index >= this.vertexCount) continue
      const vi = index * VERTEX_STRIDE
      this.baseVertexData[vi] = position[0]
      this.baseVertexData[vi + 1] = position[1]
      this.baseVertexData[vi + 2] = position[2]
    }
  }

  // Direct bone local-transform accessors (used by interactive gizmo drag).
  // Readers return the live runtime state — callers that want a snapshot for
  // later comparison should `.clone()` the returned Quat / copy the Vec3.
  getBoneLocalRotation(boneIndex: number): Quat {
    return this.runtimeSkeleton.localRotations[boneIndex]
  }

  getBoneLocalTranslation(boneIndex: number): Vec3 {
    return this.runtimeSkeleton.localTranslations[boneIndex]
  }

  // Raw absolute-local translation write. NOT equivalent to
  // `moveBones({ name: v }, 0)` — moveBones treats the input as VMD-relative
  // (offset from bind pose) and runs convertVMDTranslationToLocal() over it.
  // Use this when you already have the final local translation (e.g. the
  // gizmo's computed target). For rotation, just use rotateBones(..., 0).
  setBoneLocalTranslation(boneIndex: number, v: Vec3): void {
    const t = this.runtimeSkeleton.localTranslations[boneIndex]
    t.x = v.x; t.y = v.y; t.z = v.z
    this.tweenState.transActive[boneIndex] = 0
  }

  // When true, update() skips applyPoseFromClip, so whatever was last written to
  // localRotations / localTranslations persists across frames. Used by gizmo drag
  // and other direct-manipulation flows to prevent the currently-shown clip from
  // overwriting manual edits each frame. Auto-cleared on play()/seek() so the user
  // gets back to normal playback without having to manage this flag explicitly.
  private clipApplySuspended = false
  setClipApplySuspended(suspended: boolean): void {
    this.clipApplySuspended = suspended
  }
  isClipApplySuspended(): boolean {
    return this.clipApplySuspended
  }

  /** A bone's posed matrix — model space, column-major, the live array rather
   *  than a copy. Null for a name this rig does not have. */
  getBoneWorldMatrix(boneName: string): Float32Array | null {
    const idx = this.runtimeSkeleton.nameIndex[boneName]
    if (idx === undefined || idx < 0) return null
    return this.runtimeSkeleton.worldMatrices[idx].values
  }

  /** A bone's posed matrix by INDEX — model space, column-major, the live
   *  array. For walking bones that share a name, which the name lookup
   *  collapses to one. Null past the end. */
  getBoneWorldMatrixAt(index: number): Float32Array | null {
    return this.runtimeSkeleton.worldMatrices[index]?.values ?? null
  }

  // World bone origin (world matrix col3); unknown name → null
  getBoneWorldPosition(boneName: string): Vec3 | null {
    const idx = this.runtimeSkeleton.nameIndex[boneName]
    if (idx === undefined || idx < 0) return null
    return this.runtimeSkeleton.worldMatrices[idx].getPosition()
  }

  /**
   * The point `distance` model units down a bone's own axis, posed — where
   * `#anchor <bone> along <d>` puts an effect. The axis is the bone's rest tail
   * direction (the way a PMX editor draws it pointing) turned by the bone's
   * pose, the same mapping the named-points tips use. Model space, like
   * getBoneWorldPosition. A bone with no tail has no axis: the joint itself.
   */
  getBonePointAlong(boneName: string, distance: number): Vec3 | null {
    const idx = this.runtimeSkeleton.nameIndex[boneName]
    if (idx === undefined || idx < 0) return null
    const w = this.runtimeSkeleton.worldMatrices[idx].values
    const t = this.skeleton.bones[idx]?.tail
    const len = t ? Math.hypot(t[0], t[1], t[2]) : 0
    if (!t || len < 1e-6) return new Vec3(w[12], w[13], w[14])
    const k = distance / len
    return new Vec3(
      w[12] + (w[0] * t[0] + w[4] * t[1] + w[8] * t[2]) * k,
      w[13] + (w[1] * t[0] + w[5] * t[1] + w[9] * t[2]) * k,
      w[14] + (w[2] * t[0] + w[6] * t[1] + w[10] * t[2]) * k,
    )
  }

  /**
   * A bone's forward axis, normalised — which way a foot points, where a head
   * looks. Model space, like getBoneWorldPosition: the caller composes the model
   * transform on top if it wants world space.
   *
   * Column 2 of the world matrix. Null for a name this rig does not have, which
   * is the ordinary case across rigs that spell bones differently.
   */
  getBoneWorldForward(boneName: string): Vec3 | null {
    const idx = this.runtimeSkeleton.nameIndex[boneName]
    if (idx === undefined || idx < 0) return null
    const m = this.runtimeSkeleton.worldMatrices[idx].values
    const len = Math.hypot(m[8], m[9], m[10])
    if (len < 1e-8) return null
    return new Vec3(m[8] / len, m[9] / len, m[10] / len)
  }

  getSkinning(): Skinning {
    return this.skinning
  }

  // True when the PMX carried a usable rigidbody section. False means the
  // model renders but has no physics — surface this in the UI instead of
  // letting it read as "physics silently broken".
  hasPhysicsData(): boolean {
    return this.rigidbodies.length > 0
  }

  // Non-fatal PMX parse problems (truncated sections, suspicious counts…).
  getLoadWarnings(): readonly string[] {
    return this.loadWarnings
  }

  /** Post-pose local rotation offsets by bone index (see setBoneRotationOffset). */
  private readonly boneRotationOffsets = new Map<number, Quat>()

  // ─── Eyes on a target ────────────────────────────────────────────────
  /** What setEyeTracking asked for, or null while the eyes are the motion's. */
  private eyeTracking: { strength: number; range: number } | null = null
  /** Where the eyes are asked to look, MODEL space — set by the host each
   *  frame before update(); the camera, as the host uses it. */
  private readonly gazeTarget = new Vec3(0, 0, 0)
  private gazeTargetSet = false
  /** The gaze as it stands, per eye (左, 右), in degrees — kept so the eyes can
   *  HOLD when the camera goes behind her. */
  private readonly eyeYaw = [0, 0]
  private readonly eyePitch = [0, 0]
  private eyeSubset: Int32Array | null = null
  /** From between the eyes toward the target, model space — what the eyes
   *  are on, as opposed to the fraction of the way they turn. */
  private readonly gazeDir = new Vec3(0, 0, 0)
  private gazeDirSet = false
  /** Set when the eyes are handed back, so the next update starts them from
   *  rest before the pose sources run — see update(). */
  private eyesReleased = false

  /**
   * Eyes on a target — the camera, as the host uses it.
   *
   * BONES, NOT MORPHS. MMD gaze is the 両目 → 左目/右目 chain, 両目 driving
   * both through 付与; morphs shape the lids and never steer the iris. The
   * solve writes 左目 and 右目 and holds 両目 at identity so its append cannot
   * stack on top.
   *
   * LIVE, EVERY FRAME — after the motion, IK and 付与 have had their say and
   * before the world pass the skin reads. So it holds under an orbit camera
   * the same as under a camera motion, and an export sees what the editor did.
   *
   * `strength` is how much of the solved gaze replaces the motion's own;
   * `range` the yaw the eye reaches with the camera at 90°, in degrees — the
   * vertical reaches a fraction of it. Null gives the eyes back.
   */
  setEyeTracking(options: EyeTrackingOptions | null): void {
    if (!options) {
      if (this.eyeTracking !== null) this.eyesReleased = true
      this.eyeTracking = null
      this.gazeDirSet = false
      return
    }
    const first = this.eyeTracking === null
    this.eyeTracking = {
      strength: Math.min(1, Math.max(0, options.strength ?? 1)),
      range: Math.min(30, Math.max(2, options.range ?? 20)),
    }
    if (first) {
      this.eyeYaw[0] = this.eyeYaw[1] = 0
      this.eyePitch[0] = this.eyePitch[1] = 0
    }
  }

  hasEyeTracking(): boolean {
    return this.eyeTracking !== null
  }

  // ─── Head on a target ────────────────────────────────────────────────
  /** What setHeadTracking asked for, or null while the head is the motion's.
   *  `releasing` while it eases back after being switched off. */
  private headTracking: { strength: number; releasing: boolean } | null = null
  /** Whether this frame's target is one the head should turn to — see
   *  setGazeTarget's `head`. */
  private headTargetSet = false
  /** The point the head looks at, MODEL space, eased toward the target. */
  private readonly headLook = new Vec3(0, 0, 0)
  private headLookSet = false
  /** How much of the turn is taken, 0..1, faded rather than switched. */
  private headWeight = 0
  /** The turn held while the target is behind her (degrees, before the
   *  weight), and how much of it stands over the live one: 1 the moment the
   *  target goes behind, easing back to 0 as it comes round. */
  private headHeldYaw = 0
  private headHeldPitch = 0
  private headHold = 0
  /** 上半身2, 首 and 頭 as the motion had them before the solve turned them:
   *  put back at the start of the next update, since a clip writes only the
   *  bones it keys and the turn would otherwise pile up frame on frame. */
  private readonly headBase: [Quat, Quat, Quat] = [Quat.identity(), Quat.identity(), Quat.identity()]
  private headWritten = false
  private headSubset: Int32Array | null = null

  /**
   * Head on a target — the camera, as the host uses it. 首 and 頭 turn toward
   * it over whatever the motion does, so she faces the shot while she dances.
   *
   * LIVE, EVERY FRAME, after IK and before the eyes (which then cover the
   * rest) and before physics, so the hair swings with the turn.
   *
   * What makes it read as a person rather than a turret:
   *  - OVER THE MOTION. Measured each frame in the head's frame as the motion
   *    left it, and only three quarters of the way sideways (all the way up
   *    and down): the eyes take the rest,
   *    and a quarter of the motion's own head movement stays in.
   *  - DOWN THE CHAIN. The upper chest takes a little of a sideways turn, the
   *    neck a third, the head the rest, no roll.
   *  - SOFT LIMITS. Sideways about 60°, up and down 50°, eased into, and
   *    measured from between the eyes.
   *  - EASED ON THE POINT, not the turn: the point looked at follows the
   *    camera quickly, so a moving camera is followed smoothly and a still one
   *    is held, whatever the dance does.
   *  - BEHIND HER, THE TURN HOLDS. Past 115° off her facing it keeps the
   *    turn it had, as the eyes do, rather than resetting or whipping over
   *    to the other shoulder, and eases back onto the camera as it comes
   *    round.
   *
   * Null fades the turn out, then hands the head back to the motion.
   */
  setHeadTracking(options: HeadTrackingOptions | null): void {
    if (!options) {
      if (this.headTracking) this.headTracking.releasing = true
      return
    }
    const strength = Math.min(1, Math.max(0, options.strength ?? 1))
    if (!this.headTracking) {
      this.headLookSet = false
      this.headWeight = 0
      this.headHeldYaw = this.headHeldPitch = this.headHold = 0
    }
    this.headTracking = { strength, releasing: false }
  }

  /** True while the head is turned, or still easing back. */
  hasHeadTracking(): boolean {
    return this.headTracking !== null
  }

  // ─── Auto blink ──────────────────────────────────────────────────────
  /** The closing morphs auto blink drives (one for both eyes, or a left and
   *  right pair), or null while it is off. */
  private autoBlink: {
    morphs: number[]
    /** Each morph's weight without the blink: what the motion or the host set,
     *  handed back when the blink goes off. */
    base: number[]
    /** What the blink last wrote, to tell a fresh write from our own. */
    written: number[]
    clock: number
    /** When the current blink started, and the next. */
    start: number
    next: number
    count: number
    /** Whether the current blink is the first of a double. */
    double: boolean
    /** Whether it is either blink of a double: those run quicker. */
    pair: boolean
    options: Required<AutoBlinkOptions>
  } | null = null

  /**
   * Auto blink: she blinks every few seconds on her own, as eyes do — a
   * natural irregular gap around `interval`, now and then a double blink.
   *
   * A MORPH, on the model's own closing morph (まばたき, or a left and right
   * wink pair when there is none). It OWNS that morph while on, as eye
   * tracking owns the eye bones: a morph motion's own まばたき keys are
   * replaced, and handed back when it goes off. Its other expressions (a
   * smile, a wince) play as keyed. Steps on the scene clock (the delta
   * update() is handed, every frame, playing or paused) through a fixed
   * sequence of gaps.
   *
   * Null hands the morph back. Returns false for a model with no closing morph.
   */
  setAutoBlink(options: AutoBlinkOptions | null): boolean {
    if (!options) {
      const b = this.autoBlink
      if (b) {
        b.morphs.forEach((m, i) => (this.runtimeMorph.weights[m] = b.base[i]))
        this.morphsDirty = true
      }
      this.autoBlink = null
      return true
    }
    const opts: Required<AutoBlinkOptions> = {
      interval: Math.min(10, Math.max(1, options.interval ?? 4)),
      speed: Math.min(2, Math.max(0.5, options.speed ?? 1)),
      double: options.double ?? true,
    }
    if (this.autoBlink) {
      // A new interval takes from the next gap on; the current one stands.
      this.autoBlink.options = opts
      return true
    }
    const morphs = this.blinkMorphs()
    if (!morphs) return false
    const weights = this.runtimeMorph.weights
    this.autoBlink = {
      morphs,
      base: morphs.map((m) => weights[m]),
      written: morphs.map((m) => weights[m]),
      clock: 0,
      start: -1,
      next: blinkGap(0, opts.interval),
      count: 0,
      double: false,
      pair: false,
      options: opts,
    }
    return true
  }

  getAutoBlink(): Required<AutoBlinkOptions> | null {
    return this.autoBlink ? { ...this.autoBlink.options } : null
  }

  /** The morphs that close both eyes, by the names MMD, VRoid and the usual
   *  converters give them. A smile or a wince closes them too and is no blink. */
  private blinkMorphs(): number[] | null {
    const ni = this.runtimeMorph.nameIndex
    for (const n of BLINK_BOTH) if (ni[n] !== undefined) return [ni[n]]
    for (const [l, r] of BLINK_PAIRS) if (ni[l] !== undefined && ni[r] !== undefined) return [ni[l], ni[r]]
    return null
  }

  /** One frame of auto blink, after the pose sources set the morphs and before
   *  they are applied. True when it moved a weight. */
  private stepAutoBlink(dt: number): boolean {
    const b = this.autoBlink!
    const { interval, speed, double } = b.options
    const weights = this.runtimeMorph.weights
    // A weight that is not what we wrote was set afresh this frame.
    for (let i = 0; i < b.morphs.length; i++) {
      const w = weights[b.morphs[i]]
      if (w !== b.written[i]) b.base[i] = w
    }
    if (dt > 0) b.clock += dt
    // A seek back (or a scrub to the start) begins the sequence again.
    if (dt < 0) {
      b.clock = 0
      b.start = -1
      b.count = 0
      b.double = false
      b.pair = false
      b.next = blinkGap(0, interval)
    }
    // A loop, so a long jump forward lands on the blink it is in, not on each one passed.
    while (b.clock >= b.next) {
      b.start = b.next
      b.count++
      // Now and then a second blink follows straight after the first — never a third.
      const second = b.double
      b.double = double && !second && blinkHash(b.count * 7 + 3) < BLINK_DOUBLE
      b.pair = b.double || second
      b.next = b.start + (b.double ? BLINK_DOUBLE_GAP / speed : blinkGap(b.count, interval))
    }
    const w = blinkCurve((b.clock - b.start) * speed * (b.pair ? BLINK_DOUBLE_PACE : 1))
    let changed = false
    for (let i = 0; i < b.morphs.length; i++) {
      if (weights[b.morphs[i]] !== w) {
        weights[b.morphs[i]] = w
        changed = true
      }
      // Read back: the weights are float32, and a float64 kept here never
      // compares equal, so our own write passed for the motion's next frame.
      b.written[i] = weights[b.morphs[i]]
    }
    return changed
  }

  /**
   * Where she looks: a unit direction in model space, or null for a model
   * without eye bones. See RzSubject.gaze.
   *
   * Exact while the eyes are on something (setEyeTracking). Otherwise the
   * motion's own eye turn UNDONE THROUGH THE RANGE MAP: an eye bone turns a
   * fraction of the way toward what it looks at — on an anime face a few
   * degrees of bone read as a long look, which is why the map exists — and
   * this gives back the whole of it, so a beam or a light can go where the
   * eye visibly looks rather than down the bone's axis. The inverse of the
   * map the eyes would be under, both eyes averaged.
   */
  getGaze(): Vec3 | null {
    if (this.eyeTracking !== null && this.gazeDirSet) return new Vec3(this.gazeDir.x, this.gazeDir.y, this.gazeDir.z)
    const ni = this.runtimeSkeleton.nameIndex
    const head = ni["頭"]
    const left = ni["左目"]
    const right = ni["右目"]
    if (head === undefined || left === undefined || right === undefined) return null
    const worldMats = this.runtimeSkeleton.worldMatrices
    const hm = worldMats[head].values
    const hx = _eyeHx.setXYZ(hm[0], hm[1], hm[2]).normalizeInPlace()
    const hy = _eyeHy.setXYZ(hm[4], hm[5], hm[6]).normalizeInPlace()
    const hz = _eyeHz.setXYZ(hm[8], hm[9], hm[10]).normalizeInPlace()
    const range = this.eyeTracking?.range ?? 20
    const deg = 180 / Math.PI
    let yaw = 0
    let pitch = 0
    for (let e = 0; e < 2; e++) {
      const em = worldMats[e === 0 ? left : right].values
      // The eye looks down its local -Z: the third column, negated.
      const ax = _eyeDir.setXYZ(-em[8], -em[9], -em[10]).normalizeInPlace()
      const lx = ax.x * hx.x + ax.y * hx.y + ax.z * hx.z
      const ly = ax.x * hy.x + ax.y * hy.y + ax.z * hy.z
      const lz = -(ax.x * hz.x + ax.y * hz.y + ax.z * hz.z)
      const y = Math.atan2(lx, lz) * deg
      const p = Math.asin(Math.max(-1, Math.min(1, ly))) * deg
      // rangeMap ran 75° onto `range` and 45° onto its fractions; this runs back.
      yaw += Math.max(-75, Math.min(75, (y * 75) / range)) * 0.5
      pitch += (p > 0 ? Math.min(45, (p * 45) / (0.22 * range)) : Math.max(-45, (p * 45) / (0.3 * range))) * 0.5
    }
    const ry = yaw / deg
    const rp = pitch / deg
    const x = Math.sin(ry) * Math.cos(rp)
    const y = Math.sin(rp)
    const z = -Math.cos(ry) * Math.cos(rp)
    return new Vec3(hx.x * x + hy.x * y + hz.x * z, hx.y * x + hy.y * y + hz.y * z, hx.z * x + hy.z * y + hz.z * z).normalizeInPlace()
  }

  /** Where the eyes (and the head, under setHeadTracking) look, in MODEL
   *  space. Set each frame before update(); null leaves them to the motion
   *  until a target is set again. `head` false keeps the head off it this
   *  frame — her own first-person camera, which turning toward would chase
   *  itself — and the head eases back to the motion's. */
  setGazeTarget(target: Vec3 | null, head = true): void {
    if (!target) {
      this.gazeTargetSet = false
      this.gazeDirSet = false
      this.headTargetSet = false
      return
    }
    this.gazeTarget.set(target)
    this.gazeTargetSet = true
    this.headTargetSet = head
  }

  /**
   * The head solve — see setHeadTracking. Reads the head as IK left it,
   * writes 首 and 頭, and brings the world matrices under them up to date
   * for the eyes, the skin and physics.
   */
  private solveHead(dt: number): void {
    const t = this.headTracking
    if (!t) return
    const ni = this.runtimeSkeleton.nameIndex
    const head = ni["頭"]
    if (head === undefined) return
    const neck = ni["首"]
    const chest = ni["上半身2"]
    const bones = this.skeleton.bones
    const rots = this.runtimeSkeleton.localRotations
    const worldMats = this.runtimeSkeleton.worldMatrices
    const hm = worldMats[head].values
    const deg = 180 / Math.PI
    const step = dt > 0 ? dt : 0
    const hx = _headHx.setXYZ(hm[0], hm[1], hm[2]).normalizeInPlace()
    const hy = _headHy.setXYZ(hm[4], hm[5], hm[6]).normalizeInPlace()
    const hz = _headHz.setXYZ(hm[8], hm[9], hm[10]).normalizeInPlace()

    // The point looked at, eased toward the target; it starts on the target,
    // the fade-in being the ease into the turn.
    let wantWeight = 0
    let behind = false
    if (!t.releasing && this.headTargetSet) {
      const g = this.gazeTarget
      const l = this.headLook
      if (!this.headLookSet) {
        l.set(g)
        this.headLookSet = true
      } else {
        const a = 1 - Math.exp(-HEAD_FOLLOW * step)
        l.setXYZ(l.x + (g.x - l.x) * a, l.y + (g.y - l.y) * a, l.z + (g.z - l.z) * a)
      }
      const d = _headDir.setXYZ(g.x - hm[12], g.y - hm[13], g.z - hm[14]).normalizeInPlace()
      const off = Math.acos(Math.max(-1, Math.min(1, -(d.x * hz.x + d.y * hz.y + d.z * hz.z)))) * deg
      behind = off >= HEAD_GIVE_UP
      wantWeight = t.strength
    }
    this.headWeight += (wantWeight - this.headWeight) * (1 - Math.exp(-HEAD_FADE * step))
    // Faded out after a switch-off: hand the head over.
    if (t.releasing && this.headWeight < 0.002) {
      this.headTracking = null
      this.headWeight = 0
      this.headLookSet = false
      return
    }
    if (this.headWeight < 1e-4 || !this.headLookSet) return

    // The eased point in the motion's head frame this frame, softly limited.
    // Seen from between the eyes, not the head bone at the base of the skull:
    // from there a camera level with her eyes is above her, and she lifts her
    // chin to it.
    const le = ni["左目"]
    const re = ni["右目"]
    let ox = hm[12], oy = hm[13], oz = hm[14]
    if (le !== undefined && re !== undefined) {
      const lm = worldMats[le].values
      const rm = worldMats[re].values
      ox = (lm[12] + rm[12]) * 0.5
      oy = (lm[13] + rm[13]) * 0.5
      oz = (lm[14] + rm[14]) * 0.5
    }
    const l = this.headLook
    const d = _headDir.setXYZ(l.x - ox, l.y - oy, l.z - oz).normalizeInPlace()
    const lx = d.x * hx.x + d.y * hx.y + d.z * hx.z
    const ly = d.x * hy.x + d.y * hy.y + d.z * hy.z
    const lz = -(d.x * hz.x + d.y * hz.y + d.z * hz.z)
    const rawPitch = Math.asin(Math.max(-1, Math.min(1, ly))) * deg
    const liveYaw = softLimit(Math.atan2(lx, lz) * deg, HEAD_YAW_MAX)
    const livePitch = softLimit(rawPitch, rawPitch > 0 ? HEAD_UP_MAX : HEAD_DOWN_MAX)
    // Behind her the held turn takes over at once — it is the last live one,
    // so nothing jumps — and lets go gradually as the camera comes round.
    // Going behind again mid-way back holds the turn as it then stands.
    if (behind) {
      if (this.headHold < 1) {
        this.headHeldYaw = liveYaw + (this.headHeldYaw - liveYaw) * this.headHold
        this.headHeldPitch = livePitch + (this.headHeldPitch - livePitch) * this.headHold
        this.headHold = 1
      }
    } else {
      this.headHold -= this.headHold * (1 - Math.exp(-HEAD_FADE * step))
      if (this.headHold < 0.001) this.headHold = 0
    }
    const k = HEAD_SHARE * this.headWeight
    const hold = this.headHold
    const turnYaw = (liveYaw + (this.headHeldYaw - liveYaw) * hold) * k
    const turnPitch = (livePitch + (this.headHeldPitch - livePitch) * hold) * HEAD_PITCH_SHARE * this.headWeight

    // The turn in the head's own frame (forward -Z), then in model space:
    // H · q · H⁻¹, H the head's world rotation as the motion left it.
    const turnFor = (yawShare: number, pitchShare: number, out: Quat): Quat => {
      const ry = (turnYaw * yawShare) / deg
      const rp = (turnPitch * pitchShare) / deg
      const aim = _headAim.setXYZ(Math.sin(ry) * Math.cos(rp), Math.sin(rp), -Math.cos(ry) * Math.cos(rp))
      Quat.fromUnitVectorsInto(_eyeFwd, aim, _headQ)
      Quat.multiplyInto(_headW, _headQ, out)
      return Quat.multiplyInto(out, _headWi, out)
    }
    Mat4.toQuatFromArrayInto(worldMats[head].values, 0, _headW).normalize()
    Quat.conjugateInto(_headW, _headWi)
    // A bone turned by a model-space rotation R keeps its parent: its local
    // becomes P⁻¹ · R · P · local, P the parent's world rotation.
    const turnBone = (idx: number, r: Quat, parentWorld: Quat): void => {
      Quat.conjugateInto(parentWorld, _headPi)
      const q = rots[idx]
      Quat.multiplyInto(parentWorld, q, q)
      Quat.multiplyInto(r, q, q)
      Quat.multiplyInto(_headPi, q, q)
      q.normalize()
    }
    const parentRot = (idx: number, out: Quat): Quat => {
      const p = bones[idx].parentIndex
      if (p < 0) return out.setIdentity()
      return Mat4.toQuatFromArrayInto(worldMats[p].values, 0, out).normalize()
    }

    // Down the chain, each link taking its share of the whole turn. A link's
    // turn moves everything under it, so the next link's parent is that turn
    // over what it was, and the next link takes only what is still left.
    this.headWritten = true
    this.headBase[2].set(rots[head])
    if (neck !== undefined) this.headBase[1].set(rots[neck])
    if (chest !== undefined) this.headBase[0].set(rots[chest])
    _headDone.setIdentity()
    let yawShare = 0
    let pitchShare = 0
    for (const [idx, yawPart, pitchPart] of [
      [chest, CHEST_SHARE, 0],
      [neck, NECK_SHARE, NECK_SHARE],
      [head, 1, 1],
    ] as [number | undefined, number, number][]) {
      if (idx === undefined) continue
      yawShare = idx === head ? 1 : Math.min(1, yawShare + yawPart)
      pitchShare = idx === head ? 1 : Math.min(1, pitchShare + pitchPart)
      // This link's turn: the turn up to here, less what is already done.
      turnFor(yawShare, pitchShare, _headTurn)
      Quat.conjugateInto(_headDone, _headNeck)
      Quat.multiplyInto(_headTurn, _headNeck, _headNeck)
      parentRot(idx, _headP)
      // The parent's world as it stood before this solve, so put the turns
      // already done over it — only the chest's parent is untouched.
      Quat.multiplyInto(_headDone, _headP, _headP)
      turnBone(idx, _headNeck, _headP)
      _headDone.set(_headTurn)
    }
    this.headSubset ??= this.eyeFollowers([chest ?? neck ?? head])
    this.computeWorldMatrices(this.headSubset)
  }

  /**
   * The eye solve. Reads the head as IK left it, writes 左目/右目 and holds 両目.
   * Angles are taken in the head's frame with forward = -Z, the way the model
   * rests, and the rotation is the arc from that rest forward.
   *
   * What makes it read as alive rather than possessed, in order:
   *  - BEHIND HER, THE EYES HOLD. Past 90° off her facing there is no target
   *    to chase and nothing to return to: they keep where they were. Handing
   *    them back to the motion read as a reset, and crossing straight behind
   *    would flip the held side; a hold does neither, and they pick up again
   *    as the camera comes round.
   *  - VRM'S RANGE MAP, not an aim. The target's whole 90° of offset maps
   *    linearly onto the eye's few degrees (VRMC_vrm lookAt.rangeMap), so a
   *    camera 20° above her draws a fraction of a degree of look-up rather
   *    than the most she has. Aiming the eye and clamping saturated almost at
   *    once, and an MMD iris is most of the eyeball — a few degrees of pitch
   *    carries it under the lid — so the vertical scales are a fraction of the
   *    horizontal one.
   *  - IMMEDIATE, as VRM applies it. Any smoothing or dead band read as the
   *    eyes lagging the camera.
   *  - VERGENCE. Each eye takes its own direction, so a close camera
   *    converges them a little.
   *  - NO ROLL. The rotation is the shortest arc from the rest forward.
   */
  private solveEyes(): void {
    const t = this.eyeTracking
    if (!t) return
    const ni = this.runtimeSkeleton.nameIndex
    const head = ni["頭"]
    const left = ni["左目"]
    const right = ni["右目"]
    if (head === undefined || left === undefined || right === undefined) return
    const both = ni["両目"]
    const rots = this.runtimeSkeleton.localRotations
    const worldMats = this.runtimeSkeleton.worldMatrices
    const hm = worldMats[head].values
    // The head's axes in model space: its columns. The head LOOKS along its
    // local -Z — MMD models rest facing -Z — so forward is the third column
    // negated.
    const hx = _eyeHx.setXYZ(hm[0], hm[1], hm[2]).normalizeInPlace()
    const hy = _eyeHy.setXYZ(hm[4], hm[5], hm[6]).normalizeInPlace()
    const hz = _eyeHz.setXYZ(hm[8], hm[9], hm[10]).normalizeInPlace()
    const g = this.gazeTarget
    const toHead = _eyeDir.setXYZ(g.x - hm[12], g.y - hm[13], g.z - hm[14]).normalizeInPlace()
    const behind = -(toHead.x * hz.x + toHead.y * hz.y + toHead.z * hz.z) < 0
    const w = t.strength
    const bothRot = both !== undefined ? rots[both] : null
    // The gaze itself, for the cast: from between the eyes to the target.
    {
      const lm = worldMats[left].values
      const rm = worldMats[right].values
      const mx = (lm[12] + rm[12]) * 0.5
      const my = (lm[13] + rm[13]) * 0.5
      const mz = (lm[14] + rm[14]) * 0.5
      this.gazeDir.setXYZ(g.x - mx, g.y - my, g.z - mz).normalizeInPlace()
      this.gazeDirSet = true
    }
    // Both map a shorter input range than VRM's 90°: the eye reaches its full
    // yaw with the camera at 75°, and the vertical — a camera is rarely far
    // above or below her — its little at 45°.
    const yawOut = t.range
    const upOut = t.range * 0.22
    const downOut = t.range * 0.3
    const deg = 180 / Math.PI
    for (let e = 0; e < 2; e++) {
      const idx = e === 0 ? left : right
      const em = worldMats[idx].values
      // From this eye to the target, in the head's frame.
      const d = _eyeDir.setXYZ(g.x - em[12], g.y - em[13], g.z - em[14]).normalizeInPlace()
      const lx = d.x * hx.x + d.y * hx.y + d.z * hx.z
      const ly = d.x * hy.x + d.y * hy.y + d.z * hy.z
      const lz = -(d.x * hz.x + d.y * hz.y + d.z * hz.z)
      const yaw = Math.atan2(lx, lz) * deg
      const pitch = Math.asin(Math.max(-1, Math.min(1, ly))) * deg
      if (!behind) {
        this.eyeYaw[e] = rangeMap(yaw, 75, yawOut)
        this.eyePitch[e] = rangeMap(pitch, 45, pitch > 0 ? upOut : downOut)
      }
      const ry = this.eyeYaw[e] / deg
      const rp = this.eyePitch[e] / deg
      const gaze = _eyeGaze.setXYZ(Math.sin(ry) * Math.cos(rp), Math.sin(rp), -Math.cos(ry) * Math.cos(rp))
      Quat.fromUnitVectorsInto(_eyeFwd, gaze, _eyeQuat)
      // Over the motion's own gaze — what 両目 and this eye together had.
      const own = rots[idx]
      if (bothRot) Quat.multiplyInto(bothRot, own, _eyeOwn)
      else _eyeOwn.set(own)
      Quat.slerpInto(_eyeOwn, _eyeQuat, w, own)
    }
    if (bothRot) bothRot.setIdentity()
    // The eye bones and everything that follows them — the bones under them
    // and the bones inheriting from them. Rigs often weight the eyeball to one
    // of those (左目2, a 付与 child), and a motion keying the eyes left it on
    // the motion's gaze: the full pass had already run.
    this.eyeSubset ??= this.eyeFollowers(both !== undefined ? [both, left, right] : [left, right])
    this.appendOwnA = left
    this.appendOwnB = right
    this.computeWorldMatrices(this.eyeSubset)
    this.appendOwnA = this.appendOwnB = -1
  }

  /** The seeds, their descendants and their 付与 inheritors, transitively, in
   *  deform order. */
  private eyeFollowers(seeds: number[]): Int32Array {
    const bones = this.skeleton.bones
    const n = bones.length
    const affected = new Uint8Array(n)
    for (const s of seeds) affected[s] = 1
    let changed = true
    while (changed) {
      changed = false
      for (let k = 0; k < n; k++) {
        const i = this.deformOrder[k]
        if (affected[i]) continue
        const b = bones[i]
        const ap = b.appendParentIndex
        const inherits = (b.appendRotate || b.appendMove) && ap !== undefined && ap >= 0 && ap < n && affected[ap]
        if (inherits || (b.parentIndex >= 0 && affected[b.parentIndex])) {
          affected[i] = 1
          changed = true
        }
      }
    }
    const order: number[] = []
    for (let k = 0; k < n; k++) {
      const i = this.deformOrder[k]
      if (affected[i]) order.push(i)
    }
    return Int32Array.from(order)
  }

  /** Compose a constant local rotation onto a bone AFTER every pose source (clip,
   *  blend, tween) each frame — the classic MMD "heel correction": pitch the 足首
   *  bones so a motion authored for flat shoes grounds a heeled model. Persists
   *  across play()/show(); pass null to clear. */
  setBoneRotationOffset(boneName: string, rotation: Quat | null): boolean {
    const idx = this.runtimeSkeleton.nameIndex[boneName]
    if (idx === undefined || idx < 0) return false
    if (rotation === null) this.boneRotationOffsets.delete(idx)
    else this.boneRotationOffsets.set(idx, rotation.clone())
    return true
  }

  getRigidbodies(): Rigidbody[] {
    return this.rigidbodies
  }

  getJoints(): Joint[] {
    return this.joints
  }

  getMorphing(): Morphing {
    return this.morphing
  }

  getMorphWeights(): Float32Array {
    return this.runtimeMorph.weights
  }

  // ------- Bone helpers (API) -------

  rotateBones(boneRotations: Record<string, Quat>, durationMs?: number): void {
    const state = this.tweenState
    // Clone and normalize to avoid mutating input
    Object.values(boneRotations).forEach((q) => q.normalize())
    const now = this.tweenTimeMs
    const dur = durationMs && durationMs > 0 ? durationMs : 0

    for (const [name, targetQuat] of Object.entries(boneRotations)) {
      const idx = this.runtimeSkeleton.nameIndex[name] ?? -1
      if (idx < 0 || idx >= this.skeleton.bones.length) continue

      const rotations = this.runtimeSkeleton.localRotations
      const targetNorm = targetQuat

      if (dur === 0) {
        rotations[idx].set(targetNorm)
        state.rotActive[idx] = 0
        continue
      }

      const currentRot = rotations[idx]
      let sx = currentRot.x
      let sy = currentRot.y
      let sz = currentRot.z
      let sw = currentRot.w

      if (state.rotActive[idx] === 1) {
        const startMs = state.rotStartTimeMs[idx]
        const prevDur = Math.max(1, state.rotDurationMs[idx])
        const t = Math.max(0, Math.min(1, (now - startMs) / prevDur))
        const e = t // Linear interpolation
        const result = Quat.slerp(state.rotStartQuat[idx], state.rotTargetQuat[idx], e)
        sx = result.x
        sy = result.y
        sz = result.z
        sw = result.w
      }

      state.rotStartQuat[idx].x = sx
      state.rotStartQuat[idx].y = sy
      state.rotStartQuat[idx].z = sz
      state.rotStartQuat[idx].w = sw
      state.rotTargetQuat[idx].set(targetNorm)
      state.rotStartTimeMs[idx] = now
      state.rotDurationMs[idx] = dur
      state.rotActive[idx] = 1
    }
  }

  // Move bones using VMD-style relative translations (relative to bind pose world position)
  // This is the default behavior for VMD animations
  moveBones(boneTranslations: Record<string, Vec3>, durationMs?: number): void {
    const state = this.tweenState
    const now = this.tweenTimeMs
    const dur = durationMs && durationMs > 0 ? durationMs : 0

    for (const [name, vmdRelativeTranslation] of Object.entries(boneTranslations)) {
      const idx = this.runtimeSkeleton.nameIndex[name] ?? -1
      if (idx < 0 || idx >= this.skeleton.bones.length) continue

      const translations = this.runtimeSkeleton.localTranslations

      // Convert VMD relative translation to local translation
      const localTranslation = this.convertVMDTranslationToLocal(idx, vmdRelativeTranslation)
      const [tx, ty, tz] = [localTranslation.x, localTranslation.y, localTranslation.z]

      if (dur === 0) {
        translations[idx].x = tx
        translations[idx].y = ty
        translations[idx].z = tz
        state.transActive[idx] = 0
        continue
      }

      const currentTrans = translations[idx]
      let sx = currentTrans.x
      let sy = currentTrans.y
      let sz = currentTrans.z

      if (state.transActive[idx] === 1) {
        const startMs = state.transStartTimeMs[idx]
        const prevDur = Math.max(1, state.transDurationMs[idx])
        const t = Math.max(0, Math.min(1, (now - startMs) / prevDur))
        const e = t // Linear interpolation
        const startVec = state.transStartVec[idx]
        const targetVec = state.transTargetVec[idx]
        sx = startVec.x + (targetVec.x - startVec.x) * e
        sy = startVec.y + (targetVec.y - startVec.y) * e
        sz = startVec.z + (targetVec.z - startVec.z) * e
      }

      state.transStartVec[idx].x = sx
      state.transStartVec[idx].y = sy
      state.transStartVec[idx].z = sz
      state.transTargetVec[idx].x = tx
      state.transTargetVec[idx].y = ty
      state.transTargetVec[idx].z = tz
      state.transStartTimeMs[idx] = now
      state.transDurationMs[idx] = dur
      state.transActive[idx] = 1
    }
  }

  // VMD translation (world delta from bind pose) → bone local space; optional rotation for animation vs IK
  // Returns a REUSED scratch Vec3 (_convOut) — callers must copy immediately (they do:
  // .set() / destructure). Zero allocation; result is bit-identical to the previous
  // recursive implementation (verified numerically).
  private convertVMDTranslationToLocal(boneIdx: number, vmdRelativeTranslation: Vec3, rotation?: Quat): Vec3 {
    const bone = this.skeleton.bones[boneIdx]
    const bindWorld = this.bindWorldPos
    const bt = bone.bindTranslation
    const p = bone.parentIndex

    // afterBindTranslation = (bindWorld[bone] + vmd − bindWorld[parent]) − bindTranslation.
    // (Algebraically this reduces to vmd, since bindWorld[bone] = bindWorld[parent] +
    // bindTranslation, but the explicit form keeps the result bit-identical to before.)
    const bi3 = boneIdx * 3
    const targetX = bindWorld[bi3 + 0] + vmdRelativeTranslation.x
    const targetY = bindWorld[bi3 + 1] + vmdRelativeTranslation.y
    const targetZ = bindWorld[bi3 + 2] + vmdRelativeTranslation.z
    const px = p >= 0 ? bindWorld[p * 3 + 0] : 0
    const py = p >= 0 ? bindWorld[p * 3 + 1] : 0
    const pz = p >= 0 ? bindWorld[p * 3 + 2] : 0
    const abx = targetX - px - bt[0]
    const aby = targetY - py - bt[1]
    const abz = targetZ - pz - bt[2]

    // Inverse rotation = conjugate + normalize (matches localRotation.clone().conjugate()
    // .normalize()), applied via a rotation matrix (matches Mat4.fromQuat). Uses animation
    // rotation when provided so IK-modified localRot doesn't perturb the conversion.
    const q = rotation ?? this.runtimeSkeleton.localRotations[boneIdx]
    const qlen = Math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
    let ix: number, iy: number, iz: number, iw: number
    if (qlen === 0) {
      ix = 0; iy = 0; iz = 0; iw = 1
    } else {
      const inv = 1 / qlen
      ix = -q.x * inv; iy = -q.y * inv; iz = -q.z * inv; iw = q.w * inv
    }
    Mat4.fromQuatInto(ix, iy, iz, iw, _convMat, 0)
    const rm = _convMat
    _convOut.setXYZ(
      rm[0] * abx + rm[4] * aby + rm[8] * abz,
      rm[1] * abx + rm[5] * aby + rm[9] * abz,
      rm[2] * abx + rm[6] * aby + rm[10] * abz
    )
    return _convOut
  }

  getWorldMatrices(): Mat4[] {
    return this.runtimeSkeleton.worldMatrices
  }

  getBoneWorldMatrices(): Float32Array {
    // Convert Mat4[] to Float32Array for WebGPU compatibility
    const boneCount = this.skeleton.bones.length
    const worldMats = this.runtimeSkeleton.worldMatrices
    const result = new Float32Array(boneCount * 16)
    for (let i = 0; i < boneCount; i++) {
      result.set(worldMats[i].values, i * 16)
    }
    return result
  }

  getBoneInverseBindMatrices(): Float32Array {
    return this.skeleton.inverseBindMatrices
  }

  getSkinMatrices(): Float32Array {
    const boneCount = this.skeleton.bones.length
    const worldMats = this.runtimeSkeleton.worldMatrices
    const invBindMats = this.skeleton.inverseBindMatrices

    // Initialize cached array if needed or if bone count changed
    if (!this.skinMatricesArray || this.skinMatricesArray.length !== boneCount * 16) {
      this.skinMatricesArray = new Float32Array(boneCount * 16)
    }

    const skinMatrices = this.skinMatricesArray

    // Rebuild root matrix + cache identity-shortcut flag only when pos/rot changed.
    this.refreshRootMatrix()

    if (this.rootIsIdentity) {
      // skinMatrix = worldMatrix × inverseBindMatrix
      for (let i = 0; i < boneCount; i++) {
        const off = i * 16
        Mat4.multiplyArrays(worldMats[i].values, 0, invBindMats, off, skinMatrices, off)
      }
    } else {
      // skinMatrix = rootMatrix × worldMatrix × inverseBindMatrix
      // Two-mul path. scratchMat4Values[1] — [0] is owned by computeWorldMatrices.
      const rootVals = this.rootMatrixValues
      const tmp = scratchMat4Values[1]
      for (let i = 0; i < boneCount; i++) {
        const off = i * 16
        Mat4.multiplyArrays(rootVals, 0, worldMats[i].values, 0, tmp, 0)
        Mat4.multiplyArrays(tmp, 0, invBindMats, off, skinMatrices, off)
      }
    }

    return skinMatrices
  }

  setMorphWeight(name: string, weight: number, durationMs?: number): void {
    const idx = this.runtimeMorph.nameIndex[name] ?? -1
    if (idx < 0 || idx >= this.runtimeMorph.weights.length) return

    const clampedWeight = Math.max(0, Math.min(1, weight))
    const dur = durationMs && durationMs > 0 ? durationMs : 0

    if (dur === 0) {
      // Instant change
      this.runtimeMorph.weights[idx] = clampedWeight
      this.tweenState.morphActive[idx] = 0
      this.applyMorphs()
      // Vertex and material morphs are done by applyMorphs alone, but a bone
      // morph lands in the pose pass — and a model with no clip (every stage)
      // reports idle, so without this the pass never runs and the switch does
      // nothing. Costs one redundant applyMorphs on the next frame.
      if (this.boneMorphPlan.length > 0) this.morphsDirty = true
      try {
        Engine.getInstance().markVertexBufferDirty(this)
      } catch {
        // not registered yet
      }
      return
    }

    // Animated change
    const state = this.tweenState
    const now = this.tweenTimeMs

    // If already tweening, start from current interpolated value
    let startWeight = this.runtimeMorph.weights[idx]
    if (state.morphActive[idx] === 1) {
      const startMs = state.morphStartTimeMs[idx]
      const prevDur = Math.max(1, state.morphDurationMs[idx])
      const t = Math.max(0, Math.min(1, (now - startMs) / prevDur))
      const e = t // Linear interpolation
      startWeight = state.morphStartWeight[idx] + (state.morphTargetWeight[idx] - state.morphStartWeight[idx]) * e
    }

    state.morphStartWeight[idx] = startWeight
    state.morphTargetWeight[idx] = clampedWeight
    state.morphStartTimeMs[idx] = now
    state.morphDurationMs[idx] = dur
    state.morphActive[idx] = 1

    // Immediately apply morphs with current weight
    this.runtimeMorph.weights[idx] = startWeight
    this.applyMorphs()
  }

  private applyMorphs(): void {
    const vertexCount = this.vertexCount
    const morphCount = this.morphing.morphs.length
    const weights = this.runtimeMorph.weights

    // Effective weights (group-morph resolution + clamp). Both paths need these: the GPU
    // path uploads them for the compute pass; the CPU path applies them below. Reused buffer.
    if (!this.morphEffectiveWeights || this.morphEffectiveWeights.length !== morphCount) {
      this.morphEffectiveWeights = new Float32Array(morphCount)
    }
    const effectiveWeights = this.morphEffectiveWeights
    effectiveWeights.set(weights) // Start with direct weights

    // Apply group morphs: group morph weight * ratio affects referenced morphs
    for (let morphIdx = 0; morphIdx < morphCount; morphIdx++) {
      const morph = this.morphing.morphs[morphIdx]
      if (morph.type === 0 && morph.groupReferences) {
        const groupWeight = weights[morphIdx]
        if (groupWeight > 0.0001) {
          for (const ref of morph.groupReferences) {
            if (ref.morphIndex >= 0 && ref.morphIndex < morphCount) {
              effectiveWeights[ref.morphIndex] += groupWeight * ref.ratio
            }
          }
        }
      }
    }
    for (let i = 0; i < morphCount; i++) {
      effectiveWeights[i] = Math.max(0, Math.min(1, effectiveWeights[i]))
    }

    // Bone morphs read these every frame, but material/UV consumers live outside
    // this class and need telling. Set on BOTH paths — a model whose only morphs
    // are material morphs never enables the GPU vertex path at all.
    this.auxMorphDirty = true

    // GPU path: the compute pass applies the vertex offsets from these weights.
    if (this.gpuMorphEnabled) {
      this.morphWeightsDirty = true
      return
    }

    // ── CPU path ── Reset only the vertices morphed by the previous pass back to base
    // (targeted reset; vertexData never diverges from base outside that range).
    if (this.morphPrevMaxVert >= 0) {
      const s = this.morphPrevMinVert * VERTEX_STRIDE
      const e = (this.morphPrevMaxVert + 1) * VERTEX_STRIDE
      this.vertexData.set(this.baseVertexData.subarray(s, e), s)
    }

    // Apply vertex morphs, tracking the touched vertex-index range for partial upload.
    let curMinVert = -1
    let curMaxVert = -1
    for (let morphIdx = 0; morphIdx < morphCount; morphIdx++) {
      const effectiveWeight = effectiveWeights[morphIdx]
      if (effectiveWeight === 0 || effectiveWeight < 0.0001) continue

      const morph = this.morphing.morphs[morphIdx]
      if (morph.type !== 1) continue // Only process vertex morphs

      for (const vertexOffset of morph.vertexOffsets) {
        const vIdx = vertexOffset.vertexIndex
        if (vIdx < 0 || vIdx >= vertexCount) continue

        const offsetX = vertexOffset.positionOffset[0]
        const offsetY = vertexOffset.positionOffset[1]
        const offsetZ = vertexOffset.positionOffset[2]
        if (Math.abs(offsetX) < 0.0001 && Math.abs(offsetY) < 0.0001 && Math.abs(offsetZ) < 0.0001) {
          continue
        }

        const vertexIdx = vIdx * VERTEX_STRIDE
        this.vertexData[vertexIdx] += offsetX * effectiveWeight
        this.vertexData[vertexIdx + 1] += offsetY * effectiveWeight
        this.vertexData[vertexIdx + 2] += offsetZ * effectiveWeight

        if (curMinVert < 0 || vIdx < curMinVert) curMinVert = vIdx
        if (vIdx > curMaxVert) curMaxVert = vIdx
      }
    }

    // UV morphs: the base UV moved, the same way a vertex morph moves the
    // position, into the same touched range.
    for (let morphIdx = 0; morphIdx < morphCount; morphIdx++) {
      const effectiveWeight = effectiveWeights[morphIdx]
      if (effectiveWeight < 0.0001) continue
      const morph = this.morphing.morphs[morphIdx]
      if (morph.type !== 3 || !morph.uvOffsets) continue
      for (const o of morph.uvOffsets) {
        const vIdx = o.vertexIndex
        if (vIdx < 0 || vIdx >= vertexCount) continue
        if (Math.abs(o.offset[0]) < 0.0001 && Math.abs(o.offset[1]) < 0.0001) continue
        const vertexIdx = vIdx * VERTEX_STRIDE
        this.vertexData[vertexIdx + 6] += o.offset[0] * effectiveWeight
        this.vertexData[vertexIdx + 7] += o.offset[1] * effectiveWeight
        if (curMinVert < 0 || vIdx < curMinVert) curMinVert = vIdx
        if (vIdx > curMaxVert) curMaxVert = vIdx
      }
    }

    let dirtyMin = curMinVert
    let dirtyMax = curMaxVert
    if (this.morphPrevMaxVert >= 0) {
      if (dirtyMin < 0 || this.morphPrevMinVert < dirtyMin) dirtyMin = this.morphPrevMinVert
      if (this.morphPrevMaxVert > dirtyMax) dirtyMax = this.morphPrevMaxVert
    }
    if (dirtyMin >= 0 && dirtyMax >= 0) {
      this.morphPendingMinVert =
        this.morphPendingMinVert < 0 ? dirtyMin : Math.min(this.morphPendingMinVert, dirtyMin)
      this.morphPendingMaxVert =
        this.morphPendingMaxVert < 0 ? dirtyMax : Math.max(this.morphPendingMaxVert, dirtyMax)
    }
    this.morphPrevMinVert = curMinVert
    this.morphPrevMaxVert = curMaxVert
  }

  // ── GPU morph path support ──
  // Called by the engine once it has created the compute buffers for this model; switches
  // applyMorphs to the weights-only branch.
  enableGpuMorphs(): void {
    this.gpuMorphEnabled = true
  }

  // True (once) when morph weights changed since the last check — the engine then uploads
  // getEffectiveMorphWeights() and dispatches the compute pass.
  consumeMorphWeightsDirty(): boolean {
    const d = this.morphWeightsDirty
    this.morphWeightsDirty = false
    return d
  }

  // Effective (group-resolved, clamped) morph weights for GPU upload. Ensures they're
  // computed at least once even before the first weight change.
  getEffectiveMorphWeights(): Float32Array {
    if (!this.morphEffectiveWeights) this.applyMorphs()
    return this.morphEffectiveWeights ?? new Float32Array(0)
  }

  // Build the CSR inversion of vertex-morph offsets for the GPU compute pass. Returns null
  // when the model has no vertex-morph offsets (no GPU path needed). Entries for each vertex
  // are emitted in ascending morph-index order, matching the CPU accumulation order.
  buildMorphComputeData(): MorphComputeData | null {
    const V = this.vertexCount
    const M = this.morphing.morphs.length
    const morphs = this.morphing.morphs
    const EPS = 0.0001

    const isLive = (o: VertexMorphOffset): boolean =>
      o.vertexIndex >= 0 &&
      o.vertexIndex < V &&
      (Math.abs(o.positionOffset[0]) >= EPS ||
        Math.abs(o.positionOffset[1]) >= EPS ||
        Math.abs(o.positionOffset[2]) >= EPS)
    // A UV morph (type 3) moves the base UV: a scrolling or spinning texture,
    // a pattern swapped by sliding to another part of the sheet.
    const isLiveUv = (o: UvMorphOffset): boolean =>
      o.vertexIndex >= 0 && o.vertexIndex < V && (Math.abs(o.offset[0]) >= EPS || Math.abs(o.offset[1]) >= EPS)

    const counts = new Uint32Array(V)
    for (let m = 0; m < M; m++) {
      const morph = morphs[m]
      if (morph.type === 1) for (const o of morph.vertexOffsets) if (isLive(o)) counts[o.vertexIndex]++
      if (morph.type === 3) for (const o of morph.uvOffsets ?? []) if (isLiveUv(o)) counts[o.vertexIndex]++
    }

    const rowStart = new Uint32Array(V + 1)
    let acc = 0
    for (let v = 0; v < V; v++) {
      rowStart[v] = acc
      acc += counts[v]
    }
    rowStart[V] = acc
    const E = acc
    if (E === 0) return null

    const colMorph = new Uint32Array(E)
    const colOffset = new Float32Array(E * 5)
    const fill = new Uint32Array(V)
    for (let m = 0; m < M; m++) {
      const morph = morphs[m]
      if (morph.type === 1) {
        for (const o of morph.vertexOffsets) {
          if (!isLive(o)) continue
          const v = o.vertexIndex
          const p = rowStart[v] + fill[v]++
          colMorph[p] = m
          colOffset[p * 5] = o.positionOffset[0]
          colOffset[p * 5 + 1] = o.positionOffset[1]
          colOffset[p * 5 + 2] = o.positionOffset[2]
        }
      } else if (morph.type === 3) {
        for (const o of morph.uvOffsets ?? []) {
          if (!isLiveUv(o)) continue
          const v = o.vertexIndex
          const p = rowStart[v] + fill[v]++
          colMorph[p] = m
          colOffset[p * 5 + 3] = o.offset[0]
          colOffset[p * 5 + 4] = o.offset[1]
        }
      }
    }

    const base = new Float32Array(V * 5)
    for (let v = 0; v < V; v++) {
      const vi = v * VERTEX_STRIDE
      base[v * 5] = this.baseVertexData[vi]
      base[v * 5 + 1] = this.baseVertexData[vi + 1]
      base[v * 5 + 2] = this.baseVertexData[vi + 2]
      base[v * 5 + 3] = this.baseVertexData[vi + 6]
      base[v * 5 + 4] = this.baseVertexData[vi + 7]
    }

    return { base, rowStart, colMorph, colOffset, morphCount: M, vertexCount: V, entryCount: E }
  }

  // Consume the pending morph vertex-upload range for the engine. Returns null when a
  // full upload is needed (first time after load, or nothing tracked), else the inclusive
  // [minVert, maxVert] slice that changed. Resets pending state.
  consumeVertexUploadRange(): { minVert: number; maxVert: number } | null {
    if (this.morphUploadFull || this.morphPendingMaxVert < 0) {
      this.morphUploadFull = false
      this.morphPendingMinVert = -1
      this.morphPendingMaxVert = -1
      return null
    }
    const range = { minVert: this.morphPendingMinVert, maxVert: this.morphPendingMaxVert }
    this.morphPendingMinVert = -1
    this.morphPendingMaxVert = -1
    return range
  }

  private buildClipFromVmdKeyFrames(vmdKeyFrames: VMDKeyFrame[]): AnimationClip {
    const boneTracksByBone: Record<string, Array<{ frame: number; rotation: Quat; translation: Vec3; interpolation: BoneInterpolation }>> = {}
    // A dance has tens of thousands of keys and a handful of distinct easings,
    // and an easing is thirteen objects. Keys with the same curves hold ONE
    // copy, frozen so a write to it fails loudly instead of re-easing every key
    // that shares it: to change a key's easing, give the key a new one.
    const curves = new Map<string, BoneInterpolation>()
    const sharedCurves = (raw: Uint8Array): BoneInterpolation => {
      // The sixteen bytes rawInterpolationToBoneInterpolation reads.
      let key = ""
      for (let c = 0; c < 4; c++) {
        const b = c * 16
        key += String.fromCharCode(raw[b], raw[b + 4], raw[b + 8], raw[b + 12])
      }
      let ip = curves.get(key)
      if (!ip) {
        ip = rawInterpolationToBoneInterpolation(raw)
        for (const ch of [ip.rotation, ip.translationX, ip.translationY, ip.translationZ]) {
          for (const pt of ch) Object.freeze(pt)
          Object.freeze(ch)
        }
        Object.freeze(ip)
        curves.set(key, ip)
      }
      return ip
    }
    for (const keyFrame of vmdKeyFrames) {
      for (const bf of keyFrame.boneFrames) {
        if (!boneTracksByBone[bf.boneName]) boneTracksByBone[bf.boneName] = []
        boneTracksByBone[bf.boneName].push({
          frame: bf.frame,
          rotation: bf.rotation,
          translation: bf.translation,
          interpolation: sharedCurves(bf.interpolation),
        })
      }
    }
    const boneTracks = new Map<string, BoneKeyframe[]>()
    for (const name in boneTracksByBone) {
      const keyframes = boneTracksByBone[name]
      const sorted = [...keyframes].sort((a, b) => a.frame - b.frame)
      boneTracks.set(
        name,
        sorted.map((kf) => ({
          boneName: name,
          frame: kf.frame,
          rotation: kf.rotation,
          translation: kf.translation,
          interpolation: kf.interpolation,
        }))
      )
    }
    const morphTracksByMorph: Record<string, Array<{ frame: number; weight: number }>> = {}
    for (const keyFrame of vmdKeyFrames) {
      for (const mf of keyFrame.morphFrames) {
        if (!morphTracksByMorph[mf.morphName]) morphTracksByMorph[mf.morphName] = []
        morphTracksByMorph[mf.morphName].push({ frame: mf.frame, weight: mf.weight })
      }
    }
    const morphTracks = new Map<string, MorphKeyframe[]>()
    for (const name in morphTracksByMorph) {
      const keyframes = morphTracksByMorph[name]
      const sorted = [...keyframes].sort((a, b) => a.frame - b.frame)
      morphTracks.set(
        name,
        sorted.map((kf) => ({
          morphName: name,
          frame: kf.frame,
          weight: kf.weight,
        }))
      )
    }
    let maxFrame = 0
    for (const frames of boneTracks.values()) {
      if (frames.length > 0) maxFrame = Math.max(maxFrame, frames[frames.length - 1].frame)
    }
    for (const frames of morphTracks.values()) {
      if (frames.length > 0) maxFrame = Math.max(maxFrame, frames[frames.length - 1].frame)
    }
    return { boneTracks, morphTracks, frameCount: maxFrame }
  }

  /**
   * Load a VMD as the clip called `name`.
   *
   * `tracks: "morphs"` takes only the expression half and lays it over whatever
   * clip `name` already holds — see AnimationState.setMorphTracks for why an
   * morph file overwrites rather than merges. Everything else about the
   * load is identical, which is the reason it is an option here rather than a
   * second method: the path resolution below (site fetch, blob, or a folder
   * upload's asset reader) is the part nobody should own twice.
   */
  loadVmd(name: string, urlOrRelative: string, options?: { tracks?: "all" | "morphs" }): Promise<void> {
    const loadBuffer = (): Promise<ArrayBuffer> => {
      const u = urlOrRelative.trim()
      const useSiteFetch =
        u.startsWith("http://") ||
        u.startsWith("https://") ||
        u.startsWith("/") ||
        u.startsWith("blob:") ||
        u.startsWith("data:")
      if (useSiteFetch) {
        return fetch(u).then((r) => {
          if (!r.ok) throw new Error(`Failed to fetch VMD ${u}: ${r.status}`)
          return r.arrayBuffer()
        })
      }
      if (this.assetReader) {
        return this.assetReader.readBinary(joinAssetPath(this.assetBasePath, u))
      }
      return fetch(u).then((r) => {
        if (!r.ok) throw new Error(`Failed to fetch VMD ${u}: ${r.status}`)
        return r.arrayBuffer()
      })
    }
    return loadBuffer().then((buf) => {
      const vmdKeyFrames = VMDLoader.loadFromBuffer(buf)
      const clip = this.buildClipFromVmdKeyFrames(vmdKeyFrames)
      if (options?.tracks === "morphs") {
        this.clearRetiredMorphs(name, clip.morphTracks)
        this.animationState.setMorphTracks(name, clip.morphTracks, clip.frameCount)
        return
      }
      // A whole new clip retires the old one's morphs for the same reason.
      this.clearRetiredMorphs(name, clip.morphTracks)
      // The IK block lives past every other section, so it is read separately
      // rather than threaded through the keyframe grouping.
      const ikFrames = VMDLoader.loadIkFromBuffer(buf)
      if (ikFrames.length > 0) {
        const ikTracks = new Map<string, IkKeyframe[]>()
        for (const record of ikFrames) {
          for (const state of record.states) {
            const track = ikTracks.get(state.boneName)
            if (track) track.push({ frame: record.frame, enabled: state.enabled })
            else ikTracks.set(state.boneName, [{ frame: record.frame, enabled: state.enabled }])
          }
        }
        for (const track of ikTracks.values()) track.sort((a, b) => a.frame - b.frame)
        clip.ikTracks = ikTracks
        // The same records carry the model's 表示 flag. Kept only when some
        // record hides her: a motion that never does plays exactly as before.
        if (ikFrames.some((r) => !r.visible)) {
          clip.visibility = ikFrames.map((r) => ({ frame: r.frame, visible: r.visible }))
        }
      }
      this.animationState.loadAnimation(name, clip)
    })
  }

  /** Zero the morphs a replaced track set drove and the new one does not, so
   *  the face it left behind does not sit frozen under the new morphs.
   *  See retiredMorphs for why nothing else clears them. */
  private clearRetiredMorphs(name: string, next: Map<string, MorphKeyframe[]>): void {
    for (const morphName of retiredMorphs(this.animationState.getAnimationClip(name), next)) {
      const idx = this.runtimeMorph.nameIndex[morphName]
      if (idx === undefined) continue
      this.runtimeMorph.weights[idx] = 0
      this.morphsDirty = true
    }
  }

  loadClip(name: string, clip: AnimationClip): void {
    this.animationState.loadAnimation(name, clip)
  }

  resetAllBones(): void {
    for (let boneIdx = 0; boneIdx < this.skeleton.bones.length; boneIdx++) {
      const localRot = this.runtimeSkeleton.localRotations[boneIdx]
      const localTrans = this.runtimeSkeleton.localTranslations[boneIdx]

      localRot.set(Quat.identity())
      localTrans.set(Vec3.zeros())
    }
    this.computeWorldMatrices()
  }

  resetAllMorphs(): void {
    for (let morphIdx = 0; morphIdx < this.morphing.morphs.length; morphIdx++) {
      const morphName = this.morphing.morphs[morphIdx].name
      this.setMorphWeight(morphName, 0)
    }
    this.morphsDirty = true
    this.applyMorphs()
  }

  getClip(name: string): AnimationClip | null {
    return this.animationState.getAnimationClip(name)
  }

  /** Lift a clip's authored horizontal root path off センター so the host can
   *  drive the MODEL ROOT along it — game-style root motion. The clip keeps
   *  its vertical bob but its horizontal センター flattens to `rest` (default
   *  0,0): a displaced first frame — common in per-pose game exports — would
   *  otherwise ride the whole clip as a constant and visibly slide off during
   *  the exit crossfade. Pass the pack's NEUTRAL standing offset (the idle
   *  clip's first センター key) as `rest` so the flattened pose blends into
   *  the surrounding states without even a micro-slide. The removed path
   *  returns RELATIVE TO THE FIRST KEY, raw clip units, clip space (rest
   *  facing -Z). Leg-IK target position tracks lose the same path so feet
   *  keep oscillating around the body. Call once per clip, after
   *  loadVmd/loadClip; null if the clip or its センター track doesn't exist. */
  extractRootMotion(name: string, rest?: { x?: number; z?: number }): RootMotionProfile | null {
    const clip = this.animationState.getAnimationClip(name)
    const track = clip?.boneTracks.get("センター")
    if (!clip || !track || track.length === 0) return null
    const restX = rest?.x ?? 0
    const restZ = rest?.z ?? 0
    const frames: number[] = []
    const x: number[] = []
    const z: number[] = []
    const pathX: number[] = [] // horizontal removed (rel. rest), for the IK tracks
    const pathZ: number[] = []
    const x0 = track[0].translation.x
    const z0 = track[0].translation.z
    for (const kf of track) {
      frames.push(kf.frame)
      x.push(kf.translation.x - x0)
      z.push(kf.translation.z - z0)
      pathX.push(kf.translation.x - restX)
      pathZ.push(kf.translation.z - restZ)
      kf.translation.x = restX
      kf.translation.z = restZ
    }
    for (const [bone, kfs] of clip.boneTracks) {
      if (!bone.includes("ＩＫ")) continue
      for (const kf of kfs) {
        kf.translation.x -= Model.sampleTrack(frames, pathX, kf.frame)
        kf.translation.z -= Model.sampleTrack(frames, pathZ, kf.frame)
      }
    }
    return { frames, x, z }
  }

  /** Linear sample of a keyed scalar track at fractional frame f. */
  private static sampleTrack(frames: number[], values: number[], f: number): number {
    const n = frames.length
    if (f <= frames[0]) return values[0]
    if (f >= frames[n - 1]) return values[n - 1]
    let i = 1
    while (frames[i] < f) i++
    const t = (f - frames[i - 1]) / (frames[i] - frames[i - 1])
    return values[i - 1] + (values[i] - values[i - 1]) * t
  }

  /**
   * The clip called `name` as VMD bytes.
   *
   * `tracks` splits the file the same way `loadVmd`'s option splits what it
   * reads: "motion" is the dance (bones + IK), "morphs" is the expression file
   * to lay over one, "all" (the default) is both in one file as MMD exports it.
   * A clip missing the half you asked for still writes — an empty motion or an
   * empty expression file is a valid VMD, and is the honest answer to "export
   * the morphs" for a clip that has none.
   */
  exportVmd(name: string, options?: { tracks?: VmdTrackSelection }): ArrayBuffer {
    const clip = this.animationState.getAnimationClip(name)
    if (!clip) throw new Error(`Animation clip "${name}" not found`)
    return new VMDWriter().write(clip, options)
  }

  play(): void
  play(name: string): boolean
  play(name: string, options?: AnimationPlayOptions): boolean
  play(name?: string, options?: AnimationPlayOptions): void | boolean {
    this.clipApplySuspended = false
    if (name === undefined) {
      // Resume: a paused crossfade continues from where it held.
      this.animationState.play()
      return
    }
    this.blendEntries = null
    this.crossfade = null
    this.oneShot = null
    this.resetAllBones()
    this.resetAllMorphs()
    return this.animationState.play(name, options)
  }

  show(name: string): void {
    this.blendEntries = null
    this.crossfade = null
    this.oneShot = null
    this.resetAllBones()
    this.resetAllMorphs()
    this.animationState.show(name)
  }

  /** Drive the pose from N weighted clips; the caller owns every clock (see BlendEntry).
   *  The entries array is held by reference and read each update, so a per-frame driver
   *  can mutate it in place without re-calling. Cleared by play(name)/show()/stop()/
   *  clearAnimation()/crossfadeTo(). The single-clip player keeps ticking underneath
   *  but stops writing the pose while a blend is set. */
  setBlendPose(entries: BlendEntry[]): void {
    this.blendEntries = entries
    this.crossfade = null
    this.clipApplySuspended = false
  }

  clearBlendPose(): void {
    this.blendEntries = null
  }

  /** Play a clip ONCE over whatever currently drives the pose — the locomotion blend,
   *  a playing clip, a crossfade, or rest. The background keeps advancing underneath;
   *  fade-in ramps the one-shot over it and fade-out returns to whatever the
   *  background is doing by then. Replaces any active one-shot immediately. */
  playOneShot(name: string, options?: { fadeIn?: number; fadeOut?: number; onEnd?: () => void }): boolean {
    const clip = this.animationState.getAnimationClip(name)
    if (!clip || clip.frameCount <= 0 || !Number.isFinite(clip.frameCount)) return false
    const duration = clip.frameCount / FPS
    const fadeIn = Math.max(0, options?.fadeIn ?? 0.15)
    const fadeOut = Math.max(0, Math.min(options?.fadeOut ?? 0.25, duration))
    this.oneShot = { name, time: 0, duration, fadeIn, fadeOut, cancelW: 1, cancelling: false, onEnd: options?.onEnd ?? null }
    this.clipApplySuspended = false
    return true
  }

  /** Fade the active one-shot out early over `fadeOut` seconds (default 0.2). */
  cancelOneShot(fadeOut = 0.2): void {
    if (!this.oneShot) return
    if (fadeOut <= 0) {
      this.oneShot = null
      return
    }
    this.oneShot.cancelling = true
    this.oneShot.fadeOut = fadeOut
  }

  /** Name of the active one-shot, or null. */
  getOneShot(): string | null {
    return this.oneShot?.name ?? null
  }

  /** Fire `callback` whenever `clip`'s playback crosses `time` (seconds) with at
   *  least `minWeight` influence (default 0.1) — on any path: blend entries,
   *  one-shots, crossfades, or plain play. Loop wraps fire correctly; hard cursor
   *  jumps may occasionally fire or skip (events are for sfx-grade timing, not
   *  logic). Returns an unsubscribe function. */
  addClipEvent(clip: string, time: number, callback: (e: ClipEventInfo) => void, options?: { minWeight?: number }): () => void {
    let list = this.clipEvents.get(clip)
    if (!list) {
      list = []
      this.clipEvents.set(clip, list)
    }
    const def = { time, minWeight: options?.minWeight ?? 0.1, callback }
    list.push(def)
    return () => {
      const i = list.indexOf(def)
      if (i >= 0) list.splice(i, 1)
    }
  }

  private fireClipEvents(name: string, prev: number, now: number, weight: number): void {
    const evs = this.clipEvents.get(name)
    if (!evs || evs.length === 0) return
    const wrapped = now < prev
    for (let i = 0; i < evs.length; i++) {
      const ev = evs[i]
      if (weight < ev.minWeight) continue
      const hit = wrapped ? ev.time > prev || ev.time <= now : ev.time > prev && ev.time <= now
      if (hit) ev.callback({ clip: name, time: ev.time, weight })
    }
  }

  /** Per-entry cursor memory for event crossing detection; keyed on entry object
   *  identity (controllers reuse their arrays, so this stays warm). */
  private trackEntryEvents(e: BlendEntry): void {
    const prev = this.entryEventPrev.get(e)
    if (prev === undefined) {
      this.entryEventPrev.set(e, { name: e.name, time: e.time })
      return
    }
    if (prev.name === e.name && prev.time !== e.time) this.fireClipEvents(e.name, prev.time, e.time, e.weight)
    prev.name = e.name
    prev.time = e.time
  }

  /** Fade from the currently playing clip (or from the rest pose when nothing plays)
   *  into `name` over `seconds`. The target starts at frame 0 and becomes the current
   *  clip immediately — progress, looping and the camera clock report the target for
   *  the whole fade. Bones only the outgoing clip animates ease back to rest. */
  crossfadeTo(name: string, seconds: number, options?: { loop?: boolean }): boolean {
    if (!this.animationState.hasAnimation(name)) return false
    this.blendEntries = null
    this.oneShot = null
    this.clipApplySuspended = false

    const fromName = this.animationState.getCurrentAnimation()
    const fromFrame = this.animationState.getCurrentFrame()
    const fromLoop = this.animationState.getProgress().looping
    this.animationState.forcePlay(name, options?.loop ?? false)

    // Fading a clip into itself has no second pose to hold — just restart.
    if (seconds <= 0 || fromName === name) {
      this.crossfade = null
      return true
    }
    this.crossfade = { fromName, fromFrame, fromLoop, elapsed: 0, duration: seconds }
    return true
  }

  pause(): void {
    this.animationState.pause()
  }

  stop(): void {
    this.blendEntries = null
    this.crossfade = null
    this.oneShot = null
    this.animationState.stop()
  }

  /** Deactivate the current clip entirely (stop + forget). Unlike stop(), the
   *  pose is no longer re-applied each frame afterwards — follow with
   *  resetAllBones()/resetAllMorphs() to return to the bind pose. */
  clearAnimation(): void {
    this.blendEntries = null
    this.crossfade = null
    this.oneShot = null
    this.animationState.clear()
    // No clip, no motion to hide her: a cleared clip must not leave her gone.
    this.motionHidden = false
  }

  // Seek by absolute timeline seconds, not frame index.
  seek(seconds: number): void {
    this.clipApplySuspended = false
    this.crossfade = null // a timeline jump mid-fade snaps to the target clip
    this.animationState.seek(seconds)
  }

  getAnimationProgress(): AnimationProgress {
    const p = this.animationState.getProgress()
    return {
      current: p.current,
      duration: p.duration,
      percentage: p.percentage,
      animationName: p.animationName,
      looping: p.looping,
      playing: p.playing,
      paused: p.paused,
    }
  }

  private static upperBound<T extends { frame: number }>(frame: number, keyFrames: T[], startIdx: number = 0): number {
    let left = startIdx,
      right = keyFrames.length
    while (left < right) {
      const mid = Math.floor((left + right) / 2)
      if (keyFrames[mid].frame <= frame) left = mid + 1
      else right = mid
    }
    return left
  }

  private findKeyframeIndex<T extends { frame: number }>(frame: number, keyFrames: T[], cachedIdx: number): number {
    if (keyFrames.length === 0) return -1

    if (cachedIdx >= 0 && cachedIdx < keyFrames.length) {
      const currentFrame = keyFrames[cachedIdx].frame
      const nextFrame = cachedIdx + 1 < keyFrames.length ? keyFrames[cachedIdx + 1].frame : Infinity
      if (frame >= currentFrame && frame < nextFrame) {
        return cachedIdx
      }
    }
    const idx = Model.upperBound(frame, keyFrames, 0) - 1
    return idx
  }

  /**
   * IK bones whose chains are switched OFF at the current frame.
   *
   * VMD carries this per chain and over time — a motion legitimately disables
   * foot IK for a lift and restores it on landing — so it belongs to the clip.
   * `ikMode` is the host's say over it.
   */
  private ikDisabled = new Set<number>()

  private ikMode: IkMode = "auto"

  /** Who decides which IK chains run — see IkMode. */
  setIkMode(mode: IkMode): void {
    this.ikMode = mode
  }

  getIkMode(): IkMode {
    return this.ikMode
  }

  /** The chains a clip without IK records poses by hand, per clip. Keyed by the
   *  clip object: an edited clip is a new one and is read again. */
  private keyedChains = new WeakMap<AnimationClip, number[]>()

  /**
   * The chains a motion poses bone by bone: the IK bones whose target the clip
   * never moves while it turns the bones the solver would turn.
   *
   * A motion baked out of Blender keys 足 and ひざ directly and writes no IK
   * records; left to the solver, the feet return to where 足ＩＫ rests and the
   * baked legs are thrown away. A motion made in MMD moves 足ＩＫ, and the
   * knees it registers under IK hold no turn of their own.
   */
  private chainsKeyedByHand(clip: AnimationClip): number[] {
    const cached = this.keyedChains.get(clip)
    if (cached) return cached
    const bones = this.skeleton.bones
    const moves = (name: string): boolean => {
      const keys = clip.boneTracks.get(name)
      if (!keys) return false
      for (const k of keys) {
        if (Math.abs(k.rotation.w) < IK_REST_W) return true
        const t = k.translation
        if (Math.abs(t.x) + Math.abs(t.y) + Math.abs(t.z) > 1e-3) return true
      }
      return false
    }
    const turns = (name: string): boolean => {
      const keys = clip.boneTracks.get(name)
      if (!keys) return false
      for (const k of keys) if (Math.abs(k.rotation.w) < IK_REST_W) return true
      return false
    }
    const out: number[] = []
    for (const solver of this.runtimeSkeleton.ikSolvers ?? []) {
      // The target is moved by its own keys or by an IK bone above it
      // (つま先ＩＫ rides 足ＩＫ, 足ＩＫ rides 足IK親).
      let targetMoves = false
      for (let b = solver.ikBoneIndex, first = true; b >= 0; b = bones[b].parentIndex, first = false) {
        if (!first && !/IK|ＩＫ/i.test(bones[b].name)) break
        if (moves(bones[b].name)) {
          targetMoves = true
          break
        }
      }
      if (targetMoves) continue
      if (solver.links.some((l) => turns(bones[l.boneIndex].name))) out.push(solver.ikBoneIndex)
    }
    this.keyedChains.set(clip, out)
    return out
  }

  /** Step the IK state to `frame`. VMD IK keys are steps: a state holds until
   *  the next one changes it, so this is a lookup, not an interpolation. */
  private applyIkFromClip(clip: AnimationClip, frame: number): void {
    this.applyVisibilityFromClip(clip, frame)
    if (this.ikDisabled.size > 0) this.ikDisabled.clear()
    if (this.ikMode === "on") return
    if (!clip.ikTracks || clip.ikTracks.size === 0) {
      for (const index of this.chainsKeyedByHand(clip)) this.ikDisabled.add(index)
      return
    }
    for (const [boneName, keys] of clip.ikTracks) {
      const index = this.runtimeSkeleton.nameIndex[boneName]
      if (index === undefined || index < 0 || keys.length === 0) continue
      let state = keys[0].frame <= frame ? keys[0].enabled : true
      for (let i = 1; i < keys.length && keys[i].frame <= frame; i++) state = keys[i].enabled
      if (!state) this.ikDisabled.add(index)
    }
  }

  /** Step the motion's display flag to `frame`. Before its first key she is
   *  shown — MMD's own reading of a motion that starts hidden later. */
  private applyVisibilityFromClip(clip: AnimationClip, frame: number): void {
    const keys = clip.visibility
    let shown = true
    if (keys) for (let i = 0; i < keys.length && keys[i].frame <= frame; i++) shown = keys[i].visible
    this.motionHidden = !shown
  }

  /** Sample one bone track at `frame` into outRot + outVmdTrans. The translation is
   *  VMD-space (bind-relative), NOT yet converted to bone-local — callers convert with
   *  convertVMDTranslationToLocal once they know the final rotation. The cursor cache
   *  belongs to the caller (single-clip path vs per-clip blend caches). Returns false
   *  for an empty track. */
  private sampleBoneTrackInto(
    boneName: string,
    keyFrames: BoneKeyframe[],
    frame: number,
    cursors: Map<string, number>,
    outRot: Quat,
    outVmdTrans: Vec3
  ): boolean {
    if (keyFrames.length === 0) return false

    const cachedIdx = cursors.get(boneName) ?? -1
    const clampedFrame = Math.max(keyFrames[0].frame, Math.min(keyFrames[keyFrames.length - 1].frame, frame))
    const idx = this.findKeyframeIndex(clampedFrame, keyFrames, cachedIdx)
    if (idx < 0) return false
    cursors.set(boneName, idx)

    const frameA = keyFrames[idx]
    const frameB = keyFrames[idx + 1]

    if (!frameB) {
      outRot.set(frameA.rotation)
      outVmdTrans.set(frameA.translation)
    } else {
      const frameDelta = frameB.frame - frameA.frame
      const gradient = frameDelta > 0 ? (clampedFrame - frameA.frame) / frameDelta : 0
      const interp = frameB.interpolation

      const rotT = interpolateControlPoints(interp.rotation, gradient)
      Quat.slerpInto(frameA.rotation, frameB.rotation, rotT, outRot)

      const txWeight = interpolateControlPoints(interp.translationX, gradient)
      const tyWeight = interpolateControlPoints(interp.translationY, gradient)
      const tzWeight = interpolateControlPoints(interp.translationZ, gradient)

      outVmdTrans.setXYZ(
        frameA.translation.x + (frameB.translation.x - frameA.translation.x) * txWeight,
        frameA.translation.y + (frameB.translation.y - frameA.translation.y) * tyWeight,
        frameA.translation.z + (frameB.translation.z - frameA.translation.z) * tzWeight
      )
    }
    return true
  }

  /** Sample one morph track at `frame` (linear weight lerp). Returns NaN for an empty track. */
  private sampleMorphTrack(morphName: string, keyFrames: MorphKeyframe[], frame: number, cursors: Map<string, number>): number {
    if (keyFrames.length === 0) return NaN

    const cachedIdx = cursors.get(morphName) ?? -1
    const clampedFrame = Math.max(keyFrames[0].frame, Math.min(keyFrames[keyFrames.length - 1].frame, frame))
    const idx = this.findKeyframeIndex(clampedFrame, keyFrames, cachedIdx)
    if (idx < 0) return NaN
    cursors.set(morphName, idx)

    const frameA = keyFrames[idx]
    const frameB = keyFrames[idx + 1]
    return frameB
      ? frameA.weight +
      (frameB.weight - frameA.weight) *
      (frameB.frame > frameA.frame ? (clampedFrame - frameA.frame) / (frameB.frame - frameA.frame) : 0)
      : frameA.weight
  }

  /**
   * Hold 軸制限 bones to their own axis.
   *
   * A twist bone (腕捩 / 手捩) exists to rotate about the length of the limb and
   * nothing else, and PMX says so by giving it a fixed axis. A VMD still keys it
   * with a full quaternion, so without the constraint the bone bends as well as
   * twists — and because the elbow is parented to 腕捩 and 腕捩1..3 inherit a
   * fraction of it, that error is carried into the whole forearm and multiplied
   * three ways down the arm. It is the most visible thing on the model.
   *
   * Projecting the quaternion's vector part onto the axis and renormalising is
   * what keeps the twist and drops everything else; the same operation MMD and
   * every faithful runtime performs.
   *
   * Applied to the STORED local rotation rather than inside a matrix path,
   * because the append children read that array directly: constrain it once and
   * the bone, its inheritors and a hand-posed gizmo all agree.
   */
  private applyFixedAxes(): void {
    for (const a of this.fixedAxisBones) {
      const q = this.runtimeSkeleton.localRotations[a.index]
      const dot = q.x * a.x + q.y * a.y + q.z * a.z
      const x = a.x * dot
      const y = a.y * dot
      const z = a.z * dot
      const len = Math.sqrt(x * x + y * y + z * z + q.w * q.w)
      if (len > 1e-8) {
        const inv = 1 / len
        q.setXYZW(x * inv, y * inv, z * inv, q.w * inv)
      }
    }
  }

  private applyPoseFromClip(clip: AnimationClip | null, frame: number): void {
    if (!clip) return
    this.applyIkFromClip(clip, frame)
    if (clip !== this.lastAppliedClip) {
      this.boneTrackIndices.clear()
      this.morphTrackIndices.clear()
      this.lastAppliedClip = clip
    }

    for (const [boneName, keyFrames] of clip.boneTracks.entries()) {
      if (!this.sampleBoneTrackInto(boneName, keyFrames, frame, this.boneTrackIndices, _animSlerp, _animInterpT)) continue

      const boneIdx = this.runtimeSkeleton.nameIndex[boneName]
      if (boneIdx === undefined) continue

      const localTranslation = this.convertVMDTranslationToLocal(boneIdx, _animInterpT, _animSlerp)
      this.runtimeSkeleton.localRotations[boneIdx].set(_animSlerp)
      this.runtimeSkeleton.localTranslations[boneIdx].set(localTranslation)
    }
    this.applyFixedAxes()

    for (const [morphName, keyFrames] of clip.morphTracks.entries()) {
      const weight = this.sampleMorphTrack(morphName, keyFrames, frame, this.morphTrackIndices)
      if (Number.isNaN(weight)) continue

      const morphIdx = this.runtimeMorph.nameIndex[morphName]
      if (morphIdx === undefined) continue

      this.runtimeMorph.weights[morphIdx] = weight
      this.morphsDirty = true // Mark as dirty when animation sets morph weights
    }
  }

  /** Weighted N-clip pose blend. Rotations accumulate by hemisphere-aligned weighted
   *  sum then normalize (nlerp generalized to N inputs); VMD-space translations lerp.
   *  A bone missing from a clip contributes that clip's share of the REST pose, so a
   *  weight sum below 1 fades toward rest — that is also how crossfading from "no
   *  clip" works. IK on/off state follows the highest-weight entry. */
  private applyBlendedPose(entries: BlendEntry[]): void {
    // Resolve entries; find the total weight and the dominant entry (drives IK state).
    let total = 0
    let live = 0
    let domClip: AnimationClip | null = null
    let domFrame = 0
    let domWeight = 0
    for (let i = 0; i < entries.length; i++) {
      const e = entries[i]
      if (!(e.weight > 1e-6)) continue
      const clip = this.animationState.getAnimationClip(e.name)
      if (!clip) continue
      total += e.weight
      live++
      if (e.weight > domWeight) {
        domWeight = e.weight
        domClip = clip
        domFrame = e.time * FPS
      }
    }
    if (live === 0 || domClip === null) return
    // A sum above 1 normalizes; below 1 stays — the remainder is the rest pose's share.
    const norm = total > 1 ? 1 / total : 1

    this.applyIkFromClip(domClip, domFrame)

    if (this.blendRotAcc === null) {
      const boneCount = this.runtimeSkeleton.localRotations.length
      this.blendRotAcc = Array.from({ length: boneCount }, () => new Quat(0, 0, 0, 0))
      this.blendTransAcc = Array.from({ length: boneCount }, () => new Vec3(0, 0, 0))
      this.blendWeightAcc = new Float32Array(boneCount)
      this.blendBoneGen = new Int32Array(boneCount).fill(-1)
      this.blendMorphAcc = new Float32Array(this.runtimeMorph.weights.length)
      this.blendMorphGen = new Int32Array(this.runtimeMorph.weights.length).fill(-1)
    }
    const rotAcc = this.blendRotAcc
    const transAcc = this.blendTransAcc!
    const weightAcc = this.blendWeightAcc!
    const boneGen = this.blendBoneGen!
    const morphAcc = this.blendMorphAcc!
    const morphGen = this.blendMorphGen!
    const gen = ++this.blendGenCounter

    for (let i = 0; i < entries.length; i++) {
      const e = entries[i]
      if (!(e.weight > 1e-6)) continue
      const clip = this.animationState.getAnimationClip(e.name)
      if (!clip) continue
      const w = e.weight * norm
      const frame = e.time * FPS
      if (this.clipEvents.size > 0) this.trackEntryEvents(e)

      let cursors = this.blendBoneCursors.get(clip)
      if (!cursors) {
        cursors = new Map()
        this.blendBoneCursors.set(clip, cursors)
      }
      for (const [boneName, keyFrames] of clip.boneTracks.entries()) {
        if (!this.sampleBoneTrackInto(boneName, keyFrames, frame, cursors, _blendQ, _blendT)) continue
        const boneIdx = this.runtimeSkeleton.nameIndex[boneName]
        if (boneIdx === undefined) continue

        const r = rotAcc[boneIdx]
        const t = transAcc[boneIdx]
        if (boneGen[boneIdx] !== gen) {
          boneGen[boneIdx] = gen
          r.setXYZW(_blendQ.x * w, _blendQ.y * w, _blendQ.z * w, _blendQ.w * w)
          t.setXYZ(_blendT.x * w, _blendT.y * w, _blendT.z * w)
          weightAcc[boneIdx] = w
        } else {
          // Hemisphere-align this sample against the accumulated sum before adding.
          const d = r.x * _blendQ.x + r.y * _blendQ.y + r.z * _blendQ.z + r.w * _blendQ.w
          const s = d < 0 ? -w : w
          r.x += _blendQ.x * s
          r.y += _blendQ.y * s
          r.z += _blendQ.z * s
          r.w += _blendQ.w * s
          t.x += _blendT.x * w
          t.y += _blendT.y * w
          t.z += _blendT.z * w
          weightAcc[boneIdx] += w
        }
      }

      let morphCursors = this.blendMorphCursors.get(clip)
      if (!morphCursors) {
        morphCursors = new Map()
        this.blendMorphCursors.set(clip, morphCursors)
      }
      for (const [morphName, keyFrames] of clip.morphTracks.entries()) {
        const weight = this.sampleMorphTrack(morphName, keyFrames, frame, morphCursors)
        if (Number.isNaN(weight)) continue
        const morphIdx = this.runtimeMorph.nameIndex[morphName]
        if (morphIdx === undefined) continue
        if (morphGen[morphIdx] !== gen) {
          morphGen[morphIdx] = gen
          morphAcc[morphIdx] = weight * w
        } else {
          morphAcc[morphIdx] += weight * w
        }
      }
    }

    // Finalize touched bones: fold the rest-pose remainder in, normalize, convert.
    const boneCount = rotAcc.length
    for (let i = 0; i < boneCount; i++) {
      if (boneGen[i] !== gen) continue
      const r = rotAcc[i]
      const wSum = weightAcc[i]
      if (wSum < 1) {
        // Rest local rotation is identity (0,0,0,1); translation contribution is zero.
        const rest = 1 - wSum
        r.w += r.w < 0 ? -rest : rest
      }
      const len = Math.sqrt(r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w)
      if (len > 1e-8) {
        const inv = 1 / len
        _blendQ.setXYZW(r.x * inv, r.y * inv, r.z * inv, r.w * inv)
      } else {
        _blendQ.setIdentity()
      }
      const localTranslation = this.convertVMDTranslationToLocal(i, transAcc[i], _blendQ)
      this.runtimeSkeleton.localRotations[i].set(_blendQ)
      this.runtimeSkeleton.localTranslations[i].set(localTranslation)
    }
    this.applyFixedAxes()

    const morphCount = morphAcc.length
    for (let i = 0; i < morphCount; i++) {
      if (morphGen[i] !== gen) continue
      this.runtimeMorph.weights[i] = morphAcc[i]
      this.morphsDirty = true
    }
  }

  /** One one-shot step: weight envelope from fade-in/out (easeInOut-shaped), the
   *  background entries scaled by 1-w underneath, the one-shot clip at w on top. */
  private applyOneShot(deltaTime: number): void {
    const os = this.oneShot
    if (os === null) return
    os.time += deltaTime

    // Envelope: min of the fade-in ramp and the fade-out ramp (or the cancel ramp).
    const wIn = os.fadeIn > 0 ? Math.min(1, os.time / os.fadeIn) : 1
    let wOut = 1
    if (os.cancelling) {
      os.cancelW -= deltaTime / os.fadeOut
      wOut = Math.max(0, os.cancelW)
    } else if (os.fadeOut > 0) {
      wOut = Math.max(0, Math.min(1, (os.duration - os.time) / os.fadeOut))
    }
    const w = easeInOut(Math.min(wIn, wOut))

    // Background entries at (1 - w): the still-advancing blend, the current clip, or
    // nothing (rest fill). Copied into a pooled array — never scale caller-owned weights.
    const pool = this.oneShotEntries
    let n = 0
    const put = (name: string, time: number, weight: number) => {
      if (pool.length <= n) pool.push({ name: "", time: 0, weight: 0 })
      const e = pool[n++]
      e.name = name
      e.time = time
      e.weight = weight
    }
    const bg = 1 - w
    if (bg > 1e-6) {
      if (this.blendEntries !== null && this.blendEntries.length > 0) {
        for (const e of this.blendEntries) put(e.name, e.time, e.weight * bg)
      } else {
        const clip = this.animationState.getCurrentClip()
        const name = this.animationState.getCurrentAnimation()
        if (clip !== null && name !== null && name !== os.name) {
          put(name, this.animationState.getCurrentFrame() / FPS, bg)
        }
        // else: rest pose fills the remainder inside applyBlendedPose
      }
    }
    put(os.name, Math.min(os.time, os.duration), w)
    for (let i = n; i < pool.length; i++) pool[i].weight = 0
    this.applyBlendedPose(pool)

    if (os.time >= os.duration || (os.cancelling && os.cancelW <= 0)) {
      const onEnd = os.onEnd
      this.oneShot = null
      onEnd?.()
    }
  }

  /** One crossfade step: advance the outgoing clock (the target's clock lives in
   *  animationState, already ticked by update), shape the weight with easeInOut,
   *  and hand both to the blend sampler. Holds in place while paused. */
  private applyCrossfade(deltaTime: number): void {
    const fade = this.crossfade
    if (fade === null) return
    const playing = this.animationState.getProgress().playing

    if (playing) {
      fade.elapsed += deltaTime
      if (fade.fromName !== null) {
        const fromClip = this.animationState.getAnimationClip(fade.fromName)
        if (fromClip && fromClip.frameCount > 0 && Number.isFinite(fromClip.frameCount)) {
          fade.fromFrame += deltaTime * FPS
          if (fade.fromLoop) {
            while (fade.fromFrame >= fromClip.frameCount) fade.fromFrame -= fromClip.frameCount
          } else if (fade.fromFrame > fromClip.frameCount) {
            fade.fromFrame = fromClip.frameCount
          }
        } else {
          fade.fromName = null // outgoing clip was removed mid-fade: fade from rest
        }
      }
    }

    const t = fade.duration > 0 ? Math.min(1, fade.elapsed / fade.duration) : 1
    const w = easeInOut(t)
    const toName = this.animationState.getCurrentAnimation()

    _fadeEntries[0].name = toName ?? ""
    _fadeEntries[0].time = this.animationState.getCurrentFrame() / FPS
    _fadeEntries[0].weight = toName !== null ? w : 0
    _fadeEntries[1].name = fade.fromName ?? ""
    _fadeEntries[1].time = fade.fromFrame / FPS
    _fadeEntries[1].weight = fade.fromName !== null ? 1 - w : 0
    this.applyBlendedPose(_fadeEntries)

    if (t >= 1) this.crossfade = null
  }

  // Returns true when morphs changed (vertex buffer may need upload). `ikEnabled`
  // is the host's runtime switch (engine-wide); the clip decides which chains
  // within that. A host driving bones directly — motion capture writing FK
  // rotations every frame with no clip playing — turns it off wholesale, because
  // there is no motion present to carry the per-chain answer.
  /**
   * Nothing can have moved this frame: no clip, no blend, no live tween, no
   * morph weight change.
   *
   * Environment geometry is in this state almost every frame, so the engine
   * skips the whole pose pass — sampling, world matrices, and the skin-matrix
   * upload — for a stage that reports idle. A stage is usually the heaviest mesh
   * in the scene and the one that never moves; paying a full pose pass for it
   * every frame is the thing worth not doing.
   */
  isIdle(): boolean {
    // Never idle before the first pose pass. The constructor leaves the world
    // matrices identity, so skin = world × inverseBind collapses every vertex
    // into bone-local space — the mesh piles up at the origin. A cast member is
    // saved by running update() on frame 1 regardless; a stage that reported
    // idle immediately would render as a heap and never recover.
    if (!this.posedOnce) return false
    return (
      !this.morphsDirty &&
      this.oneShot === null &&
      this.crossfade === null &&
      (this.blendEntries === null || this.blendEntries.length === 0) &&
      this.animationState.getCurrentClip() === null &&
      !this.hasActiveTweens()
    )
  }

  /** Any live rotation / translation / morph tween. */
  private hasActiveTweens(): boolean {
    const s = this.tweenState
    for (let i = 0; i < s.rotActive.length; i++) if (s.rotActive[i] === 1) return true
    for (let i = 0; i < s.transActive.length; i++) if (s.transActive[i] === 1) return true
    for (let i = 0; i < s.morphActive.length; i++) if (s.morphActive[i] === 1) return true
    return false
  }

  update(deltaTime: number, ikEnabled = true): boolean {
    if (this.ikMode === "off") ikEnabled = false
    // Update tween time (in milliseconds)
    this.tweenTimeMs += deltaTime * 1000

    // Update all active tweens (rotations, translations, morphs)
    const tweensChangedMorphs = this.updateTweens()

    const evWatch = this.clipEvents.size > 0 ? this.animationState.getCurrentAnimation() : null
    const evPrevFrame = evWatch !== null ? this.animationState.getCurrentFrame() : 0
    this.animationState.update(deltaTime)

    // Hand the pose sources their bones unmorphed. A bone morph is an offset on
    // top of the pose, so last frame's offset has to come off before this
    // frame's pose goes on — taking it off afterwards is what froze every
    // morph-touched bone at its first posed frame.
    this.undoBoneMorphs()

    // Clear last frame's IK result off the chain links, so a solve starts from
    // the animation instead of from itself.
    //
    // solveIK bakes its output into localRotations, and applyPoseFromClip only
    // writes bones the clip actually KEYS. A motion that keys 足ＩＫ but not the
    // knees — which is most of them — therefore fed each frame's solve the
    // previous frame's solved knee: θₙ = g(θₙ₋₁), where MMD computes
    // θₙ = g(rest) afresh every frame. Near the two-bone chain's collinear
    // singularity that map is expansive, and the knee falls into a period-2
    // limit cycle: the foot stays pinned by IK while the thigh and calf whip
    // around it, frame after frame. Rigs with a generous knee pre-bend and a
    // tight extension limit never reach the singular zone, which is why this
    // read as a model-specific bug rather than an engine one.
    //
    // Links only, and only when a SOLVE is about to consume the clean start:
    // the reset exists to feed solveIKChains, and with IK off engine-wide the
    // solve never runs — the wipe then only destroys rotations the host wrote
    // by hand. MiKaPo poses legs through rotateBones with setIKEnabled(false),
    // and this line erased them every frame on any model that still HAS its IK
    // chains; the bundled demo model dodged it only because its IK bones are
    // stripped, which is why uploads misbehaved while the demo looked fine.
    // A suspended clip means the current pose IS the authority, same as before.
    if (ikEnabled && !this.clipApplySuspended) {
      const solvers = this.runtimeSkeleton.ikSolvers
      if (solvers) {
        const rots = this.runtimeSkeleton.localRotations
        for (const solver of solvers) {
          if (this.ikDisabled.has(solver.ikBoneIndex)) continue
          for (const link of solver.links) rots[link.boneIndex].setIdentity()
        }
      }
    }

    // Eyes handed back by setEyeTracking(null) start again from rest. The solve
    // wrote 左目/右目 and held 両目 at identity, and a clip only writes the bones
    // it keys — most motions key no eyes, and a model with no motion keys
    // nothing — so they kept the last tracked look for good. A clip that does
    // key them writes its own over this below.
    if (this.eyesReleased) {
      this.eyesReleased = false
      const ni = this.runtimeSkeleton.nameIndex
      const rots = this.runtimeSkeleton.localRotations
      for (const name of EYE_BONES) {
        const idx = ni[name]
        if (idx !== undefined) rots[idx].setIdentity()
      }
    }

    // 首 and 頭 back to the motion's before the pose sources run — see headBase.
    if (this.headWritten) {
      this.headWritten = false
      const ni = this.runtimeSkeleton.nameIndex
      const rots = this.runtimeSkeleton.localRotations
      const chest = ni["上半身2"]
      const neck = ni["首"]
      const head = ni["頭"]
      if (chest !== undefined) rots[chest].set(this.headBase[0])
      if (neck !== undefined) rots[neck].set(this.headBase[1])
      if (head !== undefined) rots[head].set(this.headBase[2])
    }

    if (!this.clipApplySuspended) {
      if (this.oneShot !== null) {
        this.applyOneShot(deltaTime)
      } else if (this.blendEntries !== null && this.blendEntries.length > 0) {
        this.applyBlendedPose(this.blendEntries)
      } else if (this.crossfade !== null) {
        this.applyCrossfade(deltaTime)
      } else {
        const clip = this.animationState.getCurrentClip()
        if (clip === null) this.motionHidden = false
        if (clip !== null) {
          this.applyPoseFromClip(clip, this.animationState.getCurrentFrame())
          if (evWatch !== null && evWatch === this.animationState.getCurrentAnimation()) {
            this.fireClipEvents(evWatch, evPrevFrame / FPS, this.animationState.getCurrentFrame() / FPS, 1)
          }
        }
      }
    }

    // Constant per-bone offsets compose after every pose source, before the
    // world/IK passes (ankle offsets survive IK — the solver moves thigh/knee).
    for (const [idx, offset] of this.boneRotationOffsets) {
      const r = this.runtimeSkeleton.localRotations[idx]
      Quat.multiplyInto(r, offset, r)
    }

    // The blink over whatever the motion and the host set this frame.
    if (this.autoBlink !== null && this.stepAutoBlink(deltaTime)) this.morphsDirty = true

    // Apply morphs if tweens changed morphs or animation changed morphs
    const verticesChanged = this.morphsDirty || tweensChangedMorphs
    if (this.morphsDirty || tweensChangedMorphs) {
      this.applyMorphs()
      this.morphsDirty = false
    }

    // After the pose sources and the constant offsets, before the world pass —
    // bone morphs must survive into the world matrices IK then reads.
    this.applyBoneMorphs()

    // Compute world matrices (needed for IK solving to read bone positions)
    this.computeWorldMatrices()
    this.posedOnce = true

    // Solve IK chains (modifies localRotations with final IK rotations). Chains
    // the clip switched off are skipped inside.
    if (ikEnabled) {
      this.solveIKChains()
      // Recompute world matrices with final IK rotations applied to localRotations
      this.computeWorldMatrices()
    }

    // The head toward the target, then the eyes last of all: they read the
    // head as IK and the head turn left it.
    if (this.headTracking !== null) this.solveHead(deltaTime)
    if (this.eyeTracking !== null && this.gazeTargetSet) this.solveEyes()

    return verticesChanged
  }

  private solveIKChains(): void {
    const ikSolvers = this.runtimeSkeleton.ikSolvers
    if (!ikSolvers || ikSolvers.length === 0) return

    const ikChainInfo = this.runtimeSkeleton.ikChainInfo
    if (!ikChainInfo) return

    // Solve each IK solver sequentially, ensuring consistent state between solvers
    let firstSolver = true
    for (const solver of ikSolvers) {
      // Switched off by the motion for this frame — leave the chain on whatever
      // the FK track put there.
      if (this.ikDisabled.has(solver.ikBoneIndex)) continue
      // Each solver must see the effects of previous solvers on localRotations, so
      // recompute world matrices between solvers. The first solver is skipped: the
      // caller (update) already computed them and nothing has changed localRotations yet.
      if (!firstSolver) this.computeWorldMatrices()
      firstSolver = false

      // Clear computed set for this solver's pass
      this.ikComputedSet.clear()

      // Solve this IK chain
      // Pass callback that uses model's world matrix computation (handles append correctly)
      IKSolverSystem.solve(
        [solver], // Solve one at a time
        this.skeleton.bones,
        this.runtimeSkeleton.localRotations,
        this.runtimeSkeleton.localTranslations,
        this.runtimeSkeleton.worldMatrices,
        ikChainInfo,
        (boneIndex, applyIK) => {
          // Clear computed set for each bone update to allow recomputation in same iteration
          this.ikComputedSet.delete(boneIndex)
          this.computeSingleBoneWorldMatrix(boneIndex, applyIK)
        }
      )
    }
  }

  // Cached set to track which bones are being computed in current IK pass (to avoid infinite recursion)
  private ikComputedSet: Set<number> = new Set()

  // Add this new method to compute a single bone's world matrix
  // Recursively ensures parents are computed first to avoid using stale parent matrices
  private computeSingleBoneWorldMatrix(boneIndex: number, applyIK: boolean): void {
    const bones = this.skeleton.bones
    const localRot = this.runtimeSkeleton.localRotations
    const localTrans = this.runtimeSkeleton.localTranslations
    const worldMats = this.runtimeSkeleton.worldMatrices
    const ikChainInfo = this.runtimeSkeleton.ikChainInfo

    const b = bones[boneIndex]

    // Prevent infinite recursion: if this bone is already being computed in this call chain, skip
    if (this.ikComputedSet.has(boneIndex)) {
      return
    }

    // Mark this bone as being computed to prevent infinite recursion
    this.ikComputedSet.add(boneIndex)

    // Recursively compute parent first if it exists (ensures parent matrix is up-to-date)
    if (b.parentIndex >= 0) {
      this.computeSingleBoneWorldMatrix(b.parentIndex, applyIK)
    }

    // Get base rotation
    const baseRot = localRot[boneIndex]
    let fx = baseRot.x, fy = baseRot.y, fz = baseRot.z, fw = baseRot.w

    // Apply IK rotation if requested: finalRot = ik * base, then normalize
    if (applyIK && ikChainInfo) {
      const chainInfo = ikChainInfo[boneIndex]
      if (chainInfo?.ikRotation) {
        const ik = chainInfo.ikRotation
        const nx = ik.w * fx + ik.x * fw + ik.y * fz - ik.z * fy
        const ny = ik.w * fy - ik.x * fz + ik.y * fw + ik.z * fx
        const nz = ik.w * fz + ik.x * fy - ik.y * fx + ik.z * fw
        const nw = ik.w * fw - ik.x * fx - ik.y * fy - ik.z * fz
        const len = Math.sqrt(nx * nx + ny * ny + nz * nz + nw * nw)
        const inv = len > 0 ? 1 / len : 0
        fx = nx * inv; fy = ny * inv; fz = nz * inv; fw = nw * inv
      }
    }

    let addLocalTx = 0, addLocalTy = 0, addLocalTz = 0

    // Handle append transformations (same logic as computeWorldMatrices)
    const appendParentIdx = b.appendParentIndex
    // `|| appendMove`: a move-only append (no rotation) was skipped altogether,
    // because the guard demanded appendRotate before either branch could run.
    const hasAppend = (b.appendRotate || b.appendMove) &&
      appendParentIdx !== undefined &&
      appendParentIdx >= 0 &&
      appendParentIdx < bones.length

    if (hasAppend) {
      const ratio = b.appendRatio ?? 1
      const hasRatio = Math.abs(ratio) > 1e-6

      if (hasRatio) {
        if (b.appendRotate) {
          // Recurse first (may touch scratch); all scratch use below happens after it unwinds
          if (appendParentIdx >= 0) {
            this.computeSingleBoneWorldMatrix(appendParentIdx, applyIK)
          }

          let ax: number, ay: number, az: number, aw: number
          if (this.appendRotChained[boneIndex]) {
            const o = appendParentIdx * 4
            const out = this.appendRotOut
            ax = out[o]; ay = out[o + 1]; az = out[o + 2]; aw = out[o + 3]
          } else {
            const appendRot = localRot[appendParentIdx]
            ax = appendRot.x; ay = appendRot.y; az = appendRot.z; aw = appendRot.w
          }
          const absRatio = ratio < 0 ? -ratio : ratio
          if (ratio < 0) { ax = -ax; ay = -ay; az = -az }

          // slerp(identity, appendQuat, absRatio) into scratchQuat[1]
          scratchQuat[0].setXYZW(ax, ay, az, aw)
          scratchQuat[2].setIdentity()
          Quat.slerpInto(scratchQuat[2], scratchQuat[0], absRatio, scratchQuat[1])

          // MMD composes the append on the RIGHT: own animated rotation first, then
          // the inherited one (saba's `r = r * appendRotate`). We had it on the
          // left, which is a different rotation whenever a bone carries BOTH its
          // own key and an append — the twist bones, if a motion keys them.
          const sx = scratchQuat[1].x, sy = scratchQuat[1].y, sz = scratchQuat[1].z, sw = scratchQuat[1].w
          {
            const o = boneIndex * 4
            const out = this.appendRotOut
            out[o] = sx; out[o + 1] = sy; out[o + 2] = sz; out[o + 3] = sw
          }
          const nx = fw * sx + fx * sw + fy * sz - fz * sy
          const ny = fw * sy - fx * sz + fy * sw + fz * sx
          const nz = fw * sz + fx * sy - fy * sx + fz * sw
          const nw = fw * sw - fx * sx - fy * sy - fz * sz
          fx = nx; fy = ny; fz = nz; fw = nw
        }

        if (b.appendMove) {
          const mo = this.appendMoveOut
          if (this.appendMoveChained[boneIndex]) {
            const o = appendParentIdx * 3
            addLocalTx = mo[o] * ratio
            addLocalTy = mo[o + 1] * ratio
            addLocalTz = mo[o + 2] * ratio
          } else {
            const appendTrans = localTrans[appendParentIdx]
            addLocalTx = appendTrans.x * ratio
            addLocalTy = appendTrans.y * ratio
            addLocalTz = appendTrans.z * ratio
          }
          mo[boneIndex * 3] = addLocalTx
          mo[boneIndex * 3 + 1] = addLocalTy
          mo[boneIndex * 3 + 2] = addLocalTz
        }
      }
    }

    const boneTrans = localTrans[boneIndex]
    const localTx = boneTrans.x + addLocalTx
    const localTy = boneTrans.y + addLocalTy
    const localTz = boneTrans.z + addLocalTz

    // Fused local transform: T_bind · R(finalRot) · T_local → scratchMat4Values[0]
    const localMVals = scratchMat4Values[0]
    Mat4.localTransformInto(
      b.bindTranslation[0], b.bindTranslation[1], b.bindTranslation[2],
      fx, fy, fz, fw,
      localTx, localTy, localTz,
      localMVals
    )

    const worldMat = worldMats[boneIndex]
    if (b.parentIndex >= 0) {
      const parentMat = worldMats[b.parentIndex]
      Mat4.multiplyArrays(parentMat.values, 0, localMVals, 0, worldMat.values, 0)
    } else if (this.rootParent) {
      const pr = this.primaryRootBind
      localMVals[12] -= pr[0]
      localMVals[13] -= pr[1]
      localMVals[14] -= pr[2]
      Mat4.multiplyArrays(this.rootParent, 0, localMVals, 0, worldMat.values, 0)
    } else {
      worldMat.values.set(localMVals)
    }
  }

  /**
   * Which bones the physics simulation overwrites, and what that costs the
   * append (付与) pass — the 胸 problem.
   *
   * PMX lets a bone inherit a fraction of another bone's rotation (付与親 /
   * append parent). The pipeline computes that inheritance inside
   * computeWorldMatrices, which runs BEFORE physics — and it reads the
   * parent's LOCAL rotation, which physics never writes: the simulation
   * publishes world matrices only. So when a rig hangs a bone off a simulated
   * one, the inheritance saw the animated pose and nothing else, and the
   * dependent bone sat still no matter how much the parent swung. Rigs that
   * drive a chest this way — a simulated bone with the visible bones
   * appending from it — produced no motion at all.
   *
   * The engine calls this once, after building the simulation, and it
   * precomputes the whole answer: WHICH bones need revisiting after a step,
   * in deform order. Everything downstream is a walk over that list.
   */
  setPhysicsDrivenBones(boneIndices: number[]): void {
    const bones = this.skeleton.bones
    const n = bones.length
    this.physicsDriven = new Uint8Array(n)
    for (const b of boneIndices) if (b >= 0 && b < n) this.physicsDriven[b] = 1

    // Bones to recompute after a step: anything that INHERITS from a simulated
    // bone or hangs under one, everything under those, and anything inheriting
    // from them in turn.
    // Simulated bones themselves are deliberately excluded — their world matrix
    // IS the simulation's output, and recomputing it from a local pose the
    // simulation never wrote would throw the step away.
    const affected = new Uint8Array(n)
    let changed = true
    while (changed) {
      changed = false
      for (let k = 0; k < n; k++) {
        const i = this.deformOrder[k]
        if (affected[i] || this.physicsDriven[i]) continue
        const b = bones[i]
        const ap = b.appendParentIndex
        const inheritsAffected =
          (b.appendRotate || b.appendMove) && ap !== undefined && ap >= 0 && ap < n && (this.physicsDriven[ap] || affected[ap])
        // A plain child of a simulated bone — one with no body of its own, like
        // 瞳 inside Koishi's third eye — rides on the simulated world matrix.
        const parentAffected = b.parentIndex >= 0 && (affected[b.parentIndex] || this.physicsDriven[b.parentIndex])
        if (inheritsAffected || parentAffected) {
          affected[i] = 1
          changed = true
        }
      }
    }

    const order: number[] = []
    for (let k = 0; k < n; k++) {
      const i = this.deformOrder[k]
      if (affected[i]) order.push(i)
    }
    this.physicsAppendOrder = order.length > 0 ? Int32Array.from(order) : null
    // The simulated bones something actually inherits from — the only ones
    // whose post-step local rotation has to be recovered below.
    const sources = new Set<number>()
    for (const i of order) {
      const ap = bones[i].appendParentIndex
      if (ap !== undefined && ap >= 0 && ap < n && this.physicsDriven[ap]) sources.add(ap)
    }
    this.physicsAppendSources = sources.size > 0 ? Int32Array.from(sources) : null
    if (this.appendRotOverride === null && this.physicsAppendOrder) {
      this.appendRotOverride = Array.from({ length: n }, () => Quat.identity())
      this.appendRotOverrideSet = new Uint8Array(n)
    }
  }

  /** The simulated bones that visible bones INHERIT from — the chest rig, in
   *  one list. Empty unless setPhysicsDrivenBones found such a relationship. */
  getAppendSourceBones(): number[] {
    return this.physicsAppendSources ? Array.from(this.physicsAppendSources) : []
  }

  /**
   * Re-run the append pass against the simulation's result. Call after a step.
   *
   * Two halves. First the simulated bones an append parent list names get their
   * post-step LOCAL rotation recovered — physics published only world matrices,
   * and the append math speaks local. The recovery is the ordinary change of
   * basis: local = parentWorld⁻¹ · world, read back as a quaternion off the
   * relative basis, which is exact for the rigid transforms these are.
   *
   * Then the dependent bones recompute, in deform order, reading that recovered
   * rotation instead of the animated one. The recovered value lives in its OWN
   * array rather than in localRotations, deliberately: localRotations is what
   * next frame's pose blends against and what the simulation reads to build
   * kinematic targets, and writing a simulation result back into it would make
   * the animation chase its own tail.
   */
  applyPhysicsAppend(): void {
    const order = this.physicsAppendOrder
    const sources = this.physicsAppendSources
    if (!order || !this.appendRotOverride || !this.appendRotOverrideSet) return
    const bones = this.skeleton.bones
    const worldMats = this.runtimeSkeleton.worldMatrices

    this.appendRotOverrideSet.fill(0)
    for (let s = 0; sources && s < sources.length; s++) {
      const i = sources[s]
      const w = worldMats[i].values
      const p = bones[i].parentIndex
      // Columns of the bone's own basis, expressed in its parent's frame. With
      // no parent the world basis already IS the local one.
      let bx0 = w[0], bx1 = w[1], bx2 = w[2]
      let by0 = w[4], by1 = w[5], by2 = w[6]
      let bz0 = w[8], bz1 = w[9], bz2 = w[10]
      if (p >= 0) {
        const pm = worldMats[p].values
        // parentᵀ · child, the rotation half of parentWorld⁻¹ · world: the
        // parent basis is orthonormal, so its inverse is its transpose.
        const r0 = bx0, r1 = bx1, r2 = bx2
        bx0 = pm[0] * r0 + pm[1] * r1 + pm[2] * r2
        bx1 = pm[4] * r0 + pm[5] * r1 + pm[6] * r2
        bx2 = pm[8] * r0 + pm[9] * r1 + pm[10] * r2
        const g0 = by0, g1 = by1, g2 = by2
        by0 = pm[0] * g0 + pm[1] * g1 + pm[2] * g2
        by1 = pm[4] * g0 + pm[5] * g1 + pm[6] * g2
        by2 = pm[8] * g0 + pm[9] * g1 + pm[10] * g2
        const b0 = bz0, b1 = bz1, b2 = bz2
        bz0 = pm[0] * b0 + pm[1] * b1 + pm[2] * b2
        bz1 = pm[4] * b0 + pm[5] * b1 + pm[6] * b2
        bz2 = pm[8] * b0 + pm[9] * b1 + pm[10] * b2
      }
      _appendBasisX.setXYZ(bx0, bx1, bx2)
      _appendBasisY.setXYZ(by0, by1, by2)
      _appendBasisZ.setXYZ(bz0, bz1, bz2)
      Quat.fromBasisInto(_appendBasisX, _appendBasisY, _appendBasisZ, this.appendRotOverride[i])
      this.appendRotOverrideSet[i] = 1
    }

    this.computeWorldMatrices(order)
  }

  computeWorldMatrices(subset?: Int32Array): void {
    const bones = this.skeleton.bones
    const localRot = this.runtimeSkeleton.localRotations
    const localTrans = this.runtimeSkeleton.localTranslations
    const worldMats = this.runtimeSkeleton.worldMatrices
    const boneCount = bones.length

    if (boneCount === 0) return

    // Flat traversal in precomputed order: every bone's parent is already done, so no
    // per-bone visited check, no recursion, and no per-call allocation. Same per-bone
    // math as before. Scratch slots are safe to reuse since there's no reentrancy now.
    //
    // A SUBSET is the post-physics pass (applyPhysicsAppend): the same walk over
    // the bones that inherit from a simulated one, in the same relative order,
    // leaving every other bone — the simulated ones above all — untouched.
    const order = subset ?? this.deformOrder
    const count = subset ? subset.length : boneCount
    const rootParent = this.rootParent
    const primaryRootBind = this.primaryRootBind
    const override = this.appendRotOverride
    const overrideSet = this.appendRotOverrideSet
    const rotOut = this.appendRotOut
    const moveOut = this.appendMoveOut
    const rotChained = this.appendRotChained
    const moveChained = this.appendMoveChained
    const ownA = this.appendOwnA
    const ownB = this.appendOwnB
    for (let k = 0; k < count; k++) {
      const i = order[k]
      const b = bones[i]

      const boneRot = localRot[i]
      let fx = boneRot.x, fy = boneRot.y, fz = boneRot.z, fw = boneRot.w
      let addLocalTx = 0, addLocalTy = 0, addLocalTz = 0

      const appendParentIdx = b.appendParentIndex
      const hasAppend =
        (b.appendRotate || b.appendMove) && appendParentIdx !== undefined && appendParentIdx >= 0 && appendParentIdx < boneCount

      if (hasAppend) {
        const ratio = b.appendRatio ?? 1
        const hasRatio = Math.abs(ratio) > 1e-6

        if (hasRatio) {
          if (b.appendRotate) {
            // The simulated parent's RECOVERED rotation when there is one — the
            // whole point of the post-physics pass. localRotations still holds
            // the animated pose for that bone, which is exactly what must not
            // be inherited here.
            //
            // Otherwise, from a parent that itself inherits: the amount it
            // inherited (appendRotOut), which is what MMD passes down a chain.
            let ax: number, ay: number, az: number, aw: number
            if (override && overrideSet && overrideSet[appendParentIdx]) {
              const appendRot = override[appendParentIdx]
              ax = appendRot.x; ay = appendRot.y; az = appendRot.z; aw = appendRot.w
            } else if (rotChained[i] && appendParentIdx !== ownA && appendParentIdx !== ownB) {
              const o = appendParentIdx * 4
              ax = rotOut[o]; ay = rotOut[o + 1]; az = rotOut[o + 2]; aw = rotOut[o + 3]
            } else {
              const appendRot = localRot[appendParentIdx]
              ax = appendRot.x; ay = appendRot.y; az = appendRot.z; aw = appendRot.w
            }
            const absRatio = ratio < 0 ? -ratio : ratio
            if (ratio < 0) { ax = -ax; ay = -ay; az = -az }

            scratchQuat[0].setXYZW(ax, ay, az, aw)
            scratchQuat[2].setIdentity()
            Quat.slerpInto(scratchQuat[2], scratchQuat[0], absRatio, scratchQuat[1])

            // MMD composes the append on the RIGHT: own animated rotation first, then
            // the inherited one (saba's `r = r * appendRotate`). We had it on the
            // left, which is a different rotation whenever a bone carries BOTH its
            // own key and an append — the twist bones, if a motion keys them.
            const sx = scratchQuat[1].x, sy = scratchQuat[1].y, sz = scratchQuat[1].z, sw = scratchQuat[1].w
            rotOut[i * 4] = sx; rotOut[i * 4 + 1] = sy; rotOut[i * 4 + 2] = sz; rotOut[i * 4 + 3] = sw
            const nx = fw * sx + fx * sw + fy * sz - fz * sy
            const ny = fw * sy - fx * sz + fy * sw + fz * sx
            const nz = fw * sz + fx * sy - fy * sx + fz * sw
            const nw = fw * sw - fx * sx - fy * sy - fz * sz
            fx = nx; fy = ny; fz = nz; fw = nw
          }

          if (b.appendMove) {
            const appendRatio = b.appendRatio ?? 1
            if (moveChained[i]) {
              const o = appendParentIdx * 3
              addLocalTx = moveOut[o] * appendRatio
              addLocalTy = moveOut[o + 1] * appendRatio
              addLocalTz = moveOut[o + 2] * appendRatio
            } else {
              const appendTrans = localTrans[appendParentIdx]
              addLocalTx = appendTrans.x * appendRatio
              addLocalTy = appendTrans.y * appendRatio
              addLocalTz = appendTrans.z * appendRatio
            }
            moveOut[i * 3] = addLocalTx
            moveOut[i * 3 + 1] = addLocalTy
            moveOut[i * 3 + 2] = addLocalTz
          }
        }
      }

      const boneTrans = localTrans[i]
      const localTx = boneTrans.x + addLocalTx
      const localTy = boneTrans.y + addLocalTy
      const localTz = boneTrans.z + addLocalTz

      const localMVals = scratchMat4Values[0]
      Mat4.localTransformInto(
        b.bindTranslation[0], b.bindTranslation[1], b.bindTranslation[2],
        fx, fy, fz, fw,
        localTx, localTy, localTz,
        localMVals
      )

      const worldMat = worldMats[i]
      if (b.parentIndex >= 0) {
        const parentMat = worldMats[b.parentIndex]
        Mat4.multiplyArrays(parentMat.values, 0, localMVals, 0, worldMat.values, 0)
      } else if (rootParent) {
        // The primary root's bind position comes off every root, so the primary
        // sits ON the parent bone. See primaryRootBind.
        localMVals[12] -= primaryRootBind[0]
        localMVals[13] -= primaryRootBind[1]
        localMVals[14] -= primaryRootBind[2]
        Mat4.multiplyArrays(rootParent, 0, localMVals, 0, worldMat.values, 0)
      } else {
        worldMat.values.set(localMVals)
      }
    }
  }
}