export {
  Engine,
  HAIR_OVER_EYES_DEFAULT,
  DEFAULT_BLOOM_OPTIONS,
  DEFAULT_AMBIENT_OCCLUSION_OPTIONS,
  DEFAULT_DEPTH_OF_FIELD_OPTIONS,
  DEFAULT_RIM_LIGHT_OPTIONS,
  DEFAULT_VIEW_TRANSFORM,
  DEFAULT_COLOR_GRADING,
  type ColorGradingOptions,
  type StageGradeLut,
  type SceneFog,
  type StageCastShadow,
  type SceneFogLayer,
  type EngineStats,
  type EngineOptions,
  type BloomOptions,
  type AmbientOcclusionOptions,
  type DepthOfFieldOptions,
  type RimLightOptions,
  type ViewTransformOptions,
  type ViewTransformName,
  type LoadModelFromFilesOptions,
  type MaterialPreset,
  type MaterialPresetMap,
  type ModelTransform,
  type SceneLight,
  type CastKey,
  RENDERING_LAYER_DEFAULT,
  RENDERING_LAYER_CHARACTER,
  type ModelAttachment,
  type SceneAovs,
  type LightProbe,
  type ReflectionProbeRegion,
  type PixelFilterType,
  type GizmoDragEvent,
  type GizmoDragCallback,
  type GizmoDragKind,
  type DissolveCycle,
  type EffectParamValue,
  type EffectPointValue,
  type EffectBoneValue,
  type EffectParamKey,
  type EffectResult,
  type ViewLut,
  type CullDiagnostics,
  type MidiNote,
  type MotionBlurOptions,
} from "./engine"
export { parsePmxFolderInput, pmxFileAtRelativePath, type PmxFolderInputResult } from "./folder-upload"
export { normalizeAssetPath } from "./asset-reader"
export { parseMidi } from "./midi-loader"
// Radiance .hdr, for HDRI worlds — the host fetches the file and hands the
// parsed image to setWorldEquirect. Not setBackdropEquirect: that one is the
// 360 picture you SEE, and an HDRI is what LIGHTS the scene.
export { parseHDR, type HdrImage } from "./hdr"
// Lyrics timing (.lrc) — the host parses the file and hands the lines to setLyrics.
export { LYRIC_ATLAS_MAX_H, LYRIC_ATLAS_MAX_W, parseLRC, type LyricAtlasInput, type LyricLine, type LyricRect } from "./shaders/lyrics-api"
// A material parameter over time. The sampler is exported too: a host that
// wants to draw a track, or scrub one, should read the same curve the engine
// plays rather than reimplementing it a second time.
export { sampleParamTrack, type ParamKey, type ParamValue } from "./param-track"
// The strip an effect is scheduled by, and the pure evaluator behind it —
// exported so a caller can draw a lane against the same numbers the engine
// renders from, rather than a second copy of the ramp maths.
export {
  activeWindow,
  advanceSim,
  effectState,
  SIM_MAX_STEP,
  type EffectWindow,
  type EffectState,
  type SimClock,
} from "./effect-schedule"
// Who a model hangs from over time, and the lookup behind it — exported so a
// timeline draws its holds from the same rule the engine switches by.
export { parentKeyIndex, type ModelParentKey } from "./parent-keys"
export { type LightAttach } from "./light-attach"
export {
  compileGraph,
  validateGraph,
  assignStyleSlots,
  type CompileOptions,
  type CompileResult,
  type StyleSlot,
} from "./graph/compile"
export type {
  ShaderGraph,
  GraphNode,
  GraphLink,
  ExposedParam,
  SocketValue,
  Diagnostic,
} from "./graph/schema"
export { NODE_REGISTRY, type NodeSpec, type SockT } from "./graph/registry"
export { RENDER_CLASSES, type RenderClass, type AlphaMode, type StyleBlend, type RenderClassInfo } from "./graph/render-class"
export type {
  StyleGroup,
  StyleParamValue,
  GroupImage,
  GroupImageSource,
  GroupDiagnostic,
  ApplyStyleGroupsResult,
  ApplyStyleGroupResult,
} from "./graph/style-group"
export { HAIR_GRAPH } from "./graph/presets/hair"
export { DEFAULT_GRAPH } from "./graph/presets/default"
export { CLOTH_SMOOTH_GRAPH } from "./graph/presets/cloth_smooth"
export { CLOTH_ROUGH_GRAPH } from "./graph/presets/cloth_rough"
export { CLOTH_DEFAULTS, type ClothOptions } from "./cloth"
export { METAL_GRAPH } from "./graph/presets/metal"
export { BODY_GRAPH } from "./graph/presets/body"
export { STOCKINGS_GRAPH } from "./graph/presets/stockings"
export { EYE_GRAPH } from "./graph/presets/eye"
export { FACE_GRAPH } from "./graph/presets/face"
export { UNLIT_GRAPH } from "./graph/presets/unlit"
// What an effect declares, and the source with those lines blanked. Exported
// because a host builds parameter controls from the declarations and needs the
// same answer the engine got — two parsers is how they disagree.
export {
  parseDirectives,
  stripDirectives,
  DIRECTIVE_LINE,
  DIRECTIVE_NOTE,
  type EffectDirectives,
  type EffectParamDecl,
  type EffectParamOption,
} from "./shaders/directives"
export {
  Model,
  MATERIAL_MORPH_MULTIPLY,
  MATERIAL_MORPH_ADD,
  type ClipEventInfo,
  type RootMotionProfile,
  type Morph,
  type Morphing,
  type BoneMorphOffset,
  type MaterialMorphOffset,
  type UvMorphOffset,
  uniqueMaterialNames,
} from "./model"
export { Vec3, Quat, Mat4, easeInOut, type EulerOrder } from "./math"
export type {
  AnimationClip,
  AnimationPlayOptions,
  AnimationProgress,
  BlendEntry,
  BoneKeyframe,
  IkKeyframe,
  VisibilityKeyframe,
  MorphKeyframe,
  BoneInterpolation,
  ControlPoint,
} from "./animation"
export {
  LocomotionController,
  type LocomotionClips,
  type LocomotionOptions,
  type LocomotionPose,
  type StrafeClipEntry,
  type TurnClipEntry,
  type RunTurnClipEntry,
  type StopClipEntry,
} from "./locomotion"
export { AnimationStateMachine, type AnimStateDef, type AnimTransitionDef, type StateMachineOptions } from "./state-machine"
export {
  FPS,
  bezierInterpolate,
  interpolateControlPoints,
  rawInterpolationToBoneInterpolation,
} from "./animation"
export { VMDLoader, DEFAULT_CAMERA_INTERPOLATION, type CameraKeyframe, type IkFrame } from "./vmd-loader"
export { VMDWriter, type VmdTrackSelection } from "./vmd-writer"
export { PmxLoader } from "./pmx-loader"
// The PMX file as data, losslessly — separate from Model, which drops everything
// it does not draw. An editor writes from this; a viewer never touches it.
export {
  readPmxDocument,
  writePmxDocument,
  type PmxDocument,
  type PmxGlobals,
  type PmxEncoding,
  type PmxVertex,
  type PmxWeightType,
  type PmxMaterial,
  type PmxBone,
  type PmxIkLink,
  type PmxMorph,
  type PmxMorphOffset,
  type PmxDisplayFrame,
  type PmxRigidbody,
  type PmxJoint,
} from "./pmx-document"
export { CameraAnimation, type CameraPose } from "./camera-animation"
export { RezePhysics } from "./physics"
export type { WindOptions } from "./physics/world"
export { RigidbodyShape, RigidbodyType, type Rigidbody, type Joint } from "./physics/types"
// Editor overlays. The three builders are pure and exported alongside the
// engine methods that call them, so a host can produce the same list itself —
// to show it as data, diff two poses, or hit-test it on the CPU.
export {
  boneOverlay,
  boneMarkerPositions,
  rigidbodyOverlay,
  jointOverlay,
  buildOverlayShapes,
  lineBetween,
  writeOverlayInstance,
  OVERLAY_SHAPES,
  OVERLAY_INSTANCE_FLOATS,
  OVERLAY_VERTEX_FLOATS,
  DEFAULT_BONE_PALETTE,
  DEFAULT_RIGIDBODY_PALETTE,
  DEFAULT_JOINT_PALETTE,
  DEFAULT_VERTEX_COLOR,
  OVERLAY_STYLE,
  type OverlayPrimitive,
  type OverlayShape,
  type OverlayGeometry,
  type BoneOverlayOptions,
  type BoneClass,
  type RigidbodyOverlayOptions,
  type RigidbodyClass,
  type JointOverlayOptions,
  type RGBA,
  type Vec3Tuple,
} from "./overlay"

/**
 * The WGSL an effect's own source is compiled against — the hashes, the noise,
 * the falloff, and the Particle struct the particle trio is written in terms of.
 *
 * Exported because reze-design renders LIBRARY PREVIEWS by hosting an effect's
 * source itself, and a preview that reimplements this drifts from the renderer
 * it is previewing. `rzHash13` meaning one thing on a card and another in the
 * scene is worse than no card at all — and a preview missing them entirely just
 * fails to compile, which is a blank card with nothing said anywhere.
 *
 * Pure strings, no GPU: importing them costs a host nothing.
 */
export { EFFECT_MATH_API, PARTICLE_STRUCT_WGSL } from "./shaders/passes/hosted-api"
export type { EyeTrackingOptions, HeadTrackingOptions, AutoBlinkOptions, IkMode } from "./model"
export type { CameraMountOptions, CameraMountMode } from "./camera-mount"
export type { JellyEyeOptions, EyeHighlightOptions, EyeGlowOptions } from "./jelly-eyes"

/**
 * The game's own materials (src/unity): a stage package drawn by its translated
 * shaders (Engine.setNativeStage) and a model dressed in a native look
 * (Engine.setModelNativeLook) — the shapes their files take.
 */
export type { NativeStagePackage, NativeStageReader } from "./unity/stage"
export type { NativeLook, NativeMaterialSpec, NativeTexture } from "./unity/looks"
export type { NativeShader, NativeShaderInfo } from "./unity/host"
export { AOV_PIXEL_FIELDS, AOV_PIXEL_STRIDE } from "./shaders/passes/aov"
export { GROUND_MATERIAL_ID, GROUND_OBJECT_ID } from "./shaders/passes/ground"
export { VIEW_LUT_LOG2 } from "./shaders/view-lut"
