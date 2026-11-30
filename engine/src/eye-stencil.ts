// See-through hair's stencil, one bit per character.
//
// The eye writes its character's bit; that character's hair and outline test
// the same bit, so they make way for their own eyes and cover anyone else's.
//
// The bit lives in the pipeline's MASKS against one fixed reference: a render
// bundle has no setStencilReference, and the opaque phase is a single bundle
// for every model. Characters past the eighth share bits.

export const EYE_STENCIL_REFERENCE = 0xff
export const EYE_STENCIL_BITS = 8

/** A model that stamps nothing: its hair and outline test nothing. */
export const NO_EYE_BIT = -1

/** `depthStencil` on one character's bit. Without a stencil it is as it was. */
export function onEyeBit(depthStencil: GPUDepthStencilState, bit: number): GPUDepthStencilState {
  const { stencilFront: front, stencilBack: back } = depthStencil
  if (!front || !back) return depthStencil
  if (bit === NO_EYE_BIT) {
    return {
      ...depthStencil,
      stencilFront: { ...front, compare: "always" },
      stencilBack: { ...back, compare: "always" },
      stencilWriteMask: 0,
    }
  }
  const mask = 1 << bit
  return { ...depthStencil, stencilReadMask: mask, stencilWriteMask: depthStencil.stencilWriteMask === 0 ? 0 : mask }
}
