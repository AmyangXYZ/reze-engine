// Builds a cloth sheet off the main thread: the source in, the sheet's tables out.
import { ClothSim, sheetOf, type ClothOptions, type ClothSheet, type ClothSource } from "./cloth"

const scope = self as unknown as {
  onmessage: ((e: MessageEvent<{ src: ClothSource; options?: Partial<ClothOptions> }>) => void) | null
  postMessage(message: ClothSheet, transfer: Transferable[]): void
}

scope.onmessage = (e) => {
  const sheet = sheetOf(new ClothSim(e.data.src, e.data.options))
  const buffers = new Set<ArrayBuffer>()
  for (const v of Object.values(sheet.tables)) if (ArrayBuffer.isView(v)) buffers.add(v.buffer as ArrayBuffer)
  scope.postMessage(sheet, [...buffers])
}
