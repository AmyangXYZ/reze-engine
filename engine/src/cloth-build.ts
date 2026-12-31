// Starts the worker that builds a cloth sheet. Its own file: the worker imports
// cloth.ts, so a worker made from there would be bundled into itself.
import { ClothSim, sheetOf, type ClothOptions, type ClothSheet, type ClothSource } from "./cloth"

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
