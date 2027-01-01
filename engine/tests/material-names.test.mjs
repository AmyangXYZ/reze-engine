// Materials a file names alike are told apart.
//
// PMX allows several materials one name, and a mesh split in Blender exports
// that way (a body in five pieces, all "体"). Everything that addresses a
// material does it by name, so five rows in an editor's tree were one switch:
// hiding, styling or simulating any of them did all five. Each now gets a
// numbered name in file order, and the bare shared name, which is no
// material's any more, still reads as all of them for a document saved before.

import { test } from "node:test"
import assert from "node:assert/strict"

const { uniqueMaterialNames, Model } = await import("../dist/model.js")

const named = (...names) => names.map((name) => ({ name }))

test("names that are already unique are left as they are", () => {
  const list = named("顔", "体", "髪")
  uniqueMaterialNames(list)
  assert.deepEqual(list, named("顔", "体", "髪"))
})

test("every material of a shared name is numbered, in file order, and keeps the file's name", () => {
  const list = named("体", "体", "shirt", "体", "体wuli")
  uniqueMaterialNames(list)
  assert.deepEqual(
    list.map((m) => m.name),
    ["体.001", "体.002", "shirt", "体.003", "体wuli"],
  )
  assert.deepEqual(
    list.map((m) => m.sourceName),
    ["体", "体", undefined, "体", undefined],
  )
})

test("a number another material already has is skipped", () => {
  const list = named("cloth", "cloth.001", "cloth")
  uniqueMaterialNames(list)
  assert.deepEqual(
    list.map((m) => m.name),
    ["cloth.002", "cloth.001", "cloth.003"],
  )
})

test("naming twice changes nothing more", () => {
  const list = named("体", "体")
  uniqueMaterialNames(list)
  uniqueMaterialNames(list)
  assert.deepEqual(
    list.map((m) => m.name),
    ["体.001", "体.002"],
  )
})

test("a saved shared name stands for all of its materials; any other name is itself", () => {
  const materials = uniqueMaterialNames(named("体", "体", "shirt"))
  const expand = (names) => Model.prototype.expandMaterialNames.call({ materials }, names)
  assert.deepEqual(expand(["体"]), ["体.001", "体.002"])
  assert.deepEqual(expand(["体.002", "shirt"]), ["体.002", "shirt"])
  assert.deepEqual(expand(["体", "体.001"]), ["体.001", "体.002"])
  // A name the model does not have is kept: whoever reads it decides.
  assert.deepEqual(expand(["gone"]), ["gone"])
})
