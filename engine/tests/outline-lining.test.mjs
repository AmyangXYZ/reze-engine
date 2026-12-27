// A look's outline on a skirt lining. Run: npm test.
//
// A style group whose look carries an outline draws the inverted hull on every
// material in it. A lining is single-sided and faces inward, so its hull faces
// outward and wrapped the whole skirt in the outline's colour: two Genshin
// models turned black under the Anime Cel style. The author gave those
// materials no edge for that reason, and a look's outline now skips a
// single-sided material that has none. The Engine needs a GPU to construct,
// so the rule is checked against the source.

import { test } from "node:test"
import assert from "node:assert/strict"
import { readFileSync } from "node:fs"
import { fileURLToPath } from "node:url"
import { dirname, join } from "node:path"

const engine = readFileSync(join(dirname(fileURLToPath(import.meta.url)), "../src/engine.ts"), "utf8")

test("a lining is a single-sided material with no PMX edge", () => {
  assert.match(engine, /lining: !pmxEdge && \(mat\.edgeFlag & 0x01\) === 0/)
})

test("a look's outline is not drawn on a lining, and the PMX edge is unchanged", () => {
  assert.match(engine, /const drawn = o \? o\.width > 0 && !dc\.outline\.lining : dc\.outline\.pmx/)
})
