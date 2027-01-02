// The cloth solver on the GPU: ClothSim's frame as compute passes, the sheet
// never leaving the device. ClothSim builds the tables (particles, constraints,
// the body's surface, each particle's binding and drive); this runs them.
//
// A frame, all in one compute pass:
//   body      the collider's welded vertices where the skin matrices put them
//   bodyNor   their normals
//   place     each particle's place on the body or under its own bones
//   carry     a reset, a cut or a frame too long: the sheet goes with its places
//   planes    the point of the body's surface nearest each free particle
//   grid      the sheet's triangles in a grid by their middles (four passes:
//             gridClear, gridCount, gridStart, gridFill)
//   contacts  from it, the cloth triangles near each particle that the rest
//             shape gives a side: what it is kept off, and told to each
//             triangle's corners
//   N times   predict (damping, gravity, drive, freedom, collision)
//             relax   the stretch and bend constraints, K Jacobi sweeps
//             land    (collision: where the body leaves each particle)
//             touch   (each contact's correction, and how much of it is motion)
//             finish  (layers, contacts, velocity)
//   normals   the sheet's own
//   write     positions and normals into the model's vertex buffer in bind
//             space, so the skinning that draws it lands where it simulated
//
// Constraints relax by Jacobi sweeps, each particle gathering its own
// corrections, where the CPU solver walks them in order: the same cloth, summed
// in parallel.

import { type ClothSheet, CONTACT_REACH, CONTACT_REST, CONTACT_RIM, DEEP, JUMP, LAYER_GAP, MARKS, MAX_DT, MAX_STEPS, REACH, VEL_DAMP, WALL_FACING, WALL_REACH } from "./cloth"

/** Jacobi sweeps a substep, and how far each one moves a particle along its summed correction. */

/** Threads that search for one particle's contacts: a divisor of 64. */
const LANES = 8
/** Words a triangle of the contact grid's list. */
const GRID_ENTRY = 16
/** The contacts a corner is told of: those past it are not met from its side. */
const TOLD = 8

const FRAME_WGSL = /* wgsl */ `
struct Frame {
  S: u32, P: u32, R: u32, flags: u32,
  vtList: u32, bTris: u32, conList: u32, ptList: u32,
  pTris: u32, frame: u32, N: u32, marks: u32,
  A: u32, h: f32, gh: f32, thick: f32,
  friction: f32, follow: f32, damping: f32, stretchW: f32,
  bendW: f32, slack: f32, omega: f32, sign: f32,
  collide: f32, velDamp: f32, reach2: f32, deep: f32,
  live: u32, corners: u32, cornerList: u32, T: u32,
  cell: f32, cellMask: u32, cellList: u32, pad5: u32,
  piece: u32, sides: u32, sideWords: u32, pad4: u32,
}
struct Particle {
  pos: vec4f,      // bind position; w: freedom, 0 rides its place
  joints: vec4u,
  weights: vec4f,
  bindW: vec4f,    // weights on its triangle of the body; w: drive
  bindOff: vec4f,  // offset in that triangle's frame; w: drive a substep
  misc: vec4u,     // triangle (offset into the body's), rest-nearest body vertex, edge count as f32 bits; w: how far along its layer triangle the rule holds, squared, as f32 bits
  layer: vec4u,    // the triangle of another piece it lies over (x: 0xffffffff none); w: the least it keeps off it, signed by its side, as f32 bits
}
struct Plane {
  ap: vec4f, an: vec4f,   // last pose
  bp: vec4f, bn: vec4f,   // this pose; bp.w: 1 when there is one
  near: vec4u,            // x: the body vertex nearest, y: the facing wall's
  ap2: vec4f, an2: vec4f, // the wall across a gap facing the plane; an2.w: the cloth's thickness each side
  bp2: vec4f, bn2: vec4f, // bp2.w: 1 when there is one
  con: array<vec4u, 2>,   // the cloth triangles it is kept off this frame, nearest first (x: 0xffffffff none); w: the gap it keeps, signed by its side, as f32 bits
  hit: array<vec4f, 2>,   // this step, how far each moves it (a corner goes a third of that the other way); w: how much of that is not motion, -1 when it is met
  told: array<u32, ${TOLD}>, // the contacts with a triangle it is a corner of: the particle kept off it, doubled, plus which of that particle's two (0xffffffff ends the list)
}
// Where the skeleton puts a particle, and its weighted bones' 3x3 there (a, b,
// c: its columns). Their w: how the skeleton turned about the place since the
// last pose, as axis times angle.
struct Place { pos: vec4f, a: vec4f, b: vec4f, c: vec4f }
const NONE = 0xffffffffu;
`

const SKIN_WGSL = /* wgsl */ `
fn skinPos(pos: vec3f, j: vec4u, w: vec4f) -> vec3f {
  var r = vec3f(0.0);
  for (var k = 0u; k < 4u; k++) {
    if (w[k] > 0.0) { r += (skin[j[k]] * vec4f(pos, 1.0)).xyz * w[k]; }
  }
  return r;
}
`

const COLLIDE_WGSL = /* wgsl */ `
// one plane: its point a, b at the last pose and this one, normals na, nb
fn collideOne(xin: vec3f, prev: vec3f, a: vec3f, na: vec3f, b: vec3f, nb: vec3f, thick: f32, u: f32, friction: bool) -> vec3f {
  var pp = b;
  var n = nb;
  var pv = vec3f(0.0);
  var fr = 0.0;
  if ((F.flags & 4u) != 0u) {
    pp = mix(a, b, u);
    n = mix(na, nb, u);
    let l = length(n);
    if (l > 0.0) { n = n / l; }
    pv = (b - a) / f32(F.N);
    if (friction) { fr = F.friction; }
  }
  let d = dot(xin - pp, n);
  if (d >= thick || d <= -F.deep) { return xin; }
  var x = xin + n * (thick - d);
  if (fr > 0.0) {
    var r = x - prev - pv;
    r -= n * dot(r, n);
    x -= r * fr;
  }
  return x;
}
// particle q out of the nearest surface, and of the wall across a gap from it when there is one
fn collideAll(xin: vec3f, prev: vec3f, q: u32, u: f32, friction: bool) -> vec3f {
  if (F.collide <= 0.0 || planes[q].bp.w == 0.0) { return xin; }
  let wall = planes[q].bp2.w != 0.0;
  var thick = F.thick;
  if (wall) { thick = planes[q].an2.w; }
  var x = collideOne(xin, prev, planes[q].ap.xyz, planes[q].an.xyz, planes[q].bp.xyz, planes[q].bn.xyz, thick, u, friction);
  if (wall) { x = collideOne(x, prev, planes[q].ap2.xyz, planes[q].an2.xyz, planes[q].bp2.xyz, planes[q].bn2.xyz, thick, u, friction); }
  return x;
}
fn collide(xin: vec3f, prev: vec3f, q: u32, u: f32) -> vec3f {
  return collideAll(xin, prev, q, u, true);
}
`

const CLOSEST_WGSL = /* wgsl */ `
// Closest point of triangle abc to p, as weights (Ericson).
fn closest(a: vec3f, b: vec3f, c: vec3f, p: vec3f) -> vec3f {
  let ab = b - a;
  let ac = c - a;
  let ap = p - a;
  let d1 = dot(ab, ap);
  let d2 = dot(ac, ap);
  if (d1 <= 0.0 && d2 <= 0.0) { return vec3f(1.0, 0.0, 0.0); }
  let bp = p - b;
  let d3 = dot(ab, bp);
  let d4 = dot(ac, bp);
  if (d3 >= 0.0 && d4 <= d3) { return vec3f(0.0, 1.0, 0.0); }
  let vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) { let v = d1 / (d1 - d3); return vec3f(1.0 - v, v, 0.0); }
  let cp = p - c;
  let d5 = dot(ab, cp);
  let d6 = dot(ac, cp);
  if (d6 >= 0.0 && d5 <= d6) { return vec3f(0.0, 0.0, 1.0); }
  let vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) { let w = d2 / (d2 - d6); return vec3f(1.0 - w, 0.0, w); }
  let va = d3 * d6 - d5 * d4;
  if (va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0) { let w = (d4 - d3) / (d4 - d3 + (d5 - d6)); return vec3f(0.0, 1.0 - w, w); }
  let den = 1.0 / (va + vb + vc);
  let v = vb * den;
  let w = vc * den;
  return vec3f(1.0 - v - w, v, w);
}
`

// The contact grid, in one buffer: its first word is how much of the list is
// taken; then three words a row (how many triangles, where they start in the
// list, how many are in yet); then the list, a word a triangle (its offset
// into the sheet's); then a word a particle, how many contacts it has been
// told of. A cell is hashed onto a row, and rows are given their run of the
// list in whatever order they ask: the list is as long as the sheet has
// triangles, so none is ever left out. The contacts pass reads it as plain
// words, not atomics, so its reads are cached. A triangle in the list is
// GRID_ENTRY words: its offset, its corners, where they are (f32 bits) and
// how far they are from its middle: a cell's triangles are ruled out or met
// from one run of the list, nothing else read (a shirt's buttons are
// thousands of tiny triangles in one cell, all of them in reach of the
// cloth under them).
const GRID_WGSL = /* wgsl */ `
fn middle(a: vec3f, b: vec3f, c: vec3f) -> vec3f { return (a + b + c) / 3.0; }
fn cellOf(p: vec3f) -> vec3i { return vec3i(floor(p / F.cell)); }
fn rowOf(c: vec3i) -> u32 {
  let u = bitcast<vec3u>(c);
  return 1u + (((u.x * 73856093u) ^ (u.y * 19349663u) ^ (u.z * 83492791u)) & F.cellMask) * 3u;
}
`
const GRID_ROW_OF_TRIANGLE = /* wgsl */ `
  if (i >= F.T) { return; }
  let t = F.pTris + i * 3u;
  let ta = X[ptopo[t]].xyz;
  let tb = X[ptopo[t + 1u]].xyz;
  let tc = X[ptopo[t + 2u]].xyz;
  let mid = middle(ta, tb, tc);
  let row = rowOf(cellOf(mid));`

const MAIN = (body: string) => /* wgsl */ `
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
${body}
}
`

// Over the particles that are simulated: those that ride the body are placed
// once a frame, and cost a step nothing.
const MAIN_ACTIVE = (body: string) => /* wgsl */ `
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= F.A) { return; }
  let i = cons[F.live + gid.x];
${body}
}
`

type Kind = "uniform" | "step" | "ro" | "rw"
type Pass = { name: string; bindings: [Kind, string, string][]; code: string }

const PASSES: Pass[] = [
  {
    name: "body",
    bindings: [
      ["uniform", "F", "Frame"],
      ["ro", "skin", "array<mat4x4f>"],
      ["ro", "bodyVert", "array<BodyVert>"],
      ["rw", "bodyPos", "array<vec4f>"],
    ],
    code:
      `struct BodyVert { pos: vec4f, joints: vec4u, weights: vec4f }\n` +
      SKIN_WGSL +
      MAIN(`
  if (i >= F.S) { return; }
  let b = bodyVert[i];
  bodyPos[i] = vec4f(skinPos(b.pos.xyz, b.joints, b.weights), 1.0);`),
  },
  {
    name: "bodyNor",
    bindings: [
      ["uniform", "F", "Frame"],
      ["ro", "topo", "array<u32>"],
      ["ro", "bodyPos", "array<vec4f>"],
      ["rw", "bodyNor", "array<vec4f>"],
    ],
    code: MAIN(`
  if (i >= F.S) { return; }
  var n = vec3f(0.0);
  let j1 = topo[i + 1u];
  for (var j = topo[i]; j < j1; j++) {
    let t = F.bTris + topo[F.vtList + j];
    let a = bodyPos[topo[t]].xyz;
    n += cross(bodyPos[topo[t + 1u]].xyz - a, bodyPos[topo[t + 2u]].xyz - a);
  }
  let l = length(n);
  if (l > 0.0) { n = n / l; }
  bodyNor[i] = vec4f(n, 0.0);`),
  },
  {
    name: "place",
    bindings: [
      ["uniform", "F", "Frame"],
      ["ro", "skin", "array<mat4x4f>"],
      ["ro", "ps", "array<Particle>"],
      ["ro", "topo", "array<u32>"],
      ["ro", "bodyPos", "array<vec4f>"],
      ["ro", "bodyNor", "array<vec4f>"],
      ["rw", "target1", "array<Place>"],
      ["ro", "target0", "array<Place>"],
    ],
    code:
      SKIN_WGSL +
      /* wgsl */ `
fn surfacePoint(tri: u32, w: vec3f, off: vec3f) -> vec3f {
  let ia = topo[F.bTris + tri];
  let ib = topo[F.bTris + tri + 1u];
  let ic = topo[F.bTris + tri + 2u];
  let pa = bodyPos[ia].xyz;
  let pb = bodyPos[ib].xyz;
  let pc = bodyPos[ic].xyz;
  var n = bodyNor[ia].xyz * w.x + bodyNor[ib].xyz * w.y + bodyNor[ic].xyz * w.z;
  var l = length(n);
  if (l > 0.0) { n = n / l; }
  var t = pb - pa;
  t -= n * dot(t, n);
  l = length(t);
  if (l > 0.0) { t = t / l; }
  let c = cross(n, t);
  return pa * w.x + pb * w.y + pc * w.z + n * off.x + t * off.y + c * off.z;
}
` +
      MAIN(`
  if (i >= F.P) { return; }
  let s = ps[i];
  let k = s.bindW.w;
  let bound = s.misc.x != NONE;
  var o = vec3f(0.0);
  if (k < 0.999 || !bound) { o = skinPos(s.pos.xyz, s.joints, s.weights); }
  if (k > 0.001 && bound) {
    let q = surfacePoint(s.misc.x, s.bindW.xyz, s.bindOff.xyz);
    if (k >= 0.999) { o = q; } else { o = mix(o, q, k); }
  }
  // the skeleton's turn about the place since the last pose: the rotation in
  // L * inverse(L0), its skew half (the sine of the angle: a frame turns far
  // less than a right angle)
  var L = mat3x3f(vec3f(0.0), vec3f(0.0), vec3f(0.0));
  for (var b = 0u; b < 4u; b++) {
    let w = s.weights[b];
    if (w > 0.0) { let m = skin[s.joints[b]]; L += mat3x3f(m[0].xyz * w, m[1].xyz * w, m[2].xyz * w); }
  }
  var turn = vec3f(0.0);
  let last = target0[i];
  let r0 = cross(last.b.xyz, last.c.xyz);
  let det = dot(last.a.xyz, r0);
  if ((F.flags & 1u) == 0u && abs(det) > 1e-9) {
    let M = L * transpose(mat3x3f(r0, cross(last.c.xyz, last.a.xyz), cross(last.a.xyz, last.b.xyz)));
    turn = vec3f(M[1].z - M[2].y, M[2].x - M[0].z, M[0].y - M[1].x) * (0.5 / det);
  }
  target1[i] = Place(vec4f(o, 1.0), vec4f(L[0], turn.x), vec4f(L[1], turn.y), vec4f(L[2], turn.z));`),
  },
  {
    name: "carry",
    bindings: [
      ["uniform", "F", "Frame"],
      ["ro", "target0", "array<Place>"],
      ["ro", "target1", "array<Place>"],
      ["rw", "X", "array<vec4f>"],
      ["rw", "V", "array<vec4f>"],
      ["ro", "ps", "array<Particle>"],
    ],
    code: MAIN(`
  if (i >= F.P) { return; }
  let t1 = target1[i].pos.xyz;
  let d = t1 - target0[i].pos.xyz;
  let far = max(abs(d.x), max(abs(d.y), abs(d.z))) > ${JUMP};
  if ((F.flags & 1u) != 0u || far) {
    X[i] = vec4f(t1, 1.0);
    V[i] = vec4f(0.0);
    return;
  }
  // a particle that rides the body is where its place is, moving as it moves
  if (ps[i].pos.w == 0.0) {
    X[i] = vec4f(t1, 1.0);
    V[i] = vec4f(select(d / (F.h * f32(F.N)), vec3f(0.0), (F.flags & 2u) != 0u), 0.0);
    return;
  }
  if ((F.flags & 2u) != 0u) { X[i] = vec4f(X[i].xyz + d, 1.0); }`),
  },
  {
    name: "planes",
    bindings: [
      ["uniform", "F", "Frame"],
      ["ro", "ps", "array<Particle>"],
      ["ro", "topo", "array<u32>"],
      ["ro", "bodyPos", "array<vec4f>"],
      ["ro", "bodyNor", "array<vec4f>"],
      ["ro", "bodyPos0", "array<vec4f>"],
      ["ro", "bodyNor0", "array<vec4f>"],
      ["rw", "X", "array<vec4f>"],
      ["rw", "planes", "array<Plane>"],
    ],
    code:
      CLOSEST_WGSL +
      /* wgsl */ `
fn dist2(v: u32, p: vec3f) -> f32 {
  let d = bodyPos[v].xyz - p;
  return dot(d, d);
}
struct Walk { v: u32, d: f32 }
// From a body vertex to the one nearest the point, along the surface.
fn walk(start: u32, p: vec3f) -> Walk {
  var cur = start;
  var best = dist2(cur, p);
  for (var s = 0; s < 24; s++) {
    var next = cur;
    let j1 = topo[cur + 1u];
    for (var j = topo[cur]; j < j1; j++) {
      let t = F.bTris + topo[F.vtList + j];
      for (var e = 0u; e < 3u; e++) {
        let v = topo[t + e];
        if (v == cur) { continue; }
        let d = dist2(v, p);
        if (d < best) { best = d; next = v; }
      }
    }
    if (next == cur) { break; }
    cur = next;
  }
  return Walk(cur, best);
}
// The walk, kept to the body's surface that faces against n.
fn facing(v: u32, n: vec3f) -> bool { return dot(bodyNor[v].xyz, n) < ${WALL_FACING}; }
fn walkFacing(start: u32, p: vec3f, n: vec3f) -> Walk {
  var cur = start;
  var best = dist2(cur, p);
  for (var s = 0; s < 24; s++) {
    var next = cur;
    let j1 = topo[cur + 1u];
    for (var j = topo[cur]; j < j1; j++) {
      let t = F.bTris + topo[F.vtList + j];
      for (var e = 0u; e < 3u; e++) {
        let v = topo[t + e];
        if (v == cur || !facing(v, n)) { continue; }
        let d = dist2(v, p);
        if (d < best) { best = d; next = v; }
      }
    }
    if (next == cur) { break; }
    cur = next;
  }
  return Walk(cur, best);
}
` +
      MAIN(`
  if (i >= F.P) { return; }
  let s = ps[i];
  // one that rides the surface too: the skin under it can fold into the body
  // at a bent joint, and it is kept out at the end of the frame
  planes[i].bp2.w = 0.0;
  planes[i].told = array<u32, ${TOLD}>(${Array(TOLD).fill("NONE").join(", ")});
  let p = X[i].xyz;
  // from where it was last frame, and from the nearest mark: the nearer
  // wins, so a particle caught on the wrong limb finds the right one
  var w = walk(planes[i].near.x, p);
  var mark = 0u;
  var md = 1e30;
  for (var m = 0u; m < ${MARKS}u; m++) {
    let v = topo[F.marks + m];
    let d = dist2(v, p);
    if (d < md) { md = d; mark = v; }
  }
  let alt = walk(mark, p);
  if (alt.d < w.d) { w = alt; }
  planes[i].near.x = w.v;
  if (w.d > F.reach2) { planes[i].bp.w = 0.0; return; }
  var best = 1e30;
  var bt = NONE;
  var bw = vec3f(0.0);
  let j1 = topo[w.v + 1u];
  for (var j = topo[w.v]; j < j1; j++) {
    let t = F.bTris + topo[F.vtList + j];
    let a = bodyPos[topo[t]].xyz;
    let b = bodyPos[topo[t + 1u]].xyz;
    let c = bodyPos[topo[t + 2u]].xyz;
    let o = closest(a, b, c, p);
    let q = a * o.x + b * o.y + c * o.z - p;
    let d = dot(q, q);
    if (d < best) { best = d; bt = t; bw = o; }
  }
  if (bt == NONE) { planes[i].bp.w = 0.0; return; }
  let ia = topo[bt];
  let ib = topo[bt + 1u];
  let ic = topo[bt + 2u];
  var n = bodyNor[ia].xyz * bw.x + bodyNor[ib].xyz * bw.y + bodyNor[ic].xyz * bw.z;
  var l = length(n);
  if (l > 0.0) { n = n / l; }
  planes[i].bp = vec4f(bodyPos[ia].xyz * bw.x + bodyPos[ib].xyz * bw.y + bodyPos[ic].xyz * bw.z, 1.0);
  planes[i].bn = vec4f(n, 0.0);
  n = bodyNor0[ia].xyz * bw.x + bodyNor0[ib].xyz * bw.y + bodyNor0[ic].xyz * bw.z;
  l = length(n);
  if (l > 0.0) { n = n / l; }
  planes[i].ap = vec4f(bodyPos0[ia].xyz * bw.x + bodyPos0[ib].xyz * bw.y + bodyPos0[ic].xyz * bw.z, 1.0);
  planes[i].an = vec4f(n, 0.0);

  // Across a gap from the nearest surface, the wall facing it: the inner arm
  // across from the side of the chest, the forearm across from the upper arm
  // in a bent elbow. Kept if the two face each other (a gap), not away from
  // each other (the two sides of a finger, a solid).
  let n1 = planes[i].bn.xyz;
  let c1 = planes[i].bp.xyz;
  var wv = NONE;
  var wd = 1e30;
  let from2 = planes[i].near.y;
  if (from2 != NONE && facing(from2, n1)) { let r = walkFacing(from2, p, n1); if (r.d < wd) { wd = r.d; wv = r.v; } }
  let from0 = s.misc.y;
  if (from0 != NONE && facing(from0, n1)) { let r = walkFacing(from0, p, n1); if (r.d < wd) { wd = r.d; wv = r.v; } }
  var mark2 = NONE;
  var md2 = 1e30;
  for (var m = 0u; m < ${MARKS}u; m++) {
    let v = topo[F.marks + m];
    if (!facing(v, n1)) { continue; }
    let d = dist2(v, p);
    if (d < md2) { md2 = d; mark2 = v; }
  }
  if (mark2 != NONE) { let r = walkFacing(mark2, p, n1); if (r.d < wd) { wd = r.d; wv = r.v; } }
  if (wv != NONE && wd <= ${WALL_REACH * WALL_REACH}) {
    planes[i].near.y = wv;
    var best2 = 1e30;
    var bt2 = NONE;
    var bw2 = vec3f(0.0);
    let k1 = topo[wv + 1u];
    for (var j = topo[wv]; j < k1; j++) {
      let t = F.bTris + topo[F.vtList + j];
      let ta = topo[t];
      let tb = topo[t + 1u];
      let tc = topo[t + 2u];
      let o = closest(bodyPos[ta].xyz, bodyPos[tb].xyz, bodyPos[tc].xyz, p);
      let tn = bodyNor[ta].xyz * o.x + bodyNor[tb].xyz * o.y + bodyNor[tc].xyz * o.z;
      if (dot(tn, n1) >= ${WALL_FACING} * length(tn)) { continue; }
      let q = bodyPos[ta].xyz * o.x + bodyPos[tb].xyz * o.y + bodyPos[tc].xyz * o.z - p;
      let d = dot(q, q);
      if (d < best2) { best2 = d; bt2 = t; bw2 = o; }
    }
    if (bt2 != NONE) {
      let ja = topo[bt2];
      let jb = topo[bt2 + 1u];
      let jc = topo[bt2 + 2u];
      var n2 = bodyNor[ja].xyz * bw2.x + bodyNor[jb].xyz * bw2.y + bodyNor[jc].xyz * bw2.z;
      let l2 = length(n2);
      if (l2 > 0.0) { n2 = n2 / l2; }
      let c2 = bodyPos[ja].xyz * bw2.x + bodyPos[jb].xyz * bw2.y + bodyPos[jc].xyz * bw2.z;
      let gap = dot(c2 - c1, n1);
      let back = dot(c1 - c2, n2);
      if (gap > 0.0 && back > 0.0) {
        var m2 = bodyNor0[ja].xyz * bw2.x + bodyNor0[jb].xyz * bw2.y + bodyNor0[jc].xyz * bw2.z;
        let lm = length(m2);
        if (lm > 0.0) { m2 = m2 / lm; }
        planes[i].bp2 = vec4f(c2, 1.0);
        planes[i].bn2 = vec4f(n2, 0.0);
        planes[i].ap2 = vec4f(bodyPos0[ja].xyz * bw2.x + bodyPos0[jb].xyz * bw2.y + bodyPos0[jc].xyz * bw2.z, 0.0);
        // narrower than the cloth on both sides: it lies in the middle
        planes[i].an2 = vec4f(m2, min(F.thick, min(gap, back) * 0.5));
      }
    }
  }

  // Cloth that rides the skin is where the skin under it puts it; lifted back
  // to the body's surface where a bent joint folds that skin in, and no further.
  if (s.pos.w == 0.0 && F.collide > 0.0) {
    var x = p;
    let d1 = dot(x - c1, n1);
    if (d1 < 0.0 && d1 > -F.deep) { x -= n1 * d1; }
    if (planes[i].bp2.w != 0.0) {
      let n2 = planes[i].bn2.xyz;
      let d2 = dot(x - planes[i].bp2.xyz, n2);
      if (d2 < 0.0 && d2 > -F.deep) { x -= n2 * d2; }
    }
    X[i] = vec4f(x, 1.0);
  }`),
  },
  {
    name: "gridClear",
    bindings: [
      ["uniform", "F", "Frame"],
      ["rw", "grid", "array<atomic<u32>>"],
      ["rw", "toldCount", "array<atomic<u32>>"],
    ],
    code: MAIN(`
  if (i < F.P) { atomicStore(&toldCount[i], 0u); }
  if (i > F.cellMask) { return; }
  if (i == 0u) { atomicStore(&grid[0], 0u); }
  atomicStore(&grid[1u + i * 3u], 0u);
  atomicStore(&grid[3u + i * 3u], 0u);`),
  },
  {
    name: "gridCount",
    bindings: [
      ["uniform", "F", "Frame"],
      ["ro", "ptopo", "array<u32>"],
      ["ro", "X", "array<vec4f>"],
      ["rw", "grid", "array<atomic<u32>>"],
    ],
    code: GRID_WGSL + MAIN(GRID_ROW_OF_TRIANGLE + `
  atomicAdd(&grid[row], 1u);`),
  },
  {
    name: "gridStart",
    bindings: [
      ["uniform", "F", "Frame"],
      ["rw", "grid", "array<atomic<u32>>"],
    ],
    code: MAIN(`
  if (i > F.cellMask) { return; }
  let n = atomicLoad(&grid[1u + i * 3u]);
  if (n > 0u) { atomicStore(&grid[2u + i * 3u], atomicAdd(&grid[0], n)); }`),
  },
  {
    name: "gridFill",
    bindings: [
      ["uniform", "F", "Frame"],
      ["ro", "ptopo", "array<u32>"],
      ["ro", "X", "array<vec4f>"],
      ["rw", "grid", "array<atomic<u32>>"],
    ],
    code: GRID_WGSL + MAIN(GRID_ROW_OF_TRIANGLE + `
  let at = atomicLoad(&grid[row + 1u]) + atomicAdd(&grid[row + 2u], 1u);
  let e = F.cellList + at * ${GRID_ENTRY}u;
  atomicStore(&grid[e], i * 3u);
  for (var k = 0u; k < 3u; k++) {
    atomicStore(&grid[e + 1u + k], ptopo[t + k]);
    atomicStore(&grid[e + 4u + k], bitcast<u32>(ta[k]));
    atomicStore(&grid[e + 7u + k], bitcast<u32>(tb[k]));
    atomicStore(&grid[e + 10u + k], bitcast<u32>(tc[k]));
  }
  atomicStore(&grid[e + 13u], bitcast<u32>(max(distance(ta, mid), max(distance(tb, mid), distance(tc, mid)))));`),
  },
  {
    // Cloth met while it moves, as ClothSim.findContacts. Each simulated
    // particle finds the nearest two cloth triangles near it that it is no
    // corner of and that the rest shape gives a side (its layer triangle has
    // its own rule): the side it lay on if it lay over that triangle, else the
    // side its piece lies on. One with no side, or that it is on the far side
    // of, is not met. The gap it keeps off each is half what the two had at
    // rest, and no more than LAYER_GAP. Each contact is told to the triangle's
    // simulated corners, which part from the particle as it does from them: a
    // corner takes the first TOLD that reach it.
    name: "contacts",
    bindings: [
      ["uniform", "F", "Frame"],
      ["ro", "ps", "array<Particle>"],
      ["ro", "cons", "array<u32>"],
      ["ro", "ptopo", "array<u32>"],
      ["ro", "X", "array<vec4f>"],
      ["ro", "grid", "array<u32>"],
      ["rw", "toldCount", "array<atomic<u32>>"],
      ["rw", "planes", "array<Plane>"],
    ],
    code:
      CLOSEST_WGSL +
      GRID_WGSL +
      /* wgsl */ `
fn nearest2(a: vec3f, b: vec3f, c: vec3f, p: vec3f) -> f32 {
  let o = closest(a, b, c, p);
  let q = a * o.x + b * o.y + c * o.z - p;
  return dot(q, q);
}
// a point's height over a triangle's plane, signed by its winding
fn heightOver(a: vec3f, b: vec3f, c: vec3f, p: vec3f) -> f32 {
  let n = cross(b - a, c - a);
  let l = length(n);
  return dot(p - a, n) / select(1.0, l, l > 0.0);
}
// the side of triangle tri that piece g lies on: two bits a piece, 1 over it, 2 under it
fn pieceSide(tri: u32, g: u32) -> f32 {
  let bits = (cons[F.sides + tri * F.sideWords + (g >> 4u)] >> ((g & 15u) * 2u)) & 3u;
  return select(select(0.0, -1.0, bits == 2u), 1.0, bits == 1u);
}
` +
      /* wgsl */ `
// The lanes of one particle: each walks every LANES-th triangle of a row, and
// the first takes the nearest two of all their finds. A particle by a dense
// patch (buttons) walks thousands; one lane alone would hold the frame up.
var<workgroup> foundD: array<vec2f, 64>;
var<workgroup> found: array<vec4u, 128>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32) {
  let slot = gid.x / ${LANES}u;
  let lane = gid.x % ${LANES}u;
  let live = slot < F.A;
  var d = vec2f(1e30);
  var c0 = vec4u(NONE, 0u, 0u, 0u);
  var c1 = c0;
  var i = 0u;
  if (live) {
    i = cons[F.live + slot];
    let s = ps[i];
    let p = X[i].xyz;
    let r = s.pos.xyz;
    let piece = cons[F.piece + i];
    let home = cellOf(p);
    for (var k = 0; k < 27; k++) {
      let cell = home + vec3i(k % 3, (k / 3) % 3, k / 9) - vec3i(1);
      let row = rowOf(cell);
      let j0 = grid[row + 1u];
      let j1 = j0 + grid[row];
      for (var j = j0 + lane; j < j1; j += ${LANES}u) {
        let e = F.cellList + j * ${GRID_ENTRY}u;
        let a = bitcast<vec3f>(vec3u(grid[e + 4u], grid[e + 5u], grid[e + 6u]));
        let b = bitcast<vec3f>(vec3u(grid[e + 7u], grid[e + 8u], grid[e + 9u]));
        let c = bitcast<vec3f>(vec3u(grid[e + 10u], grid[e + 11u], grid[e + 12u]));
        let mid = middle(a, b, c);
        // another cell's, hashed onto the same row
        if (any(cellOf(mid) != cell)) { continue; }
        // too far for any of it to be in reach
        if (distance(p, mid) - bitcast<f32>(grid[e + 13u]) > ${CONTACT_REACH * 1.001}) { continue; }
        let tOff = grid[e];
        let q = vec3u(grid[e + 1u], grid[e + 2u], grid[e + 3u]);
        if (any(q == vec3u(i)) || all(q == s.layer.xyz)) { continue; }
        let d2 = nearest2(a, b, c, p);
        if (d2 >= ${CONTACT_REACH * CONTACT_REACH} || d2 >= d.y) { continue; }
        let ra = ps[q.x].pos.xyz;
        let rb = ps[q.y].pos.xyz;
        let rc = ps[q.z].pos.xyz;
        let r2 = nearest2(ra, rb, rc, r);
        let gap = min(${LAYER_GAP}, sqrt(r2) * 0.5);
        if (gap < 1e-4) { continue; }
        var side = 0.0;
        if (r2 < ${CONTACT_REST * CONTACT_REST}) {
          let h0 = heightOver(ra, rb, rc, r);
          if (h0 * h0 >= r2 * 0.5) { side = select(1.0, -1.0, h0 < 0.0); }
        }
        if (side == 0.0) { side = pieceSide(tOff / 3u, piece); }
        if (side == 0.0) { continue; }
        // on the far side of its side: never held there
        if (select(1.0, -1.0, heightOver(a, b, c, p) < 0.0) != side) { continue; }
        let con = vec4u(q, bitcast<u32>(gap * side));
        if (d2 < d.x) {
          c1 = c0;
          c0 = con;
          d = vec2f(d2, d.x);
        } else {
          c1 = con;
          d.y = d2;
        }
      }
    }
  }
  foundD[li] = d;
  found[li * 2u] = c0;
  found[li * 2u + 1u] = c1;
  workgroupBarrier();
  if (!live || lane != 0u) { return; }
  for (var l = 1u; l < ${LANES}u; l++) {
    for (var k = 0u; k < 2u; k++) {
      let d2 = foundD[li + l][k];
      if (d2 >= d.y) { break; }
      let con = found[(li + l) * 2u + k];
      if (d2 < d.x) {
        c1 = c0;
        c0 = con;
        d = vec2f(d2, d.x);
      } else {
        c1 = con;
        d.y = d2;
      }
    }
  }
  planes[i].con = array<vec4u, 2>(c0, c1);
  for (var k = 0u; k < 2u; k++) {
    var con = c0;
    if (k == 1u) { con = c1; }
    if (con.x == NONE) { break; }
    for (var e = 0u; e < 3u; e++) {
      let q = con[e];
      if (ps[q].pos.w == 0.0) { continue; }
      let n = atomicAdd(&toldCount[q], 1u);
      if (n < ${TOLD}u) { planes[q].told[n] = i * 2u + k; }
    }
  }
}
`,
  },
  {
    name: "predict",
    bindings: [
      ["uniform", "F", "Frame"],
      ["step", "U", "Step"],
      ["ro", "ps", "array<Particle>"],
      ["ro", "cons", "array<u32>"],
      ["ro", "V", "array<vec4f>"],
      ["ro", "X", "array<vec4f>"],
      ["rw", "XA", "array<vec4f>"],
      ["ro", "target0", "array<Place>"],
      ["ro", "target1", "array<Place>"],
      ["ro", "planes", "array<Plane>"],
    ],
    code:
      COLLIDE_WGSL +
      MAIN_ACTIVE(`
  let s = ps[i];
  let md = s.pos.w;
  let tg = mix(target0[i].pos.xyz, target1[i].pos.xyz, (U.at / f32(F.N)));
  var v = V[i].xyz;
  // the sheet's own damping: neighbours settle toward one velocity
  if (F.damping > 0.0) {
    var acc = vec3f(0.0);
    let j1 = cons[i + 1u];
    for (var j = cons[i]; j < j1; j++) {
      let e = F.conList + j * 3u;
      if (cons[e + 2u] != 1u) { acc += V[cons[e]].xyz - v; }
    }
    v += acc * (F.damping / max(bitcast<f32>(s.misc.z), 1.0));
  }
  v.y += F.gh;
  let prev = X[i].xyz;
  var x = prev + v * F.h;
  // toward where the skeleton puts it, by its drive, and no further from it than its freedom
  x += (tg - x) * s.bindOff.w;
  let d = x - tg;
  let d2 = dot(d, d);
  if (d2 > md * md) { x = tg + d * (md / sqrt(d2)); }
  XA[i] = vec4f(collide(x, prev, i, (U.at / f32(F.N))), 1.0);`),
  },
  {
    // One batch of constraints that share no simulated particle, each solved
    // in place: after every batch of a step, each constraint has been met once
    // against its neighbours' newest positions.
    name: "relax",
    bindings: [
      ["uniform", "F", "Frame"],
      ["step", "U", "Step"],
      ["step", "K", "Batch"],
      ["ro", "ps", "array<Particle>"],
      ["ro", "batches", "array<u32>"],
      ["rw", "XA", "array<vec4f>"],
      ["ro", "target0", "array<Place>"],
      ["ro", "target1", "array<Place>"],
    ],
    code: MAIN(`
  if (i >= K.count) { return; }
  let e = (K.base + i) * 8u;
  let a = batches[e];
  let b = batches[e + 1u];
  let pa = ps[a];
  let pb = ps[b];
  // an end that rides the body is at its place for this step, and stays there
  let wa = select(1.0, 0.0, pa.pos.w == 0.0);
  let wb = select(1.0, 0.0, pb.pos.w == 0.0);
  var xa = XA[a].xyz;
  var xb = XA[b].xyz;
  if (wa == 0.0) { xa = mix(target0[a].pos.xyz, target1[a].pos.xyz, U.at / f32(F.N)); }
  if (wb == 0.0) { xb = mix(target0[b].pos.xyz, target1[b].pos.xyz, U.at / f32(F.N)); }
  let dv = xb - xa;
  let d = length(dv);
  if (d < 1e-9) { return; }
  var len = bitcast<f32>(batches[e + 2u]);
  // A fold has a side: folded the wrong way up (its far corner on the other
  // side of its hinge), a bend is held to its mirror length, which is past
  // flat, and past flat it is its own fold again. No constraint of this batch
  // moves the hinge's ends.
  let ha = batches[e + 4u];
  if (ha != NONE) {
    let hb = batches[e + 5u];
    var xh = XA[ha].xyz;
    var xk = XA[hb].xyz;
    if (ps[ha].pos.w == 0.0) { xh = mix(target0[ha].pos.xyz, target1[ha].pos.xyz, U.at / f32(F.N)); }
    if (ps[hb].pos.w == 0.0) { xk = mix(target0[hb].pos.xyz, target1[hb].pos.xyz, U.at / f32(F.N)); }
    if (dot(cross(xk - xh, xa - xh), xb - xh) < 0.0) { len = bitcast<f32>(batches[e + 6u]); }
  }
  var lam = (d - len) / (wa + wb + select(F.stretchW, F.bendW, batches[e + 3u] == 1u)) / d;
  // Cloth that hugs the body is worn stretched over it: squeezed, it slackens
  // where loose cloth would buckle into a fold.
  if (lam < 0.0) { lam *= 1.0 - F.slack * max(pa.bindW.w, pb.bindW.w); }
  if (wa > 0.0) { XA[a] = vec4f(xa + dv * lam, 1.0); }
  if (wb > 0.0) { XA[b] = vec4f(xb - dv * lam, 1.0); }`),
  },
  {
    // Where the body leaves each particle this step: out of its planes, and one
    // that rides the body at its place. w: 1 when it is simulated.
    name: "land",
    bindings: [
      ["uniform", "F", "Frame"],
      ["step", "U", "Step"],
      ["ro", "ps", "array<Particle>"],
      ["ro", "X", "array<vec4f>"],
      ["rw", "XA", "array<vec4f>"],
      ["ro", "target0", "array<Place>"],
      ["ro", "target1", "array<Place>"],
      ["ro", "planes", "array<Plane>"],
    ],
    code:
      COLLIDE_WGSL +
      MAIN(`
  if (i >= F.P) { return; }
  let u = U.at / f32(F.N);
  if (ps[i].pos.w == 0.0) {
    XA[i] = vec4f(mix(target0[i].pos.xyz, target1[i].pos.xyz, u), 0.0);
    return;
  }
  XA[i] = vec4f(collide(XA[i].xyz, X[i].xyz, i, u), 1.0);`),
  },
  {
    // Each contact of a particle this step, as ClothSim.solveContacts meets it,
    // from where the land pass left the cloth: under its gap over the
    // triangle's plane, and over the triangle or a little past its edges, the
    // particle parts from it by its share and each simulated corner a third of
    // that the other way. Of the correction, what stops the two closing this
    // step is motion; the rest only puts them where they should be, and is no
    // one's speed. Worked out once here, so the particle and the corners it is
    // told to in finish take the same one.
    name: "touch",
    bindings: [
      ["uniform", "F", "Frame"],
      ["ro", "cons", "array<u32>"],
      ["ro", "X", "array<vec4f>"],
      ["ro", "XA", "array<vec4f>"],
      ["ro", "target0", "array<Place>"],
      ["ro", "target1", "array<Place>"],
      ["rw", "planes", "array<Plane>"],
    ],
    code:
      /* wgsl */ `
// how far a particle moved this step: one that rides the body as its place does
fn stepOf(q: u32) -> vec3f {
  if (XA[q].w == 0.0) { return (target1[q].pos.xyz - target0[q].pos.xyz) / f32(F.N); }
  return XA[q].xyz - X[q].xyz;
}
fn hitOf(con: vec4u, i: u32) -> vec4f {
  let none = vec4f(0.0, 0.0, 0.0, -1.0);
  if (con.x == NONE) { return none; }
  let a = XA[con.x];
  let b = XA[con.y];
  let c = XA[con.z];
  let u = b.xyz - a.xyz;
  let v = c.xyz - a.xyz;
  let n = cross(u, v);
  let l = length(n);
  if (l <= 1e-12) { return none; }
  let nn = n / l;
  let gap = bitcast<f32>(con.w);
  let sd = select(1.0, -1.0, gap < 0.0);
  let m = XA[i].xyz - a.xyz;
  let up = dot(m, nn) * sd;
  if (up >= abs(gap)) { return none; }
  // where it is over the triangle's plane, in the triangle's weights
  let q = m - nn * (up * sd);
  let d00 = dot(u, u);
  let d01 = dot(u, v);
  let d11 = dot(v, v);
  let d20 = dot(q, u);
  let d21 = dot(q, v);
  let den = d00 * d11 - d01 * d01;
  let wv = (d11 * d20 - d01 * d21) / den;
  let ww = (d00 * d21 - d01 * d20) / den;
  if (wv < ${-CONTACT_RIM} || ww < ${-CONTACT_RIM} || wv + ww > ${1 + CONTACT_RIM}) { return none; }
  let lack = abs(gap) - up;
  // how far the two closed this step, the particle against the point of the triangle under it
  let r = stepOf(i) - stepOf(con.x) * (1.0 - wv - ww) - stepOf(con.y) * wv - stepOf(con.z) * ww;
  let closing = max(0.0, -dot(r, nn) * sd);
  return vec4f(nn * (lack * sd / (1.0 + (a.w + b.w + c.w) / 9.0)), select(1.0 - closing / lack, 0.0, closing >= lack));
}
` +
      MAIN_ACTIVE(`
  let con = planes[i].con;
  planes[i].hit = array<vec4f, 2>(hitOf(con[0], i), hitOf(con[1], i));`),
  },
  {
    name: "finish",
    bindings: [
      ["uniform", "F", "Frame"],
      ["step", "U", "Step"],
      ["ro", "ps", "array<Particle>"],
      ["ro", "Xin", "array<vec4f>"],
      ["rw", "X", "array<vec4f>"],
      ["rw", "V", "array<vec4f>"],
      ["ro", "target0", "array<Place>"],
      ["ro", "target1", "array<Place>"],
      ["ro", "planes", "array<Plane>"],
      ["ro", "cons", "array<u32>"],
    ],
    code:
      /* wgsl */ `
// where a particle is in this step (the land pass)
fn placed(q: u32) -> vec3f { return Xin[q].xyz; }
// A particle that lies over other cloth keeps to its side of it: the two part
// between them, the particle one way and the triangle's corners the other,
// each by its share, and cloth that rides the body does not move. For the rule
// of particle q at xq: how far it goes (go; a corner goes a third of that
// the other way), 1 in met when the rule is not met, and how much of the way
// is not motion (still): a long way back is put right, not thrown, so of
// the correction only the gap counts as motion. Far under its triangle a
// particle is through it, and is not pushed at all.
struct Layer { go: vec3f, met: f32, still: vec3f }
fn layerPush(q: u32, xq: vec3f) -> Layer {
  let none = Layer(vec3f(0.0), 0.0, vec3f(0.0));
  let lay = ps[q].layer;
  if (lay.x == NONE) { return none; }
  let la = placed(lay.x);
  let lb = placed(lay.y);
  let lc = placed(lay.z);
  let ln = cross(lb - la, lc - la);
  let ll = length(ln);
  if (ll <= 1e-12) { return none; }
  let nn = ln / ll;
  let m = xq - (la + lb + lc) / 3.0;
  let gap = bitcast<f32>(lay.w);
  let sd = select(1.0, -1.0, gap < 0.0);
  let up = dot(m, nn) * sd;
  if (up >= abs(gap) || up <= -F.deep || dot(m, m) - up * up > bitcast<f32>(ps[q].misc.w)) { return none; }
  // the height is over the triangle's middle, a third of each corner
  let w = f32(ps[q].pos.w != 0.0) + (f32(ps[lay.x].pos.w != 0.0) + f32(ps[lay.y].pos.w != 0.0) + f32(ps[lay.z].pos.w != 0.0)) / 9.0;
  if (w == 0.0) { return none; }
  let lack = abs(gap) - up;
  let go = nn * (lack * sd / w);
  return Layer(go, 1.0, go * max(1.0 - ${LAYER_GAP} / lack, 0.0));
}
` +
      MAIN_ACTIVE(`
  let prev = X[i].xyz;
  var x = Xin[i].xyz;
  // layers, last, so nothing after them puts a particle back through: its own
  // rule, and those of the particles that lie over a triangle it is a corner
  // of, each constraint met alone and the particle taking their mean
  let own = layerPush(i, x);
  var push = own.go;
  var still = own.still;
  var met = own.met;
  let j1 = cons[F.corners + i + 1u];
  for (var j = cons[F.corners + i]; j < j1; j++) {
    let q = cons[F.cornerList + j];
    let r = layerPush(q, placed(q));
    push -= r.go / 3.0;
    still -= r.still / 3.0;
    met += r.met;
  }
  if (met > 0.0) { x += push / met; still /= met; }
  // then the cloth met this frame (the touch pass), the same way: its own
  // contacts, and those it was told of, a corner going a third of the way
  var touch = vec3f(0.0);
  var held = vec3f(0.0);
  var hits = 0.0;
  for (var k = 0u; k < 2u; k++) {
    let r = planes[i].hit[k];
    if (r.w < 0.0) { continue; }
    touch += r.xyz;
    held += r.xyz * r.w;
    hits += 1.0;
  }
  for (var k = 0u; k < ${TOLD}u; k++) {
    let e = planes[i].told[k];
    if (e == NONE) { break; }
    let r = planes[e >> 1u].hit[e & 1u];
    if (r.w < 0.0) { continue; }
    touch -= r.xyz / 3.0;
    held -= r.xyz * (r.w / 3.0);
    hits += 1.0;
  }
  if (hits > 0.0) { x += touch / hits; still += held / hits; }
  // What a particle's motion is measured against is the skeleton's motion
  // where the particle IS: its place's, and the turn of the skeleton about
  // that place carrying the particle's offset round with it. Against the
  // place's motion alone, cloth on a turning body trails the turn and winds in.
  let t0 = target0[i].pos.xyz;
  let t1 = target1[i];
  let turn = vec3f(t1.a.w, t1.b.w, t1.c.w);
  let vt = (t1.pos.xyz - t0 + cross(turn, x - mix(t0, t1.pos.xyz, U.at / f32(F.N)))) / (F.h * f32(F.N));
  X[i] = vec4f(x, 1.0);
  V[i] = vec4f(vt + ((x - still - prev) / F.h - vt) * (F.follow * F.velDamp), 0.0);`),
  },
  {
    name: "normals",
    bindings: [
      ["uniform", "F", "Frame"],
      ["ro", "ptopo", "array<u32>"],
      ["ro", "X", "array<vec4f>"],
      ["rw", "pnor", "array<vec4f>"],
    ],
    code: MAIN(`
  if (i >= F.P) { return; }
  var n = vec3f(0.0);
  let j1 = ptopo[i + 1u];
  for (var j = ptopo[i]; j < j1; j++) {
    let t = F.pTris + ptopo[F.ptList + j];
    let a = X[ptopo[t]].xyz;
    n += cross(X[ptopo[t + 1u]].xyz - a, X[ptopo[t + 2u]].xyz - a);
  }
  pnor[i] = vec4f(n, 0.0);`),
  },
  {
    name: "write",
    bindings: [
      ["uniform", "F", "Frame"],
      ["ro", "skin", "array<mat4x4f>"],
      ["ro", "rv", "array<RenderVert>"],
      ["ro", "X", "array<vec4f>"],
      ["ro", "pnor", "array<vec4f>"],
      ["ro", "follow", "array<Follow>"],
      ["rw", "vb", "array<f32>"],
      ["rw", "base", "array<f32>"],
    ],
    code:
      `struct RenderVert { ids: vec4u, joints: vec4u, weights: vec4f }\nstruct Follow { tri: vec4u, w: vec4f }\n` +
      MAIN(`
  if (i >= F.R) { return; }
  let r = rv[i];
  // the vertex's skin blend, and through its inverse the sheet in bind space
  var m = mat4x4f(vec4f(0.0), vec4f(0.0), vec4f(0.0), vec4f(0.0));
  for (var k = 0u; k < 4u; k++) {
    if (r.weights[k] > 0.0) { m += skin[r.joints[k]] * r.weights[k]; }
  }
  let c0 = m[0].xyz;
  let c1 = m[1].xyz;
  let c2 = m[2].xyz;
  let det = dot(c0, cross(c1, c2));
  if (abs(det) < 1e-12) { return; }
  let inv = transpose(mat3x3f(cross(c1, c2), cross(c2, c0), cross(c0, c1))) * (1.0 / det);
  // the outer sheet of a thick garment: off its particle, along the normal, and facing the other way
  let lift = bitcast<f32>(r.ids.w);
  let pn = pnor[r.ids.y].xyz;
  let pl = length(pn);
  var at = X[r.ids.y].xyz;
  if (lift != 0.0 && pl > 0.0) { at += pn * (lift / pl); }
  // a loose piece's vertex: off the sheet triangle it goes with, keeping its own normal
  let fw = follow[r.ids.y];
  let follows = fw.tri.x != 0xffffffffu;
  if (follows) {
    let a = X[fw.tri.x].xyz;
    let eu = X[fw.tri.y].xyz - a;
    let ev = X[fw.tri.z].xyz - a;
    var tn = cross(eu, ev);
    let fl = length(tn);
    let ul = length(eu);
    at = a + eu * bitcast<f32>(fw.tri.w) + ev * fw.w.x;
    if (fl > 0.0 && ul > 0.0) {
      tn = tn / fl;
      let ft = eu / ul;
      at += ft * fw.w.y + cross(tn, ft) * fw.w.z + tn * fw.w.w;
    }
  }
  let b = inv * (at - m[3].xyz);
  var n = inv * pn;
  let l = length(n);
  if (l > 0.0) { n = n * (select(F.sign, -F.sign, lift != 0.0) / l); }
  let o = r.ids.x * 8u;
  vb[o] = b.x; vb[o + 1u] = b.y; vb[o + 2u] = b.z;
  if (!follows) { vb[o + 3u] = n.x; vb[o + 4u] = n.y; vb[o + 5u] = n.z; }
  if (r.ids.z != 0u) {
    let q = r.ids.x * 5u;
    base[q] = b.x; base[q + 1u] = b.y; base[q + 2u] = b.z;
  }`),
  },
]

function passSource(pass: Pass): string {
  let decl = ""
  pass.bindings.forEach(([kind, name, type], i) => {
    const how = kind === "uniform" || kind === "step" ? "uniform" : kind === "ro" ? "storage, read" : "storage, read_write"
    decl += `@group(0) @binding(${i}) var<${how}> ${name}: ${type};\n`
  })
  return FRAME_WGSL + `struct Step { at: f32, a: f32, b: f32, c: f32 }\nstruct Batch { base: u32, count: u32, p0: u32, p1: u32 }\n` + decl + pass.code
}

const FRAME_WORDS = 40
const STEP_STRIDE = 256

/** The pipelines, made once a device. */
type Programs = Map<string, { pipeline: GPUComputePipeline; layout: GPUBindGroupLayout }>
const programs = new WeakMap<GPUDevice, Programs>()

function programsOf(device: GPUDevice): Programs {
  let made = programs.get(device)
  if (made) return made
  made = new Map()
  for (const pass of PASSES) {
    const layout = device.createBindGroupLayout({
      label: `cloth ${pass.name}`,
      entries: pass.bindings.map(([kind], binding) => ({
        binding,
        visibility: GPUShaderStage.COMPUTE,
        buffer:
          kind === "uniform"
            ? { type: "uniform" as const }
            : kind === "step"
              ? { type: "uniform" as const, hasDynamicOffset: true, minBindingSize: 16 }
              : { type: kind === "ro" ? ("read-only-storage" as const) : ("storage" as const) },
      })),
    })
    const pipeline = device.createComputePipeline({
      label: `cloth ${pass.name}`,
      layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
      compute: { module: device.createShaderModule({ label: `cloth ${pass.name}`, code: passSource(pass) }), entryPoint: "main" },
    })
    made.set(pass.name, { pipeline, layout })
  }
  programs.set(device, made)
  return made
}

/** The WGSL of every pass, by name: what a test compiles. */
export function clothPassSources(): Record<string, string> {
  return Object.fromEntries(PASSES.map((p) => [p.name, passSource(p)]))
}

/** Words a particle of the planes buffer: the Plane struct. */
const PLANE_WORDS = 52 + TOLD

/** Rows of `start[i]..start[i+1]` into `list`, from pairs (row, value). */
function rows(count: number, pairs: number[], width: number): { start: Uint32Array; list: Uint32Array } {
  const start = new Uint32Array(count + 1)
  const stride = width + 1
  for (let i = 0; i < pairs.length; i += stride) start[pairs[i] + 1]++
  for (let i = 0; i < count; i++) start[i + 1] += start[i]
  const at = start.slice(0, count)
  const list = new Uint32Array((pairs.length / stride) * width)
  for (let i = 0; i < pairs.length; i += stride) {
    const o = at[pairs[i]]++ * width
    for (let k = 0; k < width; k++) list[o + k] = pairs[i + 1 + k]
  }
  return { start, list }
}

export class ClothGpu {
  private readonly device: GPUDevice
  /** The sheet as built: its tables, its options and what it writes. */
  readonly sim: ClothSheet
  private readonly buffers: GPUBuffer[] = []
  private readonly frameBuffer: GPUBuffer
  private readonly frameData = new ArrayBuffer(FRAME_WORDS * 4)
  private readonly frameU32 = new Uint32Array(this.frameData)
  private readonly frameF32 = new Float32Array(this.frameData)
  private readonly planesBuffer: GPUBuffer
  private readonly planesRest: Uint32Array<ArrayBuffer>
  /** The sheet's positions, one vec4 a particle: what a test reads back. */
  readonly positions: GPUBuffer
  /** Bind groups by pass, for each parity of the frame's ping-pong. */
  private readonly groups: Record<string, GPUBindGroup>[] = []
  private readonly relaxGroups: GPUBindGroup[] = []
  /** How many constraints each batch holds. */
  private readonly batchCounts: number[] = []
  /** How many particles are simulated. */
  private readonly active: number
  private readonly substeps: number
  private readonly counts: { S: number; P: number; R: number; T: number; cells: number }
  private parity = 0
  private frame = 0
  private started = false
  private clock = 0
  private havePrevBody = false

  /**
   * `skin` is the model's skin matrices (array<mat4x4f>), `vertices` its vertex
   * buffer (8 floats a vertex) and `base` its morph base (5 floats a vertex)
   * when it has one: all three need STORAGE usage.
   */
  constructor(device: GPUDevice, sim: ClothSheet, skin: GPUBuffer, vertices: GPUBuffer, base: GPUBuffer | null) {
    this.device = device
    this.sim = sim
    const t = sim.tables
    const o = sim.options
    const P = sim.particleCount
    const S = t.cRep.length
    const R = t.verts.length
    const N = Math.max(1, Math.round(o.substeps))
    this.substeps = N
    const T = t.tris.length / 3

    const make = (label: string, data: ArrayBufferView<ArrayBuffer> | number, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST) => {
      const size = typeof data === "number" ? data : data.byteLength
      const buffer = device.createBuffer({ label: `cloth ${label}`, size: Math.max(16, Math.ceil(size / 4) * 4), usage })
      if (typeof data !== "number") device.queue.writeBuffer(buffer, 0, data)
      this.buffers.push(buffer)
      return buffer
    }
    const skinOf = (v: number, f32: Float32Array, u32: Uint32Array, at: number) => {
      for (let k = 0; k < 4; k++) {
        u32[at + k] = t.joints[v * 4 + k]
        f32[at + 4 + k] = t.weights[v * 4 + k] / 255
      }
    }

    // the body: its welded vertices, and vertex → triangles → corners
    const bodyData = new ArrayBuffer(S * 48)
    const bodyF = new Float32Array(bodyData)
    const bodyU = new Uint32Array(bodyData)
    for (let i = 0; i < S; i++) {
      const v = t.cRep[i]
      for (let k = 0; k < 3; k++) bodyF[i * 12 + k] = t.bind[v * 8 + k]
      bodyF[i * 12 + 3] = 1
      skinOf(v, bodyF, bodyU, i * 12 + 4)
    }
    const bodyVert = make("body vertices", bodyU)
    const vtList = S + 1
    const bTris = vtList + t.vtList.length
    const marks = bTris + t.cTris.length
    const topoData = new Uint32Array(marks + MARKS)
    topoData.set(t.marks, marks)
    topoData.set(t.vtStart, 0)
    topoData.set(t.vtList, vtList)
    topoData.set(t.cTris, bTris)
    const topo = make("body topology", topoData)

    // the particles
    const psData = new ArrayBuffer(P * 112)
    const psF = new Float32Array(psData)
    const psU = new Uint32Array(psData)
    for (let p = 0; p < P; p++) {
      const a = p * 28
      const v = t.rep[p]
      for (let k = 0; k < 3; k++) {
        psF[a + k] = t.bind[v * 8 + k]
        psF[a + 12 + k] = t.bindW[p * 3 + k]
        psF[a + 16 + k] = t.bindOff[p * 3 + k]
      }
      psF[a + 3] = t.maxDist[p]
      skinOf(v, psF, psU, a + 4)
      psF[a + 15] = t.drive[p]
      psF[a + 19] = 1 - Math.pow(1 - t.drive[p], 1 / N)
      psU[a + 20] = t.bindTri[p] < 0 ? 0xffffffff : t.bindTri[p]
      psU[a + 21] = t.near0[p]
      psF[a + 22] = t.adjCount[p]
      psF[a + 23] = t.layerGap[p * 2 + 1]
      psU[a + 24] = t.layerTri[p * 3] < 0 ? 0xffffffff : t.layerTri[p * 3]
      psU[a + 25] = Math.max(0, t.layerTri[p * 3 + 1])
      psU[a + 26] = Math.max(0, t.layerTri[p * 3 + 2])
      psF[a + 27] = t.layerGap[p * 2]
    }
    const ps = make("particles", psU)

    // each particle's constraints and edges: the other end, the rest length, the
    // kind (0 stretch, 1 bend, 2 an edge between two that ride, for damping only)
    const lenBits = new Float32Array(1)
    const lenWord = new Uint32Array(lenBits.buffer)
    const pairs: number[] = []
    const held = new Set<string>()
    for (let c = 0; c < t.conA.length; c++) {
      const a = t.conA[c]
      const b = t.conB[c]
      const kind = c < t.stretchCount ? 0 : 1
      lenBits[0] = t.conLen[c]
      pairs.push(a, b, lenWord[0], kind, b, a, lenWord[0], kind)
      if (kind === 0) held.add(a < b ? `${a},${b}` : `${b},${a}`)
    }
    for (let c = 0; c < t.edgeA.length; c++) {
      const a = t.edgeA[c]
      const b = t.edgeB[c]
      if (held.has(a < b ? `${a},${b}` : `${b},${a}`)) continue
      pairs.push(a, b, 0, 2, b, a, 0, 2)
    }
    // The constraints in batches (a greedy colouring), so a batch is solved at
    // once, in place: no two of a batch move the same simulated particle, and
    // none moves a particle another reads (a bend reads its hinge's ends).
    // Eight words a constraint: its ends, length, kind, and for a bend with a
    // side its hinge's ends and mirror length.
    const moved = [new Uint32Array(P), new Uint32Array(P)]
    const read = [new Uint32Array(P), new Uint32Array(P)]
    const byBatch: number[][] = []
    for (let c = 0; c < t.conA.length; c++) {
      const a = t.conA[c]
      const b = t.conB[c]
      const la = t.maxDist[a] !== 0
      const lb = t.maxDist[b] !== 0
      if (!la && !lb) continue
      const sided = c >= t.stretchCount && t.hingeA[c] >= 0
      const ha = sided ? t.hingeA[c] : -1
      const hb = sided ? t.hingeB[c] : -1
      // taken: the batches that move or read what this one moves, or move what it reads
      const taken = [0, 0]
      for (let w = 0; w < 2; w++) {
        let m = 0
        if (la) m |= moved[w][a] | read[w][a]
        if (lb) m |= moved[w][b] | read[w][b]
        if (sided) m |= moved[w][ha] | moved[w][hb]
        taken[w] = m >>> 0
      }
      const [lo, hi] = taken
      let k = lo !== 0xffffffff ? Math.clz32(~lo & (lo + 1)) ^ 31 : 32 + (Math.clz32(~hi & (hi + 1)) ^ 31)
      if (k > 63) k = 63
      const w = k < 32 ? 0 : 1
      const bit = 1 << (k & 31)
      if (la) moved[w][a] |= bit
      if (lb) moved[w][b] |= bit
      if (sided) {
        read[w][ha] |= bit
        read[w][hb] |= bit
      }
      lenBits[0] = t.conLen[c]
      const len = lenWord[0]
      lenBits[0] = sided ? t.conMirror[c] : 0
      ;(byBatch[k] ??= []).push(a, b, len, c < t.stretchCount ? 0 : 1, sided ? ha : 0xffffffff, sided ? hb : 0xffffffff, lenWord[0], 0)
    }
    const batchList: number[] = []
    const batchData = new Uint32Array(Math.max(byBatch.length, 1) * (STEP_STRIDE / 4))
    for (let k = 0; k < byBatch.length; k++) {
      const rowsOf = byBatch[k] ?? []
      batchData[k * (STEP_STRIDE / 4)] = batchList.length / 8
      batchData[k * (STEP_STRIDE / 4) + 1] = rowsOf.length / 8
      this.batchCounts.push(rowsOf.length / 8)
      for (const v of rowsOf) batchList.push(v)
    }
    const batches = make("constraint batches", new Uint32Array(batchList.length ? batchList : [0, 0, 0, 0, 0, 0, 0, 0]))
    const batchBuffer = make("batch ranges", batchData, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST)
    const con = rows(P, pairs, 3)
    // then the particles that are simulated
    const active: number[] = []
    for (let p = 0; p < P; p++) if (t.maxDist[p] !== 0) active.push(p)
    this.active = active.length
    const activeAt = P + 1 + con.list.length
    // and, by particle, the particles that lie over a triangle it is a corner of
    const cornerPairs: number[] = []
    for (let p = 0; p < P; p++) if (t.layerTri[p * 3] >= 0) for (let k = 0; k < 3; k++) cornerPairs.push(t.layerTri[p * 3 + k], p)
    const corner = rows(P, cornerPairs, 1)
    const cornersAt = activeAt + Math.max(active.length, 1)
    // and each particle's piece, and by triangle the side of it each piece lies
    // on, two bits a piece (1 over it, 2 under it), sixteen pieces a word
    const pieceAt = cornersAt + P + 1 + Math.max(corner.list.length, 1)
    const sidesAt = pieceAt + P
    const sideWords = Math.max(1, Math.ceil(t.pieceCount / 16))
    const consData = new Uint32Array(sidesAt + Math.max((t.tris.length / 3) * sideWords, 1))
    consData.set(con.start, 0)
    consData.set(con.list, P + 1)
    consData.set(active, activeAt)
    consData.set(corner.start, cornersAt)
    consData.set(corner.list, cornersAt + P + 1)
    consData.set(t.piece, pieceAt)
    for (let tri = 0; tri < t.tris.length / 3; tri++)
      for (let g = 0; g < t.pieceCount; g++) {
        const sd = t.pieceSide[tri * t.pieceCount + g]
        if (sd !== 0) consData[sidesAt + tri * sideWords + (g >> 4)] |= (sd > 0 ? 1 : 2) << ((g & 15) * 2)
      }
    const cons = make("constraints", consData)

    // each particle's triangles of the sheet, for its normal
    const triPairs: number[] = []
    for (let i = 0; i < t.tris.length; i += 3) for (let e = 0; e < 3; e++) triPairs.push(t.tris[i + e], i)
    const pt = rows(P, triPairs, 1)
    const ptList = P + 1
    const pTris = ptList + pt.list.length
    const ptopoData = new Uint32Array(pTris + t.tris.length)
    ptopoData.set(pt.start, 0)
    ptopoData.set(pt.list, ptList)
    ptopoData.set(t.tris, pTris)
    const ptopo = make("sheet topology", ptopoData)

    // the vertices drawn, each with its particle and its own skin blend
    const rvData = new ArrayBuffer(R * 48)
    const rvF = new Float32Array(rvData)
    const rvU = new Uint32Array(rvData)
    for (let i = 0; i < R; i++) {
      rvU[i * 12] = t.verts[i]
      rvU[i * 12 + 1] = t.vertParticle[i]
      rvU[i * 12 + 2] = base ? 1 : 0
      rvF[i * 12 + 3] = t.lift[i]
      skinOf(t.verts[i], rvF, rvU, i * 12 + 4)
    }
    const rv = make("render vertices", rvU)

    // a loose piece's particles: the sheet triangle each is drawn from, and where against it
    const followData = new ArrayBuffer(P * 32)
    {
      const fu = new Uint32Array(followData)
      const ff = new Float32Array(followData)
      for (let p = 0; p < P; p++) {
        fu[p * 8] = 0xffffffff
        if (t.followTri[p * 3] < 0) continue
        for (let k = 0; k < 3; k++) fu[p * 8 + k] = t.followTri[p * 3 + k]
        for (let k = 0; k < 5; k++) ff[p * 8 + 3 + k] = t.followW[p * 5 + k]
      }
    }
    const follow = make("followers", new Uint32Array(followData))

    // state
    const bodyPos = [make("body positions a", S * 16), make("body positions b", S * 16)]
    const bodyNor = [make("body normals a", S * 16), make("body normals b", S * 16)]
    const target = [make("places a", P * 64), make("places b", P * 64)]
    const X = make("positions", P * 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC)
    this.positions = X
    const XA = make("positions, predicted", P * 16)
    const V = make("velocities", P * 16)
    const pnor = make("sheet normals", P * 16)
    this.planesRest = new Uint32Array(P * PLANE_WORDS)
    for (let p = 0; p < P; p++) {
      this.planesRest[p * PLANE_WORDS + 16] = this.planesRest[p * PLANE_WORDS + 17] = t.near0[p]
      this.planesRest.fill(0xffffffff, p * PLANE_WORDS + 52, (p + 1) * PLANE_WORDS)
      this.planesRest[p * PLANE_WORDS + 36] = this.planesRest[p * PLANE_WORDS + 40] = 0xffffffff
      // no contact met: w -1
      this.planesRest[p * PLANE_WORDS + 47] = this.planesRest[p * PLANE_WORDS + 51] = 0xbf800000
    }
    this.planesBuffer = make("planes", this.planesRest)

    // the contact grid: as many rows as triangles or more, so few cells share one
    let cells = 1024
    while (cells < T) cells *= 2
    const grid = make("contact grid", (1 + cells * 3 + T * GRID_ENTRY) * 4)
    // by particle, how many contacts it has been told of
    const toldCount = make("contact told", P * 4)
    this.counts = { S, P, R, T, cells }
    const baseOrSpare = base ?? make("no morph base", 16)

    this.frameBuffer = make("frame", FRAME_WORDS * 4, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST)
    const stepData = new Float32Array((N * MAX_STEPS * STEP_STRIDE) / 4)
    for (let s = 0; s < N * MAX_STEPS; s++) stepData[(s * STEP_STRIDE) / 4] = s + 1
    const stepBuffer = make("substeps", stepData, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST)

    const u = this.frameU32
    const f = this.frameF32
    const h = 1 / 60 / N
    u[0] = S; u[1] = P; u[2] = R
    u[4] = vtList; u[5] = bTris; u[6] = P + 1; u[7] = ptList
    u[8] = pTris; u[10] = N; u[11] = marks; u[12] = this.active; u[28] = activeAt; u[29] = cornersAt; u[30] = cornersAt + P + 1
    u[31] = T; f[32] = t.contactCell; u[33] = cells - 1; u[34] = 1 + cells * 3; u[35] = 0
    u[36] = pieceAt; u[37] = sidesAt; u[38] = sideWords
    f[15] = o.thickness; f[16] = o.friction; f[17] = o.follow; f[18] = o.damping
    f[21] = o.slack; f[23] = t.normalSign
    f[24] = o.collision; f[25] = VEL_DAMP; f[26] = REACH * REACH; f[27] = DEEP
    f[13] = h; f[14] = o.gravity * h
    f[19] = o.stretch / (h * h); f[20] = o.bend / (h * h)

    const made = programsOf(device)
    const group = (pass: string, named: Record<string, GPUBuffer>) => {
      const def = PASSES.find((p) => p.name === pass)!
      return device.createBindGroup({
        label: `cloth ${pass}`,
        layout: made.get(pass)!.layout,
        entries: def.bindings.map(([kind, name], binding) => ({
          binding,
          resource: kind === "step" ? { buffer: named[name], size: 16 } : { buffer: named[name] },
        })),
      })
    }
    for (let a = 0; a < 2; a++) {
      const b = 1 - a
      // this frame writes side `a`; side `b` holds the last frame's
      const named = {
        F: this.frameBuffer, U: stepBuffer, skin, bodyVert, topo, ps, cons, ptopo, rv, follow,
        bodyPos: bodyPos[a], bodyNor: bodyNor[a], bodyPos0: bodyPos[b], bodyNor0: bodyNor[b],
        target1: target[a], target0: target[b],
        X, XA, V, pnor, planes: this.planesBuffer, grid, toldCount, vb: vertices, base: baseOrSpare,
        Xin: XA, K: batchBuffer, batches,
      }
      this.groups.push(Object.fromEntries(PASSES.filter((p) => p.name !== "relax").map((p) => [p.name, group(p.name, named)])))
      this.relaxGroups.push(group("relax", named))
    }
  }

  /** How the sheet is divided: see ClothSim.info. */
  get info() {
    return this.sim.info
  }

  /** The sheet back where the skeleton has it, at rest, on the next frame. */
  reset(): void {
    this.started = false
    this.clock = 0
  }

  /**
   * One frame into `encoder`: the pose the skin matrices buffer holds, `dt`
   * seconds after the last. The buffer must be written before the encoder is
   * submitted.
   */
  encode(encoder: GPUCommandEncoder, dt: number): void {
    const { S, P, R, T, cells } = this.counts
    const first = !this.started
    // The solver's step is fixed, so the cloth is the same cloth at any frame
    // rate: a frame runs as many steps as its time holds, the rest kept for the next.
    const h = 1 / 60 / this.substeps
    let N = 0
    if (!first && dt > 1e-6 && dt <= MAX_DT) {
      this.clock += dt
      N = Math.round(this.clock / h)
      if (N > this.substeps * MAX_STEPS) {
        N = this.substeps * MAX_STEPS
        this.clock = 0
      } else this.clock -= N * h
    }
    // A pose changed while time stands still, or a frame too long to simulate
    // across: the sheet is carried with the skeleton, keeping its shape on it.
    const carried = !first && N < 1
    const simulate = N >= 1
    this.parity = 1 - this.parity
    const g = this.groups[this.parity]
    const made = programsOf(this.device)
    if (first) this.device.queue.writeBuffer(this.planesBuffer, 0, this.planesRest)

    const u = this.frameU32
    const f = this.frameF32
    u[3] = (first ? 1 : 0) | (carried ? 2 : 0) | (this.havePrevBody ? 4 : 0)
    u[9] = this.frame
    u[10] = Math.max(N, 1)
    if (simulate) this.frame++
    this.device.queue.writeBuffer(this.frameBuffer, 0, this.frameData)

    const pass = encoder.beginComputePass({ label: "cloth" })
    const run = (name: string, count: number, group: GPUBindGroup = g[name], offsets?: number[]) => {
      pass.setPipeline(made.get(name)!.pipeline)
      if (offsets) pass.setBindGroup(0, group, offsets)
      else pass.setBindGroup(0, group)
      pass.dispatchWorkgroups(Math.ceil(count / 64))
    }
    run("body", S)
    run("bodyNor", S)
    run("place", P)
    run("carry", P)
    const A = this.active
    if (simulate && A > 0) {
      run("planes", P)
      if (T > 0) {
        run("gridClear", Math.max(cells, P))
        run("gridCount", T)
        run("gridStart", cells)
        run("gridFill", T)
        run("contacts", A * LANES)
      }
      for (let s = 0; s < N; s++) {
        const at = [s * STEP_STRIDE]
        run("predict", A, g.predict, at)
        for (let c = 0; c < this.batchCounts.length; c++) run("relax", this.batchCounts[c], this.relaxGroups[this.parity], [at[0], c * STEP_STRIDE])
        run("land", P, g.land, at)
        if (T > 0) run("touch", A, g.touch)
        run("finish", A, g.finish, at)
      }
    }
    run("normals", P)
    run("write", R)
    pass.end()
    // from here the other side of the ping-pong holds this frame's body
    this.started = true
    this.havePrevBody = true
  }

  destroy(): void {
    for (const b of this.buffers) b.destroy()
    this.buffers.length = 0
  }
}
