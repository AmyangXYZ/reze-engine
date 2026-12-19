/**
 * Where the demo models, motion and music come from.
 *
 * A deployed build reads them from R2, whose egress is free, so the ~43MB a
 * visitor downloads never touches the deployment's transfer budget — one pool
 * shared across every project on the account. `next dev` reads the same files
 * out of `public/`, which keeps a checkout self-contained: drop in a model,
 * reload, no round trip through a bucket.
 *
 * Keys there are versioned by path, which is what lets them carry a one-year
 * immutable cache header: rename, never overwrite in place.
 */
export const ASSETS = process.env.NODE_ENV === "production" ? "https://assets.reze.one/demo/reze-engine" : ""

/** The motion, gzipped in the bucket (Content-Encoding: gzip, unpacked by the
 *  browser): R2 serves a VMD as application/octet-stream, which Cloudflare
 *  never compresses, and the 13 clips are 18.5MB raw against 3.2MB packed. */
export const ANIMATIONS = process.env.NODE_ENV === "production" ? `${ASSETS}/animations-gz` : "/animations"

/** Reze, the model reze.design opens on: `reze-v8`, the reworked one, its
 *  textures WebP and its PMX stored gzipped. The path is the version. `next
 *  dev` reads a copy out of `public/models/reze-v8`. */
export const REZE = process.env.NODE_ENV === "production" ? "https://assets.reze.one/demo/reze-v8" : "/models/reze-v8"

/** Her bomb form, which has no reworked model yet: `reze-webp`, the earlier
 *  cast with its textures as WebP. `next dev` reads it out of
 *  `public/models/reze`. */
export const CAST = process.env.NODE_ENV === "production" ? "https://assets.reze.one/demo/reze-webp" : "/models/reze"
