/**
 * Lens dispersion over the finished frame (Engine.setDispersion).
 *
 * A lens bends each colour by a different amount, so off the axis the red,
 * green and blue images land at slightly different sizes and an edge grows a
 * coloured fringe. The frame is read along the line from the centre through
 * each pixel: red from the far half of a short stretch of it, blue from the
 * near half, green from the middle, each a run of taps so a fringe is a smooth
 * spectrum and not three ghost images. Blue lands outside red.
 *
 * The stretch is the pixel's offset from the centre times e², e its place in
 * the frame with each edge at 1: the model of Blender's Lens Distortion node,
 * measured off its renders (red to blue 0.312 x Dispersion x offset x e²). The
 * middle of the picture stays sharp and all four edges fringe alike.
 *
 * U.x scales the stretch. It is a share of the frame, so a frame keeps its
 * look at any export size.
 */
export const DISPERSION_SHADER_WGSL = /* wgsl */ `
@group(0) @binding(0) var frame: texture_2d<f32>;
@group(0) @binding(1) var frameSamp: sampler;
@group(0) @binding(2) var<uniform> U: vec4f;

@vertex fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  let x = f32((vi & 1u) << 2u) - 1.0;
  let y = f32((vi & 2u) << 1u) - 1.0;
  return vec4f(x, y, 0.0, 1.0);
}

@fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f {
  let size = vec2f(textureDimensions(frame));
  let uv = p.xy / size;
  let off = p.xy - size * 0.5;
  let e = off / (size * 0.5);
  // the stretch through this pixel, in pixels, red end first
  let stretch = off * (dot(e, e) * U.x);
  let reach = length(stretch);
  // a tap every two pixels of it, and never fewer than the three colours
  let n = clamp(i32(reach * 0.5) + 3, 3, 32);
  let along = stretch / size;
  var rgb = vec3f(0.0);
  var cover = vec3f(0.0);
  var weight = vec3f(0.0);
  for (var i = 0; i < n; i++) {
    let t = f32(i) / f32(n - 1);
    let w = max(vec3f(1.0 - 2.0 * t, 1.0 - abs(2.0 * t - 1.0), 2.0 * t - 1.0), vec3f(0.0));
    let s = textureSampleLevel(frame, frameSamp, uv + along * (0.5 - t), 0.0);
    rgb += s.rgb * w;
    cover += s.a * w;
    weight += w;
  }
  rgb = rgb / weight;
  cover = cover / weight;
  // premultiplied: the pixel is as covered as its most covered colour
  return vec4f(rgb, max(cover.r, max(cover.g, cover.b)));
}
`
