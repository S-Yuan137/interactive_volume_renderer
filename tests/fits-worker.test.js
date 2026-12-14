'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const sources = ['reader.js', 'spectral.js', 'worker.js'].map(name =>
  fs.readFileSync(path.join(__dirname, '../src/interactive_volume_renderer/web/fits', name), 'utf8'));

test('worker packs XYV into schema 7 tiles and publishes progress before the result', async () => {
  const events = [];
  // Inspect raw pixels before the browser PNG encoder.
  class Canvas {
    getContext() { return this; }
    createImageData(w, h) { return {data: new Uint8ClampedArray(w * h * 4)}; }
    putImageData(image) { this.data = image.data.slice(); }
    convertToBlob() { return this.data; }
  }
  const context = {self: {}, postMessage: event => events.push(event), OffscreenCanvas: Canvas, TextDecoder};
  vm.runInNewContext(sources.join('\n'), context);
  const bytes = fs.readFileSync(path.join(__dirname, '../examples/NGC2264_L_acorns_idx_32463_maksed_cube.fits'));
  const file = new Blob([bytes]);
  await context.self.onmessage({data: {file, fwhm: 0.5, textureLimit: 4096}});
  const {config, images, stage} = events.at(-1);
  assert.equal(stage, 'rendering');
  assert.equal(events[0].stage, 'reading');
  assert.ok(events.every((e, i) => !i || e.fraction >= events[i - 1].fraction));
  assert.equal(events.filter(e => e.stage === 'baking').length, 16);
  assert.deepEqual([...config.ppv.bin_counts], [18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3]);
  assert.equal(config.frame_images.length, images.length);
  assert.equal(config.ppv.effective_native_resolution_fwhm_kms, 0.5);
  assert.equal(config.ppv.source_kind, 'observed');
  const [w, h] = config.atlas_size;
  const [nx, ny, nz] = config.dimensions;
  const {cols} = config.main_atlas;
  const [low, high] = config.clim;
  const cube = await context.readFits(file);
  const [node] = context.resolutionNodes(cube, 0.5);
  const values = context.rebinSpectrumCube(cube, node, 0.5);
  const sample = images[0];
  assert.equal(sample.length, w * h * 4);
  assert.equal(sample[(h - 1) * w * 4], 255);
  for (let v = 0; v < nz; v++) {
    for (const [x, y] of [[0, 0], [5, 16], [nx - 1, ny - 1], [79, 62]]) {
      const pixel = w * (Math.floor(v / cols) * ny + y) + (v % cols) * nx + x;
      const scalar = values[(y * nx + x) * nz + v];
      const code = Number.isFinite(scalar) ? Math.round(255 * (scalar - low) / (high - low)) : 0;
      assert.deepEqual([...sample.slice(4 * pixel, 4 * pixel + 4)], [code, code, code, 255]);
    }
  }
  assert.throws(() => context.atlasLayout(nx, ny, nz, 256), /texture/);
  assert.throws(() => context.atlasLayout(2, 2, 1024, 4096), /ray marcher/);
});
