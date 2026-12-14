'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

for (const name of ['reader.js', 'spectral.js']) {
  const source = path.join(__dirname, '../src/interactive_volume_renderer/web/fits', name);
  vm.runInThisContext(fs.readFileSync(source, 'utf8'), {filename: source});
}

function compare(values, reference) {
  assert.equal(values.length, reference.length);
  reference.forEach((expected, i) => {
    assert.ok(Math.abs(values[i] - expected) < 2e-6, values[i] + ' differs from ' + expected);
  });
}

test('FITS sample retains its velocity span and matches Python at a partially masked pixel', async () => {
  const bytes = fs.readFileSync(path.join(__dirname, '../examples/NGC2264_L_acorns_idx_32463_maksed_cube.fits'));
  const cube = await readFits(new Blob([bytes]));
  const nodes = resolutionNodes(cube);
  assert.equal(nodes.length, 24);
  assert.equal(nodes[0].count, 57);
  assert.equal(nodes.at(-1).count, 3);
  nodes.forEach(({count, widthKms}, i) => {
    assert.ok(i === 0 || count < nodes[i - 1].count);
    assert.ok(Math.abs(count * widthKms - 57 * 0.1660404205322) < 1e-10);
  });
  assert.equal(rebinSpectrumCube(cube, nodes[0]), cube.data);
  const coarse = rebinSpectrumCube(cube, nodes.at(-1));
  const start = (16 * cube.nx + 5) * cube.nz;
  assert.equal(cube.data.subarray(start, start + cube.nz).filter(Number.isFinite).length, 11);
  // Reference spectrum from pipeline._PPVResolutionFrames at [5, 16, :].
  compare(coarse.subarray(start, start + cube.nz), [
    ...Array(19).fill(1.61475885), ...Array(19).fill(3.86827350), ...Array(19).fill(4.49915028),
  ]);
});

test('coarser instruments limit resolution and large grids get distinct nodes including both ends', () => {
  const cube = {nz: 2048, binWidthKms: 0.1, observation: {instrumental_resolution_fwhm_kms: 0.3}};
  const nodes = resolutionNodes(cube);
  assert.equal(nodes.length, 24);
  assert.equal(nodes[0].count, 682);
  assert.equal(nodes.at(-1).count, 3);
  nodes.forEach(({widthKms, count}, i) => {
    assert.ok(i === 0 || count < nodes[i - 1].count);
    assert.ok(widthKms >= 0.3);
  });
  assert.deepEqual(resolutionNodes(cube, 0.2, 1), [{count: 1024, widthKms: 0.2}]);
  assert.equal(resolutionNodes(cube, 0.01)[0].count, cube.nz);
  assert.deepEqual(resolutionNodes({nz: 2, binWidthKms: 1}), [{count: 2, widthKms: 1}]);
  assert.throws(() => resolutionNodes(cube, 120), /two bins/);
  assert.throws(() => resolutionNodes(cube, -1), /FWHM/);
});

test('fractional overlaps and Gaussian weights omit blanks without leaking between spectra', () => {
  const values = [1, 8, 4, NaN, -2, 3, NaN, 8, 1, 1, 9];
  const data = Float32Array.from([...values, ...Array(11).fill(NaN), ...Array(11).fill(-2)]);
  const cube = {nx: 3, ny: 1, nz: 11, data, binWidthKms: 0.1};
  const nodes = resolutionNodes(cube);
  // The central sample lies on a bin edge for 11 -> 10 and belongs to the right bin.
  compare(rebinSpectrumCube(cube, nodes[1]).subarray(0, 11),
    [1.63636351, 7.27272701, 4, -2, 0.27272722, 3, 3, 8, 2.90909099, 1, 8.27272701]);
  const coarse = rebinSpectrumCube(cube, nodes.at(-1));
  compare(coarse.subarray(0, 11), [
    ...Array(4).fill(3.65813184), ...Array(3).fill(2.31535053), ...Array(4).fill(4.67529821),
  ]);
  assert.ok(coarse.subarray(11, 22).every(Number.isNaN));
  assert.ok(coarse.subarray(22).every(value => value === -2));
  assert.deepEqual([...data.subarray(0, 11)], values);
});
