'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const source = path.join(__dirname, '../src/interactive_volume_renderer/web/fits/reader.js');
vm.runInThisContext(fs.readFileSync(source, 'utf8'), {filename: source});

function header(fields) {
  const cards = Object.entries(fields).map(([key, value]) =>
    (key.padEnd(8) + '= ' + value).padEnd(80));
  return (cards.join('') + 'END').padEnd(2880);
}

function image(overrides, data = new Uint8Array([1, 2, 3, 4, 5, 6])) {
  return new Blob([header({
    SIMPLE: 'T', BITPIX: 8, NAXIS: 3, NAXIS1: 2, NAXIS2: 1, NAXIS3: 3,
    CTYPE3: "'VELO'", CRVAL3: 0, CRPIX3: 1, CDELT3: 100,
    ...overrides,
  }), data]);
}

test('sample matches every big-endian FITS sample in spectrum-contiguous layout', async () => {
  const bytes = fs.readFileSync(path.join(__dirname, '../examples/NGC2264_L_acorns_idx_32463_maksed_cube.fits'));
  const cube = await readFits(new Blob([bytes]));
  const {nx, ny, nz, data, observation} = cube;
  assert.deepEqual([nx, ny, nz], [83, 77, 57]);
  assert.equal(cube.units, 'input units');
  assert.equal(observation.line, null);
  assert.equal(observation.rest_frequency_hz, 110201353000);
  assert.equal(observation.instrumental_resolution_fwhm_kms, null);
  assert.equal(observation.header_velocity_reference_kms, null);
  assert.equal(observation.invalid_voxel_count, 332577);
  assert.ok(Math.abs(cube.vStartKms + 6.641616821288) < 1e-9);
  assert.equal(cube.binWidthKms, 0.1660404205322);
  assert.equal(cube.min, Math.fround(-0.78358376));
  assert.equal(cube.max, Math.fround(9.6377535));
  for (let xy = 0; xy < nx * ny; xy++) {
    for (let v = 0; v < nz; v++) {
      const offset = 2880 + 4 * (v * nx * ny + xy);
      assert.equal(data[xy * nz + v], bytes.readFloatBE(offset));
    }
  }
});

test('descending velocity, singleton STOKES and integer BLANK before scaling', async () => {
  const bytes = Buffer.alloc(12);
  [1, 2, 3, -32768, 5, 6].forEach((x, i) => bytes.writeInt16BE(x, i * 2));
  const cube = await readFits(image({
    NAXIS: 4, NAXIS4: 1, CTYPE4: "'STOKES'", BITPIX: 16, BLANK: -32768,
    BSCALE: 2, BZERO: 10, CUNIT3: "'km/s' / velocity", CDELT3: '-2.5D-1',
    CRVAL3: 3, CRPIX3: 2, LINE: "'CO''s line'", PC3_3: 2,
  }, bytes));
  assert.deepEqual([...cube.data], [20, 16, 12, 22, NaN, 14]);
  assert.equal(cube.vStartKms, 2.5);
  assert.equal(cube.binWidthKms, 0.5);
  assert.equal(cube.observation.invalid_voxel_count, 1);
  assert.equal(cube.observation.line, "CO's line");
});

test('auto-selects image after a padded primary, using radio velocity on FITS axis 2', async () => {
  const primary = header({SIMPLE: 'T', BITPIX: 8, NAXIS: 1, NAXIS1: 10});
  const ext = header({
    XTENSION: "'IMAGE   '", BITPIX: 8, NAXIS: 3, NAXIS1: 2, NAXIS2: 3, NAXIS3: 2,
    PCOUNT: 0, GCOUNT: 1, CTYPE2: "'FREQ'", CUNIT2: "'MHz'", CRVAL2: 1000,
    CRPIX2: 1, CD2_2: 0.001, RESTFREQ: 1e9,
  });
  const cube = await readFits(new Blob([primary, new Uint8Array(2880), ext,
    new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])]));
  assert.deepEqual([...cube.data], [5, 3, 1, 6, 4, 2, 11, 9, 7, 12, 10, 8]);
  assert.equal(cube.observation.fits_hdu, '1');
  assert.equal(cube.observation.doppler_convention, 'radio');
  assert.ok(Math.abs(cube.binWidthKms - 0.299792458) < 1e-12);
  assert.ok(Math.abs(cube.vStartKms + 0.599584916) < 1e-12);
});

test('64-bit integer BLANK is compared before conversion to floating point', async () => {
  const bias = 2n ** 63n;
  const bytes = Buffer.alloc(6 * 8);
  for (let i = 0; i < 6; i++) bytes.writeBigInt64BE(BigInt(i) - bias, i * 8);
  const cube = await readFits(image({BITPIX: 64, BZERO: bias, BLANK: 1n - bias}, bytes));
  assert.deepEqual([...cube.data], [0, 2, 4, NaN, 3, 5]);
});

test('float NaN and infinity are excluded from statistics and marked missing', async () => {
  const bytes = Buffer.alloc(6 * 8);
  [Infinity, NaN, 1, 2, 3, 4].forEach((x, i) => bytes.writeDoubleBE(x, i * 8));
  const cube = await readFits(image({BITPIX: -64}, bytes));
  assert.deepEqual([...cube.data], [NaN, 1, 3, NaN, 2, 4]);
  assert.deepEqual([cube.min, cube.max, cube.observation.invalid_voxel_count], [1, 4, 2]);
});

test('rejects ambiguous WCS, invalid input and over-budget data before decoding', async () => {
  await assert.rejects(readFits(image({CTYPE3: "'FREQ'"})), /RESTFRQ/);
  await assert.rejects(readFits(image({CTYPE3: "'VELO-F2V'"})), /linear/);
  await assert.rejects(readFits(image({PC3_1: 0.1})), /coupled/);
  await assert.rejects(readFits(image({PC003001: 0.1})), /Legacy/);
  await assert.rejects(readFits(image({CD2_3: 0.1})), /coupled/);
  await assert.rejects(readFits(image({CDELT3: 0})), /spacing/);
  await assert.rejects(readFits(image({CUNIT3: "'Hz'"})), /velocity unit/);
  await assert.rejects(readFits(image({NAXIS3: 10})), /truncated/);
  await assert.rejects(readFits(image({}), {maxVoxels: 5}), /limit/);
  await assert.rejects(readFits(image({BLANK: 0}, new Uint8Array(6))), /finite/);
});
