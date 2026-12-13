// Classic worker script. Read only the header blocks and the chosen image,
// keeping a single Float32 copy in spectrum-contiguous (y, x, v) order.
'use strict';

const FITS_BLOCK = 2880;
const FITS_READERS = new Map([
  [8, 'getUint8'], [16, 'getInt16'], [32, 'getInt32'], [64, 'getBigInt64'],
  [-32, 'getFloat32'], [-64, 'getFloat64'],
]);

async function fitsHeader(file, offset) {
  const header = Object.create(null);
  const decoder = new TextDecoder('ascii');
  const start = offset;
  while (offset - start < 1024 * FITS_BLOCK) {
    if (offset + FITS_BLOCK > file.size) throw new Error('Truncated FITS header.');
    const block = decoder.decode(await file.slice(offset, offset + FITS_BLOCK).arrayBuffer());
    if (offset === 0 && !block.startsWith('SIMPLE  =')) {
      throw new Error('Choose an uncompressed FITS file starting with SIMPLE.');
    }
    offset += FITS_BLOCK;
    for (let i = 0; i < block.length; i += 80) {
      const card = block.slice(i, i + 80);
      const key = card.slice(0, 8).trim();
      if (key === 'END') return {header, offset};
      if (card[8] !== '=') continue;
      // Slashes inside quoted strings are data (e.g. 'km/s'). Keep integer
      // strings intact until conversion so 64-bit BLANK values are exact.
      const raw = card.slice(10).trim();
      if (raw.startsWith("'")) {
        const quoted = raw.match(/^'((?:[^']|'')*)'/);
        if (!quoted) throw new Error('Invalid FITS string in ' + key);
        header[key] = quoted[1].replace(/''/g, "'").trim();
      } else {
        header[key] = raw.split('/')[0].trim();
      }
    }
  }
  throw new Error('FITS header is too large or has no END card.');
}

function fitsNumber(header, key, fallback) {
  if (!header[key] && fallback !== undefined) return fallback;
  const raw = header[key] || '';
  const value = Number(raw.replace(/[dD]/, 'e'));
  if (!raw || !Number.isFinite(value)) throw new Error('Missing or invalid FITS ' + key);
  return value;
}

function fitsCount(header, key, fallback) {
  const value = fitsNumber(header, key, fallback);
  if (!Number.isSafeInteger(value) || value < 0) throw new Error('Invalid FITS ' + key);
  return value;
}

function fitsSpectralGrid(header, shape, hdu) {
  const axes = shape.map((size, i) => ({
    n: i + 1, size, type: (header['CTYPE' + (i + 1)] || '').toUpperCase(),
  }));
  const stokes = axes.filter(a => a.type === 'STOKES');
  if (stokes.length !== shape.length - 3 || stokes.some(a => a.size !== 1)) {
    throw new Error('Expected a 3D cube or one extra singleton STOKES axis.');
  }
  const spectral = axes.filter(a => /^(VELO|VRAD|VOPT|FREQ|WAVE|AWAV|ZOPT|BETA|ENER|WAVN)/.test(a.type));
  if (spectral.length !== 1 || !/^(VELO|VRAD|VOPT|FREQ)(-(LSR|HEL|OBS))?$/.test(spectral[0].type)) {
    throw new Error('Expected one linear VELO, VRAD, VOPT or FREQ spectral axis.');
  }
  const {n, size: nz, type} = spectral[0];
  if (nz < 2) throw new Error('FITS spectral axis must contain at least two bins.');
  const [nx, ny] = axes.filter(a => a.n !== n && a.type !== 'STOKES').map(a => a.size);

  // A projected sky plane is fine, provided every pixel has the same
  // velocity grid. Do not approximate a coupled or nonlinear WCS.
  if (fitsCount(header, 'WCSAXES', shape.length) !== shape.length ||
      fitsNumber(header, 'CROTA' + n, 0) !== 0) {
    throw new Error('Unsupported FITS WCS dimensions or spectral rotation.');
  }
  const matrices = new Set();
  for (const key of Object.keys(header)) {
    if (/^(PC|CD)\d{6}$/.test(key)) {
      throw new Error('Legacy FITS matrix notation is unsupported. Use PCi_j or CDi_j.');
    }
    const match = /^(PC|CD)(\d+)_(\d+)$/.exec(key);
    if (!match) continue;
    matrices.add(match[1]);
    if ((Number(match[2]) === n) !== (Number(match[3]) === n) && fitsNumber(header, key) !== 0) {
      throw new Error('FITS spectral axis is coupled to other axes.');
    }
  }
  if (matrices.size > 1) throw new Error('Cannot mix FITS PC and CD matrices.');
  const diag = n + '_' + n;
  const increment = matrices.has('CD') ? fitsNumber(header, 'CD' + diag)
    : fitsNumber(header, 'CDELT' + n) * fitsNumber(header, 'PC' + diag, 1);
  const reference = fitsNumber(header, 'CRVAL' + n);
  const pixel = fitsNumber(header, 'CRPIX' + n);
  const frequency = type.startsWith('FREQ');
  const unit = header['CUNIT' + n] || (frequency ? 'Hz' : 'm/s');
  const rest = fitsNumber(header, 'RESTFRQ', null) ?? fitsNumber(header, 'RESTFREQ', null);
  let start, step;
  if (frequency) {
    const scale = new Map([['Hz', 1], ['kHz', 1e3], ['MHz', 1e6], ['GHz', 1e9], ['THz', 1e12]])
      .get(unit.replace(/HZ$/i, 'Hz').replace(/^K/, 'k'));
    if (!scale) throw new Error('Unsupported FITS frequency unit: ' + unit);
    if (!(rest > 0)) throw new Error('FREQ requires a positive RESTFRQ or RESTFREQ in Hz.');
    // Radio convention. Convert the increment directly to avoid subtracting
    // two close frequencies for every bin.
    const c = 299792.458;
    step = -c * (increment * scale / rest);
    start = c * ((rest - reference * scale) / rest) + (1 - pixel) * step;
  } else {
    const velocity = /^(k?m)(?:\/s|\.?s(?:\*\*|\^)?-1)$/i.exec(unit.replace(/\s/g, ''));
    if (!velocity) throw new Error('Unsupported FITS velocity unit: ' + unit);
    const scale = velocity[1].length === 2 ? 1 : 1e-3;
    step = increment * scale;
    start = reference * scale + (1 - pixel) * step;
  }
  const end = start + (nz - 1) * step;
  if (!Number.isFinite(start) || !Number.isFinite(end) || start === end) {
    throw new Error('FITS velocity grid must have finite, nonzero spacing.');
  }

  const beam = {};
  for (const key of ['BMAJ', 'BMIN', 'BPA']) {
    if (header[key]) beam[key.toLowerCase()] = fitsNumber(header, key);
  }
  const observation = {
    source_format: 'FITS', fits_hdu: String(hdu),
    line: header.LINE || null, brightness_unit: header.BUNIT || null,
    spectral_ctype: type, spectral_coordinate_kind: frequency ? 'frequency' : 'velocity',
    spectral_cunit: unit, spectral_frame: header.SPECSYS || null,
    rest_frequency_hz: rest, doppler_convention: frequency ? 'radio' : null,
    beam_deg: Object.keys(beam).length ? beam : null,
    channel_spacing_kms: Math.abs(step), instrumental_resolution_fwhm_kms: null,
    resolution_note: 'The sampling interval sets the minimum display bin width. Instrumental FWHM is unknown.',
    header_velocity_reference_kms: fitsNumber(header, 'VLSR', null) ?? fitsNumber(header, 'VSYS', null),
  };
  return {
    nx, ny, nz, units: header.BUNIT || 'input units', observation,
    vStartKms: Math.min(start, end), binWidthKms: Math.abs(step),
    reverse: step < 0, stride: shape.slice(0, n - 1).reduce((a, b) => a * b, 1),
  };
}

async function fitsPixels(file, offset, header, grid, onProgress) {
  const {reverse, stride, ...cube} = grid;
  const {nx, ny, nz} = cube;
  const bitpix = fitsNumber(header, 'BITPIX');
  const bytes = Math.abs(bitpix) / 8;
  const scale = fitsNumber(header, 'BSCALE', 1);
  const zero = fitsNumber(header, 'BZERO', 0);
  let blank = null;
  if (bitpix > 0 && header.BLANK) {
    blank = bitpix === 64 ? BigInt(header.BLANK) : fitsNumber(header, 'BLANK');
  }
  // Pseudo-unsigned 64-bit FITS stores small values near -2^63.
  const unsigned64 = bitpix === 64 && scale === 1 && zero === 2 ** 63;
  const data = new Float32Array(nx * ny * nz);
  let min = Infinity, max = -Infinity, invalid = 0;
  const chunk = (4 * 1024 * 1024) / bytes;
  for (let base = 0; base < data.length; base += chunk) {
    const limit = Math.min(data.length, base + chunk);
    const buffer = await file.slice(offset + base * bytes, offset + limit * bytes).arrayBuffer();
    const view = new DataView(buffer);
    const get = view[FITS_READERS.get(bitpix)].bind(view);
    for (let i = base; i < limit; i++) {
      // FITS axis 1 varies fastest. Remove the spectral index from
      // the input offset to recover the flattened sky pixel.
      const plane = Math.floor(i / stride);
      const v = plane % nz;
      const xy = Math.floor(plane / nz) * stride + i % stride;
      const raw = get((i - base) * bytes);
      let value = raw === blank ? NaN : Math.fround(unsigned64
        ? Number(raw + 9223372036854775808n) : Number(raw) * scale + zero);
      if (Number.isFinite(value)) {
        if (value < min) min = value;
        if (value > max) max = value;
      } else {
        value = NaN;
        invalid++;
      }
      data[xy * nz + (reverse ? nz - 1 - v : v)] = value;
    }
    onProgress?.(limit / data.length);
  }
  if (invalid === data.length) throw new Error('FITS cube contains no finite samples.');
  cube.observation.invalid_voxel_count = invalid;
  return {...cube, data, min, max};
}

/** Select the first supported image HDU. NaN marks missing samples. */
async function readFits(file, options = {}) {
  const {maxVoxels = 64 * 1024 * 1024, onProgress} = options;
  if (!Number.isSafeInteger(maxVoxels) || maxVoxels < 1) throw new Error('Invalid FITS voxel limit.');
  let offset = 0, reason;
  for (let hdu = 0; offset < file.size; hdu++) {
    const block = await fitsHeader(file, offset);
    const {header} = block;
    const image = hdu === 0 || header.XTENSION === 'IMAGE';
    if ((hdu === 0 ? header.SIMPLE !== 'T' : !header.XTENSION) || header.GROUPS === 'T') {
      throw new Error('Expected a standard FITS image without random groups.');
    }
    const bitpix = fitsNumber(header, 'BITPIX');
    if (!FITS_READERS.has(bitpix)) throw new Error('Unsupported FITS BITPIX: ' + bitpix);
    const ndim = fitsCount(header, 'NAXIS');
    if (ndim > 999) throw new Error('Invalid FITS NAXIS.');
    const shape = Array.from({length: ndim}, (_, i) => fitsCount(header, 'NAXIS' + (i + 1)));
    const count = shape.reduce((a, b) => a * b, ndim ? 1 : 0);
    const pcount = fitsCount(header, 'PCOUNT', 0);
    const gcount = fitsCount(header, 'GCOUNT', 1);
    const bytes = (count + pcount) * gcount * (Math.abs(bitpix) / 8);
    if (!gcount || !Number.isSafeInteger(bytes) || bytes > file.size - block.offset) {
      throw new Error('Invalid dimensions or truncated FITS data.');
    }
    offset = block.offset + Math.ceil(bytes / FITS_BLOCK) * FITS_BLOCK;
    if (header.ZIMAGE === 'T') {
      reason ??= new Error('Compressed FITS images are unsupported. Open an uncompressed cube.');
      continue;
    }
    if (!image || !count || ndim < 3 || ndim > 4 || pcount || gcount !== 1) continue;
    let grid;
    try {
      grid = fitsSpectralGrid(header, shape, hdu);
    } catch (error) {
      reason ??= error;
      continue;
    }
    if (count > maxVoxels) {
      throw new Error('FITS cube has ' + count + ' voxels. Browser limit: ' + maxVoxels + '.');
    }
    return fitsPixels(file, block.offset, header, grid, onProgress);
  }
  throw reason || new Error('No uncompressed 3D FITS image cube was found.');
}
