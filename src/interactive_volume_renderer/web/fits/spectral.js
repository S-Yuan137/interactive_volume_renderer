'use strict';

// Use the measured FWHM when available. The sampling interval is the fallback
// used by pipeline.bake_ppv when the instrument response is unknown.
function spectralFwhm(cube, override) {
  const width = override ?? cube.observation?.instrumental_resolution_fwhm_kms ?? cube.binWidthKms;
  if (!Number.isFinite(width) || width <= 0) {
    throw new Error('Native spectral FWHM must be finite and positive.');
  }
  return width;
}

function resolutionNodes(cube, nativeFwhmKms = null, limit = 24) {
  if (!Number.isSafeInteger(limit) || limit < 1) throw new Error('Invalid resolution node limit.');
  const extent = cube.nz * cube.binWidthKms;
  const finest = Math.min(cube.nz, Math.floor(extent / spectralFwhm(cube, nativeFwhmKms) + 1e-9));
  if (finest < 2) throw new Error('The spectral window is too narrow for two bins at this FWHM.');
  const length = Math.min(limit, Math.max(1, finest - 2));
  const nodes = [];
  for (let i = 0; i < length; i++) {
    // Keep all integer counts down to 3 on small cubes. On large cubes sample
    // geometrically so the last step does not skip most of the coarse widths.
    let count = finest - i;
    if (i && length < finest - 2) {
      const target = Math.round(finest * (3 / finest) ** (i / (length - 1)));
      count = Math.min(nodes[i - 1].count - 1, Math.max(length - i + 2, target));
    }
    nodes.push({count, widthKms: extent / count});
  }
  return nodes;
}

// Match _PPVResolutionFrames: subtract the native and top-hat variances,
// truncate the extra Gaussian at 4 sigma and extend with the nearest sample.
// Integrating the discrete kernel over each output bin folds the convolution
// and fractional overlap into a single sparse set of weights for every LOS.
function spectralWeights(nz, count, fwhmInBins) {
  const step = nz / count;
  const variance = (step ** 2 - fwhmInBins ** 2) / 2.354820045 ** 2 - step ** 2 / 12;
  const radius = Math.round(4 * Math.sqrt(Math.max(0, variance)));
  const size = 2 * radius + 1;
  const prefix = new Float64Array(size + 1);
  for (let i = 0; i < size; i++) {
    const value = radius ? Math.exp(-0.5 * (i - radius) ** 2 / variance) : 1;
    prefix[i + 1] = prefix[i] + value;
  }
  for (let i = 1; i <= size; i++) prefix[i] /= prefix[size];
  function integral(x) {
    if (x <= 0) return 0;
    if (x >= size) return 1;
    const i = Math.floor(x);
    return prefix[i] + (x - i) * (prefix[i + 1] - prefix[i]);
  }

  const rows = [];
  for (let i = 0; i < count; i++) {
    const left = i * step;
    const right = i + 1 === count ? nz : (i + 1) * step;
    const first = Math.floor(left) - radius;
    const end = Math.ceil(right) + radius;
    const start = Math.max(0, first);
    const weights = new Float64Array(Math.min(end, nz) - start);
    for (let v = first; v < end; v++) {
      const source = Math.max(0, Math.min(nz - 1, v));
      weights[source - start] += integral(right - v + radius) - integral(left - v + radius);
    }
    // The renderer keeps the original grid. Assign centers on an exact edge
    // to the bin on the right, as in numpy.searchsorted(..., side="right").
    rows.push({start, weights, stop: Math.ceil(right - 0.5)});
  }
  return rows;
}

/** Input and output spectra are contiguous, v fastest. Treat the result as
 * read-only since the native node shares the original cube's buffer. */
function rebinSpectrumCube(cube, node, nativeFwhmKms = null) {
  const {nz, data} = cube;
  if (node.count === nz) return data;
  const rows = spectralWeights(nz, node.count, spectralFwhm(cube, nativeFwhmKms) / cube.binWidthKms);
  const result = new Float32Array(data.length);
  for (let base = 0; base < data.length; base += nz) {
    let dest = base;
    for (const {start, weights, stop} of rows) {
      let sum = 0, norm = 0;
      for (let j = 0; j < weights.length; j++) {
        const value = data[base + start + j];
        if (Number.isFinite(value)) {
          sum += value * weights[j];
          norm += weights[j];
        }
      }
      const average = norm > 1e-6 ? sum / norm : NaN;
      while (dest < base + stop) result[dest++] = average;
    }
  }
  return result;
}
