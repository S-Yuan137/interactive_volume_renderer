'use strict';

// Joined with reader.js and spectral.js when the offline application is built.
// Keep the native XYV grid at every resolution, like pipeline.bake_ppv.
function atlasLayout(nx, ny, nz, textureLimit) {
  if (Math.min(nx, ny, nz) < 2) throw new Error('At least two samples are required on each axis.');
  if (Math.ceil(Math.hypot(nx - 1, ny - 1, nz - 1) * 1.25) + 8 > 1024) {
    throw new Error('The volume exceeds the ray marcher step limit. Select a smaller region of the cube.');
  }
  const minCols = Math.ceil(nz / Math.floor((textureLimit - 1) / ny));
  const maxCols = Math.min(nz, Math.floor(textureLimit / nx));
  if (minCols > maxCols) throw new Error('The volume exceeds the GPU texture size. Select a smaller region.');
  const cols = Math.max(minCols, Math.min(maxCols, Math.round(Math.sqrt(nz * ny / nx))));
  const rows = Math.ceil(nz / cols);
  const dimensions = [nx, ny, nz];
  return {
    dimensions, atlas_size: [cols * nx, rows * ny + 1],
    main_atlas: {
      dimensions, cols, rows, origin: [0, 0], tile_size: [nx, ny], tile_stride: [nx, ny], gutter: [0, 0],
    },
    // No shadows or empty-space skipping. One guard cell covers the full
    // volume, so every ray segment goes through the existing adaptive sampler.
    helper_atlas: {
      dimensions: [1, 1, 1], cols: 1, rows: 1, origin: [0, rows * ny],
      tile_size: [1, 1], tile_stride: [1, 1], gutter: [0, 0], block_size: dimensions,
      encoding: 'tagged_illumination_or_empty_distance', tag_split: 0.5,
      empty_code_range: [0, 114 / 255], light_code_range: [141 / 255, 1], light_range: [1, 1],
      visible_threshold: 0.5 / 255, alpha_cutoff: 0.002, max_skip_voxels: 0, skip_safety: 1,
    },
  };
}

function observedConfig(cube, nodes, fwhm, layout) {
  const {nx, ny, nz, observation, min, max, binWidthKms} = cube;
  const margin = Math.max(Math.abs(min) * 1e-6, 1e-6);
  const clim = min < max ? [min, max] : min === 0 ? [0, 1] : [min - margin, max + margin];
  return {
    ...layout, schema_version: 7, axis_order: 'XYZ', grid_location: 'point',
    source_dimensions: [nx, ny, nz], spacing: [1, 1, 1], samples_per_voxel: 0.9,
    scalar_name: 'intensity', scalar_units: cube.units, show_scalar_bar: true, clim, log_scale: false,
    transfer: 'transfer.png', preintegrated_transfer: 'transfer_preintegrated.png',
    transfer_function: {preintegrated_size: [256, 256]}, frames: nodes.length,
    frame_images: nodes.map((_, i) => 'frames/frame-' + String(i).padStart(4, '0') + '.png'),
    ppv: {
      source_kind: 'observed', axis: 'Z', axis_order: 'XYV', observation,
      velocity_start_kms: cube.vStartKms, systemic_velocity_kms: observation.header_velocity_reference_kms ?? 0,
      input_bin_count: nz, bin_count: nz, bin_quantity: 'per_bin',
      input_bin_width_kms: binWidthKms, display_grid_bin_width_kms: binWidthKms, bin_width_kms: binWidthKms,
      bin_widths_kms: nodes.map(node => node.widthKms), bin_counts: nodes.map(node => node.count),
      resolution_floor_kms: nodes[0].widthKms, effective_native_resolution_fwhm_kms: spectralFwhm(cube, fwhm),
      resolution_floor_assumption: fwhm != null ? 'native spectral FWHM supplied by the user'
        : 'channel spacing used as a conservative minimum-resolution assumption',
    },
    views: [{id: 'ppv', label: 'PPV cube'}],
  };
}

function atlasEncoder(config) {
  const [width, height] = config.atlas_size;
  const [nx, ny, nz] = config.dimensions;
  const {cols} = config.main_atlas;
  const [low, high] = config.clim;
  const scale = 255 / (high - low);
  const canvas = new OffscreenCanvas(width, height);
  const ctx = canvas.getContext('2d', {alpha: false});
  if (!ctx) throw new Error('Cannot allocate an atlas. Select a smaller cube.');
  const image = ctx.createImageData(width, height);
  const bytes = image.data;
  const helper = 4 * width * (height - 1);
  bytes.fill(255, helper, helper + 4);
  return async values => {
    for (let v = 0; v < nz; v++) {
      const tile = Math.floor(v / cols) * ny * width + (v % cols) * nx;
      let src = v;
      for (let y = 0; y < ny; y++) {
        let dst = 4 * (tile + y * width);
        for (let x = 0; x < nx; x++, src += nz, dst += 4) {
          // Uint8ClampedArray quantizes the scalar and maps missing values to zero.
          bytes[dst] = bytes[dst + 1] = bytes[dst + 2] = (values[src] - low) * scale;
          bytes[dst + 3] = 255;
        }
      }
    }
    ctx.putImageData(image, 0, 0);
    return canvas.convertToBlob({type: 'image/png'});
  };
}

async function bakeFits({file, fwhm, textureLimit}) {
  const cube = await readFits(file, {
    maxVoxels: 16 * 1024 ** 2,
    onProgress: fraction => postMessage({stage: 'reading', fraction: 0.1 * fraction}),
  });
  const layout = atlasLayout(cube.nx, cube.ny, cube.nz, textureLimit);
  // Bound aggregate work and export memory without decimating spatial pixels.
  const limit = Math.min(24, Math.floor(96 * 1024 ** 2 / cube.data.length));
  const nodes = resolutionNodes(cube, fwhm, limit);
  const config = observedConfig(cube, nodes, fwhm, layout);
  const encode = atlasEncoder(config);
  const images = [];
  for (const [i, node] of nodes.entries()) {
    postMessage({stage: 'baking', fraction: 0.1 + 0.85 * i / nodes.length,
                 index: i + 1, total: nodes.length, count: node.count});
    images.push(await encode(rebinSpectrumCube(cube, node, fwhm)));
  }
  postMessage({stage: 'rendering', fraction: 0.95, config, images});
}

self.onmessage = event => bakeFits(event.data).catch(error => {
  postMessage({stage: 'error', message: error.message || String(error)});
});
