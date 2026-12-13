"""Command line entry points for bake, pack and HTTP Range serving."""

import argparse
from functools import partial
from pathlib import Path
import tempfile

import numpy as np

from ._cache import ArtifactCache
from .inputs import corefinder_series, numpy_series
from .pipeline import bake, bake_ppv, build_fits_viewer, pack
from .ppv import PPVCube, load_ppv_fits, load_ppv_npz, mhd_to_ppv


def _cached_mhd_ppv(source, *, source_kind, threshold, velocity_min_kms, bin_width_kms,
                    bins, systemic_velocity_kms, velocity_scale_to_kms, los_spacing, velocity_to_pc_per_myr,
                    cache_dir, force_recompute):
    cache = ArtifactCache(cache_dir)
    source_fingerprint = cache.fingerprint_file(source)
    options = {
        "source_kind": source_kind,
        "threshold": threshold,
        "velocity_min_kms": velocity_min_kms,
        "bin_width_kms": bin_width_kms,
        "bins": bins,
        "systemic_velocity_kms": systemic_velocity_kms,
        "velocity_scale_to_kms": velocity_scale_to_kms,
        "los_spacing": los_spacing,
        "velocity_to_pc_per_myr": velocity_to_pc_per_myr,
    }
    key = cache.make_key("mhd-to-ppv-v1", [source_fingerprint], options)
    required = ("ppv.npz",)
    with cache.lock(key):
        entry = None if force_recompute else cache.valid_entry(key, required)
        if entry is None:
            if source_kind == "mhd-npz":
                with np.load(source, allow_pickle=False) as archive:
                    missing = {"rho", "vz"} - set(archive.files)
                    if missing:
                        raise ValueError(f"{source}: missing arrays {', '.join(sorted(missing))}")
                    cube = mhd_to_ppv(
                        archive["rho"], archive["vz"], velocity_min_kms, bin_width_kms, bins,
                        mask=archive["mask"] if "mask" in archive.files else None,
                        velocity_scale_to_kms=velocity_scale_to_kms,
                        los_spacing=los_spacing,
                        systemic_velocity_kms=systemic_velocity_kms,
                    )
            else:
                series = corefinder_series(
                    (source,), threshold=threshold,
                    velocity_to_pc_per_myr=velocity_to_pc_per_myr,
                    cache_dir=cache_dir,
                    force_recompute=force_recompute,
                )
                frame = series.subcubes[0]()
                cube = mhd_to_ppv(
                    frame.rho, frame.vz, velocity_min_kms, bin_width_kms, bins,
                    mask=frame.mask,
                    velocity_scale_to_kms=velocity_to_pc_per_myr / 1.0227121650537077,
                    los_spacing=series.spacing_pc,
                    systemic_velocity_kms=systemic_velocity_kms,
                )
            with tempfile.TemporaryDirectory(prefix=".ivr-mhd-ppv-cache-", dir=cache.root) as temporary:
                np.savez_compressed(
                    Path(temporary) / "ppv.npz", intensity=cube.intensity,
                    v_start_kms=cube.v_start_kms, bin_width_kms=cube.bin_width_kms,
                    scalar_units=cube.scalar_units,
                    bin_quantity=cube.bin_quantity,
                    systemic_velocity_kms=cube.systemic_velocity_kms,
                )
                cache.publish(key, temporary, required)
            entry = cache.valid_entry(key, required)
        if entry is None:
            raise RuntimeError(f"MHD-to-PPV cache could not be validated for {source}")
    return load_ppv_npz(entry / "ppv.npz", source_kind="mhd")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ivr", description="Interactive volume rendering for MHD and PPV data")
    commands = parser.add_subparsers(dest="command", required=True)
    builder = commands.add_parser("bake", help="build a hosted viewer and its WebM/PNG/JSON assets")
    source = builder.add_mutually_exclusive_group(required=True)
    source.add_argument("--numpy", metavar="MANIFEST", type=Path, help="JSON manifest listing per-subcube NPZ files")
    source.add_argument("--corefinder", metavar="PICKLE", nargs="+", type=Path, help="trusted CoreFinder CoreCube files")
    builder.add_argument("--output", type=Path, required=True, help="new bundle directory")
    builder.add_argument("--threshold", type=float, default=-2, help="CoreFinder mask key (default: -2)")
    builder.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    builder.add_argument("--workers", type=int, help="CPU frame workers")
    builder.add_argument("--quality", choices=("medium", "high"), default="medium")
    builder.add_argument("--lines", type=int, default=12, help="baseline active lines per frame")
    builder.add_argument("--fps", type=int, default=30, help="encoded frame rate")
    builder.add_argument("--dense", action="store_true", help="store a dense atlas instead of sparse bricks")
    builder.add_argument("--linear-density", action="store_true", help="disable density log companding")
    builder.add_argument("--density-range", type=float, nargs=2, metavar=("MIN", "MAX"))
    for name, help_text in (("--density-units", "CoreFinder density label"), ("--magnetic-units", "CoreFinder B label")):
        builder.add_argument(name, default="code units", help=help_text)
    builder.add_argument("--velocity-to-pc-per-myr", type=float, default=1.0227121650537077,
                         help="CoreFinder velocity conversion factor (default assumes km/s)")
    builder.add_argument("--cache-dir", type=Path, default=Path(".ivr-cache"),
                         help="directory for reusable preprocessing intermediates")
    builder.add_argument("--force-recompute", action="store_true",
                         help="recompute cached intermediates from the input data")
    ppv_builder = commands.add_parser("bake-ppv", help="build a PPV viewer from one observed or MHD cube")
    ppv_source = ppv_builder.add_mutually_exclusive_group(required=True)
    ppv_source.add_argument("--ppv-npz", type=Path, metavar="INPUT", help="observed NPZ with intensity, v_start_kms and bin_width_kms")
    ppv_source.add_argument("--fits", type=Path, metavar="INPUT", help="observed FITS cube with spectral WCS metadata")
    ppv_source.add_argument("--mhd-npz", type=Path, metavar="INPUT", help="single-snapshot NPZ with rho, vz and optional mask arrays")
    ppv_source.add_argument("--corefinder", type=Path, metavar="PICKLE", help="trusted CoreFinder CoreCube pickle")
    ppv_builder.add_argument("--output", type=Path, required=True, help="new bundle directory")
    ppv_builder.add_argument("--threshold", type=float, default=-2, help="CoreFinder mask key (default: -2)")
    ppv_builder.add_argument("--v-min-kms", type=float, help="velocity coordinate of the first output bin")
    ppv_builder.add_argument("--bin-width-kms", type=float, help="positive velocity bin width for MHD conversion")
    ppv_builder.add_argument("--bins", type=int, help="number of output velocity bins for MHD conversion")
    ppv_builder.add_argument("--systemic-velocity-kms", type=float,
                             help="reference velocity shown as v=0 (defaults to the MHD weighted mean or FITS header reference)")
    ppv_builder.add_argument("--hdu", default="0", help="FITS image HDU index or extension name (default: 0)")
    ppv_builder.add_argument("--doppler-convention", choices=("radio", "optical", "relativistic"), default="radio",
                             help="frequency-to-velocity convention for FITS data (default: radio)")
    ppv_builder.add_argument("--native-resolution-kms", type=float,
                             help="instrumental spectral FWHM; if absent, FITS channel spacing is the minimum-resolution assumption")
    ppv_builder.add_argument("--velocity-scale-to-kms", type=float, default=1.0,
                             help="multiply MHD vz values by this factor to convert to km/s")
    ppv_builder.add_argument("--los-spacing", type=float, default=1.0,
                             help="line-of-sight cell length used in the density integral")
    ppv_builder.add_argument("--velocity-to-pc-per-myr", type=float, default=1.0227121650537077,
                             help="CoreFinder velocity conversion factor used to derive km/s")
    ppv_builder.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    ppv_builder.add_argument("--workers", type=int, help="CPU frame workers")
    ppv_builder.add_argument("--quality", choices=("medium", "high"), default="medium")
    ppv_builder.add_argument("--log-intensity", action="store_true", help="apply signed-log intensity companding before encoding")
    ppv_builder.add_argument("--linear-intensity", action="store_true", help=argparse.SUPPRESS)
    ppv_builder.add_argument("--cache-dir", type=Path, default=Path(".ivr-cache"),
                             help="directory for reusable preprocessing intermediates")
    ppv_builder.add_argument("--force-recompute", action="store_true",
                             help="recompute cached intermediates from the input data")
    packer = commands.add_parser("pack", help="embed a bundle in one offline HTML")
    packer.add_argument("bundle", type=Path)
    packer.add_argument("--output", type=Path, required=True)
    packer.add_argument("--max-embed-mib", type=float, default=256)
    viewer = commands.add_parser("fits-viewer", help="build a reusable offline browser app for local FITS cubes")
    viewer.add_argument("--output", type=Path, default=Path("fits-viewer.html"))
    viewer.add_argument("--example-fits", type=Path, help="embed a FITS cube behind a View example button")
    viewer.add_argument("--example-settings", type=Path, help="viewer settings JSON to apply to the embedded example")
    server = commands.add_parser("serve", help="serve a bundle with seeking and cache support")
    server.add_argument("bundle", type=Path)
    server.add_argument("--bind", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    try:
        if args.command == "bake":
            series = (numpy_series(args.numpy) if args.numpy else
                      corefinder_series(args.corefinder, threshold=args.threshold, density_units=args.density_units,
                                        magnetic_units=args.magnetic_units, velocity_to_pc_per_myr=args.velocity_to_pc_per_myr,
                                        cache_dir=args.cache_dir, force_recompute=args.force_recompute))
            print(bake(series, args.output, backend=args.backend, workers=args.workers, quality=args.quality,
                       line_count=args.lines, fps=args.fps, sparse=not args.dense,
                       log_density=not args.linear_density, density_range=args.density_range,
                       cache_dir=args.cache_dir, force_recompute=args.force_recompute))
        elif args.command == "bake-ppv":
            if args.ppv_npz:
                cube = load_ppv_npz(args.ppv_npz)
            elif args.fits:
                try:
                    hdu = int(args.hdu)
                except ValueError:
                    hdu = args.hdu
                cube = load_ppv_fits(
                    args.fits, hdu=hdu, doppler_convention=args.doppler_convention,
                    systemic_velocity_kms=args.systemic_velocity_kms,
                )
            else:
                if args.v_min_kms is None or args.bin_width_kms is None or args.bins is None:
                    raise ValueError("MHD PPV conversion requires --v-min-kms, --bin-width-kms and --bins")
                source = args.mhd_npz or args.corefinder
                source_kind = "mhd-npz" if args.mhd_npz else "corefinder"
                cube = _cached_mhd_ppv(
                    source, source_kind=source_kind, threshold=args.threshold,
                    velocity_min_kms=args.v_min_kms, bin_width_kms=args.bin_width_kms,
                    bins=args.bins, velocity_scale_to_kms=args.velocity_scale_to_kms,
                    systemic_velocity_kms=args.systemic_velocity_kms,
                    los_spacing=args.los_spacing, velocity_to_pc_per_myr=args.velocity_to_pc_per_myr,
                    cache_dir=args.cache_dir, force_recompute=args.force_recompute,
                )
            if args.systemic_velocity_kms is not None and not args.fits:
                cube = PPVCube(
                    intensity=cube.intensity,
                    v_start_kms=cube.v_start_kms,
                    bin_width_kms=cube.bin_width_kms,
                    scalar_units=cube.scalar_units,
                    bin_quantity=cube.bin_quantity,
                    systemic_velocity_kms=args.systemic_velocity_kms,
                    source_kind=cube.source_kind,
                    observation=cube.observation,
                    valid_mask=cube.valid_mask,
                )
            print(bake_ppv(cube, args.output, backend=args.backend, workers=args.workers,
                           quality=args.quality, log_intensity=args.log_intensity and not args.linear_intensity,
                           cache_dir=args.cache_dir, force_recompute=args.force_recompute,
                           native_resolution_kms=args.native_resolution_kms))
        elif args.command == "pack":
            print(pack(args.bundle, args.output, max_embed_mib=args.max_embed_mib))
        elif args.command == "fits-viewer":
            print(build_fits_viewer(args.output, example_fits=args.example_fits,
                                    example_settings=args.example_settings))
        else:
            from ._serve import VolumeHTTPServer, VolumeRequestHandler
            directory = args.bundle.resolve(strict=True)
            if not (directory / "volume_config.json").is_file():
                raise ValueError(f"not a baked bundle: {directory}")
            from .pipeline import WEB

            handler = partial(VolumeRequestHandler, directory=str(directory), viewer_path=WEB / "index.html")
            with VolumeHTTPServer((args.bind, args.port), handler) as httpd:
                print(f"Serving {directory} at http://{args.bind}:{httpd.server_port}/", flush=True)
                httpd.serve_forever()
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"ivr: {error}\n")
    return 0
