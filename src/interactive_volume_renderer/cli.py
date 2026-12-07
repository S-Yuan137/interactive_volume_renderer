"""Command line entry points for bake, pack and HTTP Range serving."""

import argparse
from functools import partial
from pathlib import Path

from .inputs import corefinder_series, numpy_series
from .pipeline import bake, pack


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ivr", description="Interactive volume rendering for MHD subcube series")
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
    packer = commands.add_parser("pack", help="embed a bundle in one offline HTML")
    packer.add_argument("bundle", type=Path)
    packer.add_argument("--output", type=Path, required=True)
    packer.add_argument("--max-embed-mib", type=float, default=256)
    server = commands.add_parser("serve", help="serve a bundle with seeking and cache support")
    server.add_argument("bundle", type=Path)
    server.add_argument("--bind", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    try:
        if args.command == "bake":
            series = (numpy_series(args.numpy) if args.numpy else
                      corefinder_series(args.corefinder, threshold=args.threshold, density_units=args.density_units,
                                        magnetic_units=args.magnetic_units, velocity_to_pc_per_myr=args.velocity_to_pc_per_myr))
            print(bake(series, args.output, backend=args.backend, workers=args.workers, quality=args.quality,
                       line_count=args.lines, fps=args.fps, sparse=not args.dense,
                       log_density=not args.linear_density, density_range=args.density_range))
        elif args.command == "pack":
            print(pack(args.bundle, args.output, max_embed_mib=args.max_embed_mib))
        else:
            from ._serve import VolumeHTTPServer, VolumeRequestHandler
            directory = args.bundle.resolve(strict=True)
            if not (directory / "volume_config.json").is_file() or not (directory / "index.html").is_file():
                raise ValueError(f"not a baked bundle: {directory}")
            handler = partial(VolumeRequestHandler, directory=str(directory))
            with VolumeHTTPServer((args.bind, args.port), handler) as httpd:
                print(f"Serving {directory} at http://{args.bind}:{httpd.server_port}/", flush=True)
                httpd.serve_forever()
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"ivr: {error}\n")
    return 0
