"""Inspect the PPV metadata IVR can infer from a FITS cube."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from interactive_volume_renderer.ppv import load_ppv_fits


def main() -> int:
    sample = Path(__file__).with_name("NGC2264_L_acorns_idx_32463_maksed_cube.fits")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=sample,
                        help=f"FITS image cube (default: {sample})")
    parser.add_argument("--hdu", default="0", help="image HDU index or extension name (default: 0)")
    parser.add_argument("--doppler-convention", choices=("radio", "optical", "relativistic"),
                        default="radio", help="frequency-to-velocity convention")
    args = parser.parse_args()
    try:
        hdu = int(args.hdu)
    except ValueError:
        hdu = args.hdu

    cube = load_ppv_fits(args.path, hdu=hdu, doppler_convention=args.doppler_convention)
    velocity_end = cube.v_start_kms + (cube.intensity.shape[2] - 1) * cube.bin_width_kms
    print(f"FITS: {args.path}")
    print(f"XYZ shape: {cube.intensity.shape}")
    print(f"line: {cube.observation.get('line') or 'not present in header'}")
    print(f"brightness unit: {cube.scalar_units}")
    print(f"velocity range: {cube.v_start_kms:.9g} .. {velocity_end:.9g} km/s")
    print(f"channel spacing: {cube.bin_width_kms:.9g} km/s")
    print("inferred header metadata:")
    print(json.dumps(cube.observation, indent=2, ensure_ascii=False, allow_nan=False))
    print("\nSpectral-resolution note")
    print(cube.observation["resolution_note"])

    output = f"{args.path.stem}-ppv"
    fit_path = str(args.path).replace('"', '`"')
    output_path = output.replace('"', '`"')
    print("\nBake command")
    print(f'ivr bake-ppv --fits "{fit_path}" --hdu "{args.hdu}" '
          f'--output "{output_path}"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
