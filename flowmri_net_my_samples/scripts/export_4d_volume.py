#!/usr/bin/env python3
"""Combine FlowMRI-Net slice reconstructions into 4D NIfTI volumes."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import nibabel as nib


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recon_dir", type=Path,
                        help="Directory containing slice*.npy outputs (e.g. results/exp/sample06_5-epoch=0)")
    parser.add_argument("output_dir", type=Path,
                        help="Destination folder for exported volumes")
    parser.add_argument("--prefix", type=str, default=None,
                        help="Optional prefix for output files (defaults to recon folder name)")
    return parser.parse_args()


def load_slices(recon_dir: Path) -> np.ndarray:
    slice_files = sorted(recon_dir.glob("slice*.npy"), key=lambda p: int(p.stem.split("slice")[-1]))
    if not slice_files:
        raise FileNotFoundError(f"No slice*.npy found in {recon_dir}")
    data = [np.load(p) for p in slice_files]  # each is (venc, cardiac, 1, H, W)
    stacked = np.stack(data, axis=2)  # -> (venc, cardiac, slices, 1, H, W)
    stacked = np.squeeze(stacked, axis=3)     # drop singleton seg axis => (venc, cardiac, slices, H, W)
    return stacked


def save_nifti(volume: np.ndarray, out_path: Path):
    img = nib.Nifti1Image(volume.astype(np.float32), affine=np.eye(4))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(img, str(out_path))


def main():
    args = parse_args()
    data = load_slices(args.recon_dir)
    venc, cardiac, slices, height, width = data.shape
    prefix = args.prefix or args.recon_dir.name

    # Loop over velocity encodings; create magnitude 4D volume (X, Y, Z, T)
    for v in range(venc):
        vol_complex = data[v]  # (cardiac, slices, H, W)
        mag = np.abs(vol_complex)
        # reorder to (X, Y, Z, T) = (width, height, slices, cardiac)
        vol4d = np.transpose(mag, (3, 2, 1, 0))
        out_file = args.output_dir / f"{prefix}_venc{v}_mag.nii.gz"
        save_nifti(vol4d, out_file)
    # Also save combined complex array for further use
    combined_path = args.output_dir / f"{prefix}_complex.npy"
    np.save(combined_path, data)

    print(f"Exported {venc} magnitude volumes to {args.output_dir}")
    print(f"Combined complex array saved to {combined_path}")


if __name__ == "__main__":
    main()
