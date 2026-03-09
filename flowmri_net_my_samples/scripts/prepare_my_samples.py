#!/usr/bin/env python3
"""Convert the provided MATLAB k-space files into FlowMRI-Net ready arrays (Zarr by default)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np
import scipy.io as sio
import zarr
from numcodecs import Blosc


def _default_paths():
    repo_root = Path(__file__).resolve().parents[1]
    input_dir = repo_root.parent / "my_samples"
    output_root = repo_root / "data" / "my_samples"
    return input_dir, output_root


def parse_args() -> argparse.Namespace:
    default_in, default_out = _default_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=default_in,
                        help="Directory that contains kspc_*.mat files (default: %(default)s)")
    parser.add_argument("--output-root", type=Path, default=default_out,
                        help="Where FlowMRI-Net ready subject folders will be written (default: %(default)s)")
    parser.add_argument("--pattern", type=str, default="kspc_*.mat",
                        help="Glob used to discover MATLAB files inside --input-dir (default: %(default)s)")
    parser.add_argument("--subject-prefix", type=str, default="sample",
                        help="Prefix used when generating subject folders (default: %(default)s)")
    parser.add_argument("--train-count", type=int, default=3,
                        help="Number of subjects assigned to the training split (default: %(default)s)")
    parser.add_argument("--val-count", type=int, default=2,
                        help="Number of subjects assigned to the validation split (default: %(default)s)")
    parser.add_argument("--test-count", type=int, default=1,
                        help="Number of subjects assigned to the test split (default: %(default)s)")
    parser.add_argument("--storage-format", choices=("zarr", "npy"), default="zarr",
                        help="Persist raw data as compressed zarr arrays (default) or plain npy")
    return parser.parse_args()


def _write_array_zarr(target: Path, array: np.ndarray, chunks: tuple[int, ...]) -> None:
    compressor = Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE)
    zarr.open(
        target,
        mode="w",
        zarr_format=2,
        shape=array.shape,
        chunks=chunks,
        dtype=array.dtype,
        compressor=compressor,
    )[:] = array


def mat_to_flowmri(mat_path: Path, subject_dir: Path, storage_format: str) -> dict:
    mat = sio.loadmat(mat_path)
    if "kspc" not in mat or "smaps" not in mat:
        raise KeyError(f"Required keys kspc/smaps missing in {mat_path}")

    kspc = np.asarray(mat["kspc"], dtype=np.complex64)
    smaps = np.asarray(mat["smaps"], dtype=np.complex64)

    # MATLAB layout: (kx, ky, kz, coils, venc, cardiac_bins)
    raw = np.transpose(kspc, (4, 3, 5, 0, 1, 2))  # -> (venc, coils, cardiac, x, y, z)
    raw = raw[:, :, :, np.newaxis, :, :, :]  # -> (venc, coils, cardiac, segments=1, x, y, z)

    # Coil maps: (kx, ky, kz, coils) -> (coils, x, y, z)
    coil = np.transpose(smaps, (3, 0, 1, 2))

    segmentation = np.ones(raw.shape[-3:], dtype=np.float32)

    subject_dir.mkdir(parents=True, exist_ok=True)
    if storage_format == "npy":
        np.save(subject_dir / "rawdata_full_R7.npy", raw)
    else:
        chunk_depth = min(4, raw.shape[4])  # chunk along the slice dimension
        raw_chunks = (raw.shape[0], raw.shape[1], 1, 1, chunk_depth, raw.shape[5], raw.shape[6])
        _write_array_zarr(subject_dir / "rawdata_full_R7.zarr", raw, raw_chunks)

    np.save(subject_dir / "coilmap_full.npy", coil)
    np.save(subject_dir / "segmentation_full.npy", segmentation)

    summary = {
        "source_file": str(mat_path),
        "rawdata_shape": raw.shape,
        "rawdata_format": "npy" if storage_format == "npy" else "zarr",
        "coilmap_shape": coil.shape,
        "segmentation_shape": segmentation.shape,
        "dtype": str(raw.dtype),
    }
    with open(subject_dir / "metadata.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def assign_subject_names(files: List[Path], prefix: str) -> List[str]:
    return [f"{prefix}{idx:02d}" for idx, _ in enumerate(files, start=1)]


def main():
    args = parse_args()
    mat_files = sorted(args.input_dir.glob(args.pattern))
    if not mat_files:
        raise FileNotFoundError(f"No files matching {args.pattern} found under {args.input_dir}")

    subject_ids = assign_subject_names(mat_files, args.subject_prefix)
    summaries = {}
    for mat_path, subject_id in zip(mat_files, subject_ids):
        subject_dir = args.output_root / subject_id
        summaries[subject_id] = mat_to_flowmri(mat_path, subject_dir, args.storage_format)

    total_subjects = len(subject_ids)
    if args.train_count + args.val_count + args.test_count > total_subjects:
        raise ValueError("Requested split counts exceed available subjects")

    splits = {
        "train": subject_ids[:args.train_count],
        "val": subject_ids[args.train_count:args.train_count + args.val_count],
        "test": subject_ids[args.train_count + args.val_count:args.train_count + args.val_count + args.test_count],
        "unused": subject_ids[args.train_count + args.val_count + args.test_count:]
    }

    dataset_manifest = {
        "input_dir": str(args.input_dir),
        "output_root": str(args.output_root),
        "pattern": args.pattern,
        "subjects": summaries,
        "splits": splits
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    with open(args.output_root / "dataset_manifest.json", "w", encoding="utf-8") as fh:
        json.dump(dataset_manifest, fh, indent=2)

    print("Converted subjects:")
    for subject_id in subject_ids:
        print(f"  {subject_id}: {summaries[subject_id]['source_file']}")
    print("Splits:")
    for split, members in splits.items():
        print(f"  {split}: {members}")


if __name__ == "__main__":
    main()
