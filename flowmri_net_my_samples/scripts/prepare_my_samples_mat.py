#!/usr/bin/env python3
"""Organize the original .mat files into FlowMRI-Net-ready subject folders."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import scipy.io as sio


def _default_paths():
    repo = Path(__file__).resolve().parents[1]
    src = repo.parent / "my_samples"
    dst = repo / "data" / "my_samples_mat"
    return src, dst


def parse_args():
    src, dst = _default_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=src,
                        help="Directory that stores kspc_*.mat and smaps entries (default: %(default)s)")
    parser.add_argument("--output-root", type=Path, default=dst,
                        help="Target dataset root with subject subfolders (default: %(default)s)")
    parser.add_argument("--pattern", type=str, default="kspc_*.mat",
                        help="Glob for MATLAB files (default: %(default)s)")
    parser.add_argument("--subject-prefix", type=str, default="sample",
                        help="Subject ID prefix (default: %(default)s)")
    parser.add_argument("--train-count", type=int, default=3,
                        help="Number of subjects for training split")
    parser.add_argument("--val-count", type=int, default=2,
                        help="Number of subjects for validation split")
    parser.add_argument("--test-count", type=int, default=1,
                        help="Number of subjects for test split")
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite existing subject folders if they exist")
    return parser.parse_args()


def write_subject(mat_path: Path, subject_dir: Path, overwrite: bool) -> dict:
    if subject_dir.exists() and overwrite:
        shutil.rmtree(subject_dir)
    subject_dir.mkdir(parents=True, exist_ok=True)

    mat = sio.loadmat(mat_path)
    if "kspc" not in mat or "smaps" not in mat:
        raise KeyError(f"{mat_path} missing kspc/smaps arrays")

    raw_target = subject_dir / "rawdata_full.mat"
    if raw_target.exists():
        raw_target.unlink()
    try:
        os.symlink(mat_path.resolve(), raw_target)
    except OSError:
        shutil.copy2(mat_path, raw_target)

    smaps = np.asarray(mat["smaps"], dtype=np.complex64)
    coil = np.transpose(smaps, (3, 0, 1, 2))
    np.save(subject_dir / "coilmap_full.npy", coil)

    kspc = np.asarray(mat["kspc"], dtype=np.complex64)
    seg = np.ones(kspc.shape[:3], dtype=np.float32)
    np.save(subject_dir / "segmentation_full.npy", seg)

    return {
        "source_file": str(mat_path.resolve()),
        "rawdata_file": str(raw_target.resolve()),
        "coilmap_shape": list(coil.shape),
        "segmentation_shape": list(seg.shape),
        "dtype": str(kspc.dtype)
    }


def main():
    args = parse_args()
    mat_files = sorted(args.input_dir.glob(args.pattern))
    if not mat_files:
        raise FileNotFoundError(f"No files matching {args.pattern} in {args.input_dir}")

    subject_ids = [f"{args.subject_prefix}{i:02d}" for i in range(1, len(mat_files) + 1)]
    summaries = {}
    for mat_file, subject_id in zip(mat_files, subject_ids):
        subj_dir = args.output_root / subject_id
        summaries[subject_id] = write_subject(mat_file, subj_dir, args.overwrite)

    total = len(subject_ids)
    if args.train_count + args.val_count + args.test_count > total:
        raise ValueError("Requested splits exceed available subjects")

    splits = {
        "train": subject_ids[:args.train_count],
        "val": subject_ids[args.train_count:args.train_count + args.val_count],
        "test": subject_ids[args.train_count + args.val_count:args.train_count + args.val_count + args.test_count],
        "unused": subject_ids[args.train_count + args.val_count + args.test_count:]
    }

    manifest = {
        "input_dir": str(args.input_dir.resolve()),
        "output_root": str(args.output_root.resolve()),
        "pattern": args.pattern,
        "subjects": summaries,
        "splits": splits,
        "notes": "rawdata_full.mat is a symlink (or copy) to the original MATLAB file"
    }

    args.output_root.mkdir(parents=True, exist_ok=True)
    with open(args.output_root / "dataset_manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    print("Prepared subjects:")
    for sid in subject_ids:
        print(f"  {sid}: {summaries[sid]['source_file']}")
    print("Splits:")
    for split, members in splits.items():
        print(f"  {split}: {members}")


if __name__ == "__main__":
    main()
