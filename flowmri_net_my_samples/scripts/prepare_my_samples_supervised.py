#!/usr/bin/env python3
"""Build FlowVN-ready supervised datasets from paired R7.6/R10 Siemens TWIX scans."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import zarr
from numcodecs import Blosc
from twixtools import read_twix

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(REPO_ROOT))
from utils.misc_utils import mriAdjointOp  # noqa: E402

DEFAULT_RAW_ROOT = REPO_ROOT / "data" / "data_raw"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "data" / "my_samples_supervised"


def load_imaging_mdbs(dat_path: Path):
    obj = read_twix(str(dat_path), parse_geometry=False, verbose=False)
    containers = obj if isinstance(obj, (list, tuple)) else [obj]
    container = max(
        (
            c
            for c in containers
            if isinstance(c, dict) and "mdb" in c and isinstance(c["mdb"], list)
        ),
        key=lambda c: len(c["mdb"]),
    )
    imaging = []
    for mdb in container["mdb"]:
        if mdb.is_flag_set("SYNCDATA") or mdb.is_flag_set("NOISEADJSCAN"):
            continue
        data = getattr(mdb, "data", None)
        if data is None:
            continue
        cnt = mdb.mdh.Counter
        if any(
            getattr(cnt, attr, None) is None
            for attr in ("Set", "Phs", "Lin", "Par")
        ):
            continue
        imaging.append(mdb)
    if not imaging:
        raise RuntimeError(f"No imaging records found in {dat_path}")
    header = container["hdr"]["MeasYaps"]
    return imaging, header


def axis_mapping(mdbs):
    axes = defaultdict(set)
    read_lengths = set()
    coil_counts = set()
    for mdb in mdbs:
        cnt = mdb.mdh.Counter
        axes["set"].add(int(cnt.Set))
        axes["phs"].add(int(cnt.Phs))
        axes["lin"].add(int(cnt.Lin))
        axes["par"].add(int(cnt.Par))
        read_lengths.add(int(mdb.mdh.SamplesInScan))
        coil_counts.add(int(mdb.mdh.UsedChannels))
    if len(read_lengths) != 1 or len(coil_counts) != 1:
        raise ValueError(
            f"Inconsistent SamplesInScan ({read_lengths}) or UsedChannels ({coil_counts})"
        )
    sorted_axes = {
        name: sorted(values)
        for name, values in axes.items()
    }
    return {
        "sets": sorted_axes["set"],
        "phases": sorted_axes["phs"],
        "lins": sorted_axes["lin"],
        "pars": sorted_axes["par"],
        "samples": read_lengths.pop(),
        "coils": coil_counts.pop(),
    }


def compute_crop(samples: int, header) -> tuple[int, int]:
    base = int(header.get("sKSpace", {}).get("lBaseResolution", samples))
    if base <= 0 or base > samples:
        base = samples
    target = base if samples >= base else samples
    start = max((samples - target) // 2, 0)
    stop = start + target
    return start, stop


def coil_compression_matrix(
    mdbs,
    start: int,
    stop: int,
    target_coils: int,
    max_lines: int = 4000,
) -> np.ndarray | None:
    orig_coils = int(mdbs[0].mdh.UsedChannels)
    if target_coils >= orig_coils:
        return None
    cov = np.zeros((orig_coils, orig_coils), dtype=np.complex64)
    used = 0
    for mdb in mdbs:
        arr = np.asarray(mdb.data, dtype=np.complex64)[:, start:stop]
        cov += arr @ arr.conj().T
        used += 1
        if used >= max_lines:
            break
    eigvals, eigvecs = np.linalg.eigh(cov)
    idx = np.argsort(eigvals)[::-1][:target_coils]
    return eigvecs[:, idx].conj().T.astype(np.complex64)


def populate_grid(
    mdbs,
    axes,
    start: int,
    stop: int,
    compression: np.ndarray | None,
) -> np.ndarray:
    set_to_idx = {val: idx for idx, val in enumerate(axes["sets"])}
    phs_to_idx = {val: idx for idx, val in enumerate(axes["phases"])}
    lin_to_idx = {val: idx for idx, val in enumerate(axes["lins"])}
    par_to_idx = {val: idx for idx, val in enumerate(axes["pars"])}
    n_sets = len(axes["sets"])
    n_phs = len(axes["phases"])
    n_lins = len(axes["lins"])
    n_pars = len(axes["pars"])
    n_read = stop - start
    n_coils = compression.shape[0] if compression is not None else axes["coils"]

    data = np.zeros(
        (n_sets, n_coils, n_phs, 1, n_read, n_lins, n_pars),
        dtype=np.complex64,
    )
    counts = np.zeros((n_sets, n_phs, n_lins, n_pars), dtype=np.int16)

    for mdb in mdbs:
        cnt = mdb.mdh.Counter
        s = set_to_idx.get(int(cnt.Set))
        t = phs_to_idx.get(int(cnt.Phs))
        ky = lin_to_idx.get(int(cnt.Lin))
        kz = par_to_idx.get(int(cnt.Par))
        if None in (s, t, ky, kz):
            continue
        arr = np.asarray(mdb.data, dtype=np.complex64)[:, start:stop]
        if compression is not None:
            arr = compression @ arr
        data[s, :, t, 0, :, ky, kz] += arr
        counts[s, t, ky, kz] += 1

    counts[counts == 0] = 1
    data /= counts[:, np.newaxis, :, np.newaxis, np.newaxis, :, :]
    return data


def estimate_coilmap(raw: np.ndarray) -> np.ndarray:
    exemplar = raw[0, :, 0, 0]
    imgs = np.fft.ifftshift(
        np.fft.ifftn(np.fft.fftshift(exemplar, axes=(-3, -2, -1)), axes=(-3, -2, -1)),
        axes=(-3, -2, -1),
    )
    rss = np.sqrt(np.sum(np.abs(imgs) ** 2, axis=0))
    coilmap = imgs / (rss + 1e-8)
    return coilmap.astype(np.complex64)


def compute_ground_truth(raw_gt: np.ndarray, coilmap: np.ndarray) -> np.ndarray:
    mask = (np.abs(raw_gt[:, 0, :, 0, :, :]) != 0).astype(np.float32)
    sens = coilmap[np.newaxis, :, np.newaxis, np.newaxis, :, :, :]
    mask = mask[:, np.newaxis, :, np.newaxis]
    img = mriAdjointOp(raw_gt, sens, mask)
    return np.squeeze(img, axis=2).astype(np.complex64)


def save_zarr(path: Path, array: np.ndarray, compressor: Blosc) -> None:
    z = zarr.open(
        path,
        mode="w",
        shape=array.shape,
        dtype=array.dtype,
        compressor=compressor,
        zarr_format=2,
    )
    z[:] = array


def find_dat_file(subject_dir: Path, keyword: str) -> Path:
    matches = sorted(p for p in subject_dir.glob("*.dat") if keyword.lower() in p.name.lower())
    if not matches:
        raise FileNotFoundError(f"No {keyword} TWIX in {subject_dir}")
    if len(matches) > 1:
        print(f"[WARN] Multiple {keyword} files in {subject_dir.name}, using {matches[0].name}")
    return matches[0]


def prepare_subject(
    subject_dir: Path,
    subject_id: str,
    output_root: Path,
    n_virtual_coils: int,
    overwrite: bool,
) -> dict:
    target = output_root / subject_id
    if target.exists() and not overwrite:
        raise FileExistsError(f"{target} exists; rerun with --overwrite to rebuild.")
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True, exist_ok=True)

    r10_dat = find_dat_file(subject_dir, "R10")
    r76_dat = find_dat_file(subject_dir, "R7")

    r10_mdbs, header = load_imaging_mdbs(r10_dat)
    axes = axis_mapping(r10_mdbs)
    start, stop = compute_crop(axes["samples"], header)
    comp = coil_compression_matrix(r10_mdbs, start, stop, n_virtual_coils)
    raw_input = populate_grid(r10_mdbs, axes, start, stop, comp)
    raw_path = target / "rawdata_full_R10.zarr"
    compressor = Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE)
    save_zarr(raw_path, raw_input, compressor)

    coilmap = estimate_coilmap(raw_input)
    np.save(target / "coilmap_full.npy", coilmap)

    r76_mdbs, _ = load_imaging_mdbs(r76_dat)
    raw_gt = populate_grid(r76_mdbs, axes, start, stop, comp)
    gt_img = compute_ground_truth(raw_gt, coilmap)
    gt_path = target / "gt_imdata.zarr"
    save_zarr(gt_path, gt_img, compressor)

    seg = np.ones(raw_input.shape[-3:], dtype=np.float32)
    np.save(target / "segmentation_full.npy", seg)

    meta = {
        "input_dat": r10_dat.name,
        "gt_dat": r76_dat.name,
        "rawdata_file": str(raw_path.relative_to(REPO_ROOT)),
        "gt_file": str(gt_path.relative_to(REPO_ROOT)),
        "rawdata_shape": list(raw_input.shape),
        "gt_shape": list(gt_img.shape),
        "coilmap_shape": list(coilmap.shape),
        "crop": [start, stop],
        "sets": axes["sets"],
        "phases": axes["phases"],
        "lins": axes["lins"],
        "pars": axes["pars"],
    }
    with open(target / "metadata.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    return meta


def build_manifest(
    output_root: Path,
    summaries: dict[str, dict],
    train_count: int,
    val_count: int,
    test_count: int,
) -> None:
    subject_ids = sorted(summaries.keys())
    if train_count + val_count + test_count > len(subject_ids):
        raise ValueError("Requested splits exceed available subjects.")
    manifest = {
        "input_root": str(output_root.resolve()),
        "subjects": summaries,
        "splits": {
            "train": subject_ids[:train_count],
            "val": subject_ids[train_count : train_count + val_count],
            "test": subject_ids[
                train_count + val_count : train_count + val_count + test_count
            ],
            "unused": subject_ids[train_count + val_count + test_count :],
        },
    }
    with open(output_root / "dataset_manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--virtual-coils", type=int, default=8)
    parser.add_argument("--train-count", type=int, default=3)
    parser.add_argument("--val-count", type=int, default=2)
    parser.add_argument("--test-count", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    subject_dirs = sorted([p for p in args.raw_root.iterdir() if p.is_dir()])
    if not subject_dirs:
        raise FileNotFoundError(f"No subject folders under {args.raw_root}")

    summaries: dict[str, dict] = {}
    for idx, subj_dir in enumerate(subject_dirs, start=1):
        subj_id = f"sample{idx:02d}"
        print(f"[INFO] Preparing {subj_dir.name} -> {subj_id}")
        summaries[subj_id] = prepare_subject(
            subj_dir,
            subj_id,
            args.output_root,
            args.virtual_coils,
            args.overwrite,
        )

    build_manifest(
        args.output_root,
        summaries,
        args.train_count,
        args.val_count,
        args.test_count,
    )
    print("[INFO] Dataset ready at", args.output_root)


if __name__ == "__main__":
    main()
