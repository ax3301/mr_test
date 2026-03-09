#!/usr/bin/env python3
"""Create animated GIFs from reconstructed FlowMRI-Net outputs."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import imageio.v3 as iio
from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recon-dir', type=Path, required=True,
                        help='Directory containing test recon .npy files (per-slice).')
    parser.add_argument('--out-dir', type=Path, required=True,
                        help='Directory where GIFs will be saved.')
    parser.add_argument('--venc-index', type=int, default=0,
                        help='Velocity encoding index to visualize (default: 0).')
    parser.add_argument('--window', type=float, default=0.99,
                        help='Percentile window for intensity normalization (default: 0.99).')
    parser.add_argument('--scale', type=float, default=1.0,
                        help='Spatial upsampling factor for each frame (default: 1.0 = original size).')
    return parser.parse_args()


def make_gif(npy_path: Path, out_path: Path, venc_index: int, window: float, scale: float):
    data = np.load(npy_path)  # shape: (V, T, D, H, W)
    if data.ndim != 5:
        raise ValueError(f"Unexpected shape {data.shape} in {npy_path}")
    vmax = data.shape[0]
    if venc_index >= vmax:
        raise ValueError(f"venc_index {venc_index} >= {vmax} for {npy_path}")
    volume = data[venc_index]  # (T, D, H, W)
    volume = volume[:, 0]  # take first slice along D
    frames = np.abs(volume)
    scale = np.quantile(frames, window)
    if scale == 0:
        scale = 1.0
    frames = np.clip(frames / scale, 0, 1)
    frames_uint8 = (frames * 255).astype(np.uint8)
    if scale != 1.0:
        h, w = frames_uint8.shape[-2:]
        new_h = max(1, int(round(h * scale)))
        new_w = max(1, int(round(w * scale)))
        resized = []
        for frame in frames_uint8:
            img = Image.fromarray(frame)
            img = img.resize((new_w, new_h), resample=Image.BILINEAR)
            resized.append(np.array(img))
        frames_uint8 = np.stack(resized, axis=0)
    frames_rgb = np.repeat(frames_uint8[..., None], 3, axis=-1)
    iio.imwrite(out_path, frames_rgb, duration=0.1, loop=0)


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    npy_files = sorted(Path(args.recon_dir).glob('**/slice*.npy'))
    if not npy_files:
        raise FileNotFoundError(f"No slice*.npy files under {args.recon_dir}")
    for npy in npy_files:
        rel = npy.relative_to(args.recon_dir)
        out_path = args.out_dir / rel.with_suffix('.gif')
        out_path.parent.mkdir(parents=True, exist_ok=True)
        make_gif(npy, out_path, args.venc_index, args.window, args.scale)
        print(f"Wrote {out_path}")


if __name__ == '__main__':
    main()
