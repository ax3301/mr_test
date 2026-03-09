Thoracic aorta (FlowMRI-Net)|Cerebrovascular arteries (FlowMRI-Net)
--|--
<img src="./gifs/aorta.gif" height="250" />|<img src="./gifs/ICA.gif" height="250" />


# FlowMRI-Net: A Generalizable Self-Supervised Physics-Driven 4D Flow MRI Reconstruction Network

by Luuk Jacobs, Marco Piccirelli, Valery Vishnevskiy, and Sebastian Kozerke

[![Status](https://img.shields.io/badge/status-active-success.svg)]()
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](/LICENSE)

## About
The implementation code, data, and pre-trained weights for the work in <https://doi.org/10.1016/j.jocmr.2025.101913> 

## Prerequisites
Required packages can be installed via conda:
```
conda env create -f environment.yml
```

## Data availability
Aortic and cerebrovascular 4D flow MRI data can be freely downloaded from <https://doi.org/10.3929/ethz-b-000705347>. What data are used for training or testing is specified using the root_dir and input arguments in `scripts/train.sh` and `scripts/test.sh`. Which volunteers are used for training, validation, and testing is specified in `utils/dataloader.py`.

## Working with the provided `my_samples` dataset

The folder `/Users/xzhang5626/Documents/mr_test/my_samples` contains six prospectively undersampled 4D flow MRI acquisitions. Each `.mat` file stores complex k-space (`kspc`) and sensitivity maps (`smaps`) with the layout `(kx, ky, kz, coils, venc, cardiac_bins)`; the number of velocity encodings (NV) is four and there are 32 cardiac bins. Compared to the paper’s sample subject (`paper_sample_subject/rawdata_full_R8.npy`, shape `(4, 10, 13, 1, 304, 234, 80)`), the custom scans are smaller in the readout direction but include more cardiac phases: `(4, 8, 32, 1, 120, 66, 24)` for `kspc_N{1-3,5-6}_R7` and `(4, 8, 32, 1, 120, 66, 26)` for `kspc_N4_R7`.

To make these data directly consumable by FlowMRI-Net:

1. **Convert the MATLAB archives** (default split = 3 train / 2 val / 1 test, compressed as Zarr to save disk space):
   ```bash
   cd flowmri_net_my_samples
   ./scripts/prepare_my_samples.py \
     --input-dir ../my_samples \
     --output-root ./data/my_samples \
     --storage-format zarr \
     --train-count 3 --val-count 2 --test-count 1
   ```
   Pass `--fast` to the script to automatically clamp training to one epoch with `limit_train_batches=0.05` and `limit_val_batches=0.1`, which is handy for sanity checks on slower/non-CUDA hardware.
   This script writes each subject to `data/my_samples/<sampleXX>/` with `rawdata_full_R7.zarr`, `coilmap_full.npy`, and `segmentation_full.npy`, plus a `dataset_manifest.json` describing the split. On a nearly full disk, the zarr-backed representation reduces each subject to ~350 MB versus >1.5 GB for plain `.npy`.

2. **Train FlowMRI-Net on the converted set** (uses the manifest-driven split automatically):
   ```bash
   conda activate flowmri_net
   cd flowmri_net_my_samples
   ./scripts/train_my_samples.sh            # add --fast to run 1 epoch on 5% of batches
   ```
   The script expands to `python main.py --mode train --loss ssdu --root_dir ./data/my_samples --input rawdata_full_R7.zarr --network FlowMRI_Net --features_in 4 --D_size 1 --T_size -1 ...`. `D_size=1` slices through the 120 readout positions, `T_size=-1` feeds all 32 cardiac bins at once, and `features_in=4` matches the four velocity encodings.

3. **Run inference/validation with a checkpoint**:
   ```bash
   ./scripts/test_my_samples.sh /path/to/checkpoint.ckpt
   ```
   Outputs land under `results/exp/<subject>_<ckpt_id>/`.

4. **Adjusting splits or formats**: rerun `prepare_my_samples.py` with different `--train-count/--val-count/--test-count` values or `--storage-format npy` if disk space allows.

## Pre-trained weights
The pre-trained weights in `weights` can be used for transfer learning or inference purposes by specifying the desired checkpoint path (specifying aorta or brain, undersampling factor, and FlowMRI-Net or FlowVN) as ckpt_path argument in `scripts/train.sh` or `scripts/test.sh`, respectively. 

## Citation 
If you use the code and/or data for your work, please cite the following:
```
@article{jacobs2025flowmri,
  title={FlowMRI-Net: A Generalizable Self-Supervised 4D Flow MRI Reconstruction Network},
  author={Jacobs, Luuk and Piccirelli, Marco and Vishnevskiy, Valery and Kozerke, Sebastian},
  journal={Journal of Cardiovascular Magnetic Resonance},
  pages={101913},
  year={2025},
  publisher={Elsevier}
}
```

```
@misc{jacobs_flowmri-net_2025,
	title = {FlowMRI-Net dataset, for aortic and cerebrovascular 4D flow MRI},
	url = {https://www.research-collection.ethz.ch/handle/20.500.11850/705347},
	doi = {10.3929/ethz-b-000705347},
	publisher = {ETH Zurich},
	author = {Jacobs, Luuk and Piccirelli, Marco and Vishnevskiy, Valery and Kozerke, Sebastian},
	year = {2025},
}
```

## Correspondence
For any questions, please contact [Luuk Jacobs](mailto:ljacobs@ethz.ch)
