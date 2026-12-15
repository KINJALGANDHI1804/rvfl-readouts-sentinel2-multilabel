# Randomized closed-form readouts on frozen deep features for multi-label Sentinel-2 land-cover classification

Code and results for the paper by Kinjal N. Patel and Bijal Talati (Parul University), prepared for the Frontiers in Artificial Intelligence Research Topic "Optimization and Hybrid Randomized Neural Networks for Pattern Recognition".

## What this does
Two ResNet-50-style backbones (standard and doubled width) are trained for 3 epochs on 1,983 BigEarthNet v2.0 patches (12 Sentinel-2 bands, one tile) and then frozen. Their sigmoid heads are compared with ridge, ELM, RVFL and class-weighted RVFL readouts fitted in closed form on the pooled features.

## How to run (Google Colab)
1. Run `PART1_download_and_save.ipynb` (downloads 2,000 patches from the official BigEarthNet v2.0 archive and saves `split_arrays.npz` to Google Drive).
2. Run `PART2_train_and_hybrid_3epochs.ipynb` on a GPU runtime. It trains both backbones, fits all readouts and writes `results_heads.json` and `robustness_cost.json`.
3. Optional: run `DATASET_overview_figures.ipynb` for the dataset statistics and sample patches.

Random seeds: split 42, calibration/evaluation halvings from seed 43, random-weight seeds 1000 to 1029, noise seed 123.

## Data
The BigEarthNet v2.0 archive is not included. Download it from https://bigearth.net and follow its licence.

## Note
The backbones were trained for only 3 epochs because of Colab runtime limits, so the results describe a limited-training-budget setting, not converged performance.

## License
Code: MIT.
