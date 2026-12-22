# Reproducing the experiments

Use the [pretrained models and environment instructions](README.md#inference) from the repository root. Each group contains three spatially aligned observations and one clear reference. The datasets and metric networks are distributed separately.

## Input layouts and splits

The paths below are examples. Replace the roots in the commands with your local dataset directories.

```text
data/old/multipleImage/
  cloudy/<id>_0.jpg, <id>_1.jpg, <id>_2.jpg
  clear/<id>.jpg

data/new/Sen2_MTC/<tile>/
  cloud/<tile>_<index>_0.tif, <tile>_<index>_1.tif, <tile>_<index>_2.tif
  cloudless/<tile>_<index>.tif

data/asia/<split>/<region>/<roi>/S2/patch_<id>/
  IN1__*.tif, IN2__*.tif, IN3__*.tif, GT__*.tif
```

| Dataset | Train | Validation | Test | Split protocol |
| --- | ---: | ---: | ---: | --- |
| Sen2_MTC_Old | 2,504 | 313 | 313 | Sort samples by name and use PyTorch `random_split` with seed 2022. |
| Sen2_MTC_New | 2,380 | 350 | 687 | Use the [34 / 5 / 10 disjoint tile lists](splits/sen2_mtc_new). |
| Sen2_AsiaWest | 1,456 | — | 262 | Use the prepared `train/` and `test/` patch directories. |

The [Old](splits/sen2_mtc_old_test_ids.txt) and [New](splits/sen2_mtc_new_test_ids.txt) test IDs match the archived evaluation predictions. The New tile lists were recovered from the experiment files by matching the 687 test IDs. Some dataset copies contain a different 700-image test split. Training and paired evaluation now default to the bundled New tile lists. To use a custom split, pass the same `--split-dir` to both commands. Keep all three lists together.

## Prediction without reference images

```bash
python -m inference.predict --dataset old_multi --checkpoint checkpoints/WaveDH_final_Sen2_old.pth --data-root data/old/multipleImage --ids splits/sen2_mtc_old_test_ids.txt --output results/old_test
python -m inference.predict --dataset new_multi --checkpoint checkpoints/WaveDH_final_Sen2_new.pth --data-root data/new --ids splits/sen2_mtc_new_test_ids.txt --output results/new_test
python -m inference.predict --dataset s2asiawest --checkpoint checkpoints/WaveDH_final_S2awest.pth --data-root data/asia --output results/asia_test
```

The RGB commands save one PNG per ID. For RGB batch prediction, omitting `--ids` uses the bundled test IDs. Supply your own ID file for a custom split. AsiaWest saves `prediction.tif` in each relative patch directory. Outputs contain pixel values without georeferencing. Choose a fresh output directory for each run.

## Paired evaluation

For RGB, the following commands run the model, save predicted and reference PNGs, and calculate PSNR, SSIM, SAM, LPIPS (AlexNet) and Clean-FID. Metric libraries may download pretrained feature extractors on first use. Results are written to `metrics/metrics_summary.txt` and `metrics/detailed_metrics.csv` under the output directory. Add `--visualize-attention` to save attention previews.

```bash
python -m inference.test_png_old --data-root data/old/multipleImage --checkpoint checkpoints/WaveDH_final_Sen2_old.pth --output results/old_eval
python -m inference.test_png --data-root data/new --split-dir splits/sen2_mtc_new --checkpoint checkpoints/WaveDH_final_Sen2_new.pth --output results/new_eval
```

For AsiaWest, export predictions with the matching `GT__*.tif` filenames in a separate folder. The evaluator pairs files by name and requires one prediction per reference. It writes `average_metrics.txt` with overall and per-band scores.

```bash
python -m inference.test_s2awest --data-root data/asia --checkpoint checkpoints/WaveDH_final_S2awest.pth --output results/asia_eval
python -m evaluation.eval_s2awest --predictions results/asia_eval --references data/asia/test --output results/asia_metrics
```

### Numerical conventions

- **Old** uses RGB JPEGs scaled to [−1, 1]. Predictions are mapped to [0, 255] and truncated to unsigned bytes. Reference pixels retain their decoded 8-bit values.
- **New** uses the first three channels of HWC TIFFs. Each input is divided by 10,000 and normalized with mean and standard deviation 0.5. For evaluation, undo the normalization, clip to [0, 2000] in digital numbers, and apply a joint RGB min–max stretch to [0, 255] independently for each prediction and target. The resulting PNGs are for RGB evaluation.
- **AsiaWest** selects B2, B3, B4, B5, B6, B7, B8, B8A, B11 and B12 from 13 source bands. The zero-based indices are `[1, 2, 3, 4, 5, 6, 7, 8, 11, 12]`. Inputs are divided by 10,000. Predictions are multiplied by 10,000, clipped to [0, 10000], truncated to uint16, then divided by 10,000 for evaluation. PSNR and SSIM use a data range of 1 and are averaged over images and bands.

### Release verification

The evaluation commands use batch size 1 and disable TF32. Verification used PyTorch 2.11, scikit-image 0.26, LPIPS 0.1.4 and clean-fid 0.1.35. The [paper table](README.md#results-and-pretrained-models) retains the published values.

| Dataset | PSNR (dB) | SSIM | LPIPS | FID on regenerated PNGs | FID on archived PNGs with the same evaluator |
| --- | ---: | ---: | ---: | ---: | ---: |
| Old, 313 groups | 28.6249 | 0.8613 | 0.2894 | 86.1934 | 86.1925 |
| New, 687 groups | 19.7079 | 0.6776 | 0.2897 | 79.8762 | 79.8760 |

All regenerated predictions differed from the archived RGB images by at most one 8-bit level per channel. FID was sensitive to GPU precision settings even with the same input PNGs. The AsiaWest checkpoint matched the SHA-256 digest of the previously verified 262-group run (26.2042 dB, SSIM 0.85259). Release testing also checked the 10-band output on a separate real input triplet.

## Training

```bash
python train.py --dataset old_multi --data-root data/old/multipleImage --save-dir checkpoints/old
python train.py --dataset new_multi --data-root data/new --split-dir splits/sen2_mtc_new --save-dir checkpoints/new
python train.py --dataset s2asiawest --data-root data/asia --save-dir checkpoints/asia
```

The defaults are 300 epochs, batch size 8, AdamW with an initial learning rate of 0.0001 and cosine annealing. Use `--batch-size`, `--epochs`, `--num-workers` and `--device` to adjust the run. The spectral loss coefficient is 5 for New and 1 for Old and AsiaWest. The gradient and SSIM loss coefficients are both 1.

Each run saves epoch checkpoints, a CSV log and TensorBoard events. Use a separate `--save-dir` for each run. The optional `--pretrained` flag initializes model weights only. It starts a fresh optimizer and scheduler.

### Validation and checkpoint selection

In the current training code, only improvements in validation MSE produce `best.pth`. Old uses the middle 313 samples of the seeded split and New uses the five validation tiles. The training code checks split identifiers for overlap without using test pixels for validation, visualization or model selection.

AsiaWest uses `val/` when provided. With only `train/` and `test/`, all training patches remain in training. The run saves epoch checkpoints and skips validation, validation previews and `best.pth` selection. To select a checkpoint by validation MSE, reserve separate regions from the training pool in `val/` before training. Otherwise choose the epoch budget in advance.

The original v1.0.0 training code used `test/` for AsiaWest monitoring if `val/` was absent. The change applies to new runs and leaves the published checkpoints and reported metrics unchanged. Use the current main branch for training.

Run the split and checkpoint regression tests with `python -m unittest discover -s tests -v`.
