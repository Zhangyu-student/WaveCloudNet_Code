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

The bundled [Old](splits/sen2_mtc_old_test_ids.txt) and [New](splits/sen2_mtc_new_test_ids.txt) lists identify the 313 and 687 test groups used in the paper. Some distributions of Sen2_MTC_New include a different 700-group test set. Training and paired evaluation use the bundled [34 train, 5 validation and 10 test tiles](splits/sen2_mtc_new) by default. To use a custom split, pass the same `--split-dir` to both commands and include `train.txt`, `val.txt` and `test.txt` with disjoint tile IDs.

## Prediction without reference images

```bash
python -m inference.predict --dataset old_multi --checkpoint checkpoints/WaveDH_final_Sen2_old.pth --data-root data/old/multipleImage --ids splits/sen2_mtc_old_test_ids.txt --output results/old_test
python -m inference.predict --dataset new_multi --checkpoint checkpoints/WaveDH_final_Sen2_new.pth --data-root data/new --ids splits/sen2_mtc_new_test_ids.txt --output results/new_test
python -m inference.predict --dataset s2asiawest --checkpoint checkpoints/WaveDH_final_S2awest.pth --data-root data/asia --output results/asia_test
```

The RGB commands save one PNG per ID. Omitting `--ids` uses the bundled test IDs. Supply your own ID file for a custom split. AsiaWest saves a ten-band `prediction.tif` in each relative patch directory. Outputs contain pixel values without georeferencing. By default, `inference.predict` stops if a destination file exists. Add `--overwrite` to replace existing predictions.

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

### Evaluating saved RGB images

Use the `fid_real/` and `fid_generated/` directories from a paired RGB run to score saved images without running WaveCloudNet again. The evaluators pair files by complete filename stem. For example, `scene_1.png` matches `scene_1.jpg`, while `scene_10.jpg` belongs to a different pair. The folder tools stage matched pairs for FID in a temporary directory and leave the original images in place.

```bash
python -m evaluation.eval --gt-dir results/old_eval/fid_real --pred-dir results/old_eval/fid_generated --output-dir results/old_scores
python -m evaluation.eval_multi_folders --gt-dir results/new_eval/fid_real --pred-dirs results/new_eval/fid_generated results/another_method --output-dir results/comparison
```

For a breakdown by cloud cover, supply a whitespace-separated text file with one ID and one value per line. Old uses fractions (for example, `01WFN_60009000 0.25`). New uses percentages (for example, `T12TUR_R027_0 25`). For a missing New patch ID, the evaluator uses the tile value if supplied, then the mean of available patches in that tile. Use your own cloud measurements for these reports.

```bash
python -m evaluation.eval_by_different_cloud_old --gt-dir results/old_eval/fid_real --pred-dir results/old_eval/fid_generated --cloud-txt data/old_cloud.txt --output-dir results/old_by_cloud
python -m evaluation.eval_by_different_cloud_new --gt-dir results/new_eval/fid_real --pred-dir results/new_eval/fid_generated --cloud-txt data/new_cloud.txt --output-dir results/new_by_cloud
```

Use `--cloud-bins` to specify bin edges in the same units as the cloud file. The default edges are `0 0.3 0.6 1` for Old and `0 20 40 60 inf` for New. Each interval includes its lower edge and the final interval includes its upper edge. The four RGB folder commands support `--use-cpu`, `--skip-lpips` and `--skip-fid`.

### Numerical conventions

- **RGB metrics** use 8-bit RGB pairs. PSNR and SSIM use a data range of 255. SSIM uses the default uniform window and averages the three channels. SAM is measured in degrees over pixels with two nonzero color vectors. If no such pixels exist, the image has undefined SAM.
- **Old** uses RGB JPEGs scaled to [−1, 1]. Predictions are mapped to [0, 255] and truncated to unsigned bytes. Round references to the nearest integer after reversing the normalization to preserve the original decoded JPEG values.
- **New** uses the first three channels of HWC TIFFs. Each input is divided by 10,000 and normalized with mean and standard deviation 0.5. For evaluation, undo the normalization, clip to [0, 2000] in digital numbers, and apply a joint RGB min–max stretch to [0, 255] independently for each prediction and target. The resulting PNGs are for RGB evaluation.
- **AsiaWest** selects B2, B3, B4, B5, B6, B7, B8, B8A, B11 and B12 from 13 source bands. The zero-based indices are `[1, 2, 3, 4, 5, 6, 7, 8, 11, 12]`. Inputs are divided by 10,000. Predictions are multiplied by 10,000, clipped to [0, 10000], truncated to uint16, then divided by 10,000 for evaluation. PSNR and SSIM use a data range of 1 and are averaged over images and bands.

### Reproducibility notes

The paired RGB scripts use batch size 1 and disable TF32 for matrix multiplication and cuDNN. The reference environment used PyTorch 2.11, scikit-image 0.26, LPIPS 0.1.4 and clean-fid 0.1.35. FID can vary by about 0.1 with PyTorch, CUDA and GPU precision settings, even for identical PNGs. The [results table](README.md#results-and-pretrained-models) reports the paper's values.

## Training

```bash
python train.py --dataset old_multi --data-root data/old/multipleImage --save-dir checkpoints/old
python train.py --dataset new_multi --data-root data/new --split-dir splits/sen2_mtc_new --save-dir checkpoints/new
python train.py --dataset s2asiawest --data-root data/asia --save-dir checkpoints/asia
```

The defaults are 300 epochs, batch size 8, AdamW with an initial learning rate of 0.0001 and cosine annealing. Use `--batch-size`, `--epochs`, `--num-workers` and `--device` to adjust the run. The spectral loss coefficient is 5 for New and 1 for Old and AsiaWest. The gradient and SSIM loss coefficients are both 1.

Each run saves epoch checkpoints, a CSV log and TensorBoard events. Use a separate `--save-dir` for each run. The optional `--pretrained` flag initializes model weights only. It starts a fresh optimizer and scheduler.

To reproduce the original training protocol, Old uses no geometric augmentation. New and AsiaWest sample a transform per training group when the dataset is created and reuse it across epochs. The same transform applies to all three observations and the reference. The RGB spectral loss uses the signed training range [−1, 1]. The reported RGB SAM uses the exported 8-bit images.

### Validation and checkpoint selection

Training updates `best.pth` only when validation MSE improves.

- **Old** uses the middle 313 samples of the seeded split (`seed=2022`).
- **New** uses the five tiles in [val.txt](splits/sen2_mtc_new/val.txt).
- **AsiaWest** uses `val/` when available. With only `train/` and `test/`, training uses all samples in `train/` and saves a checkpoint after each epoch. It skips validation and automatic selection of `best.pth`.

The data loaders check split identifiers for overlap with the test set. Run the regression tests with `python -m unittest discover -s tests -v`.
