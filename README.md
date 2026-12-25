# WaveCloudNet

**[WaveCloudNet: Wavelet-Guided Reliability Fusion for Mask-free Multi-Temporal Cloud Removal](https://doi.org/10.1109/JSTARS.2026.3762548)**

Yu Zhang, Lijia Huang, Yang Yang, Guangyao Zhou, and Hairong Tang

*IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing* (JSTARS), 2026

[Paper](https://doi.org/10.1109/JSTARS.2026.3762548) · [Pretrained models](https://github.com/Zhangyu-student/WaveCloudNet_Code/releases/tag/v1.0.0) · [Inference](#inference) · [Reproduction guide](REPRODUCE.md) · [Citation](#citation)

WaveCloudNet reconstructs a cloud-free optical image from **three co-registered cloudy observations** of the same scene. Training uses paired clear targets. The model requires no external cloud masks for supervision or inference.

![WaveCloudNet combines wavelet features with attention-guided temporal fusion](assets/model_architecture.png)

The encoder processes each observation separately, using Fourier-domain enhancement and wavelet decomposition to extract features at multiple scales. **Frequency-Aware Cloud Attention (FACA)** combines color and high-frequency responses to estimate cloud contamination at each location. **Cloud-aware Temporal Fusion (CATF)** gives more weight to reliable observations across dates. Wavelet bottleneck blocks refine the fused features. Cloud-aware non-local modules operate before and between the inverse wavelet upsampling stages.

## Results and pretrained models

The table reports the paper's test results. Each checkpoint links directly to a PyTorch state dictionary in [release v1.0.0](https://github.com/Zhangyu-student/WaveCloudNet_Code/releases/tag/v1.0.0).

| Dataset | Test groups | Channels | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | FID ↓ | Weights |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Sen2_MTC_Old | 313 | 3 | 28.625 | 0.861 | 0.289 | 86.299 | [Old · .pth](https://github.com/Zhangyu-student/WaveCloudNet_Code/releases/download/v1.0.0/WaveDH_final_Sen2_old.pth) |
| Sen2_MTC_New | 687 | 3 | 19.708 | 0.678 | 0.290 | 79.876 | [New · .pth](https://github.com/Zhangyu-student/WaveCloudNet_Code/releases/download/v1.0.0/WaveDH_final_Sen2_new.pth) |
| Sen2_AsiaWest | 262 | 10 | 26.20 | 0.8526 | — | — | [AsiaWest · .pth](https://github.com/Zhangyu-student/WaveCloudNet_Code/releases/download/v1.0.0/WaveDH_final_S2awest.pth) |

Old and New use RGB evaluation. AsiaWest reports mean per-band PSNR and SSIM over ten Sentinel-2 bands. The [reproduction guide](REPRODUCE.md) details the image conversion and split used for each benchmark.

![Qualitative examples of multi-temporal cloud removal](assets/result_demo.gif)

The first row compares the three inputs, the reconstruction and the reference. In each attention row, T1–T3 correspond to the input dates. The fourth panel (labeled T4 in this animation) shows the combined cloud mask used by the non-local module.

## Inference

Run commands from the repository root. The tested environment used Python 3.12, PyTorch 2.11 and torchvision 0.26. Install a PyTorch build compatible with your hardware.

```bash
git clone https://github.com/Zhangyu-student/WaveCloudNet_Code.git
cd WaveCloudNet_Code
python -m pip install -r requirements.txt
```

Download the checkpoint for your input format into `checkpoints/` and verify it against [SHA256SUMS](https://github.com/Zhangyu-student/WaveCloudNet_Code/releases/download/v1.0.0/SHA256SUMS). Old and New share the same architecture but use different weights and input scaling.

For a single scene, supply three spatially aligned patches of the same size in temporal order. The models were trained on 256 × 256 patches. For inference, **height and width must each be at least 64 pixels and divisible by 8**. Rectangular patches are supported. No reference image or dataset split is needed. Add `--device cpu` to run on the CPU.

```bash
python -m inference.predict --dataset old_multi --checkpoint checkpoints/WaveDH_final_Sen2_old.pth --inputs scene_0.jpg scene_1.jpg scene_2.jpg --output results/old
python -m inference.predict --dataset new_multi --checkpoint checkpoints/WaveDH_final_Sen2_new.pth --inputs scene_0.tif scene_1.tif scene_2.tif --output results/new
python -m inference.predict --dataset s2asiawest --checkpoint checkpoints/WaveDH_final_S2awest.pth --inputs IN1.tif IN2.tif IN3.tif --output results/asia
```

| Configuration | One observation | Output |
| --- | --- | --- |
| `old_multi` | 8-bit RGB JPEG | `prediction.png`, RGB |
| `new_multi` | 3- or 4-band TIFF (RGB or RGB+NIR), DN scale 10,000 | `prediction.png`, contrast-stretched RGB |
| `s2asiawest` | 13-band Sentinel-2 TIFF in native band order, DN scale 10,000 | `prediction.tif`, ten bands, unsigned 16-bit |

The model class [`WaveDH`](models/WaveCloudNet.py) maps `[B, 3, C, H, W]` to a reconstructed image `[B, C, H, W]` and two lists of attention maps. The RGB and ten-band variants each have about 5 million parameters.

For dataset layouts, batch inference, evaluation and training, see [Reproducing the experiments](REPRODUCE.md).

## Citation

```bibtex
@article{zhang2026wavecloudnet,
  author  = {Zhang, Yu and Huang, Lijia and Yang, Yang and Zhou, Guangyao and Tang, Hairong},
  title   = {{WaveCloudNet}: Wavelet-Guided Reliability Fusion for Mask-free Multi-Temporal Cloud Removal},
  journal = {IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  year    = {2026},
  doi     = {10.1109/JSTARS.2026.3762548}
}
```
