# Coronary Vessel Segmentation with a Hybrid CNN–Mamba U-Net

A deep-learning project for segmenting coronary arteries in X-ray angiograms using a hybrid CNN–Mamba U-Net. The project investigates how high-resolution convolutional features and topology-aware objectives can improve the continuity of thin coronary vessels.

## Project highlights

- Designed a **hybrid CNN–Mamba U-Net (22.7M parameters)** combining VMamba-based sequence modelling with convolutional encoder–decoder stages at full and half image resolution.
- Implemented **Direction-Gated Continuous Scanning (DGCS)** using horizontal, vertical and diagonal continuous scan paths, with learned direction-wise weights to aggregate scan features.
- Added topology-aware training with **soft clDice loss** and Siamese consistency to encourage connected vessel predictions and improve robustness to rotated and mirrored inputs.
- Conducted a controlled experiment campaign of **34 model configurations**, including U-Net and Mamba-UNet baselines, architecture/loss ablations and training-setting comparisons.
- Evaluated on the **[DCA1 coronary angiography dataset](http://personal.cimat.mx:8181/~ivan.cruz/DB_Angiograms_files/DB_Angiograms_134.zip)** (134 images; fixed split of 85 training, 19 validation and 30 test images).

## Key results

On the 30 held-out test images, at a fixed probability threshold of 0.5 and without post-processing:

| Metric | U-Net | Mamba-UNet | Hybrid-clDice (proposed) |
|---|---:|---:|---:|
| Dice | 0.781 | 0.796 | **0.798** |
| clDice | 0.852 | 0.856 | **0.881** |
| Predicted connected components / image | 11.5 | 11.7 | **3.1** |
| HD95 (pixels) | 16.31 | 11.58 | **11.15** |

The proposed Hybrid-clDice model reduced the average number of predicted connected components from 11.5 (U-Net) to **3.1**, while improving Dice from 0.781 to **0.798** and clDice from 0.852 to **0.881**. The four reported improvements over U-Net were statistically significant under paired Wilcoxon signed-rank tests with Holm correction.

**Interpretation:** The highest Dice among the selected models was obtained by the Mamba-UNet + Siamese consistency variant (0.806), but it produced 9.6 connected components per image. The hybrid model's main contribution is therefore improved vessel-tree continuity, rather than the highest Dice score in every configuration.

## Architecture

The proposed model extends Mamba-UNet with two architectural components:

1. **High-resolution convolutional stages:** Replaces the final 4× patch-expansion step with convolutional encoder–decoder stages at 1× and 1/2× resolution, including skip connections from the input image. This preserves fine vessel details that may be lost when decoding directly from 1/4-resolution features.
2. **Direction-Gated Continuous Scanning (DGCS):** Uses continuous horizontal and vertical snakes and diagonal zig-zag scan paths, in both forward and reverse directions. A 1×1 convolution predicts pixel-wise weights to combine scan directions. The direction gate is zero-initialised, so the initial aggregation is an average.

The hybrid architecture has **22.7M parameters**. The Hybrid-clDice configuration combines this architecture with the objective:

$$
L = 0.5L_{\mathrm{CE}} + 0.5L_{\mathrm{Dice}} + 0.5L_{\mathrm{clDice}} + L_{\mathrm{Siamese}}
$$

The Siamese term enforces consistency between predictions for an image and a rotated or mirrored view of that image.

## Dataset and evaluation

- **Dataset:** [DCA1](http://personal.cimat.mx:8181/~ivan.cruz/DB_Angiograms_files/DB_Angiograms_134.zip), containing grayscale X-ray coronary angiograms and expert vessel masks.
- **Image size:** 300 × 300 pixels; images are zero-padded to 320 × 320 for model input and cropped back after inference.
- **Split:** 85 training, 19 validation and 30 test images. The same split is used across all configurations.
- **Pre-processing:** Pixel intensities are scaled to [0, 1]. The grayscale channel is repeated three times for Mamba models using RGB-pretrained patch embeddings.
- **Evaluation:** Dice, IoU, precision, recall, specificity, HD95, average surface distance, clDice, connected-component counts, thin-vessel recall, ROC-AUC and average precision.
- **Inference protocol:** Fixed threshold of 0.5 and no post-processing for the main reported results. Test-time augmentation results are evaluated separately.

## Training

Experiments were run on Kaggle using **2 × NVIDIA Tesla T4 GPUs**.

| Setting | Configuration |
|---|---|
| Optimizer | AdamW |
| Learning rate | 3 × 10⁻⁴ |
| Weight decay | 0.01 |
| Batch size | 24 (gradient accumulation when required) |
| Training budget | Up to 300 epochs |
| Early stopping | 50 epochs without validation improvement; not before epoch 100 |
| Learning-rate schedule | 5% linear warm-up followed by polynomial decay |
| Augmentation | Random rotations and flips |
| Precision | FP16 mixed precision; selective scan in FP32 |
| Random seed | 42 |

The experiment campaign contains 34 configurations covering baseline comparisons, architectural ablations, loss ablations, augmentation, training budgets, optimizer settings and pretrained-versus-scratch initialization.

## Repository structure

```text
AI512-artery-segmentation/
├── train_models.ipynb
├── trained_models/
│   ├── baselines/
│   ├── selected_top5/
│   ├── other_runs/
│   └── kaggle_session_logs/
├── .github/
│   └── workflows/
└── interface/
    ├── vessel_core.py
    ├── paper_models.py
    ├── paper_metrics.py
    ├── app_desktop.py
    ├── app_web.py
    ├── Interface_Colab.ipynb
    └── README.md
```

- `train_models.ipynb` — training and evaluation pipeline for all 34 configurations.
- `trained_models/` — exported model checkpoints, metrics, plots and training logs.
- `interface/` — desktop and browser applications for running, inspecting and comparing trained models.

Model checkpoints are stored using Git LFS. Install Git LFS before cloning or run `git lfs pull` after cloning to retrieve the checkpoint files.

## Running the interface

The repository includes a desktop viewer and a Gradio browser interface. Both use the same inference and evaluation code.

### Desktop application

```bash
cd interface
uv run app_desktop.py ../trained_models/baselines ../trained_models/selected_top5
```

### Browser application

```bash
pip install -r interface/requirements.txt
python interface/app_web.py trained_models/baselines trained_models/selected_top5
```

The browser interface opens at `http://127.0.0.1:7860`.

The interface supports:
- Loading individual model runs, folders of runs or exported run archives.
- Segmenting angiograms and viewing probability maps, binary masks and error maps.
- Comparing multiple models on the same image.
- Inspecting saved test-set metrics, training curves and statistical comparisons.

A GitHub Actions workflow builds standalone desktop applications for Linux, Windows and macOS.

## Reproducing the experiments

The original experiments were run using Kaggle with the **GPU T4 ×2** accelerator and Internet enabled.

1. Open `train_models.ipynb` in Kaggle.
2. Set `RUN_NUMBER` to `1`, then run all cells using **Save Version → Save & Run All (Commit)**.
3. Repeat for `RUN_NUMBER = 2` and `RUN_NUMBER = 3`.
4. Download the exported run archives and logs from the notebook's Output tab.

The notebook can also export a standalone experiment script, `dca1_experiment.py`, for running a selected configuration in another GPU environment. See the notebook for the complete configuration and environment-variable options.

## Limitations

- Each configuration was trained with one random seed, and the test set contains 30 images; small differences between top-performing models may reflect run-to-run variation.
- DCA1 contains consecutive frames from angiographic sequences, and some test images resemble training images. This may make absolute performance estimates optimistic.
- The hybrid models require more computation than the U-Net baseline: Hybrid-clDice takes approximately 54.9 ms per 320 × 320 image on a Tesla T4, compared with 17.5 ms for U-Net.
- DGCS did not show a measurable standalone improvement in the reported ablation; its contribution should not be presented as independently established.
---

## References

- F. Cervantes-Sanchez, I. Cruz-Aceves, A. Hernandez-Aguirre, M. A. Hernandez-Gonzalez, S. E. Solorio-Meza.
  *Automatic Segmentation of Coronary Arteries in X-ray Angiograms using Multiscale Analysis and Artificial Neural
  Networks.* Applied Sciences 9(24):5507, 2019. (DCA1)
- O. Ronneberger, P. Fischer, T. Brox. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI 2015.
- Z. Wang, J.-Q. Zheng, Y. Zhang, G. Cui, L. Li. *Mamba-UNet: UNet-Like Pure Visual Mamba for Medical Image
  Segmentation.* arXiv:2402.05079, 2024.
- Y. Liu et al. *VMamba: Visual State Space Model.* arXiv:2401.10166, 2024.
- A. Gu, T. Dao. *Mamba: Linear-Time Sequence Modeling with Selective State Spaces.* arXiv:2312.00752, 2023.
- S. Shit et al. *clDice: A Novel Topology-Preserving Loss Function for Tubular Structure Segmentation.* CVPR 2021.
- Y. Kirchhoff et al. *Skeleton Recall Loss for Connectivity Conserving and Resource Efficient Segmentation of Thin
  Tubular Structures.* ECCV 2024.
- G. Bortsova, F. Dubost, L. Hogeweg, I. Katramados, M. de Bruijne. *Semi-Supervised Medical Image Segmentation via
  Learning Consistency under Transformations.* MICCAI 2019.
- N. Abraham, N. M. Khan. *A Novel Focal Tversky Loss Function with Improved Attention U-Net for Lesion
  Segmentation.* ISBI 2019.
