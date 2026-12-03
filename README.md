# ReproHamlet

A scaled-down reproduction of CDC's **HaMLET** chest X-ray model for tuberculosis ([code](https://github.com/cdcai/hamlet), [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11441656/), *PLOS Digital Health* 2024) on public data, focused on what happens when a TB model meets a new site.

**Headline:** a model trained on one hospital reached AUC 0.88 internally but 0.72 on an external site. At the external site, sensitivity at the validation-chosen threshold fell from 0.90 to 0.48, and Grad-CAM shows the model reading burned-in text ("PA ERECT") instead of the lungs.

## Original paper

Lee SH, et al. [Development and validation of a deep learning model for detecting signs of tuberculosis on chest radiographs among US-bound immigrants and refugees](https://pmc.ncbi.nlm.nih.gov/articles/PMC11441656/). *PLOS Digital Health.* 2024;3(9):e0000612. Code: [cdcai/hamlet](https://github.com/cdcai/hamlet).

## What was reproduced

| | HaMLET paper | This reproduction |
|---|---|---|
| Training data | 152,012 CDC overseas-exam CXRs, multi-country | 463 Shenzhen Hospital CXRs (single site) |
| Model | EfficientNetV2-M, 600 px, Keras | EfficientNetV2-B0 (TF-ported ImageNet weights via `timm`), 384 px, PyTorch |
| Optimizer | Adam 1e-4, batch 12, stop when val AUC falls | Same |
| External test | Montgomery, Shenzhen, VinDr-CXR, ChestX-ray8 | Montgomery County (138 CXRs) |
| Task | TB-suggestive abnormality (radiologist labels) | TB vs normal (dataset labels) |
| Metrics | HaMLET `hamlet.tools.metrics` | Same functions, plus BCa bootstrap CIs (2,000 resamples) |
| Hardware | 3× RTX A6000 | 2 CPU cores, no GPU |

PyTorch replaces Keras because Keras' ImageNet weight download was blocked in the build environment, and HaMLET's augmentation layer does not run under Keras 3. The statistics code is HaMLET's own.

## Results

Operating points were chosen on the Shenzhen validation set (n = 99) and applied unchanged to both test sets.

| Metric | Run 1 (patience 2) | Run 2 (patience 4) | Paper |
|---|---|---|---|
| Shenzhen internal test AUC | 0.81 | **0.88** (95% CI 0.79–0.93) | 0.97 (Shenzhen as external) |
| Montgomery external AUC | 0.61 | **0.72** (95% CI 0.62–0.80) | 0.99 |
| Sensitivity at Youden cutpoint: internal → external | 0.80 → 0.45 | 0.90 → 0.48 | — |
| Abnormal-count error: internal / external | +6% / −28% | +20% / −28% | −2% (internal) |

Full tables: [`results/`](results/). Samples are small and CIs are wide: read these as directions, not estimates.

![Grad-CAM](figures/gradcam_panel.png)

*Left two: Shenzhen cases, attention on lung fields. Right two: Montgomery cases, where attention falls on burned-in "PA ERECT" labels: a missed TB case (score 0.00) and a false alarm (score 0.95).*

## Lessons

1. **Burned-in text is a shortcut.** On the external site the model attends to text labels rather than lungs. This is why HaMLET includes an OCR text-removal step (`text_removal.py`); skipping it breaks external validity.
2. **Thresholds don't transfer.** A cutpoint giving 90% sensitivity on Shenzhen gave 48% on Montgomery. CAD for TB needs local threshold calibration at each site, as WHO guidance recommends.
3. **Data scale and diversity dominate.** On the same external set: single-site 463 images → AUC 0.72; multi-country 152k images → 0.99.
4. **Early stopping on a small validation set is noisy.** With patience 2 training stopped at epoch 3; patience 4 raised internal AUC from 0.81 to 0.88 with nothing else changed.
5. **Batch-level QC also needs site calibration.** HaMLET's intended use, comparing predicted vs reported abnormal counts, was off by −28% at the external site.

## Notes on the original HaMLET code

- README figures differ from the paper (e.g. ~110k training images vs 152,012), and README results are still "Coming soon".
- `requirements.txt` has no versions and includes invalid names (`preprocessing`, `skimage`); scripts hardcode personal OneDrive paths.
- `models.EfficientNet` defaults (`learning_rate=1e-2`, `EfficientNetV2S`) differ from what `train.py` passes (`1e-4`, `EfficientNetV2M`); several docstring defaults differ from the code.
- In `layers.Augmentation`, `np.random.choice` picks the resize factor once at graph-build time, so every image gets the same scale; `K.learning_phase` no longer exists in Keras 3; hue and saturation jitter have no effect on grayscale X-rays.
- Strengths worth reusing: DICOM VOI LUT and MONOCHROME1 handling, OCR text detection, BCa CIs, prevalence-adjusted PPV/NPV, and sample-size simulation.

## Reproduce

```bash
pip install -r requirements.txt
git clone https://github.com/cdcai/hamlet external/hamlet         # for HaMLET metric functions

# Data: NLM Shenzhen and Montgomery sets (mirrored on Hugging Face:
# Famatsu123/montgomery-shenzhen-tuberculosis-cxr). Put the two zips in zips/.
python scripts/prepare_data.py                                    # trim borders, resize to 512 px
EPOCHS=14 PATIENCE=4 python scripts/train.py                      # ~15 min on 2 CPU cores
python scripts/evaluate.py
python scripts/gradcam.py
```

Seeds are fixed (2022); reruns reproduce the same training curve on CPU.

## Data attribution

Jaeger S, Candemir S, Antani S, Wáng YX, Lu PX, Thoma G. Two public chest X-ray datasets for computer-aided screening of pulmonary diseases. *Quant Imaging Med Surg.* 2014;4(6):475–477. Data released by the U.S. National Library of Medicine. Images are not redistributed in this repo, apart from the four shown in the Grad-CAM figure.

This is a research exercise, not a clinical tool.

## License

Code in this repository is licensed under the [Apache License 2.0](LICENSE), matching the original HaMLET code. Copyright 2026 sechan9999. The NLM datasets keep their own terms.
