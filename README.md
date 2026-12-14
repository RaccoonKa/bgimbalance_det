# Heavy-Detection — Industrial Defect Detection Under Extreme Background Imbalance

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-MVTec%20AD-F5C542)](https://www.mvtec.com/company/research/datasets/mvtec-ad)
[![License: MIT](https://img.shields.io/badge/License-MIT-F5C542.svg)](LICENSE)

A modular **PyTorch** object detection pipeline for localizing rare industrial defects on a realistic conveyor stream (**95% defect-free background frames, 5% defective frames**), built on the **MVTec AD** benchmark.

Rather than optimizing standard `mAP` in isolation, this project focuses on **controlling False Positives on empty frames** through:
- exact **95% / 5%** per-batch imbalance simulation (`ConveyorBatchSampler`) with an optional **50% / 50%** balanced generator;
- validation-driven **confidence threshold calibration** ($\tau^*$) under a strict `Empty-Frame FPR ≤ 5%` budget;
- head-to-head benchmarking of two-stage (`Faster R-CNN`) and one-stage (`RetinaNet` with **Focal Loss**) architectures.

---

## Key Features

- **MVTec AD Mask-to-Box Parser (`src/dataset.py`):** Automatically extracts tight bounding boxes from pixel-level `ground_truth/` masks via 8-connected components (`scipy.ndimage.label`), preserving empty normal frames (`[]`) and performing leak-free stratified splits across all 15 categories (`5,354` images, `1,888` GT defect boxes).
- **Conveyor Batch Generator (`ConveyorBatchSampler`):** Enforces exact **95% normal / 5% anomaly** ratios inside every training mini-batch (plus a 50/50 balanced subset builder for comparative experiments).
- **Unified Detector Interface (`src/model.py`):** Supports `fasterrcnn_resnet50_v2`, `fasterrcnn_mobilenet`, and `retinanet_resnet50_v2` behind a single `DefectDetector` wrapper with dynamic threshold control.
- **Calibration & Error Auditing (`src/engine.py`):** Computes box-level `mAP@0.5`, `Box F1`, frame-level `Precision`, `Recall`, `F1`, `ROC-AUC`, and `Empty-Frame FPR`, automatically selects $\tau^*$, and isolates `FP` / `FN` frames for inspection.
- **Minimalist Dark Visualization (`src/visualizer.py`):** Frameless dark theme (`#0B0E14` background, luminous gold `#F5C542` GT boxes & highlights, pure white `#FFFFFF` predictions, `SSF Breakthrough` typography) with auto-export to `results/figures/`.

---

## 3-Model Benchmark Results (95/5 Conveyor Test Set)

All three architectures were trained for 12 epochs at `512×512` resolution on an NVIDIA RTX 4060 Laptop GPU (`max_empty_fpr=0.05`) and evaluated on the identical held-out **`test_conveyor`** split (`818` empty normal frames + `43` defective frames):

| Model | Type | Params | mAP@0.5 | Box F1 | Frame Precision | Frame Recall | Frame F1 | ROC-AUC | Empty-Frame FPR (FP / 818) | FN | Calibrated $\tau^*$ | Speed (FPS) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Faster R-CNN ResNet-50 V2** | Two-stage (CE) | 43.26M | 0.4534 | 0.5424 | 0.8750 | 0.6512 | 0.7467 | 0.8786 | 0.49% (4) | 15 | 0.275 | 18.4 |
| **Faster R-CNN MobileNet V3** | Two-stage light | **18.95M** | 0.4811 | 0.5714 | **0.9688** | **0.7209** | **0.8267** | 0.9073 | **0.12% (1)** | **12** | 0.250 | **69.4** |
| **RetinaNet ResNet-50 V2** | One-stage (**Focal Loss**) | 36.35M | **0.5597** | **0.5865** | **0.9688** | **0.7209** | **0.8267** | **0.9370** | **0.12% (1)** | **12** | 0.150 | 48.5 |

![3-Model Metrics Comparison](results/figures/comparison_3models_metrics.png)

### Key Findings
1. **RetinaNet ResNet-50 FPN V2 (Focal Loss)** achieves the strongest localization and ranking quality (`mAP@0.5 = 0.5597`, `Box F1 = 0.5865`, `ROC-AUC = 0.9370`), triggering only **1 false alarm across 818 empty frames (`0.12% FPR`)** at `48.5 FPS`. Focal Loss down-weights easy background negatives that dominate 95/5 conveyor batches.
2. **Faster R-CNN MobileNet V3 Large FPN** is the speed and compactness winner (**`69.4 FPS`**, `14.42 ms/frame`, `18.95M` parameters), matching RetinaNet on frame-level detection (`Frame F1 = 0.8267`, `0.12% FPR`) while outperforming the heavier ResNet-50 Faster R-CNN due to lower overfitting on rare defects.
3. **Faster R-CNN ResNet-50 FPN V2** trails both models (`mAP@0.5 = 0.4534`, `Frame F1 = 0.7467`, `4 FP`, `15 FN`, `18.4 FPS`), as its heavy two-stage Cross-Entropy head overfits faster under severe 95/5 positive scarcity.

---

## Project Structure

```text
Heavy-Detection/
├── assets/
│   └── fonts/                  # SSF Breakthrough typeface (.ttf)
├── data/
│   └── mvtec_ad/               # MVTec AD dataset (15 categories, not tracked)
├── results/
│   ├── figures/                # Saved evaluation & comparison plots (.png)
│   ├── metrics/                # Training histories & benchmark summaries (.csv, .json)
│   └── models/                 # Trained model checkpoints (.pt, ignored in git)
├── src/
│   ├── __init__.py
│   ├── dataset.py              # MVTec AD parser, mask-to-bbox, 95/5 & 50/50 samplers
│   ├── model.py                # DefectDetector (Faster R-CNN, MobileNetV3, RetinaNet)
│   ├── engine.py               # train_one_epoch, evaluate, threshold calibration, fit
│   └── visualizer.py           # Minimalist dark/gold/white plotting utilities
├── main.ipynb                  # End-to-end presentation notebook (EDA -> 3-model comparison)
├── requirements.txt            # Python dependencies
└── LICENSE                     # MIT License
```

---

## Quick Start

### 1. Set Up Environment

```bash
python -m venv .venv
source .venv/bin/activate      # Linux / macOS
# .venv\Scripts\activate       # Windows

pip install -r requirements.txt
```

### 2. Prepare MVTec AD Dataset

Download the [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) dataset and extract it into `data/mvtec_ad/` (both direct `data/mvtec_ad/<category>` and nested `data/mvtec_ad/mvtech_anomaly_detection/<category>` layouts are automatically resolved).

### 3. Run the Notebook

Open [`main.ipynb`](main.ipynb) in Jupyter or VS Code and run the cells sequentially to:
1. inspect dataset statistics and the **95% / 5%** class imbalance (EDA);
2. train or load checkpoints for all three architectures;
3. calibrate confidence thresholds ($\tau^*$) and audit `FP` / `FN` failures;
4. reproduce the full 3-model benchmark tables and comparison plots.

---

## License

This codebase is released under the **MIT License** — see [LICENSE](LICENSE) for details.

> **Note:** The **MVTec AD** dataset is distributed by MVTec Software GmbH under the **CC BY-NC-SA 4.0** license (non-commercial research and educational use only).
