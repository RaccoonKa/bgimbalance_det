# Heavy-Detection — Детекция дефектов в условиях сильного дисбаланса фона

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-MVTec%20AD-F5C542)](https://www.mvtec.com/company/research/datasets/mvtec-ad)
[![License: MIT](https://img.shields.io/badge/License-MIT-F5C542.svg)](LICENSE)

Модульный ML-пайплайн на **PyTorch** для обнаружения и локализации редких промышленных дефектов в условиях, приближенных к реальному конвейеру: **95% пустых (нормальных) кадров и 5% кадров с аномалиями** на базе датасета **MVTec AD**.

Главная инженерная цель проекта — не просто максимизировать `mAP@0.5`, а **минимизировать ложные срабатывания (False Positives) на пустых кадрах** за счет:
- точного воспроизведения дисбаланса **95/5** на уровне каждого батча (`ConveyorBatchSampler`);
- автоматической **калибровки порога уверенности** ($\tau^*$) на валидации под жесткий бюджет `Empty-Frame FPR ≤ 5%`;
- сравнительного анализа двухстадийных (`Faster R-CNN`) и одностадийных (`RetinaNet` с **Focal Loss**) архитектур.

---

## Ключевые возможности

- **Парсинг MVTec AD в формат Object Detection:** автоматическое извлечение bounding boxes из попиксельных масок `ground_truth/` через 8-связные компоненты (`scipy.ndimage.label`) с сохранением пустых кадров (`[]`) без утечки данных между сплитами.
- **Имитация реального конвейера (`ConveyorBatchSampler`):** гарантированное соотношение **95% норма / 5% дефект** (а также режим **50/50** для сравнительных экспериментов) внутри каждого батча.
- **Единый класс детектора (`DefectDetector`):** поддержка `fasterrcnn_resnet50_v2`, `fasterrcnn_mobilenet` и `retinanet_resnet50_v2` с гибким управлением порогом уверенности.
- **Калибровка порога и аудит ошибок:** расчет `mAP@0.5`, `Box F1`, `Frame F1`, `ROC-AUC`, `Empty-Frame FPR`, автоматический подбор $\tau^*$ и отбор примеров `FP`/`FN` для ручной интерпретации.
- **Минималистичная визуализация:** темная бескаркасная тема (`dark_background`, frameless spines, акценты в золотом `#F5C542` и белом `#FFFFFF`, кастомный шрифт `SSF Breakthrough`) с автосохранением в `results/figures/`.

---

## Результаты сравнения трех архитектур (тест 95/5)

Все модели обучены на 12 эпохах при разрешении `512×512` (RTX 4060 Laptop GPU) и оценены на отложенной конвейерной выборке **`test_conveyor`** (`818` пустых кадров и `43` кадра с дефектами, `95% / 5%`):

| Модель | Тип | Параметры | mAP@0.5 | Box F1 | Frame Precision | Frame Recall | Frame F1 | ROC-AUC | Empty-Frame FPR (FP / 818) | FN | Порог $\tau^*$ | Скорость (FPS) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Faster R-CNN ResNet-50 V2** | Two-stage (CE) | 43.26M | 0.4534 | 0.5424 | 0.8750 | 0.6512 | 0.7467 | 0.8786 | 0.49% (4) | 15 | 0.275 | 18.4 |
| **Faster R-CNN MobileNet V3** | Two-stage light | **18.95M** | 0.4811 | 0.5714 | **0.9688** | **0.7209** | **0.8267** | 0.9073 | **0.12% (1)** | **12** | 0.250 | **69.4** |
| **RetinaNet ResNet-50 V2** | One-stage (**Focal Loss**) | 36.35M | **0.5597** | **0.5865** | **0.9688** | **0.7209** | **0.8267** | **0.9370** | **0.12% (1)** | **12** | 0.150 | 48.5 |

### Основные выводы
1. **RetinaNet ResNet-50 FPN V2 (Focal Loss)** — лучшая модель по качеству локализации и ранжирования (`mAP@0.5 = 0.5597`, `ROC-AUC = 0.9370`), обеспечивающая всего **1 ложную тревогу на 818 пустых кадров (`0.12%`)** при `48.5 FPS`.
2. **Faster R-CNN MobileNet V3 Large FPN** — лидер по скорости (**`69.4 FPS`**, `14.42 мс/кадр`) и компактности (`18.95M` параметров), не уступающий RetinaNet в кадровой классификации (`Frame F1 = 0.8267`).
3. **Faster R-CNN ResNet-50 FPN V2** показала худшую устойчивость к дисбалансу 95/5 без Focal Loss (`mAP@0.5 = 0.4534`, `4 FP`, `15 FN`, `18.4 FPS`).

---

## Структура проекта

```text
Heavy-Detection/
├── assets/
│   └── fonts/                  # Шрифты SSF Breakthrough (.ttf)
├── data/
│   └── mvtec_ad/               # Исходный датасет MVTec AD (15 категорий)
├── results/
│   ├── figures/                # Автосохраняемые графики (.png)
│   ├── metrics/                # Логи обучения, сводки и таблицы (.csv, .json)
│   └── models/                 # Чекпоинты обученных моделей (.pt)
├── src/
│   ├── __init__.py
│   ├── dataset.py              # Парсер MVTec AD, маски -> bbox, сэмплеры 95/5 и 50/50
│   ├── model.py                # DefectDetector (Faster R-CNN, MobileNetV3, RetinaNet)
│   ├── engine.py               # train_one_epoch, evaluate, калибровка порога, fit
│   └── visualizer.py           # Темная минималистичная графика (EDA, кривые, CM, боксы)
├── main.ipynb                  # Презентационный ноутбук (EDA -> обучение -> сравнение 3 моделей)
├── requirements.txt            # Зависимости проекта
└── LICENSE                     # Лицензия MIT
```

---

## Быстрый старт

### 1. Установка окружения

```bash
python -m venv .venv
source .venv/bin/activate      # Linux / macOS
# .venv\Scripts\activate       # Windows

pip install -r requirements.txt
```

### 2. Подготовка датасета MVTec AD

Скачайте архив [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) и распакуйте категории в `data/mvtec_ad/` (поддерживается как прямая структура `data/mvtec_ad/<category>`, так и вложенная `data/mvtec_ad/mvtech_anomaly_detection/<category>`).

### 3. Запуск экспериментов

Откройте [`main.ipynb`](main.ipynb) в Jupyter / VS Code и последовательно выполните ячейки для:
1. разведочного анализа данных (EDA) и проверки дисбаланса **95% / 5%**;
2. обучения или загрузки чекпоинтов (`Faster R-CNN ResNet-50 V2`, `Faster R-CNN MobileNet V3`, `RetinaNet ResNet-50 V2`);
3. калибровки порога уверенности $\tau^*$ и анализа ошибок (`FP` / `FN`);
4. построения сводного сравнения всех трех архитектур.

---

## Лицензия

Программный код проекта распространяется под лицензией **MIT** — подробности см. в файле [LICENSE](LICENSE).

> **Примечание:** Сам датасет **MVTec AD** распространяется правообладателями по лицензии **CC BY-NC-SA 4.0** (только для некоммерческого и исследовательского использования).
