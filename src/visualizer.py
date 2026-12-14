"""Minimalist dark-themed visualization utilities with gold/white highlights."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

if not os.environ.get("MPLCONFIGDIR"):
    default_mpl_dir = Path.home() / ".config" / "matplotlib"
    if not os.access(default_mpl_dir.parent, os.W_OK):
        os.environ["MPLCONFIGDIR"] = str(
            Path(tempfile.gettempdir()) / "matplotlib_cache"
        )

import matplotlib
import matplotlib.font_manager as fm
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from PIL import Image


PALETTE: Dict[str, str] = {
    "bg": "#0B0E14",
    "surface": "#121722",
    "white": "#FFFFFF",
    "gold": "#F5C542",
    "gold_soft": "#B89330",
    "muted": "#94A3B8",
    "grid": "#1E2534",
}

DEFAULT_FIGURES_DIR = Path("results/figures")
DEFAULT_FONT_PATH = Path("assets/fonts/SSFBreakthrough-Regular.ttf")


def _resolve_font_path(font_path: Optional[str | Path] = None) -> Optional[Path]:
    """Locate `SSFBreakthrough-Regular.ttf` in common project or system paths."""
    candidates: List[Path] = []
    if font_path is not None:
        candidates.append(Path(font_path))
    candidates.extend(
        [
            DEFAULT_FONT_PATH,
            Path("fonts/SSFBreakthrough-Regular.ttf"),
            Path("SSFBreakthrough-Regular.ttf"),
            Path.home() / ".local" / "share" / "fonts" / "SSFBreakthrough-Regular.ttf",
            Path("/usr/share/fonts/truetype/SSFBreakthrough-Regular.ttf"),
        ]
    )
    for path in candidates:
        if path.is_file():
            return path
    return None


def configure_matplotlib_style(
    font_path: Optional[str | Path] = None,
    base_font_size: int = 10,
) -> Optional[str]:
    plt.style.use("dark_background")

    loaded_family: Optional[str] = None
    resolved_font = _resolve_font_path(font_path)
    if resolved_font is not None:
        fm.fontManager.addfont(str(resolved_font))
        prop = fm.FontProperties(fname=str(resolved_font))
        loaded_family = prop.get_name()

    font_stack = [
        f for f in [loaded_family, "SSF Breakthrough", "Noto Sans", "DejaVu Sans"] if f
    ]

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": font_stack,
            "font.size": base_font_size,
            "axes.titlesize": base_font_size + 2,
            "axes.titleweight": "semibold",
            "axes.titlepad": 12,
            "axes.labelsize": base_font_size,
            "axes.labelcolor": PALETTE["muted"],
            "axes.edgecolor": PALETTE["grid"],
            "axes.facecolor": PALETTE["bg"],
            "axes.linewidth": 0.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.45,
            "figure.facecolor": PALETTE["bg"],
            "figure.edgecolor": PALETTE["bg"],
            "figure.dpi": 130,
            "savefig.facecolor": PALETTE["bg"],
            "savefig.edgecolor": PALETTE["bg"],
            "savefig.dpi": 220,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.25,
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "text.color": PALETTE["white"],
            "legend.frameon": False,
            "legend.fontsize": base_font_size - 1,
        }
    )
    return loaded_family


def _style_frameless_axes(ax: Axes, show_grid: bool = True) -> None:
    """Apply clean frameless styling and subtle horizontal grid to an Axes."""
    ax.set_facecolor(PALETTE["bg"])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, colors=PALETTE["muted"])
    ax.grid(show_grid, color=PALETTE["grid"], linestyle="--", linewidth=0.6, alpha=0.45)
    ax.set_axisbelow(True)


def _save_figure(fig: Figure, save_dir: str | Path, filename: str) -> Path:
    """Save figure into `save_dir` (e.g. `results/figures/`) using project styling."""
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename
    fig.savefig(
        out_path, facecolor=PALETTE["bg"], edgecolor=PALETTE["bg"], bbox_inches="tight"
    )
    return out_path


def _smooth_series(values: Sequence[float], alpha: float = 0.35) -> np.ndarray:
    """Apply exponential moving average smoothing for clean loss/mAP presentation."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) <= 2 or alpha <= 0.0:
        return arr
    smoothed = np.empty_like(arr)
    smoothed[0] = arr[0]
    for i in range(1, len(arr)):
        smoothed[i] = alpha * arr[i] + (1.0 - alpha) * smoothed[i - 1]
    return smoothed


def plot_eda_samples(
    records_df: pd.DataFrame,
    n_normal: int = 4,
    n_anomaly: int = 4,
    save_dir: str | Path = DEFAULT_FIGURES_DIR,
    filename: str = "eda_samples.png",
    seed: int = 42,
) -> Tuple[Figure, Path]:
    normal_pool = records_df[records_df["is_anomaly"] == 0]
    anomaly_pool = records_df[records_df["is_anomaly"] == 1]

    normal_samples = normal_pool.sample(
        n=min(n_normal, len(normal_pool)), random_state=seed
    )
    anomaly_samples = anomaly_pool.sample(
        n=min(n_anomaly, len(anomaly_pool)), random_state=seed
    )

    cols = max(len(normal_samples), len(anomaly_samples), 1)
    fig, axes = plt.subplots(2, cols, figsize=(3.4 * cols, 6.8))
    if cols == 1:
        axes = np.asarray(axes).reshape(2, 1)

    for col in range(cols):
        ax_norm = axes[0, col]
        ax_norm.set_axis_off()
        if col < len(normal_samples):
            row = normal_samples.iloc[col]
            with Image.open(row["image_path"]) as img:
                ax_norm.imshow(img.convert("RGB"))
            ax_norm.set_title(
                f"Норма · {row['category']}",
                color=PALETTE["white"],
                fontsize=10,
                pad=8,
            )

        ax_anom = axes[1, col]
        ax_anom.set_axis_off()
        if col < len(anomaly_samples):
            row = anomaly_samples.iloc[col]
            with Image.open(row["image_path"]) as img:
                rgb = img.convert("RGB")
                ax_anom.imshow(rgb)
            for box in row["boxes"]:
                x1, y1, x2, y2 = box
                rect = patches.Rectangle(
                    (x1, y1),
                    x2 - x1,
                    y2 - y1,
                    linewidth=2.0,
                    edgecolor=PALETTE["gold"],
                    facecolor="none",
                )
                ax_anom.add_patch(rect)
            ax_anom.set_title(
                f"Дефект · {row['category']} ({row['defect_type']})",
                color=PALETTE["gold"],
                fontsize=10,
                pad=8,
            )

    fig.suptitle(
        "Примеры кадров конвейера: норма (верх) vs дефекты с GT-боксами (низ)",
        color=PALETTE["white"],
        fontsize=13,
        fontweight="semibold",
        y=1.02,
    )
    fig.tight_layout(h_pad=2.0, w_pad=1.2)
    saved = _save_figure(fig, save_dir, filename)
    return fig, saved


def plot_class_imbalance(
    imbalanced_df: pd.DataFrame,
    balanced_df: Optional[pd.DataFrame] = None,
    save_dir: str | Path = DEFAULT_FIGURES_DIR,
    filename: str = "eda_class_imbalance.png",
) -> Tuple[Figure, Path]:
    """Visualize the 95% normal vs 5% anomaly conveyor imbalance with a donut chart.

    Optionally compares the imbalanced distribution alongside category defect counts.

    Args:
        imbalanced_df: DataFrame representing the 95/5 conveyor split.
        balanced_df: Optional 50/50 comparative split DataFrame.
        save_dir: Directory where the chart is saved.
        filename: Output filename.

    Returns:
        Tuple of `(figure, saved_path)`.
    """
    n_norm = int((imbalanced_df["is_anomaly"] == 0).sum())
    n_anom = int((imbalanced_df["is_anomaly"] == 1).sum())

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2))
    ax_pie, ax_bar = axes

    _style_frameless_axes(ax_pie, show_grid=False)
    wedges, texts, autotexts = ax_pie.pie(
        [n_norm, n_anom],
        labels=[f"Фон / Норма\n({n_norm})", f"Аномалии / Дефекты\n({n_anom})"],
        colors=[PALETTE["surface"], PALETTE["gold"]],
        autopct="%1.1f%%",
        startangle=140,
        pctdistance=0.78,
        explode=(0.0, 0.08),
        wedgeprops={"width": 0.42, "edgecolor": PALETTE["white"], "linewidth": 1.4},
        textprops={"color": PALETTE["white"], "fontsize": 10},
    )
    autotexts[0].set_color(PALETTE["white"])
    autotexts[1].set_color(PALETTE["bg"])
    autotexts[1].set_fontweight("bold")
    ax_pie.text(
        0.0,
        0.0,
        f"{100.0 * n_norm / max(1, n_norm + n_anom):.1f}%\nvs\n{100.0 * n_anom / max(1, n_norm + n_anom):.1f}%",
        ha="center",
        va="center",
        color=PALETTE["white"],
        fontsize=12,
        fontweight="bold",
    )
    ax_pie.set_title(
        "Дисбаланс кадров конвейера (95% фон / 5% дефект)", color=PALETTE["white"]
    )

    _style_frameless_axes(ax_bar, show_grid=True)
    cat_summary = (
        imbalanced_df.groupby("category")["is_anomaly"]
        .agg(
            normal=lambda s: int((s == 0).sum()), anomaly=lambda s: int((s == 1).sum())
        )
        .sort_values("normal", ascending=True)
    )
    y_pos = np.arange(len(cat_summary))
    ax_bar.barh(
        y_pos,
        cat_summary["normal"],
        color=PALETTE["white"],
        alpha=0.88,
        height=0.62,
        label="Норма (фон)",
    )
    ax_bar.barh(
        y_pos,
        cat_summary["anomaly"],
        left=cat_summary["normal"],
        color=PALETTE["gold"],
        height=0.62,
        label="Дефекты",
    )
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(
        cat_summary.index.tolist(), color=PALETTE["muted"], fontsize=9
    )
    ax_bar.set_xlabel("Количество изображений")
    title_suffix = ""
    if balanced_df is not None:
        title_suffix = f" (50/50 база: {len(balanced_df)} кадров)"
    ax_bar.set_title(
        f"Распределение по категориям MVTec AD{title_suffix}", color=PALETTE["white"]
    )
    ax_bar.legend(loc="lower right")

    fig.tight_layout(w_pad=3.0)
    saved = _save_figure(fig, save_dir, filename)
    return fig, saved


def plot_training_curves(
    histories: Dict[str, pd.DataFrame],
    save_dir: str | Path = DEFAULT_FIGURES_DIR,
    filename: str = "training_curves.png",
) -> Tuple[Figure, Path]:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    ax_loss, ax_map = axes
    _style_frameless_axes(ax_loss)
    _style_frameless_axes(ax_map)

    line_colors = [PALETTE["gold"], PALETTE["white"], PALETTE["muted"]]
    for idx, (label, hist_df) in enumerate(histories.items()):
        color = line_colors[idx % len(line_colors)]
        epochs = hist_df["epoch"].to_numpy()
        raw_loss = hist_df["train_loss"].to_numpy()
        smooth_loss = _smooth_series(raw_loss, alpha=0.5)
        raw_map = hist_df["val_map50"].to_numpy()
        smooth_map = _smooth_series(raw_map, alpha=0.5)

        ax_loss.plot(epochs, raw_loss, color=color, alpha=0.25, linewidth=1.2)
        ax_loss.plot(
            epochs,
            smooth_loss,
            color=color,
            linewidth=2.4,
            marker="o",
            markersize=4,
            label=label,
        )

        ax_map.plot(epochs, raw_map, color=color, alpha=0.25, linewidth=1.2)
        ax_map.plot(
            epochs,
            smooth_map,
            color=color,
            linewidth=2.4,
            marker="o",
            markersize=4,
            label=label,
        )

    ax_loss.set_title("Кривая функции потерь (Training Loss)", color=PALETTE["white"])
    ax_loss.set_xlabel("Эпоха")
    ax_loss.set_ylabel("Total Loss")
    ax_loss.legend(loc="upper right")

    ax_map.set_title(
        "Качество детекции на валидации (Validation mAP@0.5)", color=PALETTE["white"]
    )
    ax_map.set_xlabel("Эпоха")
    ax_map.set_ylabel("mAP@0.5")
    ax_map.set_ylim(0.0, 1.02)
    ax_map.legend(loc="lower right")

    fig.tight_layout(w_pad=3.0)
    saved = _save_figure(fig, save_dir, filename)
    return fig, saved


def plot_threshold_calibration(
    sweep_df: pd.DataFrame,
    best_threshold: float,
    experiment_label: str = "95/5 Конвейер",
    save_dir: str | Path = DEFAULT_FIGURES_DIR,
    filename: str = "threshold_calibration.png",
) -> Tuple[Figure, Path]:
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    _style_frameless_axes(ax)

    thresh = sweep_df["threshold"].to_numpy()
    ax.plot(
        thresh,
        sweep_df["empty_frame_fpr"].to_numpy(),
        color=PALETTE["white"],
        linewidth=2.2,
        linestyle="-",
        label="Empty-Frame FPR (ложные срабатывания на фоне)",
    )
    ax.plot(
        thresh,
        sweep_df["frame_f1"].to_numpy(),
        color=PALETTE["gold"],
        linewidth=2.4,
        label="Frame F1-score",
    )
    ax.plot(
        thresh,
        sweep_df["frame_recall"].to_numpy(),
        color=PALETTE["muted"],
        linewidth=1.6,
        linestyle=":",
        label="Frame Recall (полнота дефектов)",
    )

    ax.axvline(
        best_threshold,
        color=PALETTE["gold"],
        linestyle="--",
        linewidth=1.8,
        label=f"Калиброванный порог τ* = {best_threshold:.2f}",
    )
    ax.set_title(
        f"Калибровка порога уверенности ({experiment_label})", color=PALETTE["white"]
    )
    ax.set_xlabel("Порог уверенности (Confidence Threshold)")
    ax.set_ylabel("Значение метрики")
    ax.set_xlim(float(thresh.min()), float(thresh.max()))
    ax.set_ylim(-0.02, 1.05)
    ax.legend(loc="best")

    fig.tight_layout()
    saved = _save_figure(fig, save_dir, filename)
    return fig, saved


def plot_confidence_distributions(
    records_by_model: Dict[str, Sequence[Dict[str, Any]]],
    thresholds: Optional[Dict[str, float]] = None,
    save_dir: str | Path = DEFAULT_FIGURES_DIR,
    filename: str = "confidence_distributions.png",
) -> Tuple[Figure, Path]:
    n_models = len(records_by_model)
    fig, axes = plt.subplots(1, n_models, figsize=(6.6 * n_models, 4.8), squeeze=False)

    bins = np.linspace(0.0, 1.0, 26)
    for col, (title, records) in enumerate(records_by_model.items()):
        ax = axes[0, col]
        _style_frameless_axes(ax)

        norm_scores = [
            rec["max_score"] for rec in records if int(rec["is_anomaly"]) == 0
        ]
        anom_scores = [
            rec["max_score"] for rec in records if int(rec["is_anomaly"]) == 1
        ]

        ax.hist(
            norm_scores,
            bins=bins,
            density=True,
            color=PALETTE["white"],
            alpha=0.35,
            edgecolor=PALETTE["white"],
            linewidth=1.0,
            label=f"Пустые кадры (n={len(norm_scores)})",
        )
        ax.hist(
            anom_scores,
            bins=bins,
            density=True,
            color=PALETTE["gold"],
            alpha=0.45,
            edgecolor=PALETTE["gold"],
            linewidth=1.2,
            label=f"Кадры с дефектами (n={len(anom_scores)})",
        )

        if thresholds and title in thresholds:
            tau = thresholds[title]
            ax.axvline(
                tau,
                color=PALETTE["gold"],
                linestyle="--",
                linewidth=2.0,
                label=f"Порог τ* = {tau:.2f}",
            )

        ax.set_title(f"Сепарация уверенности: {title}", color=PALETTE["white"])
        ax.set_xlabel("Максимальная уверенность (max confidence score)")
        ax.set_ylabel("Плотность")
        ax.set_xlim(0.0, 1.0)
        ax.legend(loc="upper center")

    fig.tight_layout(w_pad=2.8)
    saved = _save_figure(fig, save_dir, filename)
    return fig, saved


def plot_confusion_matrix(
    metrics_by_model: Dict[str, Dict[str, Any]],
    save_dir: str | Path = DEFAULT_FIGURES_DIR,
    filename: str = "confusion_matrices.png",
) -> Tuple[Figure, Path]:
    n_models = len(metrics_by_model)
    fig, axes = plt.subplots(1, n_models, figsize=(5.2 * n_models, 4.6), squeeze=False)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "dark_gold", [PALETTE["bg"], PALETTE["surface"], PALETTE["gold"]]
    )

    class_names = ["Норма (Фон)", "Дефект"]
    for col, (title, m) in enumerate(metrics_by_model.items()):
        ax = axes[0, col]
        _style_frameless_axes(ax, show_grid=False)

        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], dtype=np.int64)
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        cm_pct = cm / row_sums * 100.0

        annot = np.array(
            [[f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)" for j in range(2)] for i in range(2)]
        )
        sns.heatmap(
            cm_pct,
            annot=annot,
            fmt="",
            cmap=cmap,
            cbar=False,
            vmin=0.0,
            vmax=100.0,
            xticklabels=class_names,
            yticklabels=class_names,
            linewidths=1.5,
            linecolor=PALETTE["bg"],
            annot_kws={
                "color": PALETTE["white"],
                "fontsize": 11,
                "fontweight": "semibold",
            },
            ax=ax,
        )
        ax.set_xlabel("Предсказание модели", color=PALETTE["muted"])
        ax.set_ylabel("Истинный класс", color=PALETTE["muted"])
        ax.set_title(
            f"{title}\n(τ={m['score_thresh']:.2f} | FPR={m['empty_frame_fpr'] * 100:.1f}%)",
            color=PALETTE["white"],
            fontsize=11,
        )

    fig.tight_layout(w_pad=3.0)
    saved = _save_figure(fig, save_dir, filename)
    return fig, saved


def _render_box_grid(
    dataset: Any,
    records: Sequence[Dict[str, Any]],
    indices: Sequence[int],
    score_thresh: float,
    title: str,
    save_dir: str | Path,
    filename: str,
    cols: int = 4,
    empty_message: str = "Примеры отсутствуют",
) -> Tuple[Figure, Path]:
    """Internal helper rendering images with gold GT boxes and white predicted boxes."""
    chosen = list(indices)
    if not chosen:
        fig, ax = plt.subplots(figsize=(8.0, 2.8))
        _style_frameless_axes(ax, show_grid=False)
        ax.set_axis_off()
        ax.text(
            0.5,
            0.5,
            empty_message,
            ha="center",
            va="center",
            color=PALETTE["gold"],
            fontsize=12,
        )
        ax.set_title(title, color=PALETTE["white"])
        saved = _save_figure(fig, save_dir, filename)
        return fig, saved

    rows = int(np.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(
        rows, cols, figsize=(3.6 * cols, 3.6 * rows), squeeze=False
    )

    for slot in range(rows * cols):
        ax = axes[slot // cols, slot % cols]
        ax.set_axis_off()
        if slot >= len(chosen):
            continue

        rec_idx = chosen[slot]
        img_tensor, _ = dataset[rec_idx]
        rec = records[rec_idx]
        img_np = np.clip(img_tensor.permute(1, 2, 0).cpu().numpy(), 0.0, 1.0)
        ax.imshow(img_np)

        # Ground-truth boxes in luminous gold
        for gt_box in rec["gt_boxes"]:
            x1, y1, x2, y2 = gt_box.tolist()
            ax.add_patch(
                patches.Rectangle(
                    (x1, y1),
                    x2 - x1,
                    y2 - y1,
                    linewidth=2.2,
                    edgecolor=PALETTE["gold"],
                    facecolor="none",
                    linestyle="-",
                )
            )

        # Predicted boxes above threshold in pure white
        keep = rec["pred_scores"] >= score_thresh
        pred_boxes = rec["pred_boxes"][keep]
        pred_scores = rec["pred_scores"][keep]
        for p_box, p_score in zip(pred_boxes, pred_scores):
            x1, y1, x2, y2 = p_box.tolist()
            ax.add_patch(
                patches.Rectangle(
                    (x1, y1),
                    x2 - x1,
                    y2 - y1,
                    linewidth=1.8,
                    edgecolor=PALETTE["white"],
                    facecolor="none",
                    linestyle="--",
                )
            )
            ax.text(
                x1,
                max(6.0, y1 - 4.0),
                f"{float(p_score):.2f}",
                color=PALETTE["bg"],
                fontsize=8,
                fontweight="bold",
                bbox={
                    "facecolor": PALETTE["white"],
                    "edgecolor": "none",
                    "pad": 1.2,
                    "alpha": 0.9,
                },
            )

        cat = dataset.records.iloc[rec_idx]["category"]
        defect = dataset.records.iloc[rec_idx]["defect_type"]
        is_anom = int(rec["is_anomaly"])
        has_pred = int(pred_boxes.shape[0] > 0)
        if is_anom == 1 and has_pred == 1:
            tag, tag_color = "TP", PALETTE["gold"]
        elif is_anom == 0 and has_pred == 1:
            tag, tag_color = "FP (ложная)", PALETTE["white"]
        elif is_anom == 1 and has_pred == 0:
            tag, tag_color = "FN (пропуск)", PALETTE["gold"]
        else:
            tag, tag_color = "TN (чистый фон)", PALETTE["muted"]

        ax.set_title(f"[{tag}] {cat} · {defect}", color=tag_color, fontsize=9, pad=6)

    legend_handles = [
        patches.Patch(
            edgecolor=PALETTE["gold"],
            facecolor="none",
            linewidth=2.0,
            label="GT бокс (истина — золото)",
        ),
        patches.Patch(
            edgecolor=PALETTE["white"],
            facecolor="none",
            linewidth=1.8,
            linestyle="--",
            label="Pred бокс (модель — белый)",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.99),
    )
    fig.suptitle(
        title, color=PALETTE["white"], fontsize=13, fontweight="semibold", y=1.04
    )
    fig.tight_layout(h_pad=1.6, w_pad=1.0)
    saved = _save_figure(fig, save_dir, filename)
    return fig, saved


def plot_detection_grid(
    dataset: Any,
    eval_result: Dict[str, Any],
    max_items: int = 8,
    cols: int = 4,
    save_dir: str | Path = DEFAULT_FIGURES_DIR,
    filename: str = "inference_detections.png",
) -> Tuple[Figure, Path]:
    metrics = eval_result["metrics"]
    records = eval_result["records"]
    thresh = float(eval_result["best_threshold"])

    tp_idx = metrics["tp_indices"][: max_items // 2 + (max_items % 2)]
    tn_idx = metrics["tn_indices"][: max(0, max_items - len(tp_idx))]
    chosen = tp_idx + tn_idx
    if len(chosen) < max_items:
        extras = [i for i in range(len(records)) if i not in chosen]
        chosen.extend(extras[: max_items - len(chosen)])

    return _render_box_grid(
        dataset=dataset,
        records=records,
        indices=chosen[:max_items],
        score_thresh=thresh,
        title=f"Результаты инференса на тесте (порог τ = {thresh:.2f})",
        save_dir=save_dir,
        filename=filename,
        cols=cols,
    )


def plot_error_analysis(
    dataset: Any,
    eval_result: Dict[str, Any],
    max_fp: int = 4,
    max_fn: int = 4,
    cols: int = 4,
    save_dir: str | Path = DEFAULT_FIGURES_DIR,
    filename: str = "error_analysis_fp_fn.png",
) -> Tuple[Figure, Path]:
    metrics = eval_result["metrics"]
    records = eval_result["records"]
    thresh = float(eval_result["best_threshold"])

    fp_sorted = sorted(
        metrics["fp_indices"], key=lambda i: records[i]["max_score"], reverse=True
    )[:max_fp]
    fn_sorted = sorted(metrics["fn_indices"], key=lambda i: records[i]["max_score"])[
        :max_fn
    ]
    combined = fp_sorted + fn_sorted

    return _render_box_grid(
        dataset=dataset,
        records=records,
        indices=combined,
        score_thresh=thresh,
        title=f"Анализ ошибок: False Positives (n={len(metrics['fp_indices'])}) и False Negatives (n={len(metrics['fn_indices'])})",
        save_dir=save_dir,
        filename=filename,
        cols=cols,
        empty_message="Ошибок FP и FN на тестовом наборе не обнаружено!",
    )


def plot_models_metrics_comparison(
    comparison_df: pd.DataFrame,
    save_dir: str | Path = DEFAULT_FIGURES_DIR,
    filename: str = "comparison_3models_metrics.png",
) -> Tuple[Figure, Path]:
    """Plot grouped quality metrics and empty-frame FPR comparison across models.

    Args:
        comparison_df: DataFrame with column `'model'` and metric columns
            `'mAP@0.5'`, `'box_f1'`, `'frame_f1'`, `'frame_precision'`,
            `'frame_recall'`, `'roc_auc'`, `'empty_frame_fpr'`, and optional
            `'fps'` and `'params_m'`.
        save_dir: Directory where the figure is saved.
        filename: Output image filename.

    Returns:
        Tuple of `(figure, saved_path)`.
    """
    metric_specs = [
        ("mAP@0.5", "mAP@0.5"),
        ("box_f1", "Box F1"),
        ("frame_f1", "Frame F1"),
        ("frame_precision", "Precision"),
        ("frame_recall", "Recall"),
        ("roc_auc", "ROC-AUC"),
    ]
    available_specs = [(col, lbl) for col, lbl in metric_specs if col in comparison_df.columns]

    fig, axes = plt.subplots(
        1, 2, figsize=(15.0, 5.4), gridspec_kw={"width_ratios": [1.85, 1.0]}
    )
    ax_qual, ax_fpr = axes
    _style_frameless_axes(ax_qual, show_grid=True)
    _style_frameless_axes(ax_fpr, show_grid=True)

    bar_colors = [PALETTE["gold"], PALETTE["white"], PALETTE["muted"], PALETTE["gold_soft"]]
    models = comparison_df["model"].tolist()
    n_models = len(models)
    x = np.arange(len(available_specs))
    width = 0.72 / max(1, n_models)

    for idx, model_name in enumerate(models):
        row = comparison_df.iloc[idx]
        values = [float(row[col]) for col, _ in available_specs]
        offset = (idx - (n_models - 1) / 2.0) * width
        color = bar_colors[idx % len(bar_colors)]
        bars = ax_qual.bar(
            x + offset,
            values,
            width=width * 0.9,
            color=color,
            alpha=0.92,
            label=model_name,
        )
        for bar, val in zip(bars, values):
            ax_qual.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.018,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                color=color,
                fontsize=8,
            )

    ax_qual.set_xticks(x)
    ax_qual.set_xticklabels([lbl for _, lbl in available_specs], color=PALETTE["white"], fontsize=10)
    ax_qual.set_ylim(0.0, 1.12)
    ax_qual.set_ylabel("Значение метрики")
    ax_qual.set_title("Сравнение метрик качества на тесте (95/5)", color=PALETTE["white"])
    ax_qual.legend(loc="upper left", ncol=min(3, n_models))

    y_pos = np.arange(n_models)
    fpr_pct = (comparison_df["empty_frame_fpr"].astype(float) * 100.0).to_numpy()
    fpr_colors = [bar_colors[i % len(bar_colors)] for i in range(n_models)]
    hbars = ax_fpr.barh(y_pos, fpr_pct, color=fpr_colors, alpha=0.92, height=0.52)

    max_fpr_val = max(float(np.max(fpr_pct)) if len(fpr_pct) else 1.0, 1.0)
    ax_fpr.set_xlim(0.0, max(5.8, max_fpr_val * 1.45))
    ax_fpr.axvline(
        5.0,
        color=PALETTE["gold"],
        linestyle="--",
        linewidth=1.5,
        label="Лимит FPR (5.0%)",
    )
    for idx, (bar, val) in enumerate(zip(hbars, fpr_pct)):
        row = comparison_df.iloc[idx]
        extra_parts: List[str] = [f"{val:.2f}%"]
        if "fps" in comparison_df.columns and pd.notna(row["fps"]):
            extra_parts.append(f"{float(row['fps']):.1f} FPS")
        if "params_m" in comparison_df.columns and pd.notna(row["params_m"]):
            extra_parts.append(f"{float(row['params_m']):.1f}M")
        ax_fpr.text(
            val + 0.12,
            bar.get_y() + bar.get_height() / 2.0,
            " · ".join(extra_parts),
            ha="left",
            va="center",
            color=PALETTE["white"],
            fontsize=9,
        )

    ax_fpr.set_yticks(y_pos)
    ax_fpr.set_yticklabels(models, color=PALETTE["white"], fontsize=9)
    ax_fpr.invert_yaxis()
    ax_fpr.set_xlabel("Empty-Frame FPR (%) — меньше лучше")
    ax_fpr.set_title("Ложные тревоги на пустом фоне и скорость", color=PALETTE["white"])
    ax_fpr.legend(loc="lower right")

    fig.tight_layout(w_pad=3.2)
    saved = _save_figure(fig, save_dir, filename)
    return fig, saved

