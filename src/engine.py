"""Training, evaluation, threshold calibration, and checkpointing engine."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from torchvision.ops import box_iou
from tqdm.auto import tqdm

from src.model import DefectDetector


def train_one_epoch(
    model: DefectDetector,
    optimizer: torch.optim.Optimizer,
    dataloader: DataLoader,
    device: torch.device,
    epoch: int = 1,
    scaler: Optional[torch.amp.GradScaler] = None,
    max_grad_norm: float = 5.0,
    show_progress: bool = True,
) -> Dict[str, float]:
    model.train()
    use_amp = scaler is not None and device.type == "cuda"

    running_losses: Dict[str, float] = {}
    total_loss_sum = 0.0
    valid_batches = 0

    iterator: Iterable[Tuple[List[torch.Tensor], List[Dict[str, torch.Tensor]]]] = (
        dataloader
    )
    if show_progress:
        iterator = tqdm(dataloader, desc=f"Epoch {epoch} [Train]", leave=False)

    for images, targets in iterator:
        images_dev = [img.to(device, non_blocking=True) for img in images]
        targets_dev = [
            {
                k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                for k, v in t.items()
            }
            for t in targets
        ]

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            loss_dict = model(images_dev, targets_dev)
            total_loss = sum(loss_dict.values())

        if not torch.isfinite(total_loss):
            continue

        if use_amp and scaler is not None:
            scaler.scale(total_loss).backward()
            if max_grad_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            total_loss.backward()
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

        batch_loss = float(total_loss.detach().item())
        total_loss_sum += batch_loss
        valid_batches += 1

        for key, value in loss_dict.items():
            running_losses[key] = running_losses.get(key, 0.0) + float(
                value.detach().item()
            )

        if show_progress and hasattr(iterator, "set_postfix"):
            iterator.set_postfix(loss=f"{total_loss_sum / valid_batches:.4f}")

    if valid_batches == 0:
        return {"total_loss": float("nan")}

    metrics = {"total_loss": total_loss_sum / valid_batches}
    for key, value_sum in running_losses.items():
        metrics[key] = value_sum / valid_batches
    return metrics


@torch.no_grad()
def predict_dataset(
    model: DefectDetector,
    dataloader: DataLoader,
    device: torch.device,
    raw_score_thresh: float = 0.01,
    show_progress: bool = False,
) -> List[Dict[str, Any]]:
    model.eval()
    model.set_raw_score_threshold(raw_score_thresh)

    iterator: Iterable[Tuple[List[torch.Tensor], List[Dict[str, torch.Tensor]]]] = (
        dataloader
    )
    if show_progress:
        iterator = tqdm(dataloader, desc="Inference", leave=False)

    records: List[Dict[str, Any]] = []
    for images, targets in iterator:
        images_dev = [img.to(device, non_blocking=True) for img in images]
        outputs = model(images_dev)

        for target, output in zip(targets, outputs):
            scores = output["scores"].detach().cpu()
            boxes = output["boxes"].detach().cpu()
            labels = output["labels"].detach().cpu()
            gt_boxes = target["boxes"].detach().cpu()
            is_anomaly = (
                int(target["is_anomaly"].item())
                if "is_anomaly" in target
                else int(len(gt_boxes) > 0)
            )
            image_id = (
                int(target["image_id"].item()) if "image_id" in target else len(records)
            )
            max_score = float(scores.max().item()) if scores.numel() > 0 else 0.0

            records.append(
                {
                    "image_id": image_id,
                    "is_anomaly": is_anomaly,
                    "gt_boxes": gt_boxes,
                    "pred_boxes": boxes,
                    "pred_scores": scores,
                    "pred_labels": labels,
                    "max_score": max_score,
                }
            )
    return records


def _compute_average_precision(
    records: Sequence[Dict[str, Any]],
    iou_thresh: float = 0.5,
) -> float:
    """Compute continuous 1-class AP@IoU across all images including empty frames."""
    total_gt = sum(int(rec["gt_boxes"].shape[0]) for rec in records)
    if total_gt == 0:
        return 0.0

    all_preds: List[Tuple[float, int, torch.Tensor]] = []
    gt_matched: Dict[int, torch.Tensor] = {}

    for rec_idx, rec in enumerate(records):
        gt_boxes = rec["gt_boxes"]
        gt_matched[rec_idx] = torch.zeros((gt_boxes.shape[0],), dtype=torch.bool)
        pred_boxes = rec["pred_boxes"]
        pred_scores = rec["pred_scores"]
        for box, score in zip(pred_boxes, pred_scores):
            all_preds.append((float(score.item()), rec_idx, box))

    if not all_preds:
        return 0.0

    all_preds.sort(key=lambda item: item[0], reverse=True)
    tp = np.zeros(len(all_preds), dtype=np.float64)
    fp = np.zeros(len(all_preds), dtype=np.float64)

    for pred_i, (_, rec_idx, pred_box) in enumerate(all_preds):
        gt_boxes = records[rec_idx]["gt_boxes"]
        if gt_boxes.shape[0] == 0:
            fp[pred_i] = 1.0
            continue

        ious = box_iou(pred_box.unsqueeze(0), gt_boxes).squeeze(0)
        best_iou, best_gt_idx = torch.max(ious, dim=0)
        gt_idx = int(best_gt_idx.item())
        if float(best_iou.item()) >= iou_thresh and not bool(
            gt_matched[rec_idx][gt_idx]
        ):
            tp[pred_i] = 1.0
            gt_matched[rec_idx][gt_idx] = True
        else:
            fp[pred_i] = 1.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / float(total_gt)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return ap


def compute_detection_metrics(
    records: Sequence[Dict[str, Any]],
    score_thresh: float = 0.50,
    iou_thresh: float = 0.50,
) -> Dict[str, Any]:
    ap50 = _compute_average_precision(records, iou_thresh=iou_thresh)

    box_tp = 0
    box_fp = 0
    total_gt_boxes = 0

    frame_tp = 0
    frame_fp = 0
    frame_tn = 0
    frame_fn = 0

    fp_indices: List[int] = []
    fn_indices: List[int] = []
    tp_indices: List[int] = []
    tn_indices: List[int] = []

    y_true: List[int] = []
    y_score: List[float] = []

    for idx, rec in enumerate(records):
        gt_boxes = rec["gt_boxes"]
        is_anom = int(rec["is_anomaly"])
        y_true.append(is_anom)
        y_score.append(float(rec["max_score"]))

        keep = rec["pred_scores"] >= score_thresh
        pred_boxes = rec["pred_boxes"][keep]
        pred_scores = rec["pred_scores"][keep]

        # Frame-level classification & error bucket indices
        pred_anom = int(pred_boxes.shape[0] > 0)
        if is_anom == 1 and pred_anom == 1:
            frame_tp += 1
            tp_indices.append(idx)
        elif is_anom == 0 and pred_anom == 1:
            frame_fp += 1
            fp_indices.append(idx)
        elif is_anom == 0 and pred_anom == 0:
            frame_tn += 1
            tn_indices.append(idx)
        else:
            frame_fn += 1
            fn_indices.append(idx)

        # Box-level TP/FP matching
        total_gt_boxes += int(gt_boxes.shape[0])
        if pred_boxes.shape[0] == 0:
            continue
        if gt_boxes.shape[0] == 0:
            box_fp += int(pred_boxes.shape[0])
            continue

        order = torch.argsort(pred_scores, descending=True)
        matched = torch.zeros((gt_boxes.shape[0],), dtype=torch.bool)
        for p_idx in order:
            ious = box_iou(pred_boxes[p_idx].unsqueeze(0), gt_boxes).squeeze(0)
            best_iou, best_gt = torch.max(ious, dim=0)
            gt_i = int(best_gt.item())
            if float(best_iou.item()) >= iou_thresh and not bool(matched[gt_i]):
                box_tp += 1
                matched[gt_i] = True
            else:
                box_fp += 1

    box_fn = max(0, total_gt_boxes - box_tp)
    box_prec = box_tp / max(1, box_tp + box_fp)
    box_rec = box_tp / max(1, total_gt_boxes)
    box_f1 = (
        (2 * box_prec * box_rec / (box_prec + box_rec))
        if (box_prec + box_rec) > 0
        else 0.0
    )

    frame_prec = frame_tp / max(1, frame_tp + frame_fp)
    frame_rec = frame_tp / max(1, frame_tp + frame_fn)
    frame_f1 = (
        (2 * frame_prec * frame_rec / (frame_prec + frame_rec))
        if (frame_prec + frame_rec) > 0
        else 0.0
    )
    empty_frame_fpr = frame_fp / max(1, frame_fp + frame_tn)
    frame_acc = (frame_tp + frame_tn) / max(1, len(records))
    specificity = frame_tn / max(1, frame_tn + frame_fp)
    balanced_acc = 0.5 * (frame_rec + specificity)

    if len(set(y_true)) > 1:
        roc_auc = float(roc_auc_score(y_true, y_score))
    else:
        roc_auc = float("nan")

    return {
        "score_thresh": float(score_thresh),
        "mAP@0.5": float(ap50),
        "box_precision": float(box_prec),
        "box_recall": float(box_rec),
        "box_f1": float(box_f1),
        "box_tp": int(box_tp),
        "box_fp": int(box_fp),
        "box_fn": int(box_fn),
        "tp": int(frame_tp),
        "fp": int(frame_fp),
        "tn": int(frame_tn),
        "fn": int(frame_fn),
        "empty_frame_fpr": float(empty_frame_fpr),
        "frame_precision": float(frame_prec),
        "frame_recall": float(frame_rec),
        "frame_f1": float(frame_f1),
        "frame_accuracy": float(frame_acc),
        "balanced_accuracy": float(balanced_acc),
        "roc_auc": roc_auc,
        "fp_indices": fp_indices,
        "fn_indices": fn_indices,
        "tp_indices": tp_indices,
        "tn_indices": tn_indices,
    }


def calibrate_confidence_threshold(
    records: Sequence[Dict[str, Any]],
    thresholds: Optional[Sequence[float]] = None,
    max_empty_fpr: float = 0.05,
    iou_thresh: float = 0.50,
) -> Tuple[float, Dict[str, Any], pd.DataFrame]:
    grid = (
        [float(x) for x in thresholds]
        if thresholds is not None
        else [round(float(x), 4) for x in np.linspace(0.05, 0.95, 37)]
    )

    rows: List[Dict[str, Any]] = []
    metrics_by_thresh: Dict[float, Dict[str, Any]] = {}
    for thresh in grid:
        m = compute_detection_metrics(
            records, score_thresh=thresh, iou_thresh=iou_thresh
        )
        metrics_by_thresh[thresh] = m
        rows.append(
            {
                "threshold": thresh,
                "mAP@0.5": m["mAP@0.5"],
                "empty_frame_fpr": m["empty_frame_fpr"],
                "fp": m["fp"],
                "fn": m["fn"],
                "tp": m["tp"],
                "tn": m["tn"],
                "frame_precision": m["frame_precision"],
                "frame_recall": m["frame_recall"],
                "frame_f1": m["frame_f1"],
                "box_precision": m["box_precision"],
                "box_recall": m["box_recall"],
                "box_f1": m["box_f1"],
                "balanced_accuracy": m["balanced_accuracy"],
            }
        )

    sweep_df = pd.DataFrame(rows)
    feasible = sweep_df[
        (sweep_df["empty_frame_fpr"] <= max_empty_fpr)
        & (sweep_df["frame_recall"] > 0.0)
    ]

    if not feasible.empty:
        best_row = feasible.sort_values(
            by=["frame_f1", "box_f1", "empty_frame_fpr", "threshold"],
            ascending=[False, False, True, True],
        ).iloc[0]
    else:
        scored = sweep_df.copy()
        scored["objective"] = scored["frame_f1"] - 0.5 * scored["empty_frame_fpr"]
        best_row = scored.sort_values(
            by=["objective", "empty_frame_fpr", "threshold"],
            ascending=[False, True, True],
        ).iloc[0]

    best_thresh = float(best_row["threshold"])
    return best_thresh, metrics_by_thresh[best_thresh], sweep_df


@torch.no_grad()
def evaluate(
    model: DefectDetector,
    dataloader: DataLoader,
    device: torch.device,
    score_thresh: Optional[float] = None,
    calibrate: bool = False,
    max_empty_fpr: float = 0.05,
    iou_thresh: float = 0.50,
    raw_score_thresh: float = 0.01,
    show_progress: bool = False,
) -> Dict[str, Any]:
    records = predict_dataset(
        model=model,
        dataloader=dataloader,
        device=device,
        raw_score_thresh=raw_score_thresh,
        show_progress=show_progress,
    )

    calibration_df: Optional[pd.DataFrame] = None
    if calibrate:
        best_thresh, metrics, calibration_df = calibrate_confidence_threshold(
            records=records,
            max_empty_fpr=max_empty_fpr,
            iou_thresh=iou_thresh,
        )
        model.set_score_threshold(best_thresh)
    else:
        best_thresh = (
            model.calibrated_threshold if score_thresh is None else float(score_thresh)
        )
        metrics = compute_detection_metrics(
            records, score_thresh=best_thresh, iou_thresh=iou_thresh
        )

    return {
        "best_threshold": best_thresh,
        "metrics": metrics,
        "records": records,
        "calibration_df": calibration_df,
    }


def save_checkpoint(
    model: DefectDetector,
    optimizer: Optional[torch.optim.Optimizer],
    epoch: int,
    metrics: Dict[str, Any],
    save_dir: str | Path = "results/models",
    filename: str = "best_detector.pt",
) -> Path:
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / filename

    serializable_metrics = {
        k: v for k, v in metrics.items() if isinstance(v, (int, float, str, bool))
    }

    payload = {
        "arch": model.arch,
        "num_classes": model.num_classes,
        "epoch": int(epoch),
        "calibrated_threshold": float(model.calibrated_threshold),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict()
        if optimizer is not None
        else None,
        "metrics": serializable_metrics,
    }
    torch.save(payload, ckpt_path)
    return ckpt_path


def fit(
    model: DefectDetector,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 8,
    lr: float = 2e-4,
    weight_decay: float = 1e-4,
    max_empty_fpr: float = 0.05,
    experiment_name: str = "imbalanced_95_5",
    models_dir: str | Path = "results/models",
    metrics_dir: str | Path = "results/metrics",
    use_amp: bool = True,
    show_progress: bool = True,
) -> Dict[str, Any]:
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=lr * 0.05
    )
    scaler = (
        torch.amp.GradScaler("cuda") if (use_amp and device.type == "cuda") else None
    )

    history_rows: List[Dict[str, Any]] = []
    best_score = -math.inf
    best_ckpt_path: Optional[Path] = None
    best_val_eval: Optional[Dict[str, Any]] = None

    for epoch in range(1, epochs + 1):
        train_stats = train_one_epoch(
            model=model,
            optimizer=optimizer,
            dataloader=train_loader,
            device=device,
            epoch=epoch,
            scaler=scaler,
            show_progress=show_progress,
        )
        scheduler.step()

        val_eval = evaluate(
            model=model,
            dataloader=val_loader,
            device=device,
            calibrate=True,
            max_empty_fpr=max_empty_fpr,
            show_progress=False,
        )
        m = val_eval["metrics"]

        row = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": float(train_stats["total_loss"]),
            "val_map50": float(m["mAP@0.5"]),
            "val_calibrated_thresh": float(val_eval["best_threshold"]),
            "val_empty_fpr": float(m["empty_frame_fpr"]),
            "val_frame_f1": float(m["frame_f1"]),
            "val_frame_precision": float(m["frame_precision"]),
            "val_frame_recall": float(m["frame_recall"]),
            "val_box_f1": float(m["box_f1"]),
            "val_roc_auc": float(m["roc_auc"]),
        }
        history_rows.append(row)

        selection_score = (
            m["mAP@0.5"] + 0.25 * m["frame_f1"] - 0.5 * m["empty_frame_fpr"]
        )
        if selection_score > best_score:
            best_score = selection_score
            best_val_eval = val_eval
            best_ckpt_path = save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                metrics=m,
                save_dir=models_dir,
                filename=f"{experiment_name}_best.pt",
            )

        print(
            f"[{experiment_name}] Epoch {epoch}/{epochs} | "
            f"loss={row['train_loss']:.4f} | mAP@0.5={row['val_map50']:.4f} | "
            f"thresh={row['val_calibrated_thresh']:.2f} | "
            f"empty_FPR={row['val_empty_fpr']:.3f} | F1={row['val_frame_f1']:.3f}"
        )

    save_checkpoint(
        model=model,
        optimizer=optimizer,
        epoch=epochs,
        metrics=history_rows[-1],
        save_dir=models_dir,
        filename=f"{experiment_name}_last.pt",
    )

    if best_ckpt_path is not None and best_ckpt_path.exists():
        ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        model.set_score_threshold(float(ckpt["calibrated_threshold"]))

    metrics_out_dir = Path(metrics_dir)
    metrics_out_dir.mkdir(parents=True, exist_ok=True)
    history_df = pd.DataFrame(history_rows)
    history_df.to_csv(metrics_out_dir / f"{experiment_name}_history.csv", index=False)

    if best_val_eval is not None:
        summary = {
            k: v
            for k, v in best_val_eval["metrics"].items()
            if isinstance(v, (int, float, str, bool))
        }
        with open(
            metrics_out_dir / f"{experiment_name}_val_summary.json",
            "w",
            encoding="utf-8",
        ) as fp:
            json.dump(summary, fp, indent=2, ensure_ascii=False)

    return {
        "history": history_df,
        "best_checkpoint": best_ckpt_path,
        "best_threshold": float(model.calibrated_threshold),
        "best_val_eval": best_val_eval,
    }
