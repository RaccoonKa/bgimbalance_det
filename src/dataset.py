"""MVTec AD parsing, imbalanced conveyor batch generation, and dataset classes."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import ndimage
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision.transforms import functional as TF

MVTEC_CATEGORIES: Tuple[str, ...] = (
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
)

IMAGE_EXTENSIONS: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def resolve_mvtec_root(root_dir: str | Path) -> Path:
    base = Path(root_dir)
    if not base.exists():
        raise FileNotFoundError(f"MVTec AD root directory does not exist: {base}")

    def _has_categories(path: Path) -> bool:
        return any((path / cat).is_dir() for cat in MVTEC_CATEGORIES)

    if _has_categories(base):
        return base

    for child in sorted(base.iterdir()):
        if child.is_dir() and _has_categories(child):
            return child

    raise FileNotFoundError(
        f"No MVTec AD category directories found under {base}. "
        f"Expected subdirectories such as {MVTEC_CATEGORIES[:3]}."
    )


def mask_to_bboxes(
    mask_path: str | Path,
    min_area: int = 16,
    min_side: int = 2,
) -> Tuple[List[List[float]], int, int]:
    with Image.open(mask_path) as mask_img:
        mask_arr = np.asarray(mask_img.convert("L"))

    height, width = mask_arr.shape
    binary = mask_arr > 0
    if not np.any(binary):
        return [], width, height

    structure = np.ones((3, 3), dtype=np.int32)
    labeled, num_features = ndimage.label(binary, structure=structure)
    slices = ndimage.find_objects(labeled)

    boxes: List[List[float]] = []
    for comp_id in range(1, num_features + 1):
        comp_slice = slices[comp_id - 1]
        if comp_slice is None:
            continue
        row_slice, col_slice = comp_slice
        comp_mask = labeled[row_slice, col_slice] == comp_id
        area = int(np.sum(comp_mask))
        y_min = int(row_slice.start)
        y_max = int(row_slice.stop)
        x_min = int(col_slice.start)
        x_max = int(col_slice.stop)
        if (
            area >= min_area
            and (x_max - x_min) >= min_side
            and (y_max - y_min) >= min_side
        ):
            boxes.append([float(x_min), float(y_min), float(x_max), float(y_max)])

    if not boxes:
        ys, xs = np.where(binary)
        x_min = float(xs.min())
        y_min = float(ys.min())
        x_max = float(min(width, max(int(xs.max()) + 1, int(x_min) + min_side)))
        y_max = float(min(height, max(int(ys.max()) + 1, int(y_min) + min_side)))
        boxes.append([x_min, y_min, x_max, y_max])

    return boxes, width, height


def _find_matching_mask(gt_dir: Path, image_path: Path) -> Optional[Path]:
    """Locate the ground-truth mask matching an MVTec AD defect image."""
    stem = image_path.stem
    candidates = [
        gt_dir / f"{stem}_mask.png",
        gt_dir / f"{stem}.png",
        gt_dir / f"{stem}_mask{image_path.suffix}",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _list_images(directory: Path) -> List[Path]:
    """Return sorted image file paths inside `directory`."""
    if not directory.is_dir():
        return []
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def parse_mvtec_ad(
    root_dir: str | Path,
    categories: Optional[Sequence[str]] = None,
    min_box_area: int = 16,
) -> pd.DataFrame:
    dataset_root = resolve_mvtec_root(root_dir)
    selected_categories = (
        list(categories)
        if categories is not None
        else [cat for cat in MVTEC_CATEGORIES if (dataset_root / cat).is_dir()]
    )
    if not selected_categories:
        raise ValueError(f"No matching MVTec AD categories found in {dataset_root}.")

    records: List[Dict[str, object]] = []
    for category in selected_categories:
        cat_dir = dataset_root / category
        if not cat_dir.is_dir():
            raise FileNotFoundError(f"Category directory not found: {cat_dir}")

        for orig_split in ("train", "test"):
            split_dir = cat_dir / orig_split
            if not split_dir.is_dir():
                continue

            for defect_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
                defect_type = defect_dir.name
                is_good = defect_type == "good"
                gt_dir = cat_dir / "ground_truth" / defect_type

                for img_path in _list_images(defect_dir):
                    with Image.open(img_path) as img:
                        width, height = img.size

                    if is_good:
                        mask_path_str: Optional[str] = None
                        boxes: List[List[float]] = []
                        is_anomaly = 0
                    else:
                        mask_path = _find_matching_mask(gt_dir, img_path)
                        if mask_path is None:
                            continue
                        boxes, _, _ = mask_to_bboxes(mask_path, min_area=min_box_area)
                        if not boxes:
                            continue
                        mask_path_str = str(mask_path)
                        is_anomaly = 1

                    records.append(
                        {
                            "image_path": str(img_path),
                            "mask_path": mask_path_str,
                            "category": category,
                            "orig_split": orig_split,
                            "defect_type": defect_type,
                            "is_anomaly": is_anomaly,
                            "boxes": boxes,
                            "num_boxes": len(boxes),
                            "width": int(width),
                            "height": int(height),
                        }
                    )

    if not records:
        raise RuntimeError(
            f"Parsed 0 valid samples from MVTec AD directory {dataset_root}."
        )

    df = pd.DataFrame(records)
    return df.sort_values(
        by=["category", "orig_split", "defect_type", "image_path"]
    ).reset_index(drop=True)


def split_mvtec_records(
    records_df: pd.DataFrame,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    test_ratio: float = 0.20,
    seed: int = 42,
) -> Dict[str, pd.DataFrame]:
    total_ratio = train_ratio + val_ratio + test_ratio
    if not math.isclose(total_ratio, 1.0, rel_tol=1e-5, abs_tol=1e-5):
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.4f}.")

    rng = np.random.default_rng(seed)
    split_indices: Dict[str, List[int]] = {"train": [], "val": [], "test": []}

    for _, group in records_df.groupby(["category", "is_anomaly"], sort=True):
        idx = group.index.to_numpy().copy()
        rng.shuffle(idx)
        n = len(idx)

        if n < 3:
            split_indices["train"].extend(idx.tolist())
            continue

        n_val = max(1, int(round(n * val_ratio)))
        n_test = max(1, int(round(n * test_ratio)))
        while n_val + n_test >= n:
            if n_val >= n_test and n_val > 1:
                n_val -= 1
            elif n_test > 1:
                n_test -= 1
            else:
                break

        n_train = n - n_val - n_test
        split_indices["train"].extend(idx[:n_train].tolist())
        split_indices["val"].extend(idx[n_train : n_train + n_val].tolist())
        split_indices["test"].extend(idx[n_train + n_val :].tolist())

    return {
        name: records_df.loc[sorted(indices)].reset_index(drop=True)
        for name, indices in split_indices.items()
    }


def _stratified_sample(
    df: pd.DataFrame,
    target_count: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Sample `target_count` rows from `df` approximately stratified by category."""
    if target_count >= len(df):
        return df.copy().reset_index(drop=True)
    if target_count <= 0:
        return df.iloc[0:0].copy().reset_index(drop=True)

    groups = list(df.groupby("category", sort=True))
    total = len(df)
    allocations: List[Tuple[str, pd.DataFrame, int]] = []
    remainders: List[Tuple[float, int]] = []

    for i, (cat, grp) in enumerate(groups):
        exact = target_count * len(grp) / total
        floored = min(len(grp), int(math.floor(exact)))
        allocations.append((str(cat), grp, floored))
        remainders.append((exact - floored, i))

    deficit = target_count - sum(item[2] for item in allocations)
    remainders.sort(key=lambda pair: (-pair[0], pair[1]))
    for _, idx in remainders:
        if deficit <= 0:
            break
        cat, grp, count = allocations[idx]
        if count < len(grp):
            allocations[idx] = (cat, grp, count + 1)
            deficit -= 1

    chosen_indices: List[int] = []
    for _, grp, count in allocations:
        if count <= 0:
            continue
        perm = grp.index.to_numpy().copy()
        rng.shuffle(perm)
        chosen_indices.extend(perm[:count].tolist())

    return df.loc[sorted(chosen_indices)].reset_index(drop=True)


def create_imbalanced_subset(
    records_df: pd.DataFrame,
    anomaly_ratio: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    if not 0.0 < anomaly_ratio < 1.0:
        raise ValueError(f"anomaly_ratio must be in (0, 1), got {anomaly_ratio}.")

    rng = np.random.default_rng(seed)
    normal_df = records_df[records_df["is_anomaly"] == 0]
    anomaly_df = records_df[records_df["is_anomaly"] == 1]

    if normal_df.empty or anomaly_df.empty:
        raise ValueError(
            "Both normal and anomaly samples are required to build a subset."
        )

    desired_anomalies = int(
        round(len(normal_df) * anomaly_ratio / (1.0 - anomaly_ratio))
    )
    if desired_anomalies <= len(anomaly_df):
        sampled_norm = normal_df.copy().reset_index(drop=True)
        sampled_anom = _stratified_sample(anomaly_df, max(1, desired_anomalies), rng)
    else:
        desired_normals = int(
            round(len(anomaly_df) * (1.0 - anomaly_ratio) / anomaly_ratio)
        )
        sampled_anom = anomaly_df.copy().reset_index(drop=True)
        sampled_norm = _stratified_sample(normal_df, max(1, desired_normals), rng)

    combined = pd.concat([sampled_norm, sampled_anom], ignore_index=True)
    return combined.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def create_balanced_subset(
    records_df: pd.DataFrame,
    max_samples_per_class: Optional[int] = None,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    normal_df = records_df[records_df["is_anomaly"] == 0]
    anomaly_df = records_df[records_df["is_anomaly"] == 1]

    if normal_df.empty or anomaly_df.empty:
        raise ValueError(
            "Both normal and anomaly samples are required to create a 50/50 subset."
        )

    per_class = min(len(normal_df), len(anomaly_df))
    if max_samples_per_class is not None:
        per_class = min(per_class, max_samples_per_class)

    sampled_norm = _stratified_sample(normal_df, per_class, rng)
    sampled_anom = _stratified_sample(anomaly_df, per_class, rng)
    combined = pd.concat([sampled_norm, sampled_anom], ignore_index=True)
    return combined.sample(frac=1.0, random_state=seed).reset_index(drop=True)


class ConveyorBatchSampler(Sampler[List[int]]):
    """Batch sampler enforcing exact normal/anomaly ratios inside every batch.

    For `batch_size=20` and `anomaly_ratio=0.05`, every yielded batch contains
    exactly 19 normal background images (95%) and 1 defect image (5%). For
    `anomaly_ratio=0.50`, every batch contains 10 normal and 10 defect images.
    """

    def __init__(
        self,
        labels: Sequence[int],
        batch_size: int = 20,
        anomaly_ratio: float = 0.05,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if batch_size < 2:
            raise ValueError(f"batch_size must be at least 2, got {batch_size}.")
        if not 0.0 <= anomaly_ratio <= 1.0:
            raise ValueError(f"anomaly_ratio must be in [0, 1], got {anomaly_ratio}.")

        labels_arr = np.asarray(labels, dtype=np.int64)
        self.normal_indices = np.where(labels_arr == 0)[0]
        self.anomaly_indices = np.where(labels_arr == 1)[0]
        if len(self.normal_indices) == 0 or len(self.anomaly_indices) == 0:
            raise ValueError(
                "ConveyorBatchSampler requires both normal and anomaly samples."
            )

        self.batch_size = int(batch_size)
        self.anomaly_ratio = float(anomaly_ratio)
        self.seed = int(seed)
        self._epoch = 0

        if anomaly_ratio == 0.0:
            self.n_anom_per_batch = 0
        elif anomaly_ratio == 1.0:
            self.n_anom_per_batch = self.batch_size
        else:
            self.n_anom_per_batch = max(
                1, min(self.batch_size - 1, round(self.batch_size * anomaly_ratio))
            )
        self.n_norm_per_batch = self.batch_size - self.n_anom_per_batch

        norm_batches = math.ceil(
            len(self.normal_indices) / max(1, self.n_norm_per_batch)
        )
        anom_batches = math.ceil(
            len(self.anomaly_indices) / max(1, self.n_anom_per_batch)
        )
        self.num_batches = max(norm_batches, anom_batches)

    def _cycle_pool(
        self, pool: np.ndarray, total_needed: int, rng: np.random.Generator
    ) -> np.ndarray:
        """Generate `total_needed` indices by shuffling and cycling `pool` without truncation bias."""
        chunks: List[np.ndarray] = []
        collected = 0
        while collected < total_needed:
            perm = pool.copy()
            rng.shuffle(perm)
            chunks.append(perm)
            collected += len(perm)
        return np.concatenate(chunks)[:total_needed]

    def __iter__(self) -> Iterator[List[int]]:
        rng = np.random.default_rng(self.seed + self._epoch)
        self._epoch += 1

        norm_stream = self._cycle_pool(
            self.normal_indices, self.num_batches * self.n_norm_per_batch, rng
        )
        anom_stream = self._cycle_pool(
            self.anomaly_indices, self.num_batches * self.n_anom_per_batch, rng
        )

        for batch_idx in range(self.num_batches):
            n_start = batch_idx * self.n_norm_per_batch
            a_start = batch_idx * self.n_anom_per_batch
            batch = np.concatenate(
                [
                    norm_stream[n_start : n_start + self.n_norm_per_batch],
                    anom_stream[a_start : a_start + self.n_anom_per_batch],
                ]
            )
            rng.shuffle(batch)
            yield batch.tolist()

    def __len__(self) -> int:
        return self.num_batches


class MVTecDetectionDataset(Dataset):
    """PyTorch Dataset returning resized MVTec AD images and detection target dicts."""

    def __init__(
        self,
        records_df: pd.DataFrame,
        image_size: int = 512,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.records = records_df.reset_index(drop=True)
        self.image_size = int(image_size)
        self.augment = bool(augment)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.records)

    @property
    def labels(self) -> List[int]:
        """Return image-level anomaly flags (`0` normal, `1` anomaly)."""
        return self.records["is_anomaly"].astype(int).tolist()

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        row = self.records.iloc[idx]
        with Image.open(row["image_path"]) as img:
            rgb_img = img.convert("RGB")
            orig_w, orig_h = rgb_img.size
            resized = rgb_img.resize((self.image_size, self.image_size), Image.BILINEAR)

        scale_x = self.image_size / float(orig_w)
        scale_y = self.image_size / float(orig_h)

        raw_boxes: Sequence[Sequence[float]] = row["boxes"]
        if len(raw_boxes) > 0:
            boxes_np = np.asarray(raw_boxes, dtype=np.float32).copy()
            boxes_np[:, [0, 2]] *= scale_x
            boxes_np[:, [1, 3]] *= scale_y
            boxes_np[:, [0, 2]] = np.clip(
                boxes_np[:, [0, 2]], 0.0, float(self.image_size)
            )
            boxes_np[:, [1, 3]] = np.clip(
                boxes_np[:, [1, 3]], 0.0, float(self.image_size)
            )
            valid = (boxes_np[:, 2] - boxes_np[:, 0] >= 1.0) & (
                boxes_np[:, 3] - boxes_np[:, 1] >= 1.0
            )
            boxes_np = boxes_np[valid]
        else:
            boxes_np = np.zeros((0, 4), dtype=np.float32)

        image_tensor = TF.to_tensor(resized)
        boxes_tensor = torch.as_tensor(boxes_np, dtype=torch.float32).reshape(-1, 4)

        if self.augment:
            if torch.rand(1).item() < 0.5:
                image_tensor = TF.hflip(image_tensor)
                if boxes_tensor.numel() > 0:
                    x1 = self.image_size - boxes_tensor[:, 2]
                    x2 = self.image_size - boxes_tensor[:, 0]
                    boxes_tensor[:, 0] = x1
                    boxes_tensor[:, 2] = x2
            if torch.rand(1).item() < 0.25:
                image_tensor = TF.vflip(image_tensor)
                if boxes_tensor.numel() > 0:
                    y1 = self.image_size - boxes_tensor[:, 3]
                    y2 = self.image_size - boxes_tensor[:, 1]
                    boxes_tensor[:, 1] = y1
                    boxes_tensor[:, 3] = y2
            if torch.rand(1).item() < 0.5:
                brightness_factor = float(torch.empty(1).uniform_(0.88, 1.12).item())
                contrast_factor = float(torch.empty(1).uniform_(0.88, 1.12).item())
                image_tensor = TF.adjust_brightness(image_tensor, brightness_factor)
                image_tensor = TF.adjust_contrast(image_tensor, contrast_factor)
                image_tensor = image_tensor.clamp(0.0, 1.0)

        num_boxes = boxes_tensor.shape[0]
        if num_boxes > 0:
            area = (boxes_tensor[:, 2] - boxes_tensor[:, 0]) * (
                boxes_tensor[:, 3] - boxes_tensor[:, 1]
            )
            labels = torch.ones((num_boxes,), dtype=torch.int64)
            iscrowd = torch.zeros((num_boxes,), dtype=torch.int64)
        else:
            area = torch.zeros((0,), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            iscrowd = torch.zeros((0,), dtype=torch.int64)

        target: Dict[str, torch.Tensor] = {
            "boxes": boxes_tensor,
            "labels": labels,
            "image_id": torch.tensor([idx], dtype=torch.int64),
            "is_anomaly": torch.tensor([int(row["is_anomaly"])], dtype=torch.int64),
            "area": area,
            "iscrowd": iscrowd,
        }
        return image_tensor, target


def detection_collate_fn(
    batch: Sequence[Tuple[torch.Tensor, Dict[str, torch.Tensor]]],
) -> Tuple[List[torch.Tensor], List[Dict[str, torch.Tensor]]]:
    """Collate variable-length object detection targets into lists of tensors and dicts."""
    images, targets = zip(*batch)
    return list(images), list(targets)


def build_conveyor_dataloaders(
    root_dir: str | Path,
    categories: Optional[Sequence[str]] = None,
    image_size: int = 512,
    batch_size: int = 20,
    anomaly_ratio: float = 0.05,
    num_workers: int = 4,
    seed: int = 42,
    max_balanced_per_class: Optional[int] = None,
) -> Dict[str, object]:
    full_df = parse_mvtec_ad(root_dir=root_dir, categories=categories)
    splits = split_mvtec_records(
        full_df, train_ratio=0.60, val_ratio=0.20, test_ratio=0.20, seed=seed
    )

    train_imbalanced_df = create_imbalanced_subset(
        splits["train"], anomaly_ratio=anomaly_ratio, seed=seed
    )
    train_balanced_df = create_balanced_subset(
        splits["train"], max_samples_per_class=max_balanced_per_class, seed=seed
    )
    val_conveyor_df = create_imbalanced_subset(
        splits["val"], anomaly_ratio=anomaly_ratio, seed=seed + 1
    )
    test_conveyor_df = create_imbalanced_subset(
        splits["test"], anomaly_ratio=anomaly_ratio, seed=seed + 2
    )

    train_imb_ds = MVTecDetectionDataset(
        train_imbalanced_df, image_size=image_size, augment=True, seed=seed
    )
    train_bal_ds = MVTecDetectionDataset(
        train_balanced_df, image_size=image_size, augment=True, seed=seed + 3
    )
    val_ds = MVTecDetectionDataset(
        val_conveyor_df, image_size=image_size, augment=False, seed=seed + 1
    )
    test_ds = MVTecDetectionDataset(
        test_conveyor_df, image_size=image_size, augment=False, seed=seed + 2
    )

    imb_sampler = ConveyorBatchSampler(
        train_imb_ds.labels,
        batch_size=batch_size,
        anomaly_ratio=anomaly_ratio,
        seed=seed,
    )
    bal_sampler = ConveyorBatchSampler(
        train_bal_ds.labels, batch_size=batch_size, anomaly_ratio=0.50, seed=seed + 10
    )

    pin_memory = torch.cuda.is_available()
    train_imb_loader = DataLoader(
        train_imb_ds,
        batch_sampler=imb_sampler,
        num_workers=num_workers,
        collate_fn=detection_collate_fn,
        pin_memory=pin_memory,
    )
    train_bal_loader = DataLoader(
        train_bal_ds,
        batch_sampler=bal_sampler,
        num_workers=num_workers,
        collate_fn=detection_collate_fn,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=detection_collate_fn,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=detection_collate_fn,
        pin_memory=pin_memory,
    )

    return {
        "full_df": full_df,
        "splits": splits,
        "subsets": {
            "train_imbalanced": train_imbalanced_df,
            "train_balanced": train_balanced_df,
            "val_conveyor": val_conveyor_df,
            "test_conveyor": test_conveyor_df,
        },
        "datasets": {
            "train_imbalanced": train_imb_ds,
            "train_balanced": train_bal_ds,
            "val_conveyor": val_ds,
            "test_conveyor": test_ds,
        },
        "loaders": {
            "train_imbalanced": train_imb_loader,
            "train_balanced": train_bal_loader,
            "val_conveyor": val_loader,
            "test_conveyor": test_loader,
        },
    }
