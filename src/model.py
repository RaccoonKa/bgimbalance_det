"""PyTorch defect detection architectures tailored for imbalanced inspection."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    FasterRCNN_ResNet50_FPN_V2_Weights,
    RetinaNet_ResNet50_FPN_V2_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
    fasterrcnn_resnet50_fpn_v2,
    retinanet_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.retinanet import RetinaNetClassificationHead


SUPPORTED_ARCHITECTURES = (
    "fasterrcnn_mobilenet",
    "fasterrcnn_resnet50_v2",
    "retinanet_resnet50_v2",
)


class DefectDetector(nn.Module):
    def __init__(
        self,
        arch: str = "fasterrcnn_mobilenet",
        num_classes: int = 2,
        pretrained: bool = True,
        trainable_backbone_layers: int = 5,
        min_size: int = 512,
        max_size: int = 512,
        raw_score_thresh: float = 0.01,
        nms_thresh: float = 0.45,
        calibrated_threshold: float = 0.50,
    ) -> None:
        super().__init__()
        if arch not in SUPPORTED_ARCHITECTURES:
            raise ValueError(
                f"Unsupported architecture '{arch}'. Expected one of {SUPPORTED_ARCHITECTURES}."
            )
        if num_classes < 2:
            raise ValueError(
                f"num_classes must be >= 2 (background + classes), got {num_classes}."
            )

        self.arch = arch
        self.num_classes = int(num_classes)
        self.calibrated_threshold = float(calibrated_threshold)
        self.detector = self._create_backbone_detector(
            arch=arch,
            num_classes=self.num_classes,
            pretrained=pretrained,
            trainable_backbone_layers=trainable_backbone_layers,
            min_size=min_size,
            max_size=max_size,
            raw_score_thresh=raw_score_thresh,
            nms_thresh=nms_thresh,
        )

    @staticmethod
    def _create_backbone_detector(
        arch: str,
        num_classes: int,
        pretrained: bool,
        trainable_backbone_layers: int,
        min_size: int,
        max_size: int,
        raw_score_thresh: float,
        nms_thresh: float,
    ) -> nn.Module:
        """Construct the underlying torchvision detector with adapted head."""
        if arch == "fasterrcnn_mobilenet":
            weights = (
                FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
                if pretrained
                else None
            )
            model = fasterrcnn_mobilenet_v3_large_fpn(
                weights=weights,
                weights_backbone=None,
                trainable_backbone_layers=trainable_backbone_layers,
                min_size=min_size,
                max_size=max_size,
                box_score_thresh=raw_score_thresh,
                box_nms_thresh=nms_thresh,
                box_detections_per_img=50,
            )
            in_features = model.roi_heads.box_predictor.cls_score.in_features
            model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
            return model

        if arch == "fasterrcnn_resnet50_v2":
            weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
            model = fasterrcnn_resnet50_fpn_v2(
                weights=weights,
                weights_backbone=None,
                trainable_backbone_layers=trainable_backbone_layers,
                min_size=min_size,
                max_size=max_size,
                box_score_thresh=raw_score_thresh,
                box_nms_thresh=nms_thresh,
                box_detections_per_img=50,
            )
            in_features = model.roi_heads.box_predictor.cls_score.in_features
            model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
            return model

        weights = RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
        model = retinanet_resnet50_fpn_v2(
            weights=weights,
            weights_backbone=None,
            trainable_backbone_layers=trainable_backbone_layers,
            min_size=min_size,
            max_size=max_size,
            score_thresh=raw_score_thresh,
            nms_thresh=nms_thresh,
            detections_per_img=50,
        )
        num_anchors = model.head.classification_head.num_anchors
        in_channels = model.backbone.out_channels
        model.head.classification_head = RetinaNetClassificationHead(
            in_channels=in_channels,
            num_anchors=num_anchors,
            num_classes=num_classes,
        )
        return model

    def set_score_threshold(self, threshold: float) -> None:
        """Update the calibrated confidence threshold used during filtered inference."""
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"Threshold must lie in [0, 1], got {threshold}.")
        self.calibrated_threshold = float(threshold)

    def set_raw_score_threshold(self, threshold: float) -> None:
        """Update the internal detector pre-filtering threshold."""
        if hasattr(self.detector, "roi_heads"):
            self.detector.roi_heads.score_thresh = float(threshold)
        else:
            self.detector.score_thresh = float(threshold)

    def forward(
        self,
        images: Sequence[torch.Tensor],
        targets: Optional[Sequence[Dict[str, torch.Tensor]]] = None,
    ) -> Any:
        if self.training and targets is None:
            raise ValueError(
                "Targets must be provided when DefectDetector is in training mode."
            )
        return self.detector(
            list(images), list(targets) if targets is not None else None
        )

    @torch.no_grad()
    def predict(
        self,
        images: Sequence[torch.Tensor],
        score_thresh: Optional[float] = None,
    ) -> List[Dict[str, torch.Tensor]]:
        was_training = self.training
        self.eval()
        threshold = (
            self.calibrated_threshold if score_thresh is None else float(score_thresh)
        )
        raw_outputs = self.detector(list(images))

        filtered: List[Dict[str, torch.Tensor]] = []
        for out in raw_outputs:
            keep = out["scores"] >= threshold
            filtered.append(
                {
                    "boxes": out["boxes"][keep],
                    "labels": out["labels"][keep],
                    "scores": out["scores"][keep],
                }
            )

        if was_training:
            self.train()
        return filtered

    def count_parameters(self) -> Dict[str, int]:
        """Return total and trainable parameter counts for reporting."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}


def build_detector(
    arch: str = "fasterrcnn_mobilenet",
    num_classes: int = 2,
    pretrained: bool = True,
    image_size: int = 512,
    trainable_backbone_layers: int = 5,
    raw_score_thresh: float = 0.01,
    nms_thresh: float = 0.45,
) -> DefectDetector:
    return DefectDetector(
        arch=arch,
        num_classes=num_classes,
        pretrained=pretrained,
        trainable_backbone_layers=trainable_backbone_layers,
        min_size=image_size,
        max_size=image_size,
        raw_score_thresh=raw_score_thresh,
        nms_thresh=nms_thresh,
    )
