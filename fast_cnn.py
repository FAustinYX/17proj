import os
import random
import time
import argparse
import builtins
import csv
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

import numpy as np
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.ops import box_iou, sigmoid_focal_loss
import torchvision.models.detection.roi_heads as roi_heads_module

import albumentations as A
from albumentations.pytorch import ToTensorV2

from torchmetrics.detection.mean_ap import MeanAveragePrecision
from tqdm import tqdm

LOG_FILE_PATH: Optional[Path] = None


def log_output(*args, sep: str = ' ', end: str = '\n', flush: bool = False):
    """Print to console and append to log file if configured."""
    builtins.print(*args, sep=sep, end=end, flush=flush)
    if LOG_FILE_PATH is not None:
        message = sep.join(str(arg) for arg in args)
        with LOG_FILE_PATH.open('a', encoding='utf-8') as log_file:
            log_file.write(message + end)
            if flush:
                log_file.flush()


def focal_fastrcnn_loss(class_logits, box_regression, labels, regression_targets,
                       gamma: float = 2.0, alpha: float = 0.25,
                       class_weights: Optional[torch.Tensor] = None):
    """
    Custom Fast R-CNN loss using sigmoid focal loss for classification.
    Supports class weights for handling class imbalance.
    """
    if len(labels) == 0:
        return class_logits.sum() * 0.0, box_regression.sum() * 0.0

    labels = torch.cat(labels, dim=0)
    regression_targets = torch.cat(regression_targets, dim=0)

    if labels.numel() == 0:
        return class_logits.sum() * 0.0, box_regression.sum() * 0.0

    target = torch.zeros_like(class_logits)
    indices = torch.arange(labels.shape[0], device=labels.device)
    target[indices, labels] = 1

    classification_loss = sigmoid_focal_loss(
        class_logits,
        target,
        alpha=alpha,
        gamma=gamma,
        reduction="none"
    )

    if class_weights is not None and class_weights.device == classification_loss.device:
        sample_weights = class_weights[labels]
        sample_weights = sample_weights.unsqueeze(1).expand_as(classification_loss)
        classification_loss = classification_loss * sample_weights

    classification_loss = classification_loss.sum() / max(labels.numel(), 1)

    box_regression = box_regression.reshape(-1, class_logits.shape[1], 4)
    sampled_pos_inds = torch.where(labels > 0)[0]
    if sampled_pos_inds.numel() == 0:
        box_loss = box_regression.sum() * 0.0
    else:
        labels_pos = labels[sampled_pos_inds]
        box_loss = F.smooth_l1_loss(
            box_regression[sampled_pos_inds, labels_pos],
            regression_targets[sampled_pos_inds],
            beta=1.0 / 9,
            reduction="sum"
        )
        box_loss = box_loss / max(labels.numel(), 1)

    return classification_loss, box_loss


_focal_loss_gamma = 2.0
_focal_loss_alpha = 0.25
_class_weights = None

def make_focal_loss_fn(gamma: float = 2.0, alpha: float = 0.25,
                       class_weights: Optional[torch.Tensor] = None):
    """Create a focal loss function with specified parameters"""
    def focal_loss_fn(class_logits, box_regression, labels, regression_targets):
        return focal_fastrcnn_loss(class_logits, box_regression, labels, regression_targets,
                                  gamma=gamma, alpha=alpha, class_weights=class_weights)
    return focal_loss_fn

roi_heads_module.fastrcnn_loss = make_focal_loss_fn(_focal_loss_gamma, _focal_loss_alpha, None)


def save_training_plots(epoch_records: List[Dict[str, Optional[float]]], save_dir: Path):
    if not epoch_records:
        return
    epochs = [record['epoch'] for record in epoch_records]
    train_losses = [record['train_loss'] for record in epoch_records]
    val_losses = [record['val_loss'] for record in epoch_records]

    loss_path = save_dir / 'loss_curve.png'
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, label='Train Loss', marker='o')
    plt.plot(epochs, val_losses, label='Validation Loss', marker='s')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training & Validation Loss')
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(loss_path, dpi=300)
    plt.close()
    log_output(f"Loss curve saved to {loss_path}")

    map_values = [(record['epoch'], record['map']) for record in epoch_records if record.get('map') is not None]
    if map_values:
        map_path = save_dir / 'map_curve.png'
        epochs_map = [item[0] for item in map_values]
        map_scores = [item[1] for item in map_values]
        plt.figure(figsize=(8, 5))
        plt.plot(epochs_map, map_scores, label='mAP', marker='^', color='tab:orange')
        plt.xlabel('Epoch')
        plt.ylabel('mAP')
        plt.title('mAP Curve')
        plt.grid(True, linestyle='--', alpha=0.3)
        plt.tight_layout()
        plt.savefig(map_path, dpi=300)
        plt.close()
        log_output(f"mAP curve saved to {map_path}")

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_class_names(data_root: Path) -> List[str]:
    config_path = data_root / 'data.yaml'
    log_output(f"Looking for config file at: {config_path}")
    log_output(f"Absolute path: {config_path.resolve()}")
    if config_path.exists():
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        if config is None or 'names' not in config:
            raise ValueError(f"Invalid YAML file: 'names' key not found in {config_path}")
        category_names = config['names']
        return category_names
    else:
        possible_paths = [
            config_path,
            Path('data.yaml'),
            Path('./data.yaml'),
            data_root.parent / 'data.yaml',
        ]
        for path in possible_paths:
            if path.exists():
                log_output(f"Found config file at: {path}")
                with open(path, 'r') as f:
                    config = yaml.safe_load(f)
                if config and 'names' in config:
                    return config['names']
        raise FileNotFoundError(f"YAML file not found: {config_path}. Tried: {possible_paths}")


train_transforms = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.RandomResizedCrop(size=(640, 640), scale=(0.8, 1.0), ratio=(0.8, 1.2)),
    A.Affine(scale=(0.9, 1.1), translate_percent=(0.1, 0.1), rotate=(-15, 15), p=0.5),
    ToTensorV2()
], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels']))

val_transforms = A.Compose([
    A.Resize(height=640, width=640),
    ToTensorV2()
], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels']))


def convert_bbox_format(bbox_coords: np.ndarray, img_width: int, img_height: int) -> np.ndarray:
    """Convert normalized (xc,yc,w,h in [0,1]) -> absolute [x1,y1,x2,y2]."""
    center_x, center_y, bbox_width, bbox_height = bbox_coords
    center_x *= img_width
    center_y *= img_height
    bbox_width *= img_width
    bbox_height *= img_height
    x1 = center_x - bbox_width / 2.0
    y1 = center_y - bbox_height / 2.0
    x2 = center_x + bbox_width / 2.0
    y2 = center_y + bbox_height / 2.0
    return np.array([x1, y1, x2, y2], dtype=np.float32)


class DetectionDataset(Dataset):
    def __init__(self, root: Path, split: str, category_names: List[str]):
        self.root = Path(root)
        self.split = split
        self.category_names = category_names

        self.image_dir = self.root / self.split / "images"
        self.label_dir = self.root / self.split / "labels"

        if not self.image_dir.exists():
            raise FileNotFoundError(f"Image folder not found: {self.image_dir}")
        if not self.label_dir.exists():
            raise FileNotFoundError(f"Label folder not found: {self.label_dir}")

        self.image_paths = sorted([
            p for p in self.image_dir.rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ])
        self.mode = split

        self._class_counts = None
        self._compute_class_statistics()

    def _compute_class_statistics(self):
        """Calculate the number of samples for each class"""
        class_counts = defaultdict(int)
        total_samples = 0

        for image_path in self.image_paths:
            label_path = (self.label_dir / image_path.name).with_suffix('.txt')
            if not label_path.exists():
                continue

            try:
                input_image = Image.open(image_path).convert('RGB')
                img_width, img_height = input_image.size
                bboxes, categories = self._read_annotations(label_path, img_width, img_height)

                if len(categories) > 0:
                    unique_categories = torch.unique(categories)
                    for cat_id in unique_categories:
                        class_counts[int(cat_id.item())] += 1
                    total_samples += 1
            except Exception as e:
                continue

        self._class_counts = dict(class_counts)
        return self._class_counts

    def get_class_counts(self) -> Dict[int, int]:
        """Return class statistics"""
        if self._class_counts is None:
            self._compute_class_statistics()
        return self._class_counts.copy()

    def get_class_weights(self, power: float = 0.5) -> torch.Tensor:
        """
        Calculate class weights (based on inverse frequency)
        power: Power for weight calculation, 0.5 means square root inverse, 1.0 means simple inverse
        """
        if self._class_counts is None:
            self._compute_class_statistics()

        num_classes = len(self.category_names) + 1
        weights = torch.ones(num_classes, dtype=torch.float32)

        if len(self._class_counts) == 0:
            return weights

        total_count = sum(self._class_counts.values())
        if total_count == 0:
            return weights

        for class_id, count in self._class_counts.items():
            if count > 0:
                frequency = count / total_count
                weights[class_id] = (1.0 / frequency) ** power

        weights = weights / weights.mean()

        return weights


    def __len__(self) -> int:
        return len(self.image_paths)

    def _read_annotations(self, label_path: Path, img_width: int, img_height: int) -> Tuple[torch.Tensor, torch.Tensor]:
        bboxes, categories = [], []
        if not label_path.exists():
            return torch.zeros((0, 4), dtype=torch.float32), torch.zeros((0,), dtype=torch.int64)
        lines = [line.strip() for line in label_path.read_text().strip().splitlines() if line.strip()]
        for line in lines:
            parts = line.split()
            if len(parts) < 5:
                continue
            category_id = int(float(parts[0]))
            center_x, center_y, bbox_w, bbox_h = map(float, parts[1:5])
            abs_coords = convert_bbox_format(np.array([center_x, center_y, bbox_w, bbox_h], dtype=np.float32), img_width, img_height)
            x1, y1, x2, y2 = abs_coords
            x1 = max(0.0, min(x1, img_width - 1))
            y1 = max(0.0, min(y1, img_height - 1))
            x2 = max(0.0, min(x2, img_width - 1))
            y2 = max(0.0, min(y2, img_height - 1))
            if x2 - x1 <= 1 or y2 - y1 <= 1:
                continue
            bboxes.append([x1, y1, x2, y2])
            categories.append(category_id + 1)
        if not bboxes:
            return torch.zeros((0, 4), dtype=torch.float32), torch.zeros((0,), dtype=torch.int64)
        return torch.tensor(bboxes, dtype=torch.float32), torch.tensor(categories, dtype=torch.int64)

    def __getitem__(self, idx: int):
        image_path = self.image_paths[idx]
        label_path = (self.label_dir / image_path.name).with_suffix('.txt')
        input_image = Image.open(image_path).convert('RGB')
        img_width, img_height = input_image.size
        bboxes, categories = self._read_annotations(label_path, img_width, img_height)

        if self.mode == "train":
            bbox_list = bboxes.tolist() if bboxes.numel() > 0 else []
            category_list = categories.tolist() if categories.numel() > 0 else []
            augmented_result = train_transforms(image=np.array(input_image), bboxes=bbox_list, labels=category_list)
        else:
            bbox_list = bboxes.tolist() if bboxes.numel() > 0 else []
            category_list = categories.tolist() if categories.numel() > 0 else []
            augmented_result = val_transforms(image=np.array(input_image), bboxes=bbox_list, labels=category_list)

        processed_image = augmented_result['image']
        if not isinstance(processed_image, torch.Tensor):
            processed_image = torch.tensor(processed_image, dtype=torch.float32)
            if isinstance(augmented_result['image'], np.ndarray) and augmented_result['image'].dtype == np.uint8:
                processed_image = processed_image / 255.0

        if processed_image.dtype == torch.uint8:
            processed_image = processed_image.float() / 255.0
        elif processed_image.dtype != torch.float32:
            processed_image = processed_image.float()
            if processed_image.numel() > 0 and processed_image.max() > 1.0:
                processed_image = processed_image / 255.0

        processed_image = processed_image.to(torch.float32)
        if processed_image.numel() > 0:
            processed_image = torch.clamp(processed_image, 0.0, 1.0)

        processed_bboxes = torch.tensor(augmented_result['bboxes'], dtype=torch.float32) if len(augmented_result['bboxes']) > 0 else torch.zeros((0, 4), dtype=torch.float32)
        processed_categories = torch.tensor(augmented_result['labels'], dtype=torch.int64) if len(augmented_result['labels']) > 0 else torch.zeros((0,), dtype=torch.int64)

        if len(processed_bboxes) > 0:
            img_height, img_width = processed_image.shape[-2], processed_image.shape[-1]

            x1 = torch.clamp(processed_bboxes[:, 0], 0, img_width - 1)
            y1 = torch.clamp(processed_bboxes[:, 1], 0, img_height - 1)
            x2 = torch.clamp(processed_bboxes[:, 2], 0, img_width - 1)
            y2 = torch.clamp(processed_bboxes[:, 3], 0, img_height - 1)

            x1, x2 = torch.minimum(x1, x2), torch.maximum(x1, x2)
            y1, y2 = torch.minimum(y1, y2), torch.maximum(y1, y2)

            processed_bboxes = torch.stack([x1, y1, x2, y2], dim=1)

            widths = processed_bboxes[:, 2] - processed_bboxes[:, 0]
            heights = processed_bboxes[:, 3] - processed_bboxes[:, 1]

            valid_mask = (widths > 1.0) & (heights > 1.0)

            if valid_mask.sum() < len(processed_bboxes):
                processed_bboxes = processed_bboxes[valid_mask]
                processed_categories = processed_categories[valid_mask]

            if len(processed_bboxes) > 0:
                final_widths = processed_bboxes[:, 2] - processed_bboxes[:, 0]
                final_heights = processed_bboxes[:, 3] - processed_bboxes[:, 1]
                if (final_widths <= 1.0).any() or (final_heights <= 1.0).any():
                    valid_final = (final_widths > 1.0) & (final_heights > 1.0)
                    processed_bboxes = processed_bboxes[valid_final]
                    processed_categories = processed_categories[valid_final]

        if len(processed_bboxes) == 0:
            processed_bboxes = torch.zeros((0, 4), dtype=torch.float32)
            processed_categories = torch.zeros((0,), dtype=torch.int64)

        annotation_dict: Dict[str, torch.Tensor] = {
            'boxes': processed_bboxes,
            'labels': processed_categories,
            'image_id': torch.tensor([idx]),
            'iscrowd': torch.zeros((processed_bboxes.shape[0],), dtype=torch.int64) if processed_bboxes.numel() > 0 else torch.zeros((0,), dtype=torch.int64),
            'area': (processed_bboxes[:, 2] - processed_bboxes[:, 0]) * (processed_bboxes[:, 3] - processed_bboxes[:, 1]) if processed_bboxes.numel() > 0 else torch.zeros((0,), dtype=torch.float32)
        }
        return processed_image, annotation_dict

def batch_collate_fn(batch):
    input_images, annotations = list(zip(*batch))
    return list(input_images), list(annotations)


def build_model(num_categories: int, use_pretrained: bool = True, rpn_pre_nms_top_n_train: int = 1000, rpn_post_nms_top_n_train: int = 1000, rpn_pre_nms_top_n_test: int = 500, rpn_post_nms_top_n_test: int = 500) -> nn.Module:
    detection_model = fasterrcnn_resnet50_fpn_v2(weights='DEFAULT' if use_pretrained else None)
    feature_dim = detection_model.roi_heads.box_predictor.cls_score.in_features
    detection_model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(feature_dim, num_categories + 1)
    try:
        def make_pre_nms_top_n_fn(model, train_val, test_val):
            def pre_nms_top_n_fn():
                if model.training:
                    return train_val
                else:
                    return test_val
            return pre_nms_top_n_fn
        
        def make_post_nms_top_n_fn(model, train_val, test_val):
            def post_nms_top_n_fn():
                if model.training:
                    return train_val
                else:
                    return test_val
            return post_nms_top_n_fn
        
        detection_model.rpn.pre_nms_top_n = make_pre_nms_top_n_fn(detection_model, rpn_pre_nms_top_n_train, rpn_pre_nms_top_n_test)
        detection_model.rpn.post_nms_top_n = make_post_nms_top_n_fn(detection_model, rpn_post_nms_top_n_train, rpn_post_nms_top_n_test)
    except Exception as e:
        log_output(f"Warning: Could not set RPN parameters: {e}. Using default values.")
    return detection_model


def train_epoch(detection_model, optimizer_engine, data_loader, compute_device, epoch_num, print_interval=10):
    detection_model.train()
    accumulated_loss = 0.0
    epoch_loss_sum = 0.0
    batch_counter = 0
    for batch_idx, (input_images, annotations) in enumerate(data_loader):
        try:
            input_images = [img.to(compute_device, non_blocking=True) for img in input_images]
            annotations = [{k: v.to(compute_device, non_blocking=True) for k, v in ann.items()} for ann in annotations]
            loss_components = detection_model(input_images, annotations)
            total_loss = sum(loss for loss in loss_components.values())

            optimizer_engine.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(detection_model.parameters(), max_norm=10.0)
            optimizer_engine.step()

            accumulated_loss += total_loss.item()
            epoch_loss_sum += total_loss.item()
            batch_counter += 1

            if compute_device.type == 'cuda':
                torch.cuda.empty_cache()

            if (batch_idx + 1) % print_interval == 0:
                avg_loss = accumulated_loss / print_interval
                log_output(f"Epoch {epoch_num} | Iter {batch_idx+1}/{len(data_loader)} | loss {avg_loss:.4f} | components: " +
                           ', '.join([f"{k}:{v.item():.3f}" for k, v in loss_components.items()]))
                accumulated_loss = 0.0
        except RuntimeError as e:
            if 'out of memory' in str(e):
                log_output(f"CUDA out of memory at batch {batch_idx}. Try reducing batch_size.")
                if compute_device.type == 'cuda':
                    torch.cuda.empty_cache()
                raise
            else:
                raise
    return epoch_loss_sum / max(1, batch_counter)


def _match_boxes_by_iou(pred_bboxes, pred_scores, gt_bboxes, iou_threshold=0.5):
    """Return matches: indices of pred matched to gt using greedy IoU matching."""
    if pred_bboxes.numel() == 0 or gt_bboxes.numel() == 0:
        return set(), set(range(len(pred_bboxes))), set(range(len(gt_bboxes)))
    iou_matrix = box_iou(pred_bboxes, gt_bboxes).numpy()
    matched_pred_indices, matched_gt_indices = set(), set()
    sorted_indices = np.dstack(np.unravel_index(np.argsort(-iou_matrix.ravel()), iou_matrix.shape))[0]
    for pred_idx, gt_idx in sorted_indices:
        if iou_matrix[pred_idx, gt_idx] < iou_threshold:
            break
        if pred_idx in matched_pred_indices or gt_idx in matched_gt_indices:
            continue
        matched_pred_indices.add(int(pred_idx))
        matched_gt_indices.add(int(gt_idx))
    false_positives = set(range(len(pred_bboxes))) - matched_pred_indices
    false_negatives = set(range(len(gt_bboxes))) - matched_gt_indices
    return matched_pred_indices, false_positives, false_negatives


def compute_validation_loss(detection_model, data_loader, compute_device) -> float:
    detection_model.train()
    total_loss_sum, batch_count = 0.0, 0
    with torch.no_grad():
        for input_images, annotations in data_loader:
            input_images = [img.to(compute_device) for img in input_images]
            annotations = [{k: v.to(compute_device) for k, v in ann.items()} for ann in annotations]
            loss_components = detection_model(input_images, annotations)
            batch_loss = sum(loss for loss in loss_components.values())
            total_loss_sum += batch_loss.item()
            batch_count += 1
            if compute_device.type == 'cuda' and batch_count % 10 == 0:
                torch.cuda.empty_cache()
    return total_loss_sum / max(1, batch_count)


def compute_map_metrics(detection_model, data_loader, compute_device, iou_type: str = 'bbox') -> dict:
    """Compute a few simple scalar metrics (mAP/mAR) using torchmetrics."""
    """Returns only scalar keys to keep it simple."""
    detection_model.eval()
    map_metric = MeanAveragePrecision(box_format='xyxy', iou_type=iou_type, class_metrics=False)
    batch_idx = 0
    with torch.no_grad():
        for input_images, annotations in data_loader:
            input_images = [img.to(compute_device) for img in input_images]
            predictions = detection_model(input_images)
            predictions_cpu = []
            for pred in predictions:
                predictions_cpu.append({
                    'boxes': pred['boxes'].detach().cpu(),
                    'scores': pred['scores'].detach().cpu(),
                    'labels': pred['labels'].detach().cpu(),
                })
            annotations_cpu = []
            for ann in annotations:
                annotations_cpu.append({
                    'boxes': ann['boxes'].detach().cpu(),
                    'labels': ann['labels'].detach().cpu(),
                })
            map_metric.update(predictions_cpu, annotations_cpu)
            batch_idx += 1
            if compute_device.type == 'cuda' and batch_idx % 10 == 0:
                torch.cuda.empty_cache()
    metric_results = map_metric.compute()
    metric_keys = ['map', 'map_50', 'map_75', 'mar_100']
    result_dict = {}
    for key in metric_keys:
        if key in metric_results:
            value = metric_results[key]
            if isinstance(value, torch.Tensor):
                result_dict[key] = float(value.item())
            else:
                result_dict[key] = float(value)
    return result_dict


def compute_prf1_metrics(detection_model, data_loader, compute_device, iou_threshold=0.5, score_threshold=0.5, num_categories: int = None, return_extended=False) -> dict:
    """Compute per-class Precision/Recall/F1 by thresholding scores and greedy IoU matching."""
    """Background is excluded; classes are assumed 1..num_categories."""
    """If return_extended=True, also returns confusion matrix, IoU-score pairs, and all scores."""
    detection_model.eval()
    if num_categories is None:
        raise ValueError('num_categories required for PR/F1 evaluation')
    true_positives = np.zeros(num_categories + 1, dtype=np.int64)
    false_positives = np.zeros(num_categories + 1, dtype=np.int64)
    false_negatives = np.zeros(num_categories + 1, dtype=np.int64)
    confusion_matrix = np.zeros((num_categories + 1, num_categories + 1), dtype=np.int64)

    total_predictions = 0
    total_predictions_above_threshold = 0
    total_gt_boxes = 0
    all_scores = []
    iou_score_pairs = []

    batch_idx = 0
    with torch.no_grad():
        for input_images, annotations in data_loader:
            input_images = [img.to(compute_device) for img in input_images]
            predictions = detection_model(input_images)
            for pred, ann in zip(predictions, annotations):
                all_scores.extend(pred['scores'].detach().cpu().tolist())
                total_predictions += len(pred['scores'])

                score_mask = pred['scores'].detach().cpu() >= score_threshold
                total_predictions_above_threshold += score_mask.sum().item()
                pred_bboxes = pred['boxes'].detach().cpu()[score_mask]
                pred_categories = pred['labels'].detach().cpu()[score_mask]
                pred_scores = pred['scores'].detach().cpu()[score_mask]
                gt_bboxes = ann['boxes'].detach().cpu()
                gt_categories = ann['labels'].detach().cpu()
                total_gt_boxes += len(gt_bboxes)

                if return_extended and len(pred_bboxes) > 0 and len(gt_bboxes) > 0:
                    iou_matrix = box_iou(pred_bboxes, gt_bboxes).numpy()
                    matched_pred_indices_set = set()
                    matched_gt_indices_set = set()
                    sorted_indices = np.dstack(np.unravel_index(np.argsort(-iou_matrix.ravel()), iou_matrix.shape))[0]
                    for pred_idx, gt_idx in sorted_indices:
                        if iou_matrix[pred_idx, gt_idx] < iou_threshold:
                            break
                        if pred_idx in matched_pred_indices_set or gt_idx in matched_gt_indices_set:
                            continue
                        matched_pred_indices_set.add(pred_idx)
                        matched_gt_indices_set.add(gt_idx)
                        pred_cls = pred_categories[pred_idx].item()
                        gt_cls = gt_categories[gt_idx].item()
                        confusion_matrix[pred_cls, gt_cls] += 1
                        iou_score_pairs.append((pred_scores[pred_idx].item(), iou_matrix[pred_idx, gt_idx]))
                    for pred_idx in range(len(pred_bboxes)):
                        if pred_idx not in matched_pred_indices_set:
                            pred_cls = pred_categories[pred_idx].item()
                            confusion_matrix[pred_cls, 0] += 1
                    for gt_idx in range(len(gt_bboxes)):
                        if gt_idx not in matched_gt_indices_set:
                            gt_cls = gt_categories[gt_idx].item()
                            confusion_matrix[0, gt_cls] += 1

                for category_idx in range(1, num_categories + 1):
                    pred_indices = (pred_categories == category_idx).nonzero(as_tuple=False).flatten()
                    gt_indices = (gt_categories == category_idx).nonzero(as_tuple=False).flatten()
                    pred_bboxes_cls = pred_bboxes[pred_indices]
                    gt_bboxes_cls = gt_bboxes[gt_indices]
                    matched_pred_indices, fp_indices, fn_indices = _match_boxes_by_iou(pred_bboxes_cls, None, gt_bboxes_cls, iou_threshold=iou_threshold)
                    true_positives[category_idx] += len(matched_pred_indices)
                    false_positives[category_idx] += len(fp_indices)
                    false_negatives[category_idx] += len(fn_indices)
            batch_idx += 1
            if compute_device.type == 'cuda' and batch_idx % 10 == 0:
                torch.cuda.empty_cache()

    if len(all_scores) > 0:
        max_score = max(all_scores)
        min_score = min(all_scores)
        mean_score = sum(all_scores) / len(all_scores)
        log_output(f"  [Diagnostic] Total predictions: {total_predictions}, Above threshold ({score_threshold}) predictions: {total_predictions_above_threshold}")
        log_output(f"  [Diagnostic] Score range: [{min_score:.4f}, {max_score:.4f}], Average: {mean_score:.4f}")
        log_output(f"  [Diagnostic] Total ground truth boxes: {total_gt_boxes}")
        log_output(f"  [Diagnostic] Total TP: {true_positives.sum()}, Total FP: {false_positives.sum()}, Total FN: {false_negatives.sum()}")
    else:
        log_output(f"  [Diagnostic] Warning: Model did not output any detection boxes!")
    per_category_metrics = {}
    for category_idx in range(1, num_categories + 1):
        tp_count, fp_count, fn_count = true_positives[category_idx], false_positives[category_idx], false_negatives[category_idx]
        precision = tp_count / max(1, (tp_count + fp_count))
        recall = tp_count / max(1, (tp_count + fn_count))
        f1_score = 2 * precision * recall / max(1e-8, (precision + recall)) if (precision + recall) > 0 else 0.0
        per_category_metrics[category_idx] = {'precision': float(precision), 'recall': float(recall), 'f1': float(f1_score)}
    tp_total, fp_total, fn_total = true_positives.sum(), false_positives.sum(), false_negatives.sum()
    micro_precision = tp_total / max(1, (tp_total + fp_total))
    micro_recall = tp_total / max(1, (tp_total + fn_total))
    micro_f1 = 2 * micro_precision * micro_recall / max(1e-8, (micro_precision + micro_recall)) if (micro_precision + micro_recall) > 0 else 0.0
    result = {
        'per_class': per_category_metrics,
        'micro': {'precision': float(micro_precision), 'recall': float(micro_recall), 'f1': float(micro_f1)},
    }
    if return_extended:
        result['confusion_matrix'] = confusion_matrix
        result['iou_score_pairs'] = iou_score_pairs
        result['all_scores'] = all_scores
    return result


def save_per_class_f1_to_csv(per_class_metrics: dict, epoch: int, save_dir: Path, category_names: List[str]):
    """Save per-class F1 scores to CSV file."""
    csv_path = save_dir / 'per_class_f1.csv'
    file_exists = csv_path.exists()
    
    max_class_id = max(per_class_metrics.keys()) if per_class_metrics else 0
    
    with open(csv_path, 'a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            header = ['epoch'] + [category_names[i-1] if i > 0 and i <= len(category_names) else f'class_{i}' for i in range(1, max_class_id + 1)]
            writer.writerow(header)
        row = [epoch] + [per_class_metrics.get(i, {}).get('f1', 0.0) for i in range(1, max_class_id + 1)]
        writer.writerow(row)


def plot_confusion_matrix(confusion_matrix: np.ndarray, category_names: List[str], save_path: Path, epoch: int):
    """Plot confusion matrix and save to PNG."""
    plt.figure(figsize=(12, 10))
    cm_normalized = confusion_matrix.astype('float') / (confusion_matrix.sum(axis=1)[:, np.newaxis] + 1e-8)
    labels = ['BG'] + category_names
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title(f'Confusion Matrix (Epoch {epoch})')
    plt.ylabel('Predicted')
    plt.xlabel('Actual')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def visualize_detections(detection_model, data_loader, compute_device, save_dir: Path, epoch: int, 
                         num_images: int = 8, score_threshold: float = 0.45, iou_threshold: float = 0.5,
                         category_names: List[str] = None):
    """Visualize detection results (GT: green, TP: blue, FP: red, FN: yellow dashed)."""
    detection_model.eval()
    save_path = save_dir / f'detections_epoch_{epoch:03d}.png'
    
    images_to_visualize = []
    with torch.no_grad():
        for batch_idx, (input_images, annotations) in enumerate(data_loader):
            if len(images_to_visualize) >= num_images:
                break
            input_images_device = [img.to(compute_device) for img in input_images]
            predictions = detection_model(input_images_device)
            
            for img, pred, ann in zip(input_images, predictions, annotations):
                if len(images_to_visualize) >= num_images:
                    break
                
                img_np = img.permute(1, 2, 0).cpu().numpy()
                if img_np.max() <= 1.0:
                    img_np = (img_np * 255).astype(np.uint8)
                else:
                    img_np = img_np.astype(np.uint8)
                
                img_pil = Image.fromarray(img_np)
                from PIL import ImageDraw, ImageFont
                draw = ImageDraw.Draw(img_pil)
                
                pred_boxes = pred['boxes'].detach().cpu()
                pred_labels = pred['labels'].detach().cpu()
                pred_scores = pred['scores'].detach().cpu()
                gt_boxes = ann['boxes'].detach().cpu()
                gt_labels = ann['labels'].detach().cpu()
                
                score_mask = pred_scores >= score_threshold
                pred_boxes = pred_boxes[score_mask]
                pred_labels = pred_labels[score_mask]
                pred_scores = pred_scores[score_mask]
                
                if len(pred_boxes) > 0 and len(gt_boxes) > 0:
                    iou_matrix = box_iou(pred_boxes, gt_boxes).numpy()
                    matched_pred_indices = set()
                    matched_gt_indices = set()
                    sorted_indices = np.dstack(np.unravel_index(np.argsort(-iou_matrix.ravel()), iou_matrix.shape))[0]
                    
                    for pred_idx, gt_idx in sorted_indices:
                        if iou_matrix[pred_idx, gt_idx] < iou_threshold:
                            break
                        if pred_idx in matched_pred_indices or gt_idx in matched_gt_indices:
                            continue
                        matched_pred_indices.add(pred_idx)
                        matched_gt_indices.add(gt_idx)
                    
                    for pred_idx in range(len(pred_boxes)):
                        box = pred_boxes[pred_idx].tolist()
                        label = pred_labels[pred_idx].item()
                        score = pred_scores[pred_idx].item()
                        if pred_idx in matched_pred_indices:
                            draw.rectangle(box, outline='blue', width=2)
                        else:
                            draw.rectangle(box, outline='red', width=2)
                        if category_names and label <= len(category_names):
                            label_text = f"{category_names[label-1]}: {score:.2f}"
                        else:
                            label_text = f"Class {label}: {score:.2f}"
                        draw.text((box[0], box[1]), label_text, fill='blue' if pred_idx in matched_pred_indices else 'red')
                    
                    for gt_idx in range(len(gt_boxes)):
                        box = gt_boxes[gt_idx].tolist()
                        label = gt_labels[gt_idx].item()
                        if gt_idx not in matched_gt_indices:
                            draw.rectangle(box, outline='yellow', width=3)
                            if category_names and label <= len(category_names):
                                label_text = f"{category_names[label-1]} (FN)"
                            else:
                                label_text = f"Class {label} (FN)"
                            draw.text((box[0], box[1]), label_text, fill='yellow')
                        else:
                            draw.rectangle(box, outline='green', width=2)
                
                else:
                    for box in gt_boxes:
                        draw.rectangle(box.tolist(), outline='green', width=2)
                
                images_to_visualize.append(np.array(img_pil))
    
    if len(images_to_visualize) > 0:
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        axes = axes.flatten()
        for idx, img in enumerate(images_to_visualize):
            if idx < len(axes):
                axes[idx].imshow(img)
                axes[idx].axis('off')
                axes[idx].set_title(f'Image {idx+1}')
        for idx in range(len(images_to_visualize), len(axes)):
            axes[idx].axis('off')
        plt.suptitle(f'Detection Results (Epoch {epoch})\nGreen: GT, Blue: TP, Red: FP, Yellow: FN', fontsize=14)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()


def plot_confidence_distribution(all_scores: List[float], save_path: Path, epoch: int):
    """Plot confidence score distribution histogram."""
    if len(all_scores) == 0:
        return
    plt.figure(figsize=(10, 6))
    plt.hist(all_scores, bins=20, edgecolor='black', alpha=0.7)
    plt.xlabel('Confidence Score')
    plt.ylabel('Frequency')
    plt.title(f'Confidence Score Distribution (Epoch {epoch})')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_iou_score_scatter(iou_score_pairs: List[Tuple[float, float]], save_path: Path, epoch: int):
    """Plot IoU-score scatter plot."""
    if len(iou_score_pairs) == 0:
        return
    scores, ious = zip(*iou_score_pairs)
    plt.figure(figsize=(10, 6))
    plt.scatter(scores, ious, alpha=0.5, s=10)
    plt.xlabel('Confidence Score')
    plt.ylabel('IoU')
    plt.title(f'IoU vs Score Scatter Plot (Epoch {epoch})')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def compute_pr_auc_metrics(detection_model, data_loader, compute_device, iou_threshold=0.5, num_categories: int = None, num_thresholds: int = 101) -> dict:
    """Compute PR-AUC by sweeping score thresholds; returns micro PR-AUC."""
    """Note: AUC-ROC is not well-defined for detection; PR-AUC is more meaningful."""
    detection_model.eval()
    if num_categories is None:
        raise ValueError('num_categories required for PR-AUC evaluation')
    all_predictions = []
    all_annotations = []
    with torch.no_grad():
        for input_images, annotations in data_loader:
            input_images = [img.to(compute_device) for img in input_images]
            predictions = detection_model(input_images)
            for pred, ann in zip(predictions, annotations):
                all_predictions.append({
                    'boxes': pred['boxes'].detach().cpu(),
                    'scores': pred['scores'].detach().cpu(),
                    'labels': pred['labels'].detach().cpu(),
                })
                all_annotations.append({
                    'boxes': ann['boxes'].detach().cpu(),
                    'labels': ann['labels'].detach().cpu(),
                })
    threshold_values = np.linspace(0.0, 1.0, num_thresholds)
    precision_values, recall_values = [], []
    for threshold in threshold_values:
        tp_count = fp_count = fn_count = 0
        for pred, ann in zip(all_predictions, all_annotations):
            score_mask = pred['scores'] >= threshold
            pred_bboxes = pred['boxes'][score_mask]
            pred_categories = pred['labels'][score_mask]
            gt_bboxes = ann['boxes']
            gt_categories = ann['labels']
            for category_idx in range(1, num_categories + 1):
                pred_indices = (pred_categories == category_idx).nonzero(as_tuple=False).flatten()
                gt_indices = (gt_categories == category_idx).nonzero(as_tuple=False).flatten()
                matched_pred_indices, fp_indices, fn_indices = _match_boxes_by_iou(pred_bboxes[pred_indices], None, gt_bboxes[gt_indices], iou_threshold=iou_threshold)
                tp_count += len(matched_pred_indices); fp_count += len(fp_indices); fn_count += len(fn_indices)
        precision = tp_count / max(1, (tp_count + fp_count))
        recall = tp_count / max(1, (tp_count + fn_count))
        precision_values.append(precision); recall_values.append(recall)
    sort_indices = np.argsort(recall_values)
    recall_values = np.array(recall_values)[sort_indices]
    precision_values = np.array(precision_values)[sort_indices]
    pr_auc_value = float(np.trapezoid(precision_values, recall_values))
    return {'pr_auc_micro': pr_auc_value, 'pr_curve': {'recall': recall_values.tolist(), 'precision': precision_values.tolist()}}


def measure_performance(detection_model, data_loader, compute_device, num_samples: int = 100):
    """Monitor model inference speed and GPU memory usage."""
    detection_model.eval()
    inference_times = []
    memory_stats = []
    if compute_device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(compute_device)
    with torch.no_grad():
        for batch_idx, (input_images, annotations) in enumerate(data_loader):
            if batch_idx >= num_samples:
                break
            input_images = [img.to(compute_device) for img in input_images]
            if batch_idx == 0:
                _ = detection_model(input_images)
                if compute_device.type == 'cuda':
                    torch.cuda.synchronize(compute_device)
            if compute_device.type == 'cuda':
                torch.cuda.synchronize(compute_device)
            start_timestamp = time.time()
            _ = detection_model(input_images)
            if compute_device.type == 'cuda':
                torch.cuda.synchronize(compute_device)
            end_timestamp = time.time()
            elapsed_time = (end_timestamp - start_timestamp) * 1000
            inference_times.append(elapsed_time)
            if compute_device.type == 'cuda':
                current_mem = torch.cuda.memory_allocated(compute_device) / 1024**2
                peak_mem = torch.cuda.max_memory_allocated(compute_device) / 1024**2
                memory_stats.append({'current': current_mem, 'peak': peak_mem})
    if len(inference_times) == 0:
        log_output("Warning: No inference time data collected.")
        return {
            'avg_time_ms': 0.0,
            'std_time_ms': 0.0,
            'fps': 0.0,
            'memory_stats': memory_stats if memory_stats else None,
        }
    avg_time = np.mean(inference_times)
    std_time = np.std(inference_times)
    min_time = np.min(inference_times)
    max_time = np.max(inference_times)
    fps_value = 1000.0 / avg_time if avg_time > 0 else 0
    log_output(f"\n=== Inference Speed & Memory Monitoring ===")
    log_output(f"Number of samples: {num_samples}")
    log_output(f"Inference time (ms): avg={avg_time:.2f}, std={std_time:.2f}, min={min_time:.2f}, max={max_time:.2f}")
    log_output(f"FPS: {fps_value:.2f}")
    if compute_device.type == 'cuda' and memory_stats:
        avg_current_mem = np.mean([m['current'] for m in memory_stats])
        avg_peak_mem = np.mean([m['peak'] for m in memory_stats])
        max_peak_mem = np.max([m['peak'] for m in memory_stats])
        log_output(f"GPU Memory (MB): current_avg={avg_current_mem:.2f}, peak_avg={avg_peak_mem:.2f}, peak_max={max_peak_mem:.2f}")
    log_output("=" * 40)
    return {
        'avg_time_ms': avg_time,
        'std_time_ms': std_time,
        'fps': fps_value,
        'memory_stats': memory_stats if memory_stats else None,
    }


def visualize_confusion_matrix(detection_model, data_loader, compute_device, category_names: List[str], iou_threshold=0.5, score_threshold=0.5, save_path: str = None):
    """Compute and plot confusion matrix for object detection."""
    detection_model.eval()
    num_categories = len(category_names)
    confusion_matrix = np.zeros((num_categories + 1, num_categories + 1), dtype=np.int64)
    with torch.no_grad():
        for input_images, annotations in data_loader:
            input_images = [img.to(compute_device) for img in input_images]
            predictions = detection_model(input_images)
            for pred, ann in zip(predictions, annotations):
                score_mask = pred['scores'].detach().cpu() >= score_threshold
                pred_bboxes = pred['boxes'].detach().cpu()[score_mask]
                pred_categories = pred['labels'].detach().cpu()[score_mask]
                gt_bboxes = ann['boxes'].detach().cpu()
                gt_categories = ann['labels'].detach().cpu()
                if len(pred_bboxes) > 0 and len(gt_bboxes) > 0:
                    iou_matrix = box_iou(pred_bboxes, gt_bboxes).numpy()
                    matched_pred_indices, matched_gt_indices = set(), set()
                    sorted_indices = np.dstack(np.unravel_index(np.argsort(-iou_matrix.ravel()), iou_matrix.shape))[0]
                    for pred_idx, gt_idx in sorted_indices:
                        if iou_matrix[pred_idx, gt_idx] < iou_threshold:
                            break
                        if pred_idx in matched_pred_indices or gt_idx in matched_gt_indices:
                            continue
                        matched_pred_indices.add(int(pred_idx))
                        matched_gt_indices.add(int(gt_idx))
                        pred_category = int(pred_categories[pred_idx])
                        gt_category = int(gt_categories[gt_idx])
                        confusion_matrix[gt_category, pred_category] += 1
                    for pred_idx in range(len(pred_bboxes)):
                        if pred_idx not in matched_pred_indices:
                            pred_category = int(pred_categories[pred_idx])
                            confusion_matrix[0, pred_category] += 1
                    for gt_idx in range(len(gt_bboxes)):
                        if gt_idx not in matched_gt_indices:
                            gt_category = int(gt_categories[gt_idx])
                            confusion_matrix[gt_category, 0] += 1
                elif len(pred_bboxes) > 0:
                    for pred_idx in range(len(pred_bboxes)):
                        pred_category = int(pred_categories[pred_idx])
                        confusion_matrix[0, pred_category] += 1
                elif len(gt_bboxes) > 0:
                    for gt_idx in range(len(gt_bboxes)):
                        gt_category = int(gt_categories[gt_idx])
                        confusion_matrix[gt_category, 0] += 1
    plt.figure(figsize=(12, 10))
    category_labels = ['background'] + category_names
    sns.heatmap(confusion_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=category_labels, yticklabels=category_labels, cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix', fontsize=16)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        log_output(f"Confusion matrix saved to {save_path}")
    else:
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        log_output("Confusion matrix saved to confusion_matrix.png")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, default='./dataset', help='Dataset root directory')
    parser.add_argument('--epochs', type=int, default=20, help='Total number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size (reduce to 16 or 8 if GPU memory is insufficient)')
    parser.add_argument('--lr', type=float, default=2e-4, help='Learning rate (optimized: reduced to reduce false positives)')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay (for AdamW optimizer)')
    parser.add_argument('--num_workers', type=int, default=2, help='Number of worker processes for data loader')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='Training device (cuda or cpu)')
    parser.add_argument('--no_pretrain', action='store_true', help='Do not use pretrained model (set this flag to True)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--val_ratio', type=float, default=0.1, help='Validation set ratio (not used in this script)')
    parser.add_argument('--save_dir', type=str, default='./runs_frcnn', help='Model save directory')
    parser.add_argument('--eval_map', action='store_true', help='Compute mAP/mAR after each epoch')
    parser.add_argument('--eval_prf1', action='store_true', help='Compute P/R/F1 after each epoch')
    parser.add_argument('--eval_prauc', action='store_true', help='Compute PR-AUC (micro average) after training')
    parser.add_argument('--iou_eval', type=float, default=0.5, help='IoU threshold for PR/F1 and PR-AUC')
    parser.add_argument('--conf_thr', type=float, default=0.45, help='Score threshold for PR/F1 (optimized: 0.45 to improve precision from 0.43 to 0.60+)')
    parser.add_argument('--roi_batch_size', type=int, default=1024, help='Total number of samples for ROI sampling (per image)')
    parser.add_argument('--roi_positive_fraction', type=float, default=0.5, help='ROI positive sample ratio (optimized: increased to add more positive samples)')
    parser.add_argument('--roi_fg_thresh', type=float, default=0.5, help='IoU threshold for positive samples (optimized: reduced to add more positive samples)')
    parser.add_argument('--roi_bg_thresh', type=float, default=0.3, help='IoU threshold for negative samples (optimized: reduced to reduce false positives)')
    parser.add_argument('--nms_thresh', type=float, default=0.5, help='NMS threshold for ROI stage (optimized: increased to reduce duplicate detections)')
    parser.add_argument('--early_stop_patience', type=int, default=10, help='Early stopping patience (stop training after how many consecutive epochs with no improvement in both loss and mAP)')
    parser.add_argument('--early_stop_min_delta', type=float, default=0.0, help='Early stopping minimum improvement threshold (loss improvement or mAP increase must exceed this value to be considered valid)')
    parser.add_argument('--early_stop_map_delta', type=float, default=0.001, help='Minimum threshold for mAP improvement (mAP increase must exceed this value to be considered valid)')
    parser.add_argument('--monitor_speed_memory', action='store_true', help='Monitor inference speed and memory usage after training')
    parser.add_argument('--monitor_samples', type=int, default=100, help='Number of samples to use when monitoring inference speed and memory')
    parser.add_argument('--use_class_weights', action='store_true', help='Use class weights to handle class imbalance (note: may increase false positives)')
    parser.add_argument('--class_weight_power', type=float, default=0.5, help='Power for class weight calculation (0.5=sqrt inverse, 1.0=simple inverse, larger value gives more weight to rare classes)')
    parser.add_argument('--focal_alpha', type=float, default=0.5, help='Focal loss alpha parameter (optimized: increased positive sample weight, reduced false positives)')
    parser.add_argument('--focal_gamma', type=float, default=1.5, help='Focal loss gamma parameter (optimized: reduced over-focus on hard samples, reduced false positives)')
    parser.add_argument('--use_balanced_sampling', action='store_true', help='Use class-balanced sampling (oversample rare classes, note: may increase false positives)')
    parser.add_argument('--freeze_backbone_epochs', type=int, default=0, help='Number of epochs to freeze backbone (0 means no freezing, speeds up training and saves memory)')
    parser.add_argument('--rpn_pre_nms_top_n_train', type=int, default=1000, help='RPN pre-NMS top N proposals during training (reduced from 2000 to reduce false positives)')
    parser.add_argument('--rpn_post_nms_top_n_train', type=int, default=1000, help='RPN post-NMS top N proposals during training (reduced from 2000 to reduce false positives)')
    parser.add_argument('--rpn_pre_nms_top_n_test', type=int, default=500, help='RPN pre-NMS top N proposals during testing (reduced from 1000 to reduce false positives)')
    parser.add_argument('--rpn_post_nms_top_n_test', type=int, default=500, help='RPN post-NMS top N proposals during testing (reduced from 1000 to reduce false positives)')
    args = parser.parse_args()
    
    args.save_per_class_f1 = True
    args.plot_confusion_matrix = True
    args.confusion_matrix_interval = 5
    args.visualize_detections = True
    args.detection_visualization_interval = 5
    args.detection_visualization_num_images = 8
    args.plot_confidence_distribution = True
    args.plot_iou_score_scatter = True
    
    if not args.eval_prf1:
        args.eval_prf1 = True
        log_output("Note: PR/F1 evaluation is automatically enabled to generate visualizations and statistics.")

    global LOG_FILE_PATH
    save_dir_path = Path(args.save_dir)
    save_dir_path.mkdir(parents=True, exist_ok=True)
    LOG_FILE_PATH = save_dir_path / 'training_results.log'
    LOG_FILE_PATH.write_text('', encoding='utf-8')
    log_output(f"Log file: {LOG_FILE_PATH.resolve()}")

    set_seed(args.seed)
    dataset_root = Path(args.data_root)

    category_names = load_class_names(dataset_root)
    num_categories = len(category_names)
    log_output(f"Classes ({num_categories}): {category_names}")

    compute_device = torch.device(args.device)

    if compute_device.type == 'cuda':
        torch.cuda.empty_cache()
        log_output(f"GPU: {torch.cuda.get_device_name(0)}")
        total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        log_output(f"Total GPU Memory: {total_memory:.2f} GB")
        log_output(f"Batch size: {args.batch_size} (Suggestion: reduce to 16 or 8 if GPU memory is insufficient)")

    detection_model = build_model(
        num_categories=num_categories,
        use_pretrained=not args.no_pretrain,
        rpn_pre_nms_top_n_train=args.rpn_pre_nms_top_n_train,
        rpn_post_nms_top_n_train=args.rpn_post_nms_top_n_train,
        rpn_pre_nms_top_n_test=args.rpn_pre_nms_top_n_test,
        rpn_post_nms_top_n_test=args.rpn_post_nms_top_n_test
    )
    detection_model.roi_heads.batch_size_per_image = args.roi_batch_size
    detection_model.roi_heads.positive_fraction = args.roi_positive_fraction
    detection_model.roi_heads.box_fg_iou_thresh = args.roi_fg_thresh
    detection_model.roi_heads.box_bg_iou_thresh = args.roi_bg_thresh
    detection_model.roi_heads.nms_thresh = args.nms_thresh
    detection_model.train()
    log_output(f"RPN parameters: pre_nms_top_n(train)={detection_model.rpn.pre_nms_top_n()}, post_nms_top_n(train)={detection_model.rpn.post_nms_top_n()}")
    detection_model.eval()
    log_output(f"RPN parameters: pre_nms_top_n(test)={detection_model.rpn.pre_nms_top_n()}, post_nms_top_n(test)={detection_model.rpn.post_nms_top_n()}")
    detection_model.to(compute_device)

    if compute_device.type == 'cuda':
        torch.cuda.empty_cache()

    training_dataset = DetectionDataset(dataset_root, 'train', category_names)
    validation_dataset = DetectionDataset(dataset_root, 'valid', category_names)

    train_class_counts = training_dataset.get_class_counts()
    log_output("\n" + "="*60)
    log_output("Training set class statistics:")
    log_output("="*60)
    total_train_samples = sum(train_class_counts.values())
    for class_id, count in sorted(train_class_counts.items()):
        if class_id > 0 and class_id <= len(category_names):
            class_name = category_names[class_id - 1]
            frequency = count / total_train_samples if total_train_samples > 0 else 0
            log_output(f"  {class_name} (ID {class_id}): {count}  samples ({frequency*100:.2f}%)")
    log_output(f"Total samples: {total_train_samples}")
    log_output("="*60 + "\n")

    class_weights_cpu = training_dataset.get_class_weights(power=args.class_weight_power)

    class_weights_for_loss = None
    if args.use_class_weights:
        log_output("Class weights (based on training set frequency):")
        for class_id in range(1, len(category_names) + 1):
            if class_id < len(class_weights_cpu):
                class_name = category_names[class_id - 1]
                weight = class_weights_cpu[class_id].item()
                count = train_class_counts.get(class_id, 0)
                log_output(f"  {class_name}: {weight:.4f} (Sample count: {count})")
        log_output("")
        class_weights_for_loss = class_weights_cpu.to(compute_device)

    roi_heads_module.fastrcnn_loss = make_focal_loss_fn(
        gamma=args.focal_gamma,
        alpha=args.focal_alpha,
        class_weights=class_weights_for_loss
    )
    log_output(f"Focal Loss parameters: gamma={args.focal_gamma}, alpha={args.focal_alpha}, "
              f"Use class weights={'Yes' if args.use_class_weights else 'No'}")

    if args.use_balanced_sampling:
        sample_weights = []
        log_output("Computing sample weights for balanced sampling...")
        for idx in range(len(training_dataset)):
            image_path = training_dataset.image_paths[idx]
            label_path = (training_dataset.label_dir / image_path.name).with_suffix('.txt')
            if not label_path.exists():
                sample_weights.append(1.0)
                continue

            try:
                input_image = Image.open(image_path).convert('RGB')
                img_width, img_height = input_image.size
                _, categories = training_dataset._read_annotations(label_path, img_width, img_height)

                if len(categories) == 0:
                    sample_weights.append(1.0)
                else:
                    sample_weight = class_weights_cpu[categories].mean().item()
                    sample_weights.append(sample_weight)
            except Exception as e:
                sample_weights.append(1.0)

        from torch.utils.data import WeightedRandomSampler
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )
        training_loader = DataLoader(training_dataset, batch_size=args.batch_size, sampler=sampler,
                                  num_workers=args.num_workers, collate_fn=batch_collate_fn, pin_memory=True)
        log_output(f"Using class-balanced sampling (WeightedRandomSampler), sample weight range: "
                  f"[{min(sample_weights):.4f}, {max(sample_weights):.4f}]")
    else:
        training_loader = DataLoader(training_dataset, batch_size=args.batch_size, shuffle=True,
                                  num_workers=args.num_workers, collate_fn=batch_collate_fn, pin_memory=True)

    validation_loader = DataLoader(validation_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, collate_fn=batch_collate_fn, pin_memory=True)

    sample_images, sample_annotations = next(iter(training_loader))
    log_output(f"Augmented image shape: {sample_images[0].shape}, Augmented boxes shape: {sample_annotations[0]['boxes'].shape}")

    if args.freeze_backbone_epochs > 0:
        for p in detection_model.backbone.parameters():
            p.requires_grad = False
        log_output(f"Backbone frozen for first {args.freeze_backbone_epochs} epochs (speeds up training and saves memory)")

    trainable_params = [p for p in detection_model.parameters() if p.requires_grad]
    optimizer_engine = optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    learning_rate_scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer_engine, mode='min', factor=0.5, patience=3, threshold=1e-3
    )

    best_validation_loss = float('inf')
    best_map = 0.0
    best_epoch = 0
    best_epoch_loss = 0
    best_epoch_map = 0.0
    stagnation_count = 0
    training_start = time.time()
    epoch_metrics: List[Dict[str, Optional[float]]] = []

    for epoch_num in tqdm(range(1, args.epochs + 1), desc="Epochs"):
        if args.freeze_backbone_epochs > 0 and epoch_num == args.freeze_backbone_epochs + 1:
            if compute_device.type == 'cuda':
                torch.cuda.empty_cache()
            for p in detection_model.backbone.parameters():
                p.requires_grad = True
            trainable_params = [p for p in detection_model.parameters() if p.requires_grad]
            del optimizer_engine
            if compute_device.type == 'cuda':
                torch.cuda.empty_cache()
            optimizer_engine = optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
            learning_rate_scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer_engine, mode='min', factor=0.5, patience=3, threshold=1e-3
            )
            log_output(f"Backbone unfrozen at epoch {epoch_num}, fine-tuning all parameters")
        train_loss = train_epoch(detection_model, optimizer_engine, training_loader, compute_device, epoch_num)
        if compute_device.type == 'cuda':
            torch.cuda.empty_cache()
        validation_loss = compute_validation_loss(detection_model, validation_loader, compute_device)
        if compute_device.type == 'cuda':
            torch.cuda.empty_cache()

        map_value = map_50 = map_75 = mar_100 = None
        precision_micro = recall_micro = f1_micro = None

        if args.eval_map:
            map_results = compute_map_metrics(detection_model, validation_loader, compute_device)
            if compute_device.type == 'cuda':
                torch.cuda.empty_cache()
            if map_results:
                log_output('[mAP/mAR]', {k: round(v, 4) if isinstance(v, float) else v for k, v in map_results.items() if isinstance(v, (float, int))})
                map_value = map_results.get('map')
                map_50 = map_results.get('map_50')
                map_75 = map_results.get('map_75')
                mar_100 = map_results.get('mar_100')

        is_best_model = False
        improvement_reason = []

        if map_value is not None:
            map_improved = map_value > best_map + args.early_stop_map_delta
            loss_improved = validation_loss < best_validation_loss - args.early_stop_min_delta

            if map_improved:
                is_best_model = True
                improvement_reason.append(f"mAP improved: {best_map:.4f} -> {map_value:.4f} (+{map_value - best_map:.4f})")
                best_map = map_value
                best_validation_loss = validation_loss
                best_epoch = epoch_num
                best_epoch_loss = validation_loss
                best_epoch_map = map_value
            elif loss_improved and map_value >= best_map - args.early_stop_map_delta:
                is_best_model = True
                improvement_reason.append(f"loss decreased: {best_validation_loss:.4f} -> {validation_loss:.4f} (-{best_validation_loss - validation_loss:.4f})")
                if map_value > best_map:
                    improvement_reason.append(f"mAP also improved: {best_map:.4f} -> {map_value:.4f}")
                best_validation_loss = validation_loss
                if map_value > best_map:
                    best_map = map_value
                best_epoch = epoch_num
                best_epoch_loss = validation_loss
                best_epoch_map = map_value
        else:
            if validation_loss < best_validation_loss - args.early_stop_min_delta:
                is_best_model = True
                improvement_reason.append(f"loss decreased: {best_validation_loss:.4f} -> {validation_loss:.4f} (-{best_validation_loss - validation_loss:.4f})")
                best_validation_loss = validation_loss
                best_epoch = epoch_num
                best_epoch_loss = validation_loss

        if is_best_model:
            stagnation_count = 0
            checkpoint_info = {
                'model': detection_model.state_dict(),
                'epoch': epoch_num,
                'val_loss': validation_loss,
                'classes': category_names
            }
            if map_value is not None:
                checkpoint_info['map'] = map_value
                checkpoint_info['map_50'] = map_50
                checkpoint_info['map_75'] = map_75
            torch.save(checkpoint_info, Path(args.save_dir) / 'best.pth')
            log_output(f"Saved best model (epoch {epoch_num}): " + ", ".join(improvement_reason))
            if map_value is not None:
                log_output(f"   Current best: loss={best_validation_loss:.4f}, mAP={best_map:.4f}")
            else:
                log_output(f"   Current best: loss={best_validation_loss:.4f}")
        else:
            loss_no_improve = validation_loss >= best_validation_loss - args.early_stop_min_delta
            if map_value is not None:
                map_no_improve = map_value <= best_map + args.early_stop_map_delta
                if loss_no_improve and map_no_improve:
                    stagnation_count += 1
                    log_output(f"No improvement (patience: {stagnation_count}/{args.early_stop_patience}): "
                             f"loss={validation_loss:.4f} (best: {best_validation_loss:.4f}), "
                             f"mAP={map_value:.4f} (best: {best_map:.4f})")
                else:
                    stagnation_count = 0
            else:
                if loss_no_improve:
                    stagnation_count += 1
                    log_output(f"No improvement (patience: {stagnation_count}/{args.early_stop_patience}): "
                             f"loss={validation_loss:.4f} (best: {best_validation_loss:.4f})")
                else:
                    stagnation_count = 0
        if args.eval_prf1:
            log_output(f"\n[Evaluating PR/F1] Using thresholds: score_threshold={args.conf_thr}, iou_threshold={args.iou_eval}")
            return_extended = True
            prf1_results = compute_prf1_metrics(detection_model, validation_loader, compute_device, iou_threshold=args.iou_eval, score_threshold=args.conf_thr, num_categories=num_categories, return_extended=return_extended)
            if compute_device.type == 'cuda':
                torch.cuda.empty_cache()
            micro_metrics = {k: round(v, 4) for k, v in prf1_results['micro'].items()}
            log_output('[P/R/F1 micro]', micro_metrics)
            precision_micro = prf1_results['micro'].get('precision')
            recall_micro = prf1_results['micro'].get('recall')
            f1_micro = prf1_results['micro'].get('f1')
            
            save_per_class_f1_to_csv(prf1_results['per_class'], epoch_num, save_dir_path, category_names)
            
            if epoch_num % args.confusion_matrix_interval == 0:
                if 'confusion_matrix' in prf1_results:
                    confmat_path = save_dir_path / f'confmat_epoch_{epoch_num:03d}.png'
                    plot_confusion_matrix(prf1_results['confusion_matrix'], category_names, confmat_path, epoch_num)
                    log_output(f"Saved confusion matrix to {confmat_path}")
            
            if 'all_scores' in prf1_results:
                conf_dist_path = save_dir_path / f'confidence_dist_epoch_{epoch_num:03d}.png'
                plot_confidence_distribution(prf1_results['all_scores'], conf_dist_path, epoch_num)
            
            if 'iou_score_pairs' in prf1_results:
                iou_scatter_path = save_dir_path / f'iou_score_scatter_epoch_{epoch_num:03d}.png'
                plot_iou_score_scatter(prf1_results['iou_score_pairs'], iou_scatter_path, epoch_num)
            
            log_output('\n[P/R/F1 per-class]:')
            for category_idx in range(1, num_categories + 1):
                if category_idx in prf1_results['per_class']:
                    category_metrics = prf1_results['per_class'][category_idx]
                    category_name = category_names[category_idx - 1] if category_idx - 1 < len(category_names) else f'Class_{category_idx}'
                    log_output(f"  {category_name}: P={category_metrics['precision']:.4f}, R={category_metrics['recall']:.4f}, F1={category_metrics['f1']:.4f}")
            log_output('')

            if precision_micro == 0.0 and recall_micro == 0.0:
                log_output("  Warning: All P/R/F1 metrics are 0.0, possible reasons:")
                log_output("    1. Too few training epochs (currently only trained a few epochs), model has not learned effective features yet")
                log_output("    2. Evaluation threshold too high (current score_threshold={}), suggest reducing to 0.05-0.1".format(args.conf_thr))
                log_output("    3. Model output detection scores are too low, all predictions are filtered")
                log_output("    Suggestion: Continue training for more epochs, or reduce --conf_thr parameter\n")
        
        if epoch_num % args.detection_visualization_interval == 0:
            visualize_detections(detection_model, validation_loader, compute_device, save_dir_path, epoch_num,
                               num_images=args.detection_visualization_num_images, score_threshold=args.conf_thr,
                               iou_threshold=args.iou_eval, category_names=category_names)
            log_output(f"Saved detection visualizations for epoch {epoch_num}")

        epoch_summary = {
            'epoch': epoch_num,
            'train_loss': train_loss,
            'val_loss': validation_loss,
            'map': map_value,
            'map_50': map_50,
            'map_75': map_75,
            'mar_100': mar_100,
            'precision_micro': precision_micro,
            'recall_micro': recall_micro,
            'f1_micro': f1_micro,
            'pr_auc_micro': None,
        }

        epoch_metrics.append(epoch_summary)

        prev_lr = optimizer_engine.param_groups[0]['lr']
        learning_rate_scheduler.step(validation_loss)
        new_lr = optimizer_engine.param_groups[0]['lr']
        if new_lr < prev_lr:
            log_output(f"Learning rate reduced from {prev_lr:.6f} to {new_lr:.6f}")

        summary_parts = [
            f"Epoch {epoch_num}",
            f"train_loss={train_loss:.4f}",
            f"val_loss={validation_loss:.4f}",
            f"lr={new_lr:.6f}",
        ]
        if map_value is not None:
            summary_parts.append(f"mAP={map_value:.4f}")
        if precision_micro is not None and recall_micro is not None and f1_micro is not None:
            summary_parts.append(f"micro(P/R/F1)={precision_micro:.4f}/{recall_micro:.4f}/{f1_micro:.4f}")
        log_output(" | ".join(summary_parts))

        if stagnation_count >= args.early_stop_patience:
            log_output(f"Early stopping triggered (epoch {epoch_num}): Consecutive {args.early_stop_patience}  epochs with no improvement in both loss and mAP")
            if map_value is not None:
                log_output(f"   Best model: epoch {best_epoch}, loss={best_epoch_loss:.4f}, mAP={best_epoch_map:.4f}")
            else:
                log_output(f"   Best model: epoch {best_epoch}, loss={best_epoch_loss:.4f}")
            break

        checkpoint_path = Path(args.save_dir) / f"epoch{epoch_num:03d}_val{validation_loss:.4f}.pth"
        torch.save({'model': detection_model.state_dict(), 'epoch': epoch_num, 'val_loss': validation_loss, 'classes': category_names}, checkpoint_path)

    if args.plot_confusion_matrix:
        confusion_matrix_path = Path(args.save_dir) / 'confusion_matrix.png'
        visualize_confusion_matrix(detection_model, validation_loader, compute_device, category_names, iou_threshold=args.iou_eval, score_threshold=args.conf_thr, save_path=str(confusion_matrix_path))

    if args.monitor_speed_memory:
        measure_performance(detection_model, validation_loader, compute_device, num_samples=args.monitor_samples)

    pr_auc_overall = None
    if args.eval_prauc:
        pr_auc_results = compute_pr_auc_metrics(detection_model, validation_loader, compute_device, iou_threshold=args.iou_eval, num_categories=num_categories)
        pr_auc_overall = pr_auc_results.get('pr_auc_micro')
        log_output('[PR-AUC micro]', pr_auc_overall)
        if epoch_metrics:
            epoch_metrics[-1]['pr_auc_micro'] = pr_auc_overall

    total_training_time = time.time() - training_start
    total_epochs_run = len(epoch_metrics)
    log_output("\n=== Training Summary ===")
    log_output(f"Total epochs run: {total_epochs_run}")
    if best_epoch > 0:
        log_output(f"Best model (epoch {best_epoch}):")
        log_output(f"  Validation Loss: {best_epoch_loss:.4f}")
        if best_epoch_map > 0:
            log_output(f"  mAP: {best_epoch_map:.4f}")
        log_output(f"  Model saved to: {Path(args.save_dir) / 'best.pth'}")
    log_output(f"Total training time: {total_training_time/60:.2f} minutes ({total_training_time:.2f} seconds)")
    if pr_auc_overall is not None:
        log_output(f"Final PR-AUC (micro): {pr_auc_overall:.4f}")

    if epoch_metrics:
        metrics_csv_path = save_dir_path / 'training_log.csv'
        fieldnames = [
            'epoch', 'train_loss', 'val_loss',
            'map', 'map_50', 'map_75', 'mar_100',
            'precision_micro', 'recall_micro', 'f1_micro',
            'pr_auc_micro'
        ]
        with metrics_csv_path.open('w', newline='', encoding='utf-8') as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            for row in epoch_metrics:
                sanitized_row = {}
                for key in fieldnames:
                    value = row.get(key)
                    sanitized_row[key] = '' if value is None else value
                writer.writerow(sanitized_row)
        log_output(f"Epoch metrics saved to {metrics_csv_path.resolve()}")
        save_training_plots(epoch_metrics, save_dir_path)

    log_output('Training complete.')


if __name__ == '__main__':
    main()
