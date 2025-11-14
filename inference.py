"""
Inference script: Load trained model, detect objects in images and output results
Usage:
  python inference.py --model_path ./runs_frcnn/best.pth --image_path ./test_image.jpg
  python inference.py --model_path ./runs_frcnn/best.pth --image_dir ./test_images --output_dir ./results
"""

import argparse
import csv
import shutil
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import box_iou
from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.cm as cm
from typing import List, Tuple, Dict, Optional
import albumentations as A
from albumentations.pytorch import ToTensorV2
from collections import defaultdict
import cv2
from torchmetrics.detection.mean_ap import MeanAveragePrecision

def load_model(checkpoint_path: str, device: torch.device):
    """Load trained model"""
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model file does not exist: {checkpoint_path.absolute()}")

    if checkpoint_path.is_dir():
        best_path = checkpoint_path / 'best.pth'
        if best_path.exists():
            checkpoint_path = best_path
            print(f"Found best.pth in directory: {checkpoint_path.absolute()}")
        else:
            raise FileNotFoundError(f"best.pth not found in directory: {checkpoint_path.absolute()}")

    print(f"Loading model: {checkpoint_path.absolute()}")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if 'classes' not in checkpoint:
        raise ValueError(f"Model file format error: missing 'classes' key. Please ensure this is a model file saved by the training script.")
    if 'model' not in checkpoint:
        raise ValueError(f"Model file formatError: missing 'model' key. Please ensure this is a model file saved by the training script.")

    classes = checkpoint['classes']
    num_classes = len(classes)

    model = fasterrcnn_resnet50_fpn_v2(weights=None)
    feature_dim = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(feature_dim, num_classes + 1)

    try:
        model.load_state_dict(checkpoint['model'])
    except Exception as e:
        raise RuntimeError(f"Failed to load model weights: {e}\nPlease ensure the model file matches the code version.")

    model.to(device)
    model.eval()

    print(f"Model loaded successfully: {checkpoint_path.absolute()}")
    if 'epoch' in checkpoint:
        print(f"   Training epochs: {checkpoint['epoch']}")
    if 'val_loss' in checkpoint:
        print(f"   Validation loss: {checkpoint['val_loss']:.4f}")
    print(f"   Number of classes: {num_classes}")
    print(f"   Class names: {classes}")

    return model, classes

class GradCAM:
    """
    Grad-CAM implementation for Faster R-CNN
    Based on: https://arxiv.org/abs/1610.02391
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        self.hook_layers()

    def hook_layers(self):
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]

        def forward_hook(module, input, output):
            self.activations = output

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate_cam(self, input_image, target_class=None, target_box=None):
        """
        Generate Grad-CAM heatmap

        Args:
            input_image: Input image tensor [1, C, H, W]
            target_class: Target class index (if None, use highest scoring class)
            target_box: Target bounding box [x1, y1, x2, y2] (if None, use highest scoring box)

        Returns:
            heatmap: Grad-CAM heatmap
        """
        self.model.eval()
        input_image.requires_grad = True

        predictions = self.model(input_image)
        pred = predictions[0]

        if len(pred['boxes']) == 0:
            return None, None

        if target_box is None or target_class is None:
            scores = pred['scores']
            max_idx = torch.argmax(scores)
            target_box = pred['boxes'][max_idx:max_idx+1]
            target_class = pred['labels'][max_idx].item()
            target_score = scores[max_idx].item()
        else:
            boxes = pred['boxes']
            labels = pred['labels']
            scores = pred['scores']

            matching_mask = (labels == target_class)
            if matching_mask.sum() == 0:
                return None, None

            matching_boxes = boxes[matching_mask]
            matching_scores = scores[matching_mask]

            target_box_tensor = target_box.unsqueeze(0) if target_box.dim() == 1 else target_box
            ious = box_iou(target_box_tensor, matching_boxes)[0]
            best_match_idx = torch.argmax(ious)
            target_score = matching_scores[best_match_idx].item()


        self.model.zero_grad()
        target_score_tensor = torch.tensor([target_score], device=input_image.device)
        target_score_tensor.backward()

        if self.gradients is None or self.activations is None:
            return None, None

        gradients = self.gradients[0]
        activations = self.activations[0]

        weights = torch.mean(gradients, dim=(1, 2))

        cam = torch.zeros(activations.shape[1:], dtype=torch.float32, device=activations.device)
        for i, w in enumerate(weights):
            cam += w * activations[i, :, :]

        cam = F.relu(cam)

        if cam.max() > 0:
            cam = cam / cam.max()

        return cam.cpu().numpy(), target_class

def get_target_layer(model):
    """
    Get the target layer for Grad-CAM (backbone's last convolutional layer)
    For Faster R-CNN with ResNet backbone, we target the last conv layer before FPN
    """
    try:
        backbone = model.backbone
        if hasattr(backbone, 'body'):
            body = backbone.body
            if hasattr(body, 'layer4'):
                layer4 = body.layer4
                if hasattr(layer4, '__len__'):
                    last_block = layer4[-1]
                    if hasattr(last_block, 'conv3'):
                        return last_block.conv3
                    elif hasattr(last_block, 'conv2'):
                        return last_block.conv2
        elif hasattr(backbone, 'fpn'):
            fpn = backbone.fpn
            if hasattr(fpn, 'inner_blocks'):
                inner_blocks = fpn.inner_blocks
                if hasattr(inner_blocks, '__len__'):
                    return inner_blocks[-1]
    except Exception as e:
        print(f"Warning: Could not find target layer: {e}")
    return None

def get_backbone_features(model, input_tensor):
    """
    Extract backbone features from Faster R-CNN model
    This is a workaround to get features before ROI pooling
    """
    features = {}

    def get_features(name):
        def hook(module, input, output):
            features[name] = output
        return hook

    backbone = model.backbone
    hook_handle = backbone.register_forward_hook(get_features('backbone'))

    try:
        with torch.no_grad():
            _ = model(input_tensor)

        if 'backbone' in features:
            return features['backbone']
    finally:
        hook_handle.remove()

    return None

def apply_gradcam_heatmap(image, heatmap, alpha=0.5):
    """
    Apply Grad-CAM heatmap to image
    Based on Grad-CAM paper: https://arxiv.org/abs/1610.02391

    Args:
        image: PIL Image or numpy array [H, W, 3] or [H, W]
        heatmap: Heatmap numpy array [H, W], values in [0, 1]
        alpha: Transparency factor for heatmap overlay (0.0-1.0)

    Returns:
        overlay: Image with heatmap overlay [H, W, 3], uint8, RGB format
    """
    if isinstance(image, Image.Image):
        image = np.array(image)

    if image.dtype != np.uint8:
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        else:
            image = image.astype(np.uint8)

    if len(image.shape) == 2:
        image = np.stack([image] * 3, axis=-1)
    elif len(image.shape) == 3 and image.shape[2] == 4:
        image = image[:, :, :3]

    if len(image.shape) != 3 or image.shape[2] != 3:
        raise ValueError(f"Image format error: expected [H, W, 3], actual {image.shape}")

    img_height, img_width = image.shape[:2]

    if heatmap.shape != (img_height, img_width):
        heatmap = cv2.resize(heatmap, (img_width, img_height),
                            interpolation=cv2.INTER_LINEAR)

    if len(heatmap.shape) != 2:
        raise ValueError(f"Heatmap format error: expected [H, W], actual {heatmap.shape}")

    if heatmap.max() > 1.0:
        heatmap = heatmap / heatmap.max()
    heatmap = np.clip(heatmap, 0.0, 1.0)

    heatmap_uint8 = (heatmap * 255).astype(np.uint8)

    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    if heatmap_colored.shape != image.shape:
        heatmap_colored = cv2.resize(heatmap_colored, (img_width, img_height),
                                    interpolation=cv2.INTER_LINEAR)

    overlay = cv2.addWeighted(image, 1.0 - alpha, heatmap_colored, alpha, 0)

    assert overlay.shape == image.shape, f"Output image size mismatch: {overlay.shape} vs {image.shape}"

    return overlay

def generate_gradcam_for_detections(model, image_path: Path, device: torch.device,
                                   class_names: List[str], score_threshold: float = 0.5,
                                   target_size: Tuple[int, int] = (640, 640),
                                   alpha: float = 0.5) -> Optional[np.ndarray]:
    """
    Generate Grad-CAM visualization for detections in an image
    Based on: Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization
    https://arxiv.org/abs/1610.02391

    Args:
        model: Trained model
        image_path: Path to image
        device: Device to run on
        class_names: List of class names
        score_threshold: Score threshold for detections
        target_size: Target image size
        alpha: Transparency factor for heatmap overlay

    Returns:
        gradcam_image: Image with Grad-CAM heatmap overlay, or None if failed
    """
    processed_image, original_size, original_image = preprocess_image(image_path, target_size)
    input_tensor = processed_image.unsqueeze(0).to(device)
    input_tensor.requires_grad = True

    target_layer = get_target_layer(model)
    if target_layer is None:
        print("  Could not find suitable layer for Grad-CAM visualization, trying to use backbone features")
        try:
            return generate_gradcam_simple(model, input_tensor, original_image, original_size,
                                          device, score_threshold, class_names)
        except:
            return None

    activations = []
    gradients = []

    def forward_hook(module, input, output):
        activations.append(output.detach())

    def backward_hook(module, grad_input, grad_output):
        if grad_output[0] is not None:
            gradients.append(grad_output[0].detach())

    hook_forward = target_layer.register_forward_hook(forward_hook)
    hook_backward = target_layer.register_full_backward_hook(backward_hook)

    try:
        model.eval()
        predictions = model(input_tensor)
        pred = predictions[0]

        boxes = pred['boxes']
        labels = pred['labels']
        scores = pred['scores']

        mask = scores >= score_threshold
        boxes = boxes[mask]
        labels = labels[mask]
        scores = scores[mask]

        if len(boxes) == 0 or len(activations) == 0:
            return None

        max_idx = torch.argmax(scores)
        target_score = scores[max_idx]
        target_class = labels[max_idx].item()

        model.zero_grad()
        target_score.backward(retain_graph=True)

        if len(gradients) == 0 or len(activations) == 0:
            return None

        activation = activations[0]
        gradient = gradients[0]

        if activation.dim() == 4:
            activation = activation[0]
        if gradient.dim() == 4:
            gradient = gradient[0]

        weights = torch.mean(gradient, dim=(1, 2))

        cam = torch.zeros(activation.shape[1:], dtype=torch.float32, device=activation.device)
        for i, w in enumerate(weights):
            cam += w * activation[i, :, :]

        cam = F.relu(cam)

        if cam.max() > 0:
            cam = cam / cam.max()

        heatmap = cam.detach().cpu().numpy()

        original_image_np = np.array(original_image)

        expected_height, expected_width = original_size[1], original_size[0]
        actual_height, actual_width = original_image_np.shape[:2]

        if (actual_height, actual_width) != (expected_height, expected_width):
            original_image_np = cv2.resize(original_image_np, (expected_width, expected_height),
                                          interpolation=cv2.INTER_LINEAR)

        heatmap_resized = cv2.resize(heatmap, (expected_width, expected_height),
                                    interpolation=cv2.INTER_LINEAR)

        gradcam_image = apply_gradcam_heatmap(original_image_np, heatmap_resized, alpha=alpha)

        if gradcam_image.shape[:2] != (expected_height, expected_width):
            print(f"  Warning: Grad-CAM image size mismatch: {gradcam_image.shape[:2]} vs ({expected_height}, {expected_width})")
            gradcam_image = cv2.resize(gradcam_image, (expected_width, expected_height),
                                      interpolation=cv2.INTER_LINEAR)

        return gradcam_image

    except Exception as e:
        print(f"  Grad-CAM generation failed: {e}")
        import traceback
        traceback.print_exc()
        return None
    finally:
        hook_forward.remove()
        hook_backward.remove()

def generate_gradcam_simple(model, input_tensor, original_image, original_size,
                            device, score_threshold, class_names):
    """
    Simplified Grad-CAM using model's internal features
    Fallback method when target layer cannot be found
    """
    return None

def preprocess_image(image_path: Path, target_size: Tuple[int, int] = (640, 640)):
    """Preprocess image"""
    image = Image.open(image_path).convert('RGB')
    original_size = image.size

    transform = A.Compose([
        A.Resize(height=target_size[0], width=target_size[1]),
        ToTensorV2()
    ])

    image_np = np.array(image)

    transformed = transform(image=image_np)
    processed_image = transformed['image']

    if processed_image.dtype == torch.uint8:
        processed_image = processed_image.float() / 255.0
    else:
        processed_image = processed_image.float()
        if processed_image.max() > 1.0:
            processed_image = processed_image / 255.0

    processed_image = processed_image.to(torch.float32)
    processed_image = torch.clamp(processed_image, 0.0, 1.0)

    return processed_image, original_size, image

def draw_boxes(image: Image.Image, boxes: torch.Tensor, labels: torch.Tensor, scores: torch.Tensor,
               class_names: List[str], score_threshold: float = 0.5):
    """Draw detection boxes on image (use PIL to draw directly on image, ensure complete save)"""
    from PIL import ImageDraw, ImageFont

    if image.mode != 'RGBA':
        img_with_boxes = image.convert('RGBA')
    else:
        img_with_boxes = image.copy()
    draw = ImageDraw.Draw(img_with_boxes)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except:
        try:
            font = ImageFont.truetype("arial.ttf", 16)
        except:
            font = ImageFont.load_default()

    import matplotlib.colors as mcolors
    colors = plt.cm.tab20(np.linspace(0, 1, len(class_names)))
    color_rgba_list = [tuple(int(c * 255) for c in mcolors.to_rgba(color)) for color in colors]

    img_width, img_height = image.size

    for box, label, score in zip(boxes, labels, scores):
        if score < score_threshold:
            continue

        x1, y1, x2, y2 = box.cpu().numpy()

        x1 = max(0, min(x1, img_width - 1))
        y1 = max(0, min(y1, img_height - 1))
        x2 = max(x1 + 1, min(x2, img_width))
        y2 = max(y1 + 1, min(y2, img_height))

        class_idx = int(label) - 1
        if 0 <= class_idx < len(class_names):
            class_name = class_names[class_idx]
            color_rgba = color_rgba_list[class_idx]
            color_rgb = color_rgba[:3]
        else:
            class_name = f'Class_{int(label)}'
            color_rgba = (255, 0, 0, 255)
            color_rgb = (255, 0, 0)

        draw.rectangle([x1, y1, x2, y2], outline=color_rgb, width=3)

        label_text = f'{class_name}: {score:.2f}'
        bbox = draw.textbbox((0, 0), label_text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]

        label_y = max(y1 - text_height - 4, 2)
        label_x = max(x1, 2)
        padding = 4
        draw.rectangle(
            [label_x - padding, label_y - padding,
             label_x + text_width + padding, label_y + text_height + padding],
            fill=(255, 255, 255, 200)
        )

        draw.text((label_x, label_y), label_text, fill=color_rgb, font=font)

    fig, ax = plt.subplots(1, figsize=(img_width/100, img_height/100), dpi=100)
    ax.imshow(img_with_boxes)
    ax.axis('off')
    ax.set_xlim(0, img_width)
    ax.set_ylim(img_height, 0)
    plt.tight_layout(pad=0)

    return fig, img_with_boxes

def convert_bbox_format(bbox_coords: np.ndarray, img_width: int, img_height: int) -> np.ndarray:
    """Convert YOLO format (center_x, center_y, width, height) to (x1, y1, x2, y2)"""
    center_x, center_y, bbox_w, bbox_h = bbox_coords
    x1 = (center_x - bbox_w / 2) * img_width
    y1 = (center_y - bbox_h / 2) * img_height
    x2 = (center_x + bbox_w / 2) * img_width
    y2 = (center_y + bbox_h / 2) * img_height
    return np.array([x1, y1, x2, y2], dtype=np.float32)

def load_ground_truth(label_path: Path, img_width: int, img_height: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load ground truth labels"""
    if not label_path.exists():
        return torch.zeros((0, 4), dtype=torch.float32), torch.zeros((0,), dtype=torch.int64)

    bboxes, categories = [], []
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

def compute_metrics(pred_boxes: torch.Tensor, pred_labels: torch.Tensor, pred_scores: torch.Tensor,
                    gt_boxes: torch.Tensor, gt_labels: torch.Tensor,
                    iou_threshold: float = 0.5, class_names: List[str] = None) -> Dict:
    """Compute detection metrics, including overall and per-class metrics"""
    if len(pred_boxes) == 0 and len(gt_boxes) == 0:
        return {'tp': 0, 'fp': 0, 'fn': 0, 'precision': 1.0, 'recall': 1.0, 'f1': 1.0, 'per_class': {}}

    if len(pred_boxes) == 0:
        per_class = {}
        if class_names:
            for class_idx, class_name in enumerate(class_names):
                gt_count = (gt_labels == (class_idx + 1)).sum().item()
                per_class[class_name] = {'tp': 0, 'fp': 0, 'fn': gt_count}
        return {'tp': 0, 'fp': 0, 'fn': len(gt_boxes), 'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'per_class': per_class}

    if len(gt_boxes) == 0:
        per_class = {}
        if class_names:
            for class_idx, class_name in enumerate(class_names):
                pred_count = (pred_labels == (class_idx + 1)).sum().item()
                per_class[class_name] = {'tp': 0, 'fp': pred_count, 'fn': 0}
        return {'tp': 0, 'fp': len(pred_boxes), 'fn': 0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'per_class': per_class}

    if pred_boxes.device != gt_boxes.device:
        if pred_boxes.is_cuda:
            pred_boxes = pred_boxes.cpu()
            pred_labels = pred_labels.cpu()
        else:
            gt_boxes = gt_boxes.cpu()
            gt_labels = gt_labels.cpu()

    pred_boxes = pred_boxes.cpu()
    pred_labels = pred_labels.cpu()
    gt_boxes = gt_boxes.cpu()
    gt_labels = gt_labels.cpu()

    iou_matrix = box_iou(pred_boxes, gt_boxes).numpy()

    matched_pred = set()
    matched_gt = set()
    tp = 0

    per_class = {}
    if class_names:
        for class_idx, class_name in enumerate(class_names):
            per_class[class_name] = {'tp': 0, 'fp': 0, 'fn': 0}

    sorted_indices = np.dstack(np.unravel_index(np.argsort(-iou_matrix.ravel()), iou_matrix.shape))[0]

    for pred_idx, gt_idx in sorted_indices:
        if iou_matrix[pred_idx, gt_idx] < iou_threshold:
            break
        if pred_idx in matched_pred or gt_idx in matched_gt:
            continue
        if pred_labels[pred_idx].item() == gt_labels[gt_idx].item():
            matched_pred.add(int(pred_idx))
            matched_gt.add(int(gt_idx))
            tp += 1
            if class_names:
                class_idx = pred_labels[pred_idx].item() - 1
                if 0 <= class_idx < len(class_names):
                    per_class[class_names[class_idx]]['tp'] += 1

    fp = len(pred_boxes) - len(matched_pred)
    fn = len(gt_boxes) - len(matched_gt)

    if class_names:
        for class_idx, class_name in enumerate(class_names):
            class_id = class_idx + 1
            pred_class_mask = (pred_labels == class_id)
            fp_count = sum(1 for i in range(len(pred_labels)) if pred_class_mask[i] and i not in matched_pred)
            per_class[class_name]['fp'] = fp_count
            gt_class_mask = (gt_labels == class_id)
            fn_count = sum(1 for i in range(len(gt_labels)) if gt_class_mask[i] and i not in matched_gt)
            per_class[class_name]['fn'] = fn_count

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': precision, 'recall': recall, 'f1': f1, 'per_class': per_class}


def compute_map_metrics(model, image_paths: List[Path], label_dir: Optional[Path], image_dir: Path, device: torch.device, 
                       class_names: List[str], target_size: Tuple[int, int] = (640, 640),
                       score_threshold: float = 0.5) -> dict:
    """Compute mAP metrics using torchmetrics for all images with labels."""
    model.eval()
    map_metric = MeanAveragePrecision(box_format='xyxy', iou_type='bbox', class_metrics=False)
    
    all_predictions = []
    all_annotations = []
    
    with torch.no_grad():
        for image_path in image_paths:
            label_path = None
            if label_dir:
                possible_names = [
                    label_dir / f"{image_path.stem}.txt",
                    label_dir / f"{image_path.name.replace(image_path.suffix, '.txt')}",
                ]
                try:
                    if image_dir and image_path.parent != image_dir:
                        rel_path = image_path.relative_to(image_dir)
                        possible_names.append(label_dir / rel_path.with_suffix('.txt'))
                except (ValueError, AttributeError):
                    pass
                
                for name in possible_names:
                    if name.exists():
                        label_path = name
                        break
            
            if label_path is None:
                continue
            
            try:
                processed_image, original_size, original_image = preprocess_image(image_path, target_size)
                input_tensor = processed_image.unsqueeze(0).to(device)
                predictions = model(input_tensor)
                
                pred = predictions[0]
                pred_boxes = pred['boxes'].detach().cpu()
                pred_labels = pred['labels'].detach().cpu()
                pred_scores = pred['scores'].detach().cpu()
                
                score_mask = pred_scores >= score_threshold
                pred_boxes = pred_boxes[score_mask]
                pred_labels = pred_labels[score_mask]
                pred_scores = pred_scores[score_mask]
                
                gt_boxes, gt_labels = load_ground_truth(label_path, original_size[0], original_size[1])
                
                if len(gt_boxes) > 0 or len(pred_boxes) > 0:
                    all_predictions.append({
                        'boxes': pred_boxes,
                        'scores': pred_scores,
                        'labels': pred_labels,
                    })
                    all_annotations.append({
                        'boxes': gt_boxes,
                        'labels': gt_labels,
                    })
            except Exception as e:
                continue
    
    if len(all_predictions) == 0:
        return {}
    
    map_metric.update(all_predictions, all_annotations)
    metric_results = map_metric.compute()
    
    result_dict = {}
    metric_keys = ['map', 'map_50', 'map_75', 'mar_100']
    for key in metric_keys:
        if key in metric_results:
            value = metric_results[key]
            if isinstance(value, torch.Tensor):
                result_dict[key] = float(value.item())
            else:
                result_dict[key] = float(value)
    
    return result_dict


def save_predictions_as_yolo(boxes: torch.Tensor, labels: torch.Tensor, image_size: Tuple[int, int], output_path: Path):
    """Save predictions as YOLO annotation format"""
    width, height = image_size
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if width <= 0 or height <= 0:
        output_path.write_text("", encoding='utf-8')
        return

    lines = []
    for box, label in zip(boxes, labels):
        x1, y1, x2, y2 = box.cpu().tolist()
        class_idx = int(label) - 1
        bbox_width = max(x2 - x1, 1e-6)
        bbox_height = max(y2 - y1, 1e-6)
        center_x = (x1 + bbox_width / 2) / width
        center_y = (y1 + bbox_height / 2) / height
        norm_w = bbox_width / width
        norm_h = bbox_height / height
        center_x = min(max(center_x, 0.0), 1.0)
        center_y = min(max(center_y, 0.0), 1.0)
        norm_w = min(max(norm_w, 0.0), 1.0)
        norm_h = min(max(norm_h, 0.0), 1.0)
        lines.append(f"{class_idx} {center_x:.6f} {center_y:.6f} {norm_w:.6f} {norm_h:.6f}")

    output_path.write_text("\n".join(lines), encoding='utf-8')

def predict_image(model, image_path: Path, device: torch.device, class_names: List[str],
                 score_threshold: float = 0.5, target_size: Tuple[int, int] = (640, 640),
                 label_path: Optional[Path] = None, iou_threshold: float = 0.5):
    """Predict on a single image"""
    processed_image, original_size, original_image = preprocess_image(image_path, target_size)

    with torch.no_grad():
        processed_image = processed_image.unsqueeze(0).to(device)
        predictions = model(processed_image)

    pred = predictions[0]
    boxes = pred['boxes']
    labels = pred['labels']
    scores = pred['scores']

    if len(scores) > 0:
        max_score = scores.max().item()
        min_score = scores.min().item()
        mean_score = scores.mean().item()
        num_above_threshold = (scores >= score_threshold).sum().item()
        print(f"    Raw predictions: {len(scores)} detection boxes, score range: [{min_score:.4f}, {max_score:.4f}], average: {mean_score:.4f}")
        print(f"    Above threshold {score_threshold} detections: {num_above_threshold}")
    else:
        print(f"    Model did not output any detection boxes")

    mask = scores >= score_threshold
    boxes = boxes[mask]
    labels = labels[mask]
    scores = scores[mask]

    scale_x = original_size[0] / target_size[1]
    scale_y = original_size[1] / target_size[0]

    boxes[:, 0] *= scale_x
    boxes[:, 1] *= scale_y
    boxes[:, 2] *= scale_x
    boxes[:, 3] *= scale_y

    boxes[:, 0] = torch.clamp(boxes[:, 0], 0, original_size[0] - 1)
    boxes[:, 1] = torch.clamp(boxes[:, 1], 0, original_size[1] - 1)
    boxes[:, 2] = torch.clamp(boxes[:, 2], 0, original_size[0] - 1)
    boxes[:, 3] = torch.clamp(boxes[:, 3], 0, original_size[1] - 1)

    metrics = None
    if label_path is not None:
        gt_boxes, gt_labels = load_ground_truth(label_path, original_size[0], original_size[1])
        if len(gt_boxes) > 0 or len(boxes) > 0:
            boxes_cpu = boxes.cpu()
            labels_cpu = labels.cpu()
            scores_cpu = scores.cpu()
            gt_boxes_cpu = gt_boxes.cpu()
            gt_labels_cpu = gt_labels.cpu()
            metrics = compute_metrics(boxes_cpu, labels_cpu, scores_cpu, gt_boxes_cpu, gt_labels_cpu, iou_threshold, class_names)

    fig, img_with_boxes = draw_boxes(original_image, boxes, labels, scores, class_names, score_threshold)

    return fig, img_with_boxes, boxes, labels, scores, metrics, original_size

def main():
    parser = argparse.ArgumentParser(description='Inference script: Detect objects in images and output results and evaluation metrics')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained model (.pth file)')
    parser.add_argument('--image_path', type=str, default=None, help='Single image path')
    parser.add_argument('--image_dir', type=str, default=None, help='Image directory path')
    parser.add_argument('--label_dir', type=str, default=None, help='Label directory path (for computing accuracy, optional)')
    parser.add_argument('--output_dir', type=str, default='./inference_results', help='Result save directory')
    parser.add_argument('--score_threshold', type=float, default=0.5, help='Detection score threshold')
    parser.add_argument('--iou_threshold', type=float, default=0.5, help='IoU threshold (for evaluation)')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='Inference device')
    parser.add_argument('--target_size', type=int, nargs=2, default=[640, 640], help='Target image size [height, width]')
    parser.add_argument('--save_metrics', action='store_true', help='Save evaluation metrics to file')
    parser.add_argument('--failure_recall_threshold', type=float, default=0.5, help='Recall threshold for determining failed cases (requires label file)')
    parser.add_argument('--gradcam', action='store_true', help='Generate Grad-CAM heatmap visualization (based on https://arxiv.org/abs/1610.02391)')
    parser.add_argument('--gradcam_alpha', type=float, default=0.5, help='Grad-CAM heatmap transparency (0.0-1.0)')

    args = parser.parse_args()

    if args.image_path is None and args.image_dir is None:
        parser.error("Must provide --image_path or --image_dir argument")

    device = torch.device(args.device)
    print(f"Using device: {device}")

    model, class_names = load_model(args.model_path, device)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_label_dir = output_dir / 'pred_labels'
    pred_label_dir.mkdir(parents=True, exist_ok=True)
    failed_case_dir = output_dir / 'failed_cases'
    failed_case_dir.mkdir(parents=True, exist_ok=True)
    success_case_dir = output_dir / 'success_cases'
    success_case_dir.mkdir(parents=True, exist_ok=True)

    image_paths = []
    if args.image_path:
        image_paths.append(Path(args.image_path))
    if args.image_dir:
        image_dir = Path(args.image_dir)
        image_paths.extend([
            p for p in image_dir.rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ])

    print(f"\nFound {len(image_paths)}  images")
    print(f"Results will be saved to: {output_dir.absolute()}")

    all_metrics = []
    per_class_stats = defaultdict(lambda: {'tp': 0, 'fp': 0, 'fn': 0})
    detection_stats = {'total_images': 0, 'total_detections': 0, 'avg_confidence': 0.0}
    per_image_records = []

    for i, image_path in enumerate(image_paths):
        print(f"\nProcessing [{i+1}/{len(image_paths)}]: {image_path.name}")

        try:
            label_path = None
            if args.label_dir:
                label_dir = Path(args.label_dir)
                possible_names = [
                    label_dir / f"{image_path.stem}.txt",
                    label_dir / f"{image_path.name.replace(image_path.suffix, '.txt')}",
                ]
                if image_path.parent != image_dir:
                    rel_path = image_path.relative_to(image_dir)
                    possible_names.append(label_dir / rel_path.with_suffix('.txt'))

                for name in possible_names:
                    if name.exists():
                        label_path = name
                        break

            result = predict_image(
                model, image_path, device, class_names,
                args.score_threshold, tuple(args.target_size),
                label_path, args.iou_threshold
            )
            fig, img_with_boxes, boxes, labels, scores, metrics, original_size = result

            output_path = output_dir / f"{image_path.stem}_result.png"
            if img_with_boxes.mode == 'RGBA':
                rgb_img = Image.new('RGB', img_with_boxes.size, (255, 255, 255))
                rgb_img.paste(img_with_boxes, mask=img_with_boxes.split()[3])
                img_with_boxes = rgb_img
            img_with_boxes.save(output_path, quality=95)
            plt.close(fig)

            if args.gradcam and len(boxes) > 0:
                try:
                    print(f"  Generating Grad-CAM heatmap...")
                    gradcam_image = generate_gradcam_for_detections(
                        model, image_path, device, class_names,
                        args.score_threshold, tuple(args.target_size),
                        args.gradcam_alpha
                    )

                    if gradcam_image is not None:
                        if not isinstance(gradcam_image, np.ndarray):
                            gradcam_image = np.array(gradcam_image)

                        if gradcam_image.dtype != np.uint8:
                            if gradcam_image.max() <= 1.0:
                                gradcam_image = (gradcam_image * 255).astype(np.uint8)
                            else:
                                gradcam_image = gradcam_image.astype(np.uint8)

                        if len(gradcam_image.shape) == 2:
                            gradcam_image = np.stack([gradcam_image] * 3, axis=-1)
                        elif gradcam_image.shape[2] == 4:
                            gradcam_image = gradcam_image[:, :, :3]

                        gradcam_path = output_dir / f"{image_path.stem}_gradcam.png"
                        gradcam_pil = Image.fromarray(gradcam_image, mode='RGB')
                        gradcam_pil.save(gradcam_path, format='PNG', quality=95)
                        print(f"  Grad-CAM heatmap saved: {gradcam_path} (Size: {gradcam_pil.size})")

                        gradcam_with_boxes = np.copy(gradcam_image)
                        from PIL import ImageDraw, ImageFont
                        gradcam_pil_boxes = Image.fromarray(gradcam_with_boxes, mode='RGB')
                        draw_gradcam = ImageDraw.Draw(gradcam_pil_boxes)

                        try:
                            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
                        except:
                            try:
                                font = ImageFont.truetype("arial.ttf", 16)
                            except:
                                font = ImageFont.load_default()

                        for box, label, score in zip(boxes, labels, scores):
                            x1, y1, x2, y2 = box.cpu().numpy()
                            class_idx = int(label) - 1
                            if 0 <= class_idx < len(class_names):
                                class_name = class_names[class_idx]
                            else:
                                class_name = f'Class_{int(label)}'

                            draw_gradcam.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=4)

                            label_text = f'{class_name}: {score:.2f}'
                            bbox = draw_gradcam.textbbox((0, 0), label_text, font=font)
                            text_width = bbox[2] - bbox[0]
                            text_height = bbox[3] - bbox[1]
                            label_y = max(y1 - text_height - 4, 2)
                            label_x = max(x1, 2)
                            padding = 4
                            draw_gradcam.rectangle(
                                [label_x - padding, label_y - padding,
                                 label_x + text_width + padding, label_y + text_height + padding],
                                fill=(0, 255, 0, 200)
                            )
                            draw_gradcam.text((label_x, label_y), label_text, fill=(255, 255, 255), font=font)

                        gradcam_boxes_path = output_dir / f"{image_path.stem}_gradcam_boxes.png"
                        if gradcam_pil_boxes.mode == 'RGBA':
                            rgb_img = Image.new('RGB', gradcam_pil_boxes.size, (255, 255, 255))
                            rgb_img.paste(gradcam_pil_boxes, mask=gradcam_pil_boxes.split()[3])
                            gradcam_pil_boxes = rgb_img
                        gradcam_pil_boxes.save(gradcam_boxes_path, format='PNG', quality=95)
                        print(f"  Grad-CAM + detection boxes saved: {gradcam_boxes_path} (Size: {gradcam_pil_boxes.size})")

                except Exception as e:
                    print(f"  Grad-CAM generation failed: {e}")
                    import traceback
                    traceback.print_exc()

            save_path = pred_label_dir / f"{image_path.stem}.txt"
            save_predictions_as_yolo(boxes, labels, original_size, save_path)
            print(f"  Prediction annotations saved: {save_path}")

            if len(boxes) > 0:
                print(f"  Detected {len(boxes)}  objects")
                for j, (box, label, score) in enumerate(zip(boxes, labels, scores)):
                    class_idx = int(label) - 1
                    class_name = class_names[class_idx] if 0 <= class_idx < len(class_names) else f'Class_{int(label)}'
                    x1, y1, x2, y2 = box.cpu().numpy()
                    print(f"    {j+1}. {class_name}: score={score:.3f}, box=[{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")
            else:
                print(f"  No objects detected (threshold: {args.score_threshold})")

            if metrics is not None:
                print(f"  Evaluation metrics:")
                print(f"    TP: {metrics['tp']}, FP: {metrics['fp']}, FN: {metrics['fn']}")
                print(f"    Precision: {metrics['precision']:.4f}")
                print(f"    Recall: {metrics['recall']:.4f}")
                print(f"    F1 score: {metrics['f1']:.4f}")
                all_metrics.append(metrics)

                if 'per_class' in metrics and metrics['per_class']:
                    for class_name, class_metrics in metrics['per_class'].items():
                        per_class_stats[class_name]['tp'] += class_metrics['tp']
                        per_class_stats[class_name]['fp'] += class_metrics['fp']
                        per_class_stats[class_name]['fn'] += class_metrics['fn']

            avg_conf = scores.mean().item() if len(scores) > 0 else None
            detection_stats['total_images'] += 1
            detection_stats['total_detections'] += len(boxes)
            if avg_conf is not None:
                if detection_stats['total_images'] == 1:
                    detection_stats['avg_confidence'] = avg_conf
                else:
                    detection_stats['avg_confidence'] = (
                        detection_stats['avg_confidence'] * (detection_stats['total_images'] - 1) + avg_conf
                    ) / detection_stats['total_images']

            print(f"  Results saved: {output_path}")

            recall_value: Optional[float] = None
            precision_value: Optional[float] = None
            f1_value: Optional[float] = None
            is_failure = len(boxes) == 0
            is_success = False
            if metrics is not None:
                recall_value = metrics.get('recall', 0.0)
                precision_value = metrics.get('precision', 0.0)
                f1_value = metrics.get('f1', 0.0)
                if recall_value < args.failure_recall_threshold:
                    is_failure = True
                else:
                    is_success = len(boxes) > 0
            if is_failure:
                failed_result_path = failed_case_dir / output_path.name
                shutil.copyfile(output_path, failed_result_path)
                original_failed_path = failed_case_dir / image_path.name
                if not original_failed_path.exists():
                    try:
                        shutil.copyfile(image_path, original_failed_path)
                    except Exception as copy_err:
                        print(f"  Failed to copy original image for failed case: {copy_err}")
                if recall_value is not None:
                    print(f"  Recall {recall_value:.4f} < threshold {args.failure_recall_threshold:.2f}, saved failed case: {failed_result_path}")
                else:
                    print(f"  No objects detected, saved failed case: {failed_result_path}")
            elif is_success:
                success_result_path = success_case_dir / output_path.name
                shutil.copyfile(output_path, success_result_path)
                original_success_path = success_case_dir / image_path.name
                if not original_success_path.exists():
                    try:
                        shutil.copyfile(image_path, original_success_path)
                    except Exception as copy_err:
                        print(f"  Failed to copy original image for success case: {copy_err}")
                print(f"  Saved as success case: {success_result_path}")

            avg_score_value = avg_conf if avg_conf is not None else None
            record = {
                'image': image_path.name,
                'detections': len(boxes),
                'avg_score': f"{avg_score_value:.4f}" if avg_score_value is not None else '',
                'tp': metrics['tp'] if metrics is not None else '',
                'fp': metrics['fp'] if metrics is not None else '',
                'fn': metrics['fn'] if metrics is not None else '',
                'precision': f"{precision_value:.4f}" if precision_value is not None else '',
                'recall': f"{recall_value:.4f}" if recall_value is not None else '',
                'f1': f"{f1_value:.4f}" if f1_value is not None else '',
                'status': 'failure' if is_failure else ('success' if is_success else 'no_label')
            }
            per_image_records.append(record)

        except Exception as e:
            print(f"  Error: {e}")
            import traceback
            traceback.print_exc()
            continue

    print(f"\n{'='*60}")
    print(f"Overall Statistics")
    print(f"{'='*60}")
    print(f"Number of images processed: {detection_stats['total_images']}")
    print(f"Total detections: {detection_stats['total_detections']}")
    print(f"Average detections per image: {detection_stats['total_detections'] / max(1, detection_stats['total_images']):.2f}")
    print(f"Average confidence: {detection_stats['avg_confidence']:.4f}")

    map_results = {}
    if args.label_dir:
        print(f"\n{'='*60}")
        print(f"Computing mAP metrics...")
        print(f"{'='*60}")
        label_dir_path = Path(args.label_dir)
        image_dir_path = Path(args.image_dir) if args.image_dir else None
        if image_dir_path is None:
            image_dir_path = image_paths[0].parent if image_paths else Path('.')
        map_results = compute_map_metrics(
            model, image_paths, label_dir_path, image_dir_path, device, class_names,
            tuple(args.target_size), args.score_threshold
        )
        if map_results:
            print(f"mAP (IoU=0.50:0.95): {map_results.get('map', 0.0):.4f}")
            print(f"mAP@0.50: {map_results.get('map_50', 0.0):.4f}")
            print(f"mAP@0.75: {map_results.get('map_75', 0.0):.4f}")
            print(f"mAR@100: {map_results.get('mar_100', 0.0):.4f}")
        else:
            print("No valid images with labels found for mAP computation.")

    overall_precision_value = None
    overall_recall_value = None
    overall_f1_value = None
    accuracy_value = None
    total_tp = total_fp = total_fn = None

    if len(all_metrics) > 0:
        print(f"\n{'='*60}")
        print(f"Overall evaluation metrics (IoU threshold={args.iou_threshold})")
        print(f"{'='*60}")
        total_tp = sum(m['tp'] for m in all_metrics)
        total_fp = sum(m['fp'] for m in all_metrics)
        total_fn = sum(m['fn'] for m in all_metrics)

        overall_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        overall_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        overall_f1 = 2 * overall_precision * overall_recall / (overall_precision + overall_recall) if (overall_precision + overall_recall) > 0 else 0.0
        accuracy = total_tp / (total_tp + total_fp + total_fn) if (total_tp + total_fp + total_fn) > 0 else 0.0
        overall_precision_value = overall_precision
        overall_recall_value = overall_recall
        overall_f1_value = overall_f1
        accuracy_value = accuracy

        print(f"Total TP (True Positives): {total_tp}")
        print(f"Total FP (False Positives): {total_fp}")
        print(f"Total FN (False Negatives): {total_fn}")
        print(f"\nOverall Precision: {overall_precision:.4f}")
        print(f"Overall Recall: {overall_recall:.4f}")
        print(f"Overall F1 score: {overall_f1:.4f}")
        print(f"Accuracy: {accuracy:.4f}")

        per_class_rows = []
        if per_class_stats:
            print(f"\n{'='*60}")
            print(f"Per-class statistics")
            print(f"{'='*60}")
            print(f"{'Class':<20} {'TP':<8} {'FP':<8} {'FN':<8} {'Precision':<10} {'Recall':<10} {'F1':<10}")
            print(f"{'-'*80}")
            for class_name in class_names:
                stats = per_class_stats[class_name]
                tp = stats['tp']
                fp = stats['fp']
                fn = stats['fn']
                pred_count = tp + fp
                gt_count = tp + fn
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
                print(f"{class_name:<20} {tp:<8} {fp:<8} {fn:<8} {precision:<10.4f} {recall:<10.4f} {f1:<10.4f}")
                per_class_rows.append({
                    'class': class_name,
                    'tp': tp,
                    'fp': fp,
                    'fn': fn,
                    'precision': precision,
                    'recall': recall,
                    'f1': f1
                })

        if per_class_rows:
            class_csv_path = output_dir / 'class_results.csv'
            with class_csv_path.open('w', newline='', encoding='utf-8') as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=['class', 'tp', 'fp', 'fn', 'precision', 'recall', 'f1'])
                writer.writeheader()
                for row in per_class_rows:
                    writer.writerow({
                        'class': row['class'],
                        'tp': row['tp'],
                        'fp': row['fp'],
                        'fn': row['fn'],
                        'precision': f"{row['precision']:.4f}",
                        'recall': f"{row['recall']:.4f}",
                        'f1': f"{row['f1']:.4f}",
                    })
            print(f"\nClassification results saved: {class_csv_path}")

            per_class_fig_path = output_dir / 'per_class_metrics.png'
            plt.figure(figsize=(10, max(4, len(per_class_rows) * 0.5)))
            indices = np.arange(len(per_class_rows))
            bar_width = 0.25
            precisions = [row['precision'] for row in per_class_rows]
            recalls = [row['recall'] for row in per_class_rows]
            f1_scores = [row['f1'] for row in per_class_rows]
            plt.bar(indices - bar_width, precisions, width=bar_width, label='Precision')
            plt.bar(indices, recalls, width=bar_width, label='Recall')
            plt.bar(indices + bar_width, f1_scores, width=bar_width, label='F1')
            plt.xticks(indices, [row['class'] for row in per_class_rows], rotation=45, ha='right')
            plt.ylim(0, 1)
            plt.ylabel('Score')
            plt.title('Per-class Precision/Recall/F1')
            plt.legend()
            plt.tight_layout()
            plt.savefig(per_class_fig_path, dpi=300)
            plt.close()
            print(f"Per-class metrics bar chart saved: {per_class_fig_path}")

        if args.save_metrics:
            metrics_file = output_dir / 'evaluation_metrics.txt'
            with open(metrics_file, 'w', encoding='utf-8') as f:
                f.write("="*60 + "\n")
                f.write("Evaluation metrics summary\n")
                f.write("="*60 + "\n\n")
                f.write(f"IoU threshold: {args.iou_threshold}\n")
                f.write(f"Detection score threshold: {args.score_threshold}\n\n")
                if map_results:
                    f.write(f"mAP metrics:\n")
                    f.write(f"  mAP (IoU=0.50:0.95): {map_results.get('map', 0.0):.4f}\n")
                    f.write(f"  mAP@0.50: {map_results.get('map_50', 0.0):.4f}\n")
                    f.write(f"  mAP@0.75: {map_results.get('map_75', 0.0):.4f}\n")
                    f.write(f"  mAR@100: {map_results.get('mar_100', 0.0):.4f}\n\n")
                f.write(f"Overall metrics:\n")
                f.write(f"  TP: {total_tp}\n")
                f.write(f"  FP: {total_fp}\n")
                f.write(f"  FN: {total_fn}\n")
                f.write(f"  Precision: {overall_precision:.4f}\n")
                f.write(f"  Recall: {overall_recall:.4f}\n")
                f.write(f"  F1 score: {overall_f1:.4f}\n")
                f.write(f"  Accuracy: {accuracy:.4f}\n\n")
                if per_class_stats:
                    f.write("Per-class statistics:\n")
                    for class_name in sorted(per_class_stats.keys()):
                        stats = per_class_stats[class_name]
                        tp, fp, fn = stats['tp'], stats['fp'], stats['fn']
                        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
                        f.write(f"  {class_name}: TP={tp}, FP={fp}, FN={fn}, P={precision:.4f}, R={recall:.4f}, F1={f1:.4f}\n")
            print(f"\nEvaluation metrics saved to: {metrics_file}")

    if per_image_records:
        summary_csv_path = output_dir / 'results_summary.csv'
        with summary_csv_path.open('w', newline='', encoding='utf-8') as csv_file:
            fieldnames = ['image', 'detections', 'avg_score', 'tp', 'fp', 'fn', 'precision', 'recall', 'f1', 'status']
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            for row in per_image_records:
                writer.writerow(row)
        print(f"Inference results summary saved: {summary_csv_path}")

    if overall_precision_value is not None or map_results:
        summary_img_path = output_dir / 'summary_overall.jpg'
        num_rows = 1
        if map_results:
            num_rows += 4
        if overall_precision_value is not None:
            num_rows += 7
        fig, ax = plt.subplots(figsize=(6, max(3, num_rows * 0.4)))
        ax.axis('off')
        table_data = [['Metric', 'Value']]
        if map_results:
            table_data.append(['mAP (0.50:0.95)', f"{map_results.get('map', 0.0):.4f}"])
            table_data.append(['mAP@0.50', f"{map_results.get('map_50', 0.0):.4f}"])
            table_data.append(['mAP@0.75', f"{map_results.get('map_75', 0.0):.4f}"])
            table_data.append(['mAR@100', f"{map_results.get('mar_100', 0.0):.4f}"])
        if overall_precision_value is not None:
            table_data.append(['Precision', f"{overall_precision_value:.4f}"])
            table_data.append(['Recall', f"{overall_recall_value:.4f}"])
            table_data.append(['F1', f"{overall_f1_value:.4f}"])
            table_data.append(['Accuracy', f"{accuracy_value:.4f}"])
            table_data.append(['Total TP', total_tp])
            table_data.append(['Total FP', total_fp])
            table_data.append(['Total FN', total_fn])
        table = ax.table(cellText=table_data, loc='center', cellLoc='center')
        table.scale(1, 1.5)
        plt.title('Overall Metrics Summary', pad=10)
        plt.tight_layout()
        plt.savefig(summary_img_path, dpi=300)
        plt.close()
        print(f"Overall metrics chart saved: {summary_img_path}")

        if per_class_rows:
            summary_class_path = output_dir / 'summary_per_class.jpg'
            fig, ax = plt.subplots(figsize=(8, max(3, len(per_class_rows) * 0.5)))
            ax.axis('off')
            table_header = ['Class', 'TP', 'FP', 'FN', 'Precision', 'Recall', 'F1']
            table_body = [
                [
                    row['class'], row['tp'], row['fp'], row['fn'],
                    f"{row['precision']:.4f}", f"{row['recall']:.4f}", f"{row['f1']:.4f}"
                ]
                for row in per_class_rows
            ]
            table = ax.table(cellText=[table_header] + table_body, loc='center', cellLoc='center')
            table.auto_set_font_size(False)
            table.set_fontsize(9)
            table.scale(1, 1.2)
            plt.title('Per-class Metrics Summary', pad=10)
            plt.tight_layout()
            plt.savefig(summary_class_path, dpi=300)
            plt.close()
            print(f"Per-class metrics table saved: {summary_class_path}")

    print(f"\nInference complete! All results saved to: {output_dir.absolute()}")

if __name__ == '__main__':
    main()

