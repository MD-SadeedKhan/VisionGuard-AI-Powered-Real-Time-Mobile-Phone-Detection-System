# src/utils.py
import os
import yaml
import cv2
import numpy as np

def load_yaml(path):
    """Load YAML file as dict"""
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def xywh2xyxy(box, img_w, img_h):
    """
    Convert YOLO-format box (x_center, y_center, w, h) -> (x1,y1,x2,y2)
    """
    x, y, w, h = box
    x1 = int((x - w / 2) * img_w)
    y1 = int((y - h / 2) * img_h)
    x2 = int((x + w / 2) * img_w)
    y2 = int((y + h / 2) * img_h)
    return max(0, x1), max(0, y1), min(img_w - 1, x2), min(img_h - 1, y2)

def draw_boxes(image, boxes, classes, confidences, class_names=None):
    """
    Draw bounding boxes on image with labels.
    class 0 -> green (phone), class 1 -> blue (head)
    """
    img = image.copy()
    for (x1, y1, x2, y2), cls, conf in zip(boxes, classes, confidences):
        color = (0, 255, 0) if cls == 0 else (255, 0, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"{class_names[cls] if class_names else cls}:{conf:.2f}"
        t_size = cv2.getTextSize(label, 0, 0.5, 1)[0]
        cv2.rectangle(img, (x1, y1 - t_size[1] - 4), (x1 + t_size[0], y1), color, -1)
        cv2.putText(img, label, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img

def center_of_box(box):
    """Get (x,y) center from xyxy box"""
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

def euclidean(a, b):
    """Euclidean distance between two points"""
    return ((a[0] - b[0])**2 + (a[1] - b[1])**2) ** 0.5

def classify_in_use(head_boxes, phone_boxes, distance_threshold=100):
    """
    Rule-based classification:
    If phone center is within `distance_threshold` pixels of any head center -> 'using'
    Returns list of dicts:
        [{'phone_box':..., 'using': True/False, 'matched_head': index or -1}]
    """
    results = []
    head_centers = [center_of_box(h) for h in head_boxes]
    for pb in phone_boxes:
        pc = center_of_box(pb)
        matched = -1
        for i, hc in enumerate(head_centers):
            if euclidean(pc, hc) <= distance_threshold:
                matched = i
                break
        results.append({
            'phone_box': pb,
            'using': matched != -1,
            'matched_head': matched
        })
    return results
