# src/calculate_metrics.py
"""
Compute precision, recall, and F1 for phone-usage classification
using a folder of labeled test images with YOLO-format labels.
"""

import argparse
import cv2
from pathlib import Path
from ultralytics import YOLO
from src.utils import classify_in_use

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--weights', type=str, required=True)
    p.add_argument('--source', type=str, required=True, help='folder of test images')
    p.add_argument('--labels', type=str, required=True, help='folder of YOLO txt labels')
    return p.parse_args()

def main():
    args = parse_args()
    model = YOLO(args.weights)

    tp = fp = fn = 0
    for img_path in Path(args.source).glob("*.jpg"):
        label_path = Path(args.labels) / (img_path.stem + ".txt")
        if not label_path.exists():
            continue

        img = cv2.imread(str(img_path))
        r = model.predict(img, conf=0.25, verbose=False)[0]

        head_boxes, phone_boxes = [], []
        for box in r.boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            tup = (int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3]))
            cls = int(box.cls[0].cpu().numpy())
            if cls == 0: phone_boxes.append(tup)
            if cls == 1: head_boxes.append(tup)

        pred = classify_in_use(head_boxes, phone_boxes)

        # ground truth: label format (cls, x_center, y_center, w, h)
        gt_using = False
        with open(label_path) as f:
            for line in f:
                if line.startswith("0"):  # phone class
                    gt_using = True

        pred_using = any([r['using'] for r in pred])

        if pred_using and gt_using: tp += 1
        if pred_using and not gt_using: fp += 1
        if not pred_using and gt_using: fn += 1

    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)

    print(f"Precision: {precision:.3f}, Recall: {recall:.3f}, F1: {f1:.3f}")

if __name__ == '__main__':
    main()
