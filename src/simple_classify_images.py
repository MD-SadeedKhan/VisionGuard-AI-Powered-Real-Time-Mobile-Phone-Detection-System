# src/simple_classify_images.py
"""
Quick offline classification for a folder of images.
Each image gets processed -> heads & phones detected -> phone usage classified.
Outputs annotated images to `outputs/classify/`.
"""

import os
import cv2
import argparse
from pathlib import Path
from ultralytics import YOLO
from src.utils import draw_boxes, classify_in_use

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--weights', type=str, required=True, help='YOLO model weights')
    p.add_argument('--source', type=str, required=True, help='folder with input images')
    p.add_argument('--outdir', type=str, default='outputs/classify', help='output folder')
    p.add_argument('--conf', type=float, default=0.25, help='confidence threshold')
    return p.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    model = YOLO(args.weights)
    class_names = model.names

    for img_path in Path(args.source).glob("*.*"):
        img = cv2.imread(str(img_path))
        results = model.predict(img, conf=args.conf, verbose=False)
        r = results[0]

        boxes, classes, confidences = [], [], []
        head_boxes, phone_boxes = [], []
        for box in r.boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            tup = (int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3]))
            cls = int(box.cls[0].cpu().numpy())
            conf = float(box.conf[0].cpu().numpy())
            boxes.append(tup)
            classes.append(cls)
            confidences.append(conf)
            if cls == 0: phone_boxes.append(tup)
            if cls == 1: head_boxes.append(tup)

        out = draw_boxes(img, boxes, classes, confidences, class_names)
        classify_res = classify_in_use(head_boxes, phone_boxes)

        for res in classify_res:
            pb = res['phone_box']
            label = "USING" if res['using'] else "NOT"
            color = (0, 0, 255) if res['using'] else (0, 255, 255)
            cv2.putText(out, label, (pb[0], pb[1]-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        cv2.imwrite(os.path.join(args.outdir, img_path.name), out)
        print(f"✔ Processed {img_path.name}")

if __name__ == '__main__':
    main()
