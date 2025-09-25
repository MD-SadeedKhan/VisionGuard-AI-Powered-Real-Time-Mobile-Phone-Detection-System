# src/detect.py
import argparse
import cv2
import torch
from ultralytics import YOLO
import numpy as np
from pathlib import Path
from src.utils import draw_boxes, classify_in_use

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--weights', type=str, required=True)
    p.add_argument('--source', type=str, default='0', help='0 for webcam, or path to image/video/folder')
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--conf', type=float, default=0.25)
    p.add_argument('--distance-threshold', type=int, default=100, help='pixel threshold for phone->head mapping')
    return p.parse_args()

def handle_frame(img, model, args, class_names):
    results = model.predict(source=img, conf=args.conf, imgsz=args.imgsz,
                            verbose=False, device='cuda' if torch.cuda.is_available() else 'cpu')
    r = results[0]
    boxes, classes, confidences = [], [], []
    head_boxes, phone_boxes = [], []

    if r.boxes is not None and len(r.boxes) > 0:
        for box in r.boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0].cpu().numpy())
            cls = int(box.cls[0].cpu().numpy())
            tup = (int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3]))
            boxes.append(tup)
            classes.append(cls)
            confidences.append(conf)
            if cls == 1:
                head_boxes.append(tup)
            elif cls == 0:
                phone_boxes.append(tup)

    out = draw_boxes(img, boxes, classes, confidences, class_names=class_names)
    classify_res = classify_in_use(head_boxes, phone_boxes, distance_threshold=args.distance_threshold)

    for res in classify_res:
        pb = res['phone_box']
        label = "USING" if res['using'] else "NOT"
        color = (0, 0, 255) if res['using'] else (0, 255, 255)
        cv2.putText(out, label, (pb[0], pb[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return out

def main():
    args = parse_args()
    model = YOLO(args.weights)
    class_names = model.names if hasattr(model, 'names') else {0: 'phone', 1: 'head'}

    src = args.source
    if src == '0' or src == 0:  # webcam
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise SystemExit('Webcam not available')
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            out = handle_frame(frame, model, args, class_names)
            cv2.imshow('VisionGuard - RealTime', out)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC
                break
        cap.release()
        cv2.destroyAllWindows()
    else:
        p = Path(src)
        if p.is_file() and p.suffix.lower() in ['.mp4', '.avi', '.mov']:
            cap = cv2.VideoCapture(str(p))
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                out = handle_frame(frame, model, args, class_names)
                cv2.imshow('VisionGuard - Video', out)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
            cap.release()
            cv2.destroyAllWindows()
        elif p.is_dir():
            for img_path in sorted(p.glob('*.*')):
                frame = cv2.imread(str(img_path))
                out = handle_frame(frame, model, args, class_names)
                cv2.imshow('VisionGuard - Images', out)
                if cv2.waitKey(0) & 0xFF == 27:
                    break
            cv2.destroyAllWindows()
        else:  # single image
            frame = cv2.imread(src)
            out = handle_frame(frame, model, args, class_names)
            cv2.imshow('VisionGuard - Image', out)
            cv2.waitKey(0)
            cv2.destroyAllWindow
