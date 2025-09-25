# src/train.py
"""
Train script using Ultralytics YOLOv8 API.
Usage:
    python src/train.py --data datasets/phone/data.yaml --model yolov8n.pt --epochs 50 --img 640 --batch 8
"""
import argparse
import os
from ultralytics import YOLO

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=str, default='datasets/phone/data.yaml', help='path to data yaml')
    p.add_argument('--model', type=str, default='yolov8n.pt', help='base model weights')
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--img', type=int, default=640)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--name', type=str, default='visionguard_exp', help='experiment name')
    return p.parse_args()

def main():
    args = parse_args()
    os.makedirs('runs', exist_ok=True)

    print("🚀 Starting training with args:", args)
    model = YOLO(args.model)

    model.train(
        data=args.data,
        imgsz=args.img,
        epochs=args.epochs,
        batch=args.batch,
        name=args.name,
        project='runs/detect',
        exist_ok=True
    )

if __name__ == '__main__':
    main()
