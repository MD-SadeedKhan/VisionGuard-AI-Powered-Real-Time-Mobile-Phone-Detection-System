# 📱 VisionGuard: AI-Powered Real-Time Mobile Phone & Head Detection 🎯  

[![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)](https://www.python.org/)  
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Object%20Detection-orange?logo=opencv)](https://github.com/ultralytics/ultralytics)  
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red?logo=pytorch)](https://pytorch.org/)  
[![OpenCV](https://img.shields.io/badge/OpenCV-Real%20Time-green?logo=opencv)](https://opencv.org/)  
[![Status](https://img.shields.io/badge/Status-Production%20Ready-brightgreen)]()  

---

## ✨ Overview  
**VisionGuard** is an **AI-powered real-time monitoring system** that detects **mobile phone usage and student head positions** in classrooms or restricted environments.  
It combines the power of **YOLOv8, PyTorch, and OpenCV** to deliver **fast, accurate, and production-ready inference**.  

🎯 **Primary Use Case:**  
Prevent distractions in classrooms by automatically flagging students using mobile phones during lectures.  

---

## 🚀 Features  
✅ **Real-Time Detection** via webcam or CCTV streams  
✅ **Custom YOLOv8 Training** (Mobile Phones + Heads dataset)  
✅ **Optimized for Production** – seamless CPU & GPU deployment  
✅ **Modular & Extensible** – easy to add new object classes (books, laptops, etc.)  
✅ **High Accuracy** – mAP50: **84%**, Precision: **90%**  

---

## 🛠️ Tech Stack  
- **Deep Learning:** PyTorch, YOLOv8  
- **Computer Vision:** OpenCV  
- **Environment & Tools:** Conda, Git, VS Code  
- **Programming Language:** Python  

---

## 📂 Project Structure  

```bash
VisionGuard/
├── datasets/          # (ignored) training & test images
├── runs/              # (ignored) YOLO training outputs
├── data.yaml          # dataset config file
├── live_detect.py     # real-time detection script
├── requirements.txt   # dependencies
├── README.md          # project documentation
└── src/               # helper scripts
