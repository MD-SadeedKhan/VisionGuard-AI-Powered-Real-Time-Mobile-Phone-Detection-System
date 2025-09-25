# src/app_streamlit.py
"""
Streamlit app for VisionGuard:
- Upload an image or video
- Get real-time classification: phone in use or not
Run with: streamlit run src/app_streamlit.py
"""

import streamlit as st
import cv2
import tempfile
from ultralytics import YOLO
from utils import draw_boxes, classify_in_use


st.set_page_config(page_title="VisionGuard", layout="wide")
st.title("📱 VisionGuard - Mobile Phone Usage Detection")

@st.cache_resource
def load_model(weights):
    return YOLO(weights)

weights = st.sidebar.text_input("Model Weights", "runs/detect/visionguard_exp/weights/best.pt")
model = load_model(weights)
class_names = model.names if hasattr(model, 'names') else {0: 'phone', 1: 'head'}

source = st.radio("Choose Input", ["Image", "Video"])

if source == "Image":
    img_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])
    if img_file:
        file_bytes = img_file.read()
        np_arr = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_COLOR)

        r = model.predict(np_arr, conf=0.25, verbose=False)[0]

        boxes, classes, confidences = [], [], []
        head_boxes, phone_boxes = [], []
        for box in r.boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            tup = (int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3]))
            cls = int(box.cls[0].cpu().numpy())
            conf = float(box.conf[0].cpu().numpy())
            boxes.append(tup); classes.append(cls); confidences.append(conf)
            if cls == 0: phone_boxes.append(tup)
            if cls == 1: head_boxes.append(tup)

        out = draw_boxes(np_arr, boxes, classes, confidences, class_names)
        classify_res = classify_in_use(head_boxes, phone_boxes)

        for res in classify_res:
            pb = res['phone_box']
            label = "USING" if res['using'] else "NOT"
            color = (0, 0, 255) if res['using'] else (0, 255, 255)
            cv2.putText(out, label, (pb[0], pb[1]-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        st.image(out[:, :, ::-1], caption="Detection Result")

elif source == "Video":
    vid_file = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])
    if vid_file:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(vid_file.read())
        cap = cv2.VideoCapture(tfile.name)
        stframe = st.empty()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            r = model.predict(frame, conf=0.25, verbose=False)[0]

            boxes, classes, confidences = [], [], []
            head_boxes, phone_boxes = [], []
            for box in r.boxes:
                xyxy = box.xyxy[0].cpu().numpy()
                tup = (int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3]))
                cls = int(box.cls[0].cpu().numpy())
                conf = float(box.conf[0].cpu().numpy())
                boxes.append(tup); classes.append(cls); confidences.append(conf)
                if cls == 0: phone_boxes.append(tup)
                if cls == 1: head_boxes.append(tup)

            out = draw_boxes(frame, boxes, classes, confidences, class_names)
            classify_res = classify_in_use(head_boxes, phone_boxes)
            for res in classify_res:
                pb = res['phone_box']
                label = "USING" if res['using'] else "NOT"
                color = (0, 0, 255) if res['using'] else (0, 255, 255)
                cv2.putText(out, label, (pb[0], pb[1]-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            stframe.image(out[:, :, ::-1], channels="RGB")

        cap.release()
