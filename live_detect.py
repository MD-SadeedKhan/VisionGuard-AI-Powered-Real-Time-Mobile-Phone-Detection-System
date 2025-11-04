from ultralytics import YOLO
import cv2
from utils_save import save_detection  # ✅ import utility function

# Load your trained model
model = YOLO("runs/visionguard_exp_fast/weights/best.pt")

# Open webcam (0 = default camera) -> Replace with CCTV RTSP URL
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO inference
    results = model.predict(frame, imgsz=640, conf=0.5, show=False)
    annotated_frame = results[0].plot()

    # Check detections
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        conf = float(box.conf[0])

        if label == "phone" and conf > 0.6:
            print(f"⚠️ Mobile phone detected! Confidence: {conf:.2f}")
            save_detection(frame, label, conf)  # ✅ save detection & log

    # Show live detection window
    cv2.imshow("VisionGuard - Real Time Detection", annotated_frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
