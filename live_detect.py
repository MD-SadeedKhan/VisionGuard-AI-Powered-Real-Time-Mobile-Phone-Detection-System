from ultralytics import YOLO
import cv2

# Load your trained model
model = YOLO("runs/visionguard_exp_fast/weights/best.pt")

# Open webcam (0 = default camera)
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Run YOLO inference
    results = model.predict(frame, imgsz=640, conf=0.5, show=False)

    # Plot results on the frame
    annotated_frame = results[0].plot()

    # Show output
    cv2.imshow("VisionGuard - Real Time Detection", annotated_frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
