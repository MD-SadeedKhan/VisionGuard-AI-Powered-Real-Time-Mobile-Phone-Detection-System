import cv2, os
from datetime import datetime
import csv
from email_alert import send_email_alert  # ✅ import here

def save_detection(frame, class_name, confidence, save_dir="alerts", log_file="alerts_log.csv"):
    date = datetime.now().strftime("%Y-%m-%d")
    time_stamp = datetime.now().strftime("%H%M%S")
    folder = os.path.join(save_dir, date)
    os.makedirs(folder, exist_ok=True)

    filename = f"{class_name}_{time_stamp}.jpg"
    filepath = os.path.join(folder, filename)
    cv2.imwrite(filepath, frame)

    # Log CSV
    log_exists = os.path.isfile(log_file)
    with open(log_file, mode="a", newline="") as f:
        import csv
        writer = csv.writer(f)
        if not log_exists:
            writer.writerow(["timestamp", "class", "confidence", "filepath"])
        writer.writerow([datetime.now().isoformat(), class_name, confidence, filepath])

    print(f"[INFO] Detection logged in {log_file}")

    # ✅ Send email notification
    send_email_alert(filepath, class_name, confidence)
