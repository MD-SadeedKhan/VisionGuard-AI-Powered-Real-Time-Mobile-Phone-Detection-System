import smtplib, json, os
from email.message import EmailMessage

def send_email_alert(image_path, class_name, confidence):
    # Load email config
    with open("config_email.json") as f:
        config = json.load(f)

    sender = config["sender_email"]
    password = config["sender_password"]
    recipients = [config["faculty_email"], config["hod_email"], config["cc_email"]]

    # Create message
    msg = EmailMessage()
    msg["Subject"] = f"⚠️ Mobile Phone Detected in Class - {class_name}"
    msg["From"] = sender
    msg["To"] = ", ".join(recipients)
    msg.set_content(
        f"""Dear Faculty,

VisionGuard detected a student using a mobile phone during class.

Detection Details:
• Class: {class_name}
• Confidence: {confidence:.2f}

Please find the attached image for review.

Regards,
VisionGuard Monitoring System
"""
    )

    # Attach the detected image
    with open(image_path, "rb") as f:
        msg.add_attachment(f.read(), maintype="image", subtype="jpeg", filename=os.path.basename(image_path))

    # Send email
    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
            smtp.login(sender, password)
            smtp.send_message(msg)
        print(f"[INFO] Alert email sent to faculty and HOD for {class_name}")
    except Exception as e:
        print(f"[ERROR] Email sending failed: {e}")
