from flask import Flask, jsonify, send_file
from flask_cors import CORS
import cv2
from datetime import datetime
import time
import os

app = Flask(__name__)
CORS(app)

attendance_file = "attendance.csv"
captured_image_file = "captured_faces.jpg"


def run_attendance():
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    start_time = time.time()
    face_count = 0
    saved = False

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        face_count = len(faces)

        # Draw bounding boxes for ALL faces
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv2.imshow("AI Smart Attendance System (Multiple Face Detection)", frame)

        # Save image once faces are detected
        if face_count > 0 and not saved:
            now = datetime.now()
            date = now.strftime("%Y-%m-%d")
            time_now = now.strftime("%H:%M:%S")

            with open(attendance_file, "a") as f:
                f.write(f"Class_Attendance,{date},{time_now},Faces:{face_count}\n")

            cv2.imwrite(captured_image_file, frame)
            saved = True

            cv2.waitKey(1500)
            break

        # Auto close after 10 seconds
        if time.time() - start_time > 10:
            break

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    time.sleep(1)

    return face_count


@app.route("/start-attendance", methods=["GET"])
def start_attendance():
    count = run_attendance()
    return jsonify({"message": f"Attendance marked! Faces detected: {count}", "faces_detected": count})


@app.route("/download-attendance", methods=["GET"])
def download_attendance():
    return send_file(attendance_file, as_attachment=True)


@app.route("/get-attendance", methods=["GET"])
def get_attendance():
    records = []

    try:
        with open(attendance_file, "r") as f:
            lines = f.readlines()

        for line in lines:
            parts = line.strip().split(",")

            if len(parts) >= 3:
                records.append({
                    "name": parts[0],
                    "date": parts[1],
                    "time": parts[2],
                    "extra": parts[3] if len(parts) > 3 else ""
                })
    except:
        pass

    return jsonify({"records": records})


@app.route("/show-faces", methods=["GET"])
def show_faces():
    if os.path.exists(captured_image_file):
        return send_file(captured_image_file, mimetype="image/jpeg")
    else:
        return jsonify({"error": "No captured image found"}), 404


if __name__ == "__main__":
    app.run(debug=True, port=5000)