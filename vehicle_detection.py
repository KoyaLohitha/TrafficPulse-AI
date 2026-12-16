
import cv2
from ultralytics import YOLO
import os

# Load YOLO model
print("Loading YOLO model...")
model = YOLO("yolo11n.pt")

# Video path
video_path = "dataset/traffic.mp4"

# Check video
if not os.path.exists(video_path):
    print("Traffic video not found!")
    exit()

# Open video
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Unable to open video!")
    exit()

print("Traffic video opened successfully!")
print("Starting vehicle detection...")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Video completed!")
        break

    # Perform vehicle detection
    results = model.predict(
        frame,
        conf=0.15,
        verbose=False
    )

    # Get detected objects
    output = results[0].plot()

    # Display detection count
    count = len(results[0].boxes)

    cv2.putText(
        output,
        f"Objects Detected: {count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # Display video
    cv2.imshow("Traffic Pulse AI - Vehicle Detection", output)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()

print("Traffic Pulse AI stopped.")
