
import cv2
from ultralytics import YOLO
from collections import Counter

print("====================================")
print("        TRAFFIC PULSE AI")
print("====================================")

# Load YOLO model
print("Loading YOLO11 Small model...")

model = YOLO("yolo11s.pt")

# Open traffic video
video_path = "dataset/traffic.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("ERROR: Cannot open traffic.mp4")
    exit()

print("Video opened successfully!")
print("Vehicle detection started...")

# Vehicle classes in COCO dataset
vehicle_classes = {
    2: "Cars",
    3: "Motorcycles",
    5: "Buses",
    7: "Trucks"
}

frame_number = 0

while True:

    ret, frame = cap.read()

    if not ret:
        print("Video completed!")
        break

    frame_number += 1

    # Resize video while preserving aspect ratio
    height, width = frame.shape[:2]

    scale = min(1280 / width, 720 / height)

    frame = cv2.resize(
        frame,
        (int(width * scale), int(height * scale))
    )

    # YOLO vehicle detection
    results = model.predict(
        frame,
        classes=[2, 3, 5, 7],
        conf=0.15,
        imgsz=1280,
        verbose=False
    )

    boxes = results[0].boxes

    # Count detected vehicles
    counts = Counter()

    for box in boxes:

        class_id = int(box.cls[0].item())

        if class_id in vehicle_classes:
            counts[vehicle_classes[class_id]] += 1

    total = sum(counts.values())

    # Traffic density calculation
    if total <= 5:
        density = "LOW"
        color = (0, 255, 0)

    elif total <= 15:
        density = "MEDIUM"
        color = (0, 255, 255)

    else:
        density = "HIGH"
        color = (0, 0, 255)

    # Draw detection boxes
    output = results[0].plot()

    # Display statistics
    information = [
        "TRAFFIC PULSE AI",
        f"Cars: {counts['Cars']}",
        f"Motorcycles: {counts['Motorcycles']}",
        f"Buses: {counts['Buses']}",
        f"Trucks: {counts['Trucks']}",
        f"Total Vehicles: {total}",
        f"Traffic Density: {density}"
    ]

    for i, text in enumerate(information):

        text_color = color if i == 6 else (255, 255, 255)

        cv2.putText(
            output,
            text,
            (20, 35 + i * 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            text_color,
            2
        )

    # Show video
    cv2.imshow(
        "Traffic Pulse AI - Vehicle Detection",
        output
    )

    # Print counts every 50 frames
    if frame_number % 50 == 0:

        print(
            f"Frame {frame_number} | "
            f"Cars: {counts['Cars']} | "
            f"Motorcycles: {counts['Motorcycles']} | "
            f"Buses: {counts['Buses']} | "
            f"Trucks: {counts['Trucks']} | "
            f"Total: {total}"
        )

    # Press Q to stop
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("====================================")
print("Traffic Analysis Completed!")
print("====================================")
