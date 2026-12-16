
import cv2
from ultralytics import YOLO
from collections import defaultdict

# Load YOLO model
model = YOLO("yolo11n.pt")

# Open traffic video
cap = cv2.VideoCapture("dataset/traffic.mp4")

if not cap.isOpened():
    print("Unable to open traffic video!")
    exit()

# Vehicle class names
vehicle_classes = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

# Store unique vehicle IDs
counted_ids = set()

# Vehicle counts
counts = defaultdict(int)

# Counting line
line_y = 350

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Resize frame
    frame = cv2.resize(frame, (1280, 720))

    # Track vehicles
    results = model.track(
        frame,
        persist=True,
        classes=[2, 3, 5, 7],
        conf=0.25,
        tracker="bytetrack.yaml",
        verbose=False
    )

    # Draw counting line
    cv2.line(frame, (0, line_y), (1280, line_y), (0, 255, 255), 2)

    if results[0].boxes.id is not None:

        boxes = results[0].boxes

        for box, track_id in zip(
            boxes.xyxy.cpu().numpy(),
            boxes.id.int().cpu().tolist()
        ):

            x1, y1, x2, y2 = map(int, box)

            center_y = (y1 + y2) // 2
            class_id = int(boxes.cls[0].item()) if len(boxes) == 1 else None

            # Find the class for this tracked vehicle
            vehicle_index = list(boxes.id.int().cpu().tolist()).index(track_id)
            class_id = int(boxes.cls[vehicle_index].item())

            name = vehicle_classes.get(class_id, "Vehicle")

            # Draw tracking box and ID
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            cv2.putText(
                frame,
                f"{name} ID:{track_id}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            # Count vehicle once when it crosses the line
            if center_y > line_y and track_id not in counted_ids:

                counted_ids.add(track_id)
                counts[name] += 1

    # Display vehicle counts
    cv2.putText(frame, f"Cars: {counts['Car']}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.putText(frame, f"Bikes: {counts['Motorcycle']}", (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.putText(frame, f"Buses: {counts['Bus']}", (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.putText(frame, f"Trucks: {counts['Truck']}", (20, 145),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    total = sum(counts.values())

    cv2.putText(frame, f"Total: {total}", (20, 190),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

    cv2.imshow("Traffic Pulse AI - Vehicle Counting", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("\nFinal Vehicle Counts:")
for name, value in counts.items():
    print(f"{name}: {value}")

print("Total Vehicles:", sum(counts.values()))