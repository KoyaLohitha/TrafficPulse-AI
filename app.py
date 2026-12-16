
import streamlit as st
import cv2
import pandas as pd
import tempfile
import os
from ultralytics import YOLO
from collections import Counter

st.set_page_config(
    page_title="Traffic Pulse AI",
    page_icon="🚦",
    layout="wide"
)

st.title("🚦 Traffic Pulse AI")
st.subheader("AI-Powered Vehicle Detection and Traffic Monitoring")

st.markdown("---")

# Load model
@st.cache_resource
def load_model():
    return YOLO("yolo11s.pt")

model = load_model()

# Sidebar
st.sidebar.header("Traffic Settings")

confidence = st.sidebar.slider(
    "Detection Confidence",
    0.10, 0.90, 0.25, 0.05
)

# Video selection
st.header("Upload Traffic Video")

uploaded_file = st.file_uploader(
    "Choose an MP4 video",
    type=["mp4", "avi", "mov"]
)

# Use existing dataset video if no upload
if uploaded_file is None:
    default_video = "dataset/traffic.mp4"

    if os.path.exists(default_video):
        st.info("Using your existing traffic.mp4 video.")
        video_path = default_video
    else:
        st.warning("Please upload a traffic video.")
        st.stop()
else:
    temp_video = tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".mp4"
    )
    temp_video.write(uploaded_file.read())
    temp_video.close()
    video_path = temp_video.name

# Run analysis
if st.button("▶ Start Traffic Analysis", type="primary"):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        st.error("Unable to open video.")
        st.stop()

    st.success("Traffic analysis started!")

    video_placeholder = st.empty()

    col1, col2, col3 = st.columns(3)

    car_metric = col1.empty()
    bike_metric = col2.empty()
    bus_metric = col3.empty()

    truck_metric = st.empty()
    total_metric = st.empty()
    density_metric = st.empty()

    vehicle_classes = {
        2: "Cars",
        3: "Motorcycles",
        5: "Buses",
        7: "Trucks"
    }

    records = []
    frame_number = 0

    progress = st.progress(0)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total_frames = max(total_frames, 1)

    try:
        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame_number += 1

            # Resize frame
            height, width = frame.shape[:2]
            scale = min(1280 / width, 720 / height)

            frame = cv2.resize(
                frame,
                (int(width * scale), int(height * scale))
            )

            # YOLO detection
            results = model.predict(
                frame,
                classes=[2, 3, 5, 7],
                conf=confidence,
                imgsz=1280,
                verbose=False
            )

            counts = Counter()

            for box in results[0].boxes:
                class_id = int(box.cls[0].item())
                counts[vehicle_classes[class_id]] += 1

            total = sum(counts.values())

            if total <= 5:
                density = "LOW"
            elif total <= 15:
                density = "MEDIUM"
            else:
                density = "HIGH"

            # Update metrics
            car_metric.metric("🚗 Cars", counts["Cars"])
            bike_metric.metric("🏍️ Motorcycles", counts["Motorcycles"])
            bus_metric.metric("🚌 Buses", counts["Buses"])

            truck_metric.metric("🚚 Trucks", counts["Trucks"])
            total_metric.metric("Total Vehicles", total)
            density_metric.metric("Traffic Density", density)

            # Draw detection boxes
            output = results[0].plot()
            output = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)

            video_placeholder.image(
                output,
                channels="RGB",
                use_container_width=True
            )

            records.append({
                "Frame": frame_number,
                "Cars": counts["Cars"],
                "Motorcycles": counts["Motorcycles"],
                "Buses": counts["Buses"],
                "Trucks": counts["Trucks"],
                "Total Vehicles": total,
                "Traffic Density": density
            })

            if frame_number % 5 == 0:
                progress.progress(
                    min(frame_number / total_frames, 1.0)
                )

    finally:
        cap.release()

    progress.progress(1.0)

    st.success("Traffic analysis completed!")

    # Results table
    df = pd.DataFrame(records)

    st.header("📊 Traffic Analysis Report")

    st.dataframe(df, use_container_width=True)

    # Graph
    st.header("Vehicle Statistics")

    if not df.empty:
        chart_data = df[
            ["Cars", "Motorcycles", "Buses", "Trucks"]
        ].sum()

        st.bar_chart(chart_data)

        st.line_chart(
            df.set_index("Frame")[["Total Vehicles"]]
        )

        # Download CSV
        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "📥 Download Traffic Report",
            csv,
            file_name="traffic_report.csv",
            mime="text/csv"
        )

st.markdown("---")
st.caption("Traffic Pulse AI | Intelligent Traffic Monitoring System")
