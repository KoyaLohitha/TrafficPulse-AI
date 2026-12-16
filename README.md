
# 🚦 Traffic Pulse AI
### AI-Powered Vehicle Detection and Traffic Monitoring System

Traffic Pulse AI is an intelligent traffic monitoring application that uses YOLO11, OpenCV and Streamlit to detect and analyze vehicles from uploaded traffic videos.

The application identifies different vehicle categories, calculates vehicle counts, estimates traffic density and generates visual traffic analysis reports.

## 🌐 Live Application

https://traffic-pulse-ai.streamlit.app/

## 🎯 Project Objectives

- Detect vehicles from traffic videos using AI.
- Identify cars, motorcycles, buses and trucks.
- Count detected vehicles in each video frame.
- Estimate traffic density.
- Generate graphical and tabular traffic reports.
- Allow users to download analysis results as CSV.

## 🛠️ Technologies Used

- Python
- YOLO11 (Ultralytics)
- OpenCV
- Streamlit
- Pandas
- Matplotlib / Streamlit Charts

## ✨ Key Features

1. **Vehicle Detection:** Detects vehicles using YOLO11.
2. **Vehicle Classification:** Identifies cars, motorcycles, buses and trucks.
3. **Vehicle Counting:** Counts detected vehicles frame by frame.
4. **Traffic Density Estimation:** Classifies traffic as LOW, MEDIUM or HIGH.
5. **Video Processing:** Supports MP4, AVI and MOV uploads.
6. **Visual Dashboard:** Displays vehicle counts and traffic statistics.
7. **CSV Report:** Allows users to download analysis results.

## ⚙️ Project Workflow

1. Upload a traffic video.
2. Load the YOLO11 model.
3. Process the video frame by frame.
4. Detect and classify vehicles.
5. Calculate vehicle counts.
6. Estimate traffic density.
7. Display analysis results and graphs.
8. Download the traffic report.

## 📂 Project Structure

TrafficPulse-AI/
│
├── app.py
├── requirements.txt
├── traffic_analysis.py
├── vehicle_counting.py
├── vehicle_detection.py
└── README.md

## 🚀 Run Locally

### 1. Clone the repository

git clone https://github.com/KoyaLohitha/TrafficPulse-AI.git

### 2. Open the project folder

cd TrafficPulse-AI

### 3. Install dependencies

pip install -r requirements.txt

### 4. Run the application

streamlit run app.py

## 📊 Output

The application provides:
- Detected vehicle information
- Vehicle counts
- Traffic density classification
- Traffic analysis table
- Vehicle statistics charts
- Downloadable CSV report

## 🔮 Future Enhancements

- Vehicle tracking using unique IDs.
- Improved vehicle counting accuracy.
- Real-time traffic monitoring.
- Traffic congestion prediction.
- Advanced analytics dashboard.

## 👩‍💻 Project Information

**Project Name:** Traffic Pulse AI

**Domain:** Artificial Intelligence and Computer Vision

**Framework:** Streamlit

**Detection Model:** YOLO11
## 📸 Application Screenshots

### Main Dashboard
![Dashboard](screenshots/dashboard.png)

### Vehicle Detection
![Vehicle Detection](screenshots/vehicle-detection.png)

### Traffic Analysis Results
![Analysis Results](screenshots/analysis-results.png)

---

⭐ If you find this project interesting, feel free to explore the repository and try the live application!
