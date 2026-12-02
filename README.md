# Dental Cavity Detection Using Deep Learning (YOLOv12 & Flask)

A real-time web application for detecting and localizing dental cavities from intraoral images using a PyTorch-based **YOLOv12** object detection model and a **Flask** backend.

![Dental Cavity Detection Dashboard](app-view.png)

## Key Features
- **Real-Time Localization:** Detects and draws color-coded bounding boxes for `Cavity` (red) and `Normal` (green) teeth.
- **In-Memory Processing:** Processes uploaded images in memory and transfers annotated results via Base64 over the `/api/predict` endpoint, eliminating temporary disk storage for patient privacy.
- **Interactive Dashboard:** Built with HTML, Bootstrap, and Chart.js to display confidence scores, adjustable thresholds, and patient scan history (SQLite).

## Model Performance
- **Macro-Average Accuracy:** 85%
- **Cavity Detection:** 95% Recall | 86% Precision | 0.90 F1-Score
- **Healthy (No Cavity):** 100% Recall | 97% Precision | 0.98 F1-Score
- **Average Inference Latency:** 191.48 ms per image

## Tech Stack
- **Language:** Python
- **ML & Vision:** PyTorch, Ultralytics YOLOv12, OpenCV, NumPy
- **Backend & DB:** Flask, Flask-SQLAlchemy, SQLite
- **Frontend:** HTML, CSS (Bootstrap), JavaScript, Chart.js
