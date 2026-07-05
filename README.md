# Face Recognition — Commercially Safe Stadium Turnstile & Entry System

A high-performance, real-time, and **fully commercially-safe** face recognition entry system. It features a fast **FastAPI backend** using OpenCV-native **YuNet** (face detection) and **SFace** (face recognition) under the **Apache 2.0 license**, coupled with a cross-platform **Flutter mobile/tablet app**.

---

## 🚀 Architecture Overview

```mermaid
graph LR
    subgraph "Frontend (Flutter App)"
        CAM[📷 Camera Stream] -->|5 FPS JPEG via WebSockets| WS[WebSocket Client]
        REST[REST API Client] -->|Register / Logs CRUD| API[FastAPI Server :8000]
    end

    subgraph "Backend (Python Server)"
        WS --> API
        API --> ENGINE[🧠 OpenCV YuNet + SFace Engine]
        ENGINE --> DB[(💾 PostgreSQL Database)]
        ENGINE -->|JSON scan status| WS
    end
```

*   **Commercially Safe (Apache 2.0)**: Replaced non-commercial libraries (InsightFace) with OpenCV-native YuNet and SFace models. Fully free for commercial distribution.
*   **Split-Load Execution**: Bounding boxes and recognition happen server-side on 128-D vectors. The mobile client remains low-power and fast.
*   **Fast WebSocket Pipeline**: Image frames are sent at 5 FPS to the server, returning color-coded statuses (Green, Yellow, Red) with sub-180ms latency.

---

## 📂 Project Structure

```
.
├── docker-compose.yml       # PostgreSQL database & API container definition
├── pyproject.toml           # Python dependencies (managed via uv)
├── Dockerfile               # Production Docker container for the API server
├── README.md                # Project documentation
├── TUNING.md                # Tuning and sweep guidelines
├── models/                  # ONNX models directory (YuNet + SFace)
├── src/                     # Backend Python source code
│   ├── main.py              # CLI utility (database init, batch import, serve)
│   ├── server.py            # FastAPI main application
│   ├── database.py          # SQLAlchemy PostgreSQL database layer
│   ├── recognizer.py        # YuNet + SFace extraction & matching pipeline
│   ├── schemas.py           # Pydantic schema models
│   └── routers/             # API Router endpoints (REST + WebSocket)
└── flutter_app/             # Flutter mobile/tablet application
```

---

## 🛠️ Backend Setup Guide

### 1. Prerequisites
*   **Docker & Docker Compose**
*   **Python 3.12+**
*   **uv** (Python packaging manager)

### 2. Start PostgreSQL Database
Spin up the database container:
```bash
docker compose up -d db
```
*(Runs on host port `5433` to prevent conflicts with local PostgreSQL installs).*

### 3. Install Python Dependencies
```bash
uv sync
```

### 4. Initialize Database Tables
Generate tables (`persons` and `entries`):
```bash
uv run python src/main.py init-db
```

### 5. Download ONNX Models
Download the OpenCV Zoo models and save them in the `models/` directory:
*   [face_detection_yunet_2023mar.onnx](https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx)
*   [face_recognition_sface_2021dec.onnx](https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx)

### 6. Run the API Server
Start the backend server on port `8000`:
```bash
uv run python src/main.py serve
```
*   **Swagger API Docs**: `http://localhost:8000/docs`
*   **Health Check Endpoint**: `http://localhost:8000/api/v1/health`

---

## 📱 Flutter Frontend Setup Guide

### 1. Prerequisites
*   **Flutter SDK 3.x** installed on your development machine.

### 2. Configure Backend Server Address
Before running, open `flutter_app/lib/config/api_config.dart` and update the IP:
```dart
// If running on Android Emulator:
static const String baseUrl = 'http://10.0.2.2:8000';

// If running on a physical phone/tablet connected on the same LAN:
static const String baseUrl = 'http://192.168.1.100:8000'; // Replace with your server's IP
```

### 3. Get Dependencies & Run
```bash
cd flutter_app
flutter pub get
flutter run
```

---

## 📹 How to Use the App

1.  **Dashboard**: Shows server health connection status, active gate statistics, and registered person counts.
2.  **Register Person**: Tapping this allows you to take a **front-face photo** with the device camera or pick an existing image, enter their name, and register them.
3.  **Gate Scanner**: Select your gate (e.g. `Gate A`), start the scanner, and mount the phone/tablet.
    *   **🟢 Green Box (ENTRY LOGGED)**: Identifies registered user, grants entry, and stores log timestamp.
    *   **🟨 Yellow Box (ALREADY ENTERED)**: Identifies user but blocks them due to same-day gate entry (pass-back prevention).
    *   **🟥 Red Box (UNKNOWN)**: Detects a face but denies entry since it is not registered in the database.
4.  **Persons List**: View all registered faces and swipe left to delete them from the database.
5.  **Entry Log**: View today's entries or use the calendar icon to pull logs from previous dates.

---

## 🖥️ Command Line (CLI) Reference

If you prefer using the CLI or testing directly on your host machine:

*   **Batch Import Photos**:
    Name image files after the person (e.g. `John Doe.png`) and place them in a folder:
    ```bash
    uv run python src/main.py import-dir data/photos/
    ```
*   **Run Local Gate Scanner (Webcam)**:
    ```bash
    uv run python src/main.py gate --gate-name "Gate A"
    ```
*   **List Registered Persons**:
    ```bash
    uv run python src/main.py list
    ```
*   **Clear Entry Logs**:
    ```bash
    uv run python src/main.py clear-entries
    ```
*   **Run Threshold Tuning Sweeps**:
    To recalculate FAR/FRR on a directory:
    ```bash
    uv run python src/tune.py --dir data/photos/
    ```