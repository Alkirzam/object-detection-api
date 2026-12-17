# VisionCore — Enterprise Wildlife Object Detection System
## Module: 7147COMP Enterprise Machine Learning

---

## Overview

VisionCore is an enterprise-grade object detection pipeline consisting of two Docker containers orchestrated via Docker Compose:

- **Flask web application** — handles image uploads, sends REST inference requests to TF Serving, renders classified results with bounding boxes, and provides an MLOps metrics dashboard.
- **TensorFlow Serving** — simultaneously hosts two fine-tuned wildlife detection models and performs GPU-accelerated inference via REST API.

**Communication protocol:** REST API (HTTP POST, port 8501)  
**Models:** Faster RCNN ResNet101 + SSD ResNet50 (both fine-tuned on Sub-Saharan wildlife)  
**Detectable Species:** OryxGazella, PhacochoerusAfricanus (Warthog), StruthioCamelus (Ostrich)  
**GPU:** NVIDIA GeForce RTX 3090 (21768 MB)  

---

## Directory Structure

```
flask_app/
├── app.py                        # Flask application (routes, metrics, live detection)
├── tf_serving_inference.py       # TF Serving REST API client (FRCNN + SSD)
├── Dockerfile                    # Flask container definition
├── docker-compose.yml            # Multi-container orchestration
├── requirements.txt              # Python dependencies
├── README.md                     # This file
├── originals/                    # Original unclassified images (saved before inference)
├── static/
│   ├── css/style.css             # Global external stylesheet (Barlow + JetBrains Mono)
│   ├── js/main.js                # Global JavaScript (flash, animations, nav)
│   └── uploads/                  # Annotated output images served to browser
├── templates/
│   ├── base.html                 # Base Jinja2 template (nav, footer, dark/light mode)
│   ├── index.html                # Upload page with model selection + confidence slider
│   ├── results.html              # Detection results with batch grid and image comparison
│   ├── metrics.html              # MLOps metrics dashboard
│   └── live.html                 # Live webcam and video file detection
└── models/
    ├── label_map.pbtxt           # Class label definitions
    ├── config/
    │   └── models.config         # TF Serving multi-model configuration file
    └── wildlife_frcnn/
        └── 1/
            └── saved_model.pb    # Faster RCNN ResNet101 exported model graph
```

---

## Prerequisites

- Docker Desktop (Windows with WSL2 backend)
- NVIDIA GPU with CUDA support
- NVIDIA Container Toolkit installed
- Docker Compose v2 (included with Docker Desktop)
- Google Chrome (target browser)

---

## Run Instructions

### Step 1 — Navigate to the flask_app directory

```powershell
cd "path\to\flask_app"
```

### Step 2 — Start both containers

```bash
docker compose up --build
```

This command will:
1. Pull the TensorFlow Serving GPU image
2. Build the Flask Docker image from Dockerfile
3. Start both containers on the visioncore-network bridge network
4. TF Serving loads BOTH models simultaneously via models.config
5. Flask starts on port 5000 with Gunicorn (2 workers)

Wait for both of these messages before using the application:
```
Successfully loaded servable version {name: wildlife_frcnn version: 1}
Successfully loaded servable version {name: wildlife_ssd version: 1}
```

### Step 3 — Access the application

Open Google Chrome at: **http://localhost:5000**

### Step 4 — Stop the application

```bash
docker compose down
```

---

## Application Pages

| URL      | Page         | Description                                                       |
|----------|--------------|-------------------------------------------------------------------|
| /        | index.html   | Image upload with model selection and confidence threshold slider  |
| /results | results.html | Annotated image, original comparison, detection table, batch grid |
| /metrics | metrics.html | MLOps dashboard — KPIs, species histogram, model usage, log       |
| /live    | live.html    | Live detection via webcam or video file upload                    |
| /health  | JSON         | Health check endpoint for both TF Serving models                  |

---

## Features

| Feature | Description |
|---------|-------------|
| Dual model selection | Choose Faster RCNN ResNet101 (higher accuracy) or SSD ResNet50 (faster) |
| Confidence threshold | Adjustable slider (10-90%) to filter low-confidence detections |
| Multiple image upload | Upload and process multiple images simultaneously |
| Batch results grid | All uploaded images shown in a grid with detections |
| Side-by-side comparison | Original vs annotated image displayed together |
| Dark/Light mode | Toggle between night and day themes — persists across pages |
| MLOps metrics dashboard | Persistent KPIs, species histogram, model usage comparison, inference log |
| Live detection | Webcam real-time detection or video file frame-by-frame processing |
| Health check endpoint | REST endpoint verifying both TF Serving models are online |
| Download annotated image | Save classified image directly from results page |
| Image zoom | Click annotated image to zoom in for closer inspection |
| Originals folder | Every uploaded image saved to /originals before inference |

---

## Model Details

| Property | Faster RCNN ResNet101 | SSD ResNet50 |
|----------|-----------------------|--------------|
| Accuracy | Higher | Slightly lower |
| Speed | 1300-2500 ms/image | 1400-1700 ms/image |
| REST endpoint | /v1/models/wildlife_frcnn:predict | /v1/models/wildlife_ssd:predict |
| Format | TensorFlow SavedModel (.pb) | TensorFlow SavedModel (.pb) |
| Input | uint8 RGB image tensor | uint8 RGB image tensor |
| Output | detection_boxes, detection_classes, detection_scores | detection_boxes, detection_classes, detection_scores |
| Classes | 3 (OryxGazella, PhacochoerusAfricanus, StruthioCamelus) | 3 (same) |

**Note on out-of-distribution images:** Both models are trained exclusively on Sub-Saharan wildlife.
Images of other species will produce low-confidence or no detections. This is expected ML behaviour.
Use the confidence threshold slider to filter accordingly.

---

## Model Volume Mounting

The models are mounted from their training directories via docker-compose.yml.
If running on a different machine, update the host paths in docker-compose.yml:

```yaml
volumes:
  - "path\to\model_1_frcnn_resnet101\exported\saved_model:/models/wildlife_frcnn/1"
  - "path\to\model_2_ssd_resnet50\exported\saved_model:/models/wildlife_ssd/1"
  - "path\to\flask_app\models\config:/models/config"
```

---

## Run Containers Individually (without Docker Compose)

### Step 1 — Create network
```bash
docker network create visioncore-network
```

### Step 2 — Start TensorFlow Serving with both models
```bash
docker run -d \
  --name visioncore-tf-serving \
  --network visioncore-network \
  --gpus all \
  -p 8501:8501 -p 8500:8500 \
  -v "./models/config:/models/config" \
  -v "./models/wildlife_frcnn/1:/models/wildlife_frcnn/1" \
  -v "path/to/ssd/saved_model:/models/wildlife_ssd/1" \
  tensorflow/serving:latest-gpu \
  --model_config_file=/models/config/models.config
```

### Step 3 — Build Flask image
```bash
docker build -t visioncore-flask:latest .
```

### Step 4 — Run Flask container
```bash
docker run -d \
  --name visioncore-flask \
  --network visioncore-network \
  -p 5000:5000 \
  visioncore-flask:latest
```

---

## Health Check

Verify both models are running:
```bash
curl http://localhost:5000/health
```

Expected response:
```json
{
  "status": "healthy",
  "flask": "healthy",
  "tf_serving": "healthy",
  "models": {
    "frcnn": "healthy",
    "ssd": "healthy"
  }
}
```

---

## Architecture

```
Browser (Chrome)
     |
     | HTTP
     v
[Flask Container - port 5000]
     |
     | REST API (HTTP POST)
     | http://tf-serving:8501/v1/models/wildlife_frcnn:predict
     | http://tf-serving:8501/v1/models/wildlife_ssd:predict
     v
[TF Serving Container - port 8501]
     |
     | GPU inference
     v
[NVIDIA RTX 3090 - CUDA]
```

Both containers communicate over the visioncore-network Docker bridge network.

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Connection error on upload | Ensure both containers are running: docker ps |
| TF Serving not loading models | Check logs: docker logs visioncore-tf-serving |
| Models config error | Verify models.config is ASCII encoded (no BOM) |
| Invalid file type message | Only .jpg .jpeg .png files are accepted |
| Port already in use | Run docker compose down then docker compose up --build |
| Live detection no camera | Use Video File tab — upload a .webm or .mp4 file |
| Metrics not showing | Reload page — metrics persist to disk across workers |
