import os, uuid, shutil, logging, json
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, flash, session, jsonify
from werkzeug.utils import secure_filename
from tf_serving_inference import run_inference

app = Flask(__name__)
app.secret_key = "visioncore-production-secret-2024"
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

UPLOAD_FOLDER    = os.path.join(app.root_path, "static", "uploads")
ORIGINALS_FOLDER = os.path.join(app.root_path, "originals")
METRICS_FILE     = os.path.join(app.root_path, "metrics.json")
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
VALID_MODELS     = {"frcnn", "ssd"}
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024

# Create required directories at startup (works with both Gunicorn and dev server)
os.makedirs(os.path.join(os.path.dirname(__file__), "static", "uploads"), exist_ok=True)
os.makedirs(os.path.join(os.path.dirname(__file__), "originals"), exist_ok=True)

def load_metrics():
    """Load inference metrics from disk for cross-worker consistency."""
    if os.path.exists(METRICS_FILE):
        try:
            with open(METRICS_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return []

def save_metrics(metrics):
    """Persist inference metrics to disk."""
    try:
        with open(METRICS_FILE, "w") as f:
            json.dump(metrics, f, indent=2)
    except Exception as e:
        logger.error("Failed to save metrics: %s", e)

def allowed_file(filename):
    """Check if uploaded file has an allowed image extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def ensure_directories():
    """Create required directories if missing."""
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    os.makedirs(ORIGINALS_FOLDER, exist_ok=True)

def record_metric(filename, inference_time_ms, num_detections, detections, threshold, model_key, model_name):
    """Record inference result to persistent metrics store."""
    metrics = load_metrics()
    class_summary = {}
    for det in detections:
        name = det["class_name"]
        class_summary[name] = class_summary.get(name, 0) + 1
    metrics.append({
        "timestamp":         datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "filename":          filename,
        "inference_time_ms": inference_time_ms,
        "num_detections":    num_detections,
        "class_summary":     class_summary,
        "threshold":         threshold,
        "model_key":         model_key,
        "model":             model_name
    })
    save_metrics(metrics)

def compute_summary_stats(metrics):
    """Compute aggregate MLOps statistics from inference metrics."""
    if not metrics:
        return {
            "total_requests": 0, "total_detections": 0,
            "avg_inference_ms": 0, "avg_detections": 0,
            "min_inference_ms": 0, "max_inference_ms": 0,
            "class_totals": {}, "zero_detection_count": 0,
            "most_common_species": "N/A", "model_usage": {}
        }
    times      = [m["inference_time_ms"] for m in metrics]
    detections = [m["num_detections"]    for m in metrics]
    class_totals = {}
    model_usage  = {}
    for m in metrics:
        for cls, count in m["class_summary"].items():
            class_totals[cls] = class_totals.get(cls, 0) + count
        mk = m.get("model_key", "frcnn")
        model_usage[mk] = model_usage.get(mk, 0) + 1
    zero_count  = sum(1 for d in detections if d == 0)
    most_common = max(class_totals, key=class_totals.get) if class_totals else "N/A"
    return {
        "total_requests":       len(metrics),
        "total_detections":     sum(detections),
        "avg_inference_ms":     round(sum(times) / len(times), 1),
        "avg_detections":       round(sum(detections) / len(detections), 2),
        "min_inference_ms":     round(min(times), 1),
        "max_inference_ms":     round(max(times), 1),
        "class_totals":         class_totals,
        "zero_detection_count": zero_count,
        "most_common_species":  most_common,
        "model_usage":          model_usage
    }

@app.route("/health")
def health():
    """Health check endpoint for both TF Serving models."""
    import requests as req
    models_status = {}
    for model_name, model_key in [("wildlife_frcnn","frcnn"), ("wildlife_ssd","ssd")]:
        try:
            r = req.get(f"http://tf-serving:8501/v1/models/{model_name}", timeout=3)
            models_status[model_key] = "healthy" if r.status_code == 200 else "unhealthy"
        except Exception:
            models_status[model_key] = "unreachable"
    overall = "healthy" if all(v == "healthy" for v in models_status.values()) else "degraded"
    tf_serving = overall
    metrics = load_metrics()
    return jsonify({
        "status":                overall,
        "flask":                 "healthy",
        "tf_serving":            tf_serving,
        "models":                models_status,
        "timestamp":             datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_requests_served": len(metrics)
    })

@app.route("/", methods=["GET", "POST"])
def index():
    """Home page — handles single and multiple image uploads with model selection."""
    if request.method == "POST":
        try:
            threshold = float(request.form.get("threshold", 0.5))
            threshold = max(0.1, min(0.9, threshold))
        except ValueError:
            threshold = 0.5

        model_key = request.form.get("model", "frcnn")
        if model_key not in VALID_MODELS:
            model_key = "frcnn"

        files = request.files.getlist("file")
        if not files or files[0].filename == "":
            flash("No file selected. Please choose at least one image.", "error")
            return redirect(url_for("index"))

        all_results = []
        errors      = []

        for file in files:
            if not allowed_file(file.filename):
                errors.append(f"{file.filename} — invalid type, skipped.")
                continue

            ext         = file.filename.rsplit(".", 1)[1].lower()
            unique_id   = str(uuid.uuid4())[:8]
            safe_name   = secure_filename(file.filename)
            base_name   = safe_name.rsplit(".", 1)[0]
            unique_name = f"{base_name}_{unique_id}.{ext}"

            original_path   = os.path.join(ORIGINALS_FOLDER, unique_name)
            file.save(original_path)

            upload_original = os.path.join(UPLOAD_FOLDER, f"orig_{unique_name}")
            shutil.copy2(original_path, upload_original)

            annotated_name = f"annotated_{unique_name}"
            annotated_path = os.path.join(UPLOAD_FOLDER, annotated_name)

            try:
                result = run_inference(original_path, annotated_path, threshold=threshold, model=model_key)
                logger.info("Inference [%s]: %s ms — %d detections", model_key, result["inference_time_ms"], result["num_detections"])
                record_metric(safe_name, result["inference_time_ms"], result["num_detections"], result["detections"], threshold, model_key, result["model_name"])
                all_results.append({
                    "original_image":    f"orig_{unique_name}",
                    "annotated_image":   annotated_name,
                    "original_filename": safe_name,
                    "detections":        result["detections"],
                    "inference_time_ms": result["inference_time_ms"],
                    "num_detections":    result["num_detections"],
                    "model_name":        result["model_name"],
                    "model_key":         model_key,
                    "threshold":         int(threshold * 100),
                    "timestamp":         datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                })
            except Exception as e:
                errors.append(f"{safe_name} — inference error: {str(e)}")

        for err in errors:
            flash(err, "error")

        if all_results:
            session["all_results"] = all_results
            session["last_result"] = all_results[-1]
            return redirect(url_for("results"))

        return redirect(url_for("index"))

    return render_template("index.html")

@app.route("/results")
def results():
    """Results page — shows annotated images and detection summary."""
    all_results = session.get("all_results")
    result      = session.get("last_result")
    if not result:
        flash("No results to display. Please upload an image first.", "info")
        return redirect(url_for("index"))
    return render_template("results.html", result=result, all_results=all_results)

@app.route("/metrics")
def metrics():
    """MLOps dashboard — reloads from disk for cross-worker consistency."""
    inference_metrics = load_metrics()
    stats   = compute_summary_stats(inference_metrics)
    history = list(reversed(inference_metrics))
    return render_template("metrics.html", stats=stats, history=history)

@app.route("/metrics/reset", methods=["POST"])
def reset_metrics():
    """Reset all stored inference metrics."""
    save_metrics([])
    flash("Metrics reset successfully.", "success")
    return redirect(url_for("metrics"))

if __name__ == "__main__":
    ensure_directories()
    app.run(host="0.0.0.0", port=5000, debug=False)



@app.route("/live")
def live():
    """Live camera detection page."""
    return render_template("live.html")

@app.route("/detect/frame", methods=["POST"])
def detect_frame():
    """Process a single webcam frame through TF Serving REST API."""
    import base64
    import numpy as np
    import cv2
    from tf_serving_inference import call_tf_serving, parse_detections, draw_bounding_boxes
    data      = request.get_json()
    img_b64   = data.get("image", "").split(",")[-1]
    model_key = data.get("model", "frcnn")
    threshold = float(data.get("threshold", 0.5))
    try:
        img_bytes = base64.b64decode(img_b64)
        img_np    = np.frombuffer(img_bytes, dtype=np.uint8)
        img_bgr   = cv2.imdecode(img_np, cv2.IMREAD_COLOR)
        img_rgb   = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = img_rgb.shape[:2]
        payload = {"instances": [img_rgb.tolist()]}
        predictions, inference_time_ms = call_tf_serving(payload, model_key)
        detections = parse_detections(predictions, orig_h, orig_w, threshold)
        annotated_bgr = draw_bounding_boxes(img_rgb, detections)
        _, buffer  = cv2.imencode(".jpg", annotated_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        result_b64 = base64.b64encode(buffer).decode("utf-8")
        # Record to MLOps metrics (live frames tracked separately)
        if detections:
            record_metric("live_frame", round(inference_time_ms,1), len(detections), detections, threshold, model_key,
                "Faster RCNN ResNet101 (Live)" if model_key == "frcnn" else "SSD ResNet50 (Live)")
        return jsonify({
            "success": True,
            "image": "data:image/jpeg;base64," + result_b64,
            "detections": detections,
            "num_detections": len(detections),
            "inference_time_ms": round(inference_time_ms, 1)
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


