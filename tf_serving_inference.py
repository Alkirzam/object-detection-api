import requests, numpy as np, json, time, cv2, os
from PIL import Image

# TF Serving REST API endpoints for each model
TF_SERVING_URLS = {
    "frcnn": "http://tf-serving:8501/v1/models/wildlife_frcnn:predict",
    "ssd":   "http://tf-serving:8501/v1/models/wildlife_ssd:predict"
}

MODEL_DISPLAY_NAMES = {
    "frcnn": "Faster RCNN ResNet101 (TF Serving GPU)",
    "ssd":   "SSD ResNet50 (TF Serving GPU)"
}

CLASS_NAMES = {1: "Oryx Gazella", 2: "Warthog", 3: "Ostrich"}
CLASS_COLOURS_BGR = {"Oryx Gazella": (255,215,0), "Warthog": (0,255,80), "Ostrich": (255,80,0)}
CLASS_COLOURS_HEX = {"Oryx Gazella": "#00E5FF", "Warthog": "#69FF47", "Ostrich": "#FF6600"}

def preprocess_image(image_path):
    """Load image and prepare REST API payload as raw pixel array."""
    image = Image.open(image_path).convert("RGB")
    original_width, original_height = image.size
    image_np = np.array(image, dtype=np.uint8)
    payload = {"instances": [image_np.tolist()]}
    return image_np, payload, original_height, original_width

def call_tf_serving(payload, model="frcnn"):
    """Send inference request to TF Serving REST API for selected model."""
    url     = TF_SERVING_URLS.get(model, TF_SERVING_URLS["frcnn"])
    headers = {"Content-Type": "application/json"}
    start_time = time.time()
    response = requests.post(url, data=json.dumps(payload), headers=headers, timeout=60)
    inference_time_ms = (time.time() - start_time) * 1000
    response.raise_for_status()
    result = response.json()
    predictions = result.get("predictions", [{}])[0]
    return predictions, inference_time_ms

def parse_detections(predictions, original_height, original_width, threshold=0.5):
    """Parse raw TF Serving predictions into structured detection list."""
    detections = []
    boxes   = predictions.get("detection_boxes",   [[]])
    classes = predictions.get("detection_classes", [])
    scores  = predictions.get("detection_scores",  [])
    num_detections = int(predictions.get("num_detections", len(scores)))
    for i in range(num_detections):
        score = float(scores[i]) if i < len(scores) else 0.0
        if score < threshold:
            continue
        class_id   = int(round(float(classes[i]))) if i < len(classes) else 0
        class_name = CLASS_NAMES.get(class_id, None)
        if class_name is None:
            continue  # Skip detections for unknown/untrained classes
        box = boxes[i] if i < len(boxes) else [0,0,1,1]
        y1 = int(box[0] * original_height)
        x1 = int(box[1] * original_width)
        y2 = int(box[2] * original_height)
        x2 = int(box[3] * original_width)
        if class_name == "UNKNOWN": continue
        detections.append({
            "class_name":  class_name,
            "confidence":  round(score * 100, 1),
            "box":         (y1, x1, y2, x2),
            "colour_hex":  CLASS_COLOURS_HEX.get(class_name, "#FFFFFF")
        })
    return detections

def draw_bounding_boxes(image_np, detections):
    """Draw colour-coded bounding boxes and labels on image."""
    image_bgr = cv2.cvtColor(image_np.copy(), cv2.COLOR_RGB2BGR)
    for det in detections:
        y1, x1, y2, x2 = det["box"]
        class_name  = det["class_name"]
        confidence  = det["confidence"]
        colour_bgr  = CLASS_COLOURS_BGR.get(class_name, (255,255,255))
        cv2.rectangle(image_bgr, (x1,y1), (x2,y2), colour_bgr, thickness=3)
        if confidence >= 80:
            label_colour = (0,255,0)
        elif confidence >= 60:
            label_colour = (0,215,255)
        else:
            label_colour = (0,165,255)
        label = f"{class_name}: {confidence}%"
        (label_w, label_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(image_bgr, (x1, y1-label_h-baseline-8), (x1+label_w+4, y1), colour_bgr, thickness=-1)
        cv2.putText(image_bgr, label, (x1+2, y1-baseline-4), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), thickness=2, lineType=cv2.LINE_AA)
        bar_width = int((x2-x1) * (confidence/100))
        cv2.rectangle(image_bgr, (x1, y2-8), (x1+bar_width, y2), label_colour, thickness=-1)
    return image_bgr

def run_inference(image_path, output_path, threshold=0.5, model="frcnn"):
    """
    Full inference pipeline:
    1. Preprocess image
    2. Call selected TF Serving model via REST API
    3. Parse detections with confidence threshold
    4. Draw colour-coded bounding boxes
    5. Save annotated image
    """
    image_np, payload, orig_h, orig_w = preprocess_image(image_path)
    predictions, inference_time_ms    = call_tf_serving(payload, model)
    detections                         = parse_detections(predictions, orig_h, orig_w, threshold)
    annotated_bgr                      = draw_bounding_boxes(image_np, detections)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, annotated_bgr)
    return {
        "detections":        detections,
        "inference_time_ms": round(inference_time_ms, 1),
        "num_detections":    len(detections),
        "model_name":        MODEL_DISPLAY_NAMES.get(model, model),
        "model_key":         model
    }



