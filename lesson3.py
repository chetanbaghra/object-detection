import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Recreate product surface ────────────────────────────────────
img = np.ones((300, 400, 3), dtype=np.uint8) * 200
cv2.line(img, pt1=(50, 80), pt2=(180, 120), color=(40, 40, 40), thickness=2)
cv2.rectangle(img, pt1=(250, 50), pt2=(350, 130), color=(30, 30, 30), thickness=-1)
cv2.ellipse(img, center=(200, 250), axes=(60, 30),
            angle=30, startAngle=0, endAngle=360,
            color=(80, 80, 80), thickness=-1)

# ── Simulate YOLO-style detections ─────────────────────────────
# Format: [x_center, y_center, width, height, confidence, class_id]
# Coordinates in actual pixels (we'll normalize later in real YOLO)

detections = [
    {"class": "scratch",      "class_id": 0, "confidence": 0.91,
     "x_center": 115, "y_center": 100, "width": 140, "height": 12},

    {"class": "missing_part", "class_id": 1, "confidence": 0.97,
     "x_center": 300, "y_center": 90,  "width": 100, "height": 80},

    {"class": "shape_defect", "class_id": 2, "confidence": 0.78,
     "x_center": 200, "y_center": 250, "width": 130, "height": 65},
]

# ── Draw detections on image ────────────────────────────────────
colors = {
    "scratch":      (0, 0, 255),    # Red (BGR format)
    "missing_part": (0, 165, 255),  # Orange
    "shape_defect": (0, 255, 0),    # Green
}

img_annotated = img.copy()

print("=" * 55)
print("SIMULATED YOLO DETECTIONS")
print("=" * 55)

for det in detections:
    # Convert center format to corner format for drawing
    x1 = det["x_center"] - det["width"] // 2
    y1 = det["y_center"] - det["height"] // 2
    x2 = det["x_center"] + det["width"] // 2
    y2 = det["y_center"] + det["height"] // 2

    color = colors[det["class"]]

    # Draw bounding box
    cv2.rectangle(img_annotated, (x1, y1), (x2, y2), color, thickness=2)

    # Draw label + confidence
    label = f"{det['class']} {det['confidence']:.0%}"
    cv2.putText(img_annotated, label, (x1, y1 - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    # Print detection info
    print(f"\nDefect: {det['class'].upper()}")
    print(f"  Confidence:  {det['confidence']:.0%}")
    print(f"  Center:      ({det['x_center']}, {det['y_center']}) pixels")
    print(f"  Box size:    {det['width']} × {det['height']} pixels")
    print(f"  Box corners: top-left({x1},{y1}) → bottom-right({x2},{y2})")

    # Normalized coordinates (0.0 to 1.0) — actual YOLO label format
    img_h, img_w = img.shape[:2]
    norm_x = det["x_center"] / img_w
    norm_y = det["y_center"] / img_h
    norm_w = det["width"]    / img_w
    norm_h = det["height"]   / img_h
    print(f"  YOLO format: {det['class_id']} {norm_x:.4f} {norm_y:.4f} {norm_w:.4f} {norm_h:.4f}")

# ── Confidence threshold filtering ─────────────────────────────
print("\n" + "=" * 55)
print("CONFIDENCE THRESHOLD FILTERING")
print("=" * 55)

for threshold in [0.50, 0.80, 0.95]:
    kept = [d for d in detections if d["confidence"] >= threshold]
    rejected = [d for d in detections if d["confidence"] < threshold]
    print(f"\nThreshold {threshold:.0%}: keep {len(kept)} detection(s)", end="")
    if rejected:
        print(f"  | reject: {[d['class'] for d in rejected]}", end="")
    print()

# ── Visualize ──────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
axes[0].set_title("Raw Camera Image\n(no detection)", fontsize=11)
axes[0].axis('off')

axes[1].imshow(cv2.cvtColor(img_annotated, cv2.COLOR_BGR2RGB))
axes[1].set_title("After YOLO Detection\n(boxes + labels + confidence)", fontsize=11)
axes[1].axis('off')

plt.suptitle("Object Detection Output — What YOLO Produces", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("lesson3_output.png", dpi=150)
print("\n✅ Saved as lesson3_output.png — open in Finder")