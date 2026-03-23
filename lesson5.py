import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ultralytics import YOLO

# ================================================================
# CREATE TEST IMAGE (no download needed)
# ================================================================
# We'll use a numpy-generated image passed directly to YOLO
# Simulates a product surface with our 3 defect types

img = np.ones((480, 640, 3), dtype=np.uint8) * 180  # gray surface

# Defect 1: scratch
cv2.line(img, (50, 100), (250, 140), (30, 30, 30), thickness=3)

# Defect 2: missing component
cv2.rectangle(img, (400, 60), (580, 200), (20, 20, 20), thickness=-1)

# Defect 3: shape defect
cv2.ellipse(img, (300, 350), (80, 40), 20, 0, 360, (60, 60, 60), thickness=-1)

# Add some surface texture noise (realistic)
noise = np.random.randint(-15, 15, img.shape, dtype=np.int16)
img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

# Save it
cv2.imwrite('test_image.jpg', img)
print("✅ test_image.jpg created")

# ================================================================
# PART 1 — Load pretrained model
# ================================================================
print("\n" + "=" * 55)
print("LOADING YOLOV8 PRETRAINED MODEL")
print("=" * 55)

model = YOLO('yolov8n.pt')
print(f"Model loaded: YOLOv8 Nano")
print(f"Pretrained on: COCO dataset (80 classes)")
print(f"First 10 classes: {list(model.names.values())[:10]}")

# ================================================================
# PART 2 — Run detection
# ================================================================
print("\n" + "=" * 55)
print("RUNNING DETECTION ON OUR SYNTHETIC PRODUCT IMAGE")
print("=" * 55)

results = model.predict(
    source='test_image.jpg',
    conf=0.10,        # low threshold — max recall (your strategy)
    iou=0.45,
    verbose=False
)

result = results[0]

print(f"Image size:        {result.orig_shape[1]} × {result.orig_shape[0]} pixels")
print(f"Detections found:  {len(result.boxes)}")
print(f"\nNOTE: Pretrained YOLO won't detect 'scratch' or 'missing_part'")
print(f"because it was never trained on those classes.")
print(f"It knows 80 COCO classes (people, cars, animals etc.)")
print(f"THIS IS WHY we need to train on YOUR defect images in Lesson 7.")

if len(result.boxes) > 0:
    print("\n--- DETECTIONS (whatever COCO classes it sees) ---")
    for i, box in enumerate(result.boxes):
        class_id   = int(box.cls[0])
        class_name = model.names[class_id]
        confidence = float(box.conf[0])
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        w = x2 - x1
        h = y2 - y1
        img_h, img_w = result.orig_shape
        norm_cx = ((x1+x2)/2) / img_w
        norm_cy = ((y1+y2)/2) / img_h
        norm_w  = w / img_w
        norm_h  = h / img_h
        print(f"\n  Detection {i+1}: {class_name.upper()} ({confidence:.1%} confidence)")
        print(f"  Box: ({int(x1)},{int(y1)}) → ({int(x2)},{int(y2)}), size {int(w)}×{int(h)}px")
        print(f"  YOLO label format: {class_id} {norm_cx:.4f} {norm_cy:.4f} {norm_w:.4f} {norm_h:.4f}")
else:
    print("\n  No detections — expected! Pretrained YOLO doesn't know defect classes.")

# ================================================================
# PART 3 — Threshold sensitivity
# ================================================================
print("\n" + "=" * 55)
print("THRESHOLD SENSITIVITY")
print("=" * 55)
for thresh in [0.05, 0.10, 0.25, 0.50, 0.75]:
    r = model.predict(source='test_image.jpg', conf=thresh,
                      iou=0.45, verbose=False)[0]
    print(f"  conf={thresh:.2f} → {len(r.boxes):2d} detections")
print(f"\n→ For YOUR QC system: conf=0.10 to 0.15 recommended")

# ================================================================
# PART 4 — The key lesson: pretrained vs custom
# ================================================================
print("\n" + "=" * 55)
print("PRETRAINED vs CUSTOM — THE CORE CONCEPT")
print("=" * 55)
print("""
  Pretrained YOLOv8 (right now):
    ✓ Knows: person, car, dog, bicycle... (80 COCO classes)
    ✗ Doesn't know: scratch, missing_part, shape_defect

  After YOU train it (Lesson 7):
    ✓ Still knows how to see edges, shapes, textures (backbone)
    ✓ NOW ALSO knows: scratch, missing_part, shape_defect (head)

  Training = teaching the HEAD new classes
             backbone stays mostly the same
""")

# ================================================================
# PART 5 — Model variants
# ================================================================
print("=" * 55)
print("YOLOV8 MODEL OPTIONS FOR YOUR MAC (CPU)")
print("=" * 55)
print("  yolov8n  Nano   ~6MB    fastest  ← use for real-time")
print("  yolov8s  Small  ~22MB   fast     ← best balance on CPU")
print("  yolov8m  Medium ~50MB   slower   ← use if accuracy needed")
print("  yolov8l  Large  ~87MB   slow     ← GPU recommended")
print("\n  Recommendation for your offline QC system: yolov8s")

# ================================================================
# PART 6 — Visualize
# ================================================================
img_annotated = result.plot()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
axes[0].set_title("Our Synthetic Product Image\n(3 simulated defects)", fontsize=10)
axes[0].axis('off')

axes[1].imshow(cv2.cvtColor(img_annotated, cv2.COLOR_BGR2RGB))
axes[1].set_title(f"Pretrained YOLO Output\n({len(result.boxes)} detections — not defect classes yet)", fontsize=10)
axes[1].axis('off')

plt.suptitle("Lesson 5 — YOLOv8 Running (Pretrained)", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("lesson5_output.png", dpi=150)
print("\n✅ Saved as lesson5_output.png — open in Finder")