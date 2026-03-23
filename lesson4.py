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

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# ── Simulate what backbone feature maps look like ───────────────
# Each conv layer = edge detection + downsampling
# We simulate this with real Gaussian + edge filters

def simulate_feature_map(image, blur_size, edge_thresh1, edge_thresh2, scale):
    """Simulate what a backbone layer 'sees'"""
    blurred = cv2.GaussianBlur(image, (blur_size, blur_size), 0)
    edges = cv2.Canny(blurred, edge_thresh1, edge_thresh2)
    resized = cv2.resize(edges, (scale, scale))
    return resized

layer1 = simulate_feature_map(gray, 3,  20,  60,  160)  # early: fine edges
layer2 = simulate_feature_map(gray, 5,  30,  90,  80)   # mid: coarser
layer3 = simulate_feature_map(gray, 9,  40, 120,  40)   # deep: abstract shapes
layer4 = simulate_feature_map(gray, 15, 50, 150,  20)   # deepest: blobs only

# ── Grid overlay — show YOLO cell responsibility ─────────────────
img_grid = img.copy()
grid_rows, grid_cols = 5, 5
h, w = img.shape[:2]

for r in range(grid_rows):
    for c in range(grid_cols):
        x1 = int(c * w / grid_cols)
        y1 = int(r * h / grid_rows)
        x2 = int((c+1) * w / grid_cols)
        y2 = int((r+1) * h / grid_rows)
        cv2.rectangle(img_grid, (x1, y1), (x2, y2), (150, 150, 150), 1)

# Mark which cells "own" each defect center
defect_centers = [
    (115, 100, "S"),   # scratch
    (300,  90, "M"),   # missing part
    (200, 250, "D"),   # shape defect
]

for cx, cy, label in defect_centers:
    cell_c = int(cx / w * grid_cols)
    cell_r = int(cy / h * grid_rows)
    x1 = int(cell_c * w / grid_cols)
    y1 = int(cell_r * h / grid_rows)
    x2 = int((cell_c+1) * w / grid_cols)
    y2 = int((cell_r+1) * h / grid_rows)
    cv2.rectangle(img_grid, (x1, y1), (x2, y2), (0, 0, 200), 2)
    cv2.putText(img_grid, label, (x1+4, y2-6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 200), 2)

# ── Print architecture summary ──────────────────────────────────
print("=" * 55)
print("YOLO ARCHITECTURE — NUMBERS FOR YOUR SYSTEM")
print("=" * 55)

img_h, img_w = 640, 640
grid = 20
num_classes = 3
outputs_per_cell = 4 + 1 + num_classes

print(f"\nInput image size:        {img_h} × {img_w} pixels")
print(f"Grid size:               {grid} × {grid} cells")
print(f"Your defect classes:     {num_classes} (scratch, missing_part, shape_defect)")
print(f"Outputs per grid cell:   {outputs_per_cell}  (x,y,w,h + conf + 3 class probs)")
print(f"Total predictions made:  {grid}×{grid}×{outputs_per_cell} = {grid*grid*outputs_per_cell:,}")
print(f"\nAfter NMS → typically 1-5 final detections per image")

print("\n" + "=" * 55)
print("FEATURE MAP SIZES THROUGH BACKBONE")
print("=" * 55)
print(f"Input:    640 × 640 × 3    (raw image)")
print(f"Layer 1:  320 × 320 × 32   (edge features)")
print(f"Layer 2:  160 × 160 × 64   (corner/curve features)")
print(f"Layer 3:   80 × 80  × 128  (shape features)")
print(f"Layer 4:   40 × 40  × 256  (pattern features)")
print(f"Layer 5:   20 × 20  × 512  (semantic features)")
print(f"\nSpatial size ÷2 each layer, depth ×2 each layer")
print(f"Backbone learns: 'what is in this region'")
print(f"Head predicts:   'where exactly and what class'")

print("\n" + "=" * 55)
print("TRANSFER LEARNING ESTIMATE FOR YOUR PROJECT")
print("=" * 55)
print(f"Training from scratch:  ~50,000+ images per class")
print(f"With YOLOv8 pretrained:  ~100-300 images per class")
print(f"Your 3 classes need:     ~300-900 total labeled images")
print(f"Realistic starting point: 50-100 per class to test")

# ── Visualize ──────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(15, 9))

axes[0,0].imshow(cv2.cvtColor(img_grid, cv2.COLOR_BGR2RGB))
axes[0,0].set_title("YOLO Grid (5×5 shown)\nBlue cells = responsible for each defect", fontsize=9)
axes[0,0].axis('off')

axes[0,1].imshow(layer1, cmap='hot')
axes[0,1].set_title(f"Backbone Layer 1 (160×160)\nFine edges — early layer", fontsize=9)
axes[0,1].axis('off')

axes[0,2].imshow(layer2, cmap='hot')
axes[0,2].set_title(f"Backbone Layer 2 (80×80)\nCoarser edges — mid layer", fontsize=9)
axes[0,2].axis('off')

axes[1,0].imshow(layer3, cmap='hot')
axes[1,0].set_title(f"Backbone Layer 3 (40×40)\nAbstract shapes — deep layer", fontsize=9)
axes[1,0].axis('off')

axes[1,1].imshow(layer4, cmap='hot')
axes[1,1].set_title(f"Backbone Layer 4 (20×20)\nBlob detection — deepest layer", fontsize=9)
axes[1,1].axis('off')

# Prediction grid visualization
pred_grid = np.zeros((grid, grid), dtype=np.float32)
defect_cells = [
    (int(115/400*grid), int(100/300*grid)),
    (int(300/400*grid), int(90/300*grid)),
    (int(200/400*grid), int(250/300*grid)),
]
for cc, cr in defect_cells:
    if 0 <= cr < grid and 0 <= cc < grid:
        pred_grid[cr, cc] = 1.0
        for dr in [-1,0,1]:
            for dc in [-1,0,1]:
                nr, nc = cr+dr, cc+dc
                if 0 <= nr < grid and 0 <= nc < grid and pred_grid[nr,nc] == 0:
                    pred_grid[nr, nc] = 0.3

axes[1,2].imshow(pred_grid, cmap='hot', vmin=0, vmax=1)
axes[1,2].set_title(f"Head Output Grid ({grid}×{grid})\nBright = high confidence prediction", fontsize=9)
axes[1,2].axis('off')

plt.suptitle("YOLO Architecture — Visual Walkthrough", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("lesson4_output.png", dpi=150)
print("\n✅ Saved as lesson4_output.png — open in Finder")