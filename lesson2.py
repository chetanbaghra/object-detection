import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Recreate our product surface ───────────────────────────────
img = np.ones((300, 400, 3), dtype=np.uint8) * 200
cv2.line(img, pt1=(50, 80), pt2=(180, 120), color=(40, 40, 40), thickness=2)
cv2.rectangle(img, pt1=(250, 50), pt2=(350, 130), color=(30, 30, 30), thickness=-1)
cv2.ellipse(img, center=(200, 250), axes=(60, 30),
            angle=30, startAngle=0, endAngle=360,
            color=(80, 80, 80), thickness=-1)
cv2.line(img, pt1=(50, 200), pt2=(200, 230), color=(170, 170, 170), thickness=2)

# Convert to grayscale — edge detectors work on 1 channel
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# ── Apply 3 different edge detection kernels ───────────────────

# Kernel 1: Sobel X — finds vertical edges (left-right changes)
sobel_x = cv2.Sobel(gray, cv2.CV_64F, dx=1, dy=0, ksize=3)
sobel_x = np.abs(sobel_x).astype(np.uint8)

# Kernel 2: Sobel Y — finds horizontal edges (top-bottom changes)
sobel_y = cv2.Sobel(gray, cv2.CV_64F, dx=0, dy=1, ksize=3)
sobel_y = np.abs(sobel_y).astype(np.uint8)

# Kernel 3: Canny — combines both, standard edge detector
canny = cv2.Canny(gray, threshold1=30, threshold2=100)

# ── Print what happened numerically ────────────────────────────
print("=" * 55)
print("EDGE DETECTION — NUMERICAL ANALYSIS")
print("=" * 55)

print("\nOriginal pixel values across scratch border (row 100):")
print(gray[100, 108:118])   # crosses the scratch

print("\nSobel X response at same location (rate of change):")
print(sobel_x[100, 108:118])

print("\nWhere edges are strongest (high Sobel response):")
print(f"  Max Sobel X value: {sobel_x.max()} at location {np.unravel_index(sobel_x.argmax(), sobel_x.shape)}")
print(f"  Max Sobel Y value: {sobel_y.max()} at location {np.unravel_index(sobel_y.argmax(), sobel_y.shape)}")

print("\nEdge pixel counts (how much edge is detected):")
print(f"  Sobel X pixels with response > 50: {(sobel_x > 50).sum()}")
print(f"  Sobel Y pixels with response > 50: {(sobel_y > 50).sum()}")
print(f"  Canny edge pixels: {(canny > 0).sum()}")

# ── Visualize all 4 views ──────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

axes[0, 0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
axes[0, 0].set_title("Original Surface\n(what camera sees)", fontsize=10)
axes[0, 0].axis('off')

axes[0, 1].imshow(sobel_x, cmap='hot')
axes[0, 1].set_title("Sobel X — Vertical Edges\n(bright = sharp left-right change)", fontsize=10)
axes[0, 1].axis('off')

axes[1, 0].imshow(sobel_y, cmap='hot')
axes[1, 0].set_title("Sobel Y — Horizontal Edges\n(bright = sharp top-bottom change)", fontsize=10)
axes[1, 0].axis('off')

axes[1, 1].imshow(canny, cmap='gray')
axes[1, 1].set_title("Canny Edge Detector\n(combines both — thin clean edges)", fontsize=10)
axes[1, 1].axis('off')

plt.suptitle("Edge Detection — From Pixels to Features", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("lesson2_output.png", dpi=150)
print("\n✅ Saved as lesson2_output.png — open in Finder")