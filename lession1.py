import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')  # ← fixes the Mac freeze, saves to file instead of popup
import matplotlib.pyplot as plt

# ── Create a synthetic product surface ─────────────────────────
img = np.ones((300, 400, 3), dtype=np.uint8) * 200

# Defect 1: scratch (dark diagonal line)
cv2.line(img, pt1=(50, 80), pt2=(180, 120), color=(40, 40, 40), thickness=2)

# Defect 2: missing component (dark rectangular region)
cv2.rectangle(img, pt1=(250, 50), pt2=(350, 130), color=(30, 30, 30), thickness=-1)

# Defect 3: shape defect (irregular dark blob)
cv2.ellipse(img, center=(200, 250), axes=(60, 30),
            angle=30, startAngle=0, endAngle=360,
            color=(80, 80, 80), thickness=-1)

# ── EXERCISE: faint scratch ─────────────────────────────────────
cv2.line(img, pt1=(50, 200), pt2=(200, 230), color=(170, 170, 170), thickness=2)

# ── Inspect pixel values ────────────────────────────────────────
print("=" * 50)
print("IMAGE PROPERTIES")
print("=" * 50)
print(f"Shape (Height, Width, Channels): {img.shape}")
print(f"Data type: {img.dtype}")
print(f"Min pixel value: {img.min()} | Max pixel value: {img.max()}")

print("\n" + "=" * 50)
print("PIXEL VALUES — SURFACE vs DEFECTS")
print("=" * 50)

background_region = img[10:15, 10:15, 0]
print(f"Background average: {background_region.mean():.1f}")

# Scratch goes from (50,80) to (180,120) — sample the middle of it
scratch_region = img[100:105, 115:120, 0]
print(f"Scratch (dark) average: {scratch_region.mean():.1f}")

missing_region = img[70:75, 280:285, 0]
print(f"Missing component average: {missing_region.mean():.1f}")

# ── EXERCISE ANSWERS ────────────────────────────────────────────
print("\n" + "=" * 50)
print("EXERCISE — FAINT SCRATCH ANALYSIS")
print("=" * 50)

# Faint scratch goes from (50,200) to (200,230) — sample the middle
faint_scratch_region = img[215:220, 125:130, 0]
print(f"Background average:     {background_region.mean():.1f}")
print(f"Dark scratch average:   {scratch_region.mean():.1f}  ← gap of {200 - scratch_region.mean():.0f}")
print(f"Faint scratch average:  {faint_scratch_region.mean():.1f}  ← gap of {200 - faint_scratch_region.mean():.0f}")
print(f"\nDark scratch contrast:  {((200 - scratch_region.mean())/200)*100:.0f}%")
print(f"Faint scratch contrast: {((200 - faint_scratch_region.mean())/200)*100:.0f}%")
print("\n→ Smaller gap = less contrast = harder for a model to detect")

# Missing component region shape
region = img[50:130, 250:350]
print(f"\nMissing component region shape: {region.shape}")
print(f"Missing component region average: {region.mean():.1f}")

# ── Visualize — saves to file, no popup needed ──────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
axes[0].set_title("Simulated Product Surface\n(4 defects including faint scratch)", fontsize=10)
axes[0].axis('off')

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
axes[1].imshow(gray, cmap='gray')
axes[1].set_title("Grayscale View", fontsize=10)
axes[1].axis('off')

axes[2].imshow(gray, cmap='hot')
axes[2].set_title("Heatmap\n(darker = lower value = defect)", fontsize=10)
axes[2].axis('off')

plt.suptitle("How a Computer Sees a Product Surface", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("lesson1_output.png", dpi=150)
print("\n✅ Image saved as lesson1_output.png — open it in Finder to view")