"""
Run this directly to debug why segment_image() returns no detections:

    python diagnose_model.py

It checks, in order:
  1. Does models/best.pt exist?
  2. What TASK was it trained for (detect vs segment)?
  3. What classes does it know?
  4. What confidence scores does it actually produce on your image
     (with NO threshold), so you can see if 0.25 is too strict.
"""

import os
import sys

MODEL_PATH = "models/best.pt"
TEST_IMAGE = "data/processed"  # change to a specific image path if you have one

print("=" * 60)
print("STEP 1: Does the model file exist?")
print("=" * 60)

if not os.path.exists(MODEL_PATH):
    print(f"❌ {MODEL_PATH} does not exist.")
    print("   -> Put best.pt at this exact path and re-run.")
    sys.exit(1)
else:
    size_mb = os.path.getsize(MODEL_PATH) / (1024 * 1024)
    print(f"✅ Found {MODEL_PATH} ({size_mb:.1f} MB)")

print()
print("=" * 60)
print("STEP 2: What task was this model trained for?")
print("=" * 60)

from ultralytics import YOLO

model = YOLO(MODEL_PATH)
task = model.task
print(f"Model task: '{task}'")

if task != "segment":
    print(f"❌ PROBLEM FOUND: this model's task is '{task}', not 'segment'.")
    print("   A 'detect' model gives boxes only — result.masks will always be None.")
    print("   Fix: retrain/export with a *-seg.pt base (e.g. yolov8n-seg.pt),")
    print("   or ask your teammate for the segmentation weights specifically.")
else:
    print("✅ Model is a segmentation model. Masks should be available.")

print()
print("=" * 60)
print("STEP 3: What classes does the model know?")
print("=" * 60)
print(model.names)

print()
print("=" * 60)
print("STEP 4: Run inference with NO confidence threshold")
print("=" * 60)

# Find an actual image to test with
test_path = None
if os.path.isdir(TEST_IMAGE):
    for f in os.listdir(TEST_IMAGE):
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            test_path = os.path.join(TEST_IMAGE, f)
            break
elif os.path.isfile(TEST_IMAGE):
    test_path = TEST_IMAGE

if test_path is None:
    print(f"⚠️  No test image found in '{TEST_IMAGE}'.")
    print("   Edit TEST_IMAGE at the top of this script to point at one image file.")
    sys.exit(1)

print(f"Testing on: {test_path}")

results = model.predict(test_path, conf=0.001, verbose=False)  # near-zero threshold
result = results[0]

n_boxes = len(result.boxes) if result.boxes is not None else 0
print(f"Detections at conf=0.001: {n_boxes}")

if n_boxes == 0:
    print("❌ Even at near-zero confidence, NOTHING was detected.")
    print("   This points to a model/image mismatch problem, not a threshold problem.")
    print("   -> Check the model was trained on similar-looking images (stain, zoom level).")
    print("   -> Confirm this is really the right .pt file.")
else:
    confs = result.boxes.conf.cpu().numpy()
    print(f"Confidence scores found: {sorted(confs.tolist(), reverse=True)[:10]}")
    print(f"Highest confidence: {confs.max():.4f}")
    print(f"Lowest confidence:  {confs.min():.4f}")

    if confs.max() < 0.25:
        print()
        print(f"❌ PROBLEM FOUND: highest confidence is {confs.max():.4f}, below your conf=0.25 threshold.")
        print(f"   Fix: lower conf in segment_image() calls, e.g. segment_image(img, conf=0.05)")
    else:
        print()
        print("✅ Some detections clear the 0.25 threshold — segmentation should be returning results.")
        print("   If the app still shows nothing, check the image array being passed")
        print("   (BGR numpy array from preprocess.py) is reaching segment_image() correctly.")

    if result.masks is None:
        print()
        print("❌ result.masks is None even though boxes exist — confirms 'detect' task, not 'segment'.")
