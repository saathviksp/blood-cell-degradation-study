import os

import cv2
import numpy as np
from ultralytics import YOLO

# Path to your friend's trained weights
MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "models",
    "best.pt"
)

# Loaded once per process, reused for every image
_model = None


def load_model(model_path=MODEL_PATH):
    """Load the YOLOv8-Seg model once and cache it."""
    global _model
    if _model is None:
        _model = YOLO(model_path)
    return _model


def segment_image(image, conf=0.25):
    """
    Run YOLOv8-Seg on a preprocessed image and return one
    binary mask + class label per detected cell.

    Args:
        image: BGR numpy array (e.g. output of preprocess.py),
               or a path to an image file.
        conf: confidence threshold for keeping a detection.

    Returns:
        List of dicts, one per detected cell:
            {
                "mask": 2D uint8 numpy array (0/255), same H,W as image,
                "class_name": str, e.g. "RBC", "Infected_RBC",
                "confidence": float,
                "box": (x1, y1, x2, y2)
            }
    """
    model = load_model()
    results = model.predict(image, conf=conf, verbose=False)

    detections = []
    result = results[0]

    if result.masks is None:
        return detections

    # Original image size (masks come back at model resolution,
    # so resize each one back to the input image's size)
    if isinstance(image, str):
        h, w = cv2.imread(image).shape[:2]
    else:
        h, w = image.shape[:2]

    class_names = result.names

    mask_data = result.masks.data.cpu().numpy()      # (N, mh, mw), values 0-1
    boxes = result.boxes.xyxy.cpu().numpy()           # (N, 4)
    confs = result.boxes.conf.cpu().numpy()            # (N,)
    class_ids = result.boxes.cls.cpu().numpy().astype(int)  # (N,)

    for i in range(len(mask_data)):
        # Resize mask to original image dimensions
        mask = cv2.resize(
            mask_data[i],
            (w, h),
            interpolation=cv2.INTER_NEAREST
        )

        # Convert to the 0/255 uint8 binary mask that
        # src/morphology/morphology.py expects
        binary_mask = (mask > 0.5).astype(np.uint8) * 255

        detections.append({
            "mask": binary_mask,
            "class_name": class_names[class_ids[i]],
            "confidence": float(confs[i]),
            "box": tuple(boxes[i].astype(int))
        })

    return detections
