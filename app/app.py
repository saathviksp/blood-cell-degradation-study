import os
import sys

import cv2
import numpy as np
import streamlit as st

# Make src/ and segmentation/ importable regardless of where
# streamlit is launched from
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(ROOT_DIR, "src", "preprocessing"))
sys.path.append(os.path.join(ROOT_DIR, "src", "morphology"))
sys.path.append(os.path.join(ROOT_DIR, "segmentation"))

from preprocess import preprocess_image                            # src/preprocessing/preprocess.py
from morphology import extract_features, flag_overlapping_cells    # src/morphology/morphology.py
from screening import classify_cell                                 # src/morphology/screening.py
from yolo_segment import segment_image                             # segmentation/yolo_segment.py


st.set_page_config(
    page_title="Blood Smear Screening",
    layout="wide"
)

st.title("🩸 Low-Cost AI Blood Smear Screening")

uploaded_file = st.file_uploader(
    "Upload Blood Smear Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    # -------------------------------------------------
    # Step 0: Decode upload into an OpenCV (BGR) image
    # -------------------------------------------------
    file_bytes = np.frombuffer(uploaded_file.read(), dtype=np.uint8)
    original_image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    st.image(
        cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB),
        caption="Original Upload",
        use_container_width=True
    )

    st.subheader("Pipeline Status")
    status = st.empty()

    # -------------------------------------------------
    # Step 1: Preprocessing
    # -------------------------------------------------
    status.info("Running preprocessing...")
    processed_image = preprocess_image(original_image)
    st.success("Preprocessing complete")

    # -------------------------------------------------
    # Step 2: YOLOv8-Seg inference (best.pt)
    # -------------------------------------------------
    status.info("Running segmentation...")
    detections = segment_image(processed_image)

    if not detections:
        st.warning("No cells detected in this image.")
        st.stop()

    st.success(f"Segmentation complete — {len(detections)} cell(s) detected")

    # -------------------------------------------------
    # Step 3: Morphology + Screening per detected cell
    # -------------------------------------------------
    status.info("Running morphological analysis and screening...")

    # Cross-cell check FIRST: cells whose mask boundary may be unreliable
    # because they're suspiciously close to a neighbor (likely touching/
    # overlapping in the original image) get excluded from shape scoring.
    all_masks = [det["mask"] for det in detections]
    overlap_results = flag_overlapping_cells(all_masks)

    rows = []
    overlay = processed_image.copy()

    for i, det in enumerate(detections):
        x1, y1, x2, y2 = det["box"]

        # Crop the matching region of the actual color image (not just
        # the mask) so central pallor can look at real pixel brightness.
        x1c, y1c = max(x1, 0), max(y1, 0)
        x2c, y2c = min(x2, processed_image.shape[1]), min(y2, processed_image.shape[0])
        color_crop = processed_image[y1c:y2c, x1c:x2c]
        mask_crop = det["mask"][y1c:y2c, x1c:x2c]

        features = extract_features(mask_crop, color_crop=color_crop) if color_crop.size > 0 else None

        overlap_info = overlap_results[i]
        needs_review = overlap_info["flagged"]
        screening_result = classify_cell(
            features,
            yolo_class_name=det["class_name"],
            needs_review=needs_review,
        )

        nearest_dist = overlap_info["nearest_distance_px"]
        expected_dist = overlap_info["expected_min_distance_px"]

        rows.append({
            "Cell #": i + 1,
            "YOLO Class": det["class_name"],
            "Confidence": round(det["confidence"], 2),
            "Area": round(features["area"], 1) if features else None,
            "Circularity": round(features["circularity"], 3) if features else None,
            "Aspect Ratio": round(features["aspect_ratio"], 2) if features else None,
            "Solidity": round(features["solidity"], 3) if features else None,
            "Convexity": round(features["convexity"], 3) if features else None,
            "Eccentricity": round(features["eccentricity"], 3) if (features and features["eccentricity"] is not None) else None,
            "Pallor Ratio": round(features["pallor_ratio"], 3) if (features and features["pallor_ratio"] is not None) else None,
            "Neighbor Dist (px)": round(nearest_dist, 1) if nearest_dist is not None else None,
            "Expected Min Dist (px)": round(expected_dist, 1) if expected_dist is not None else None,
            "Possible Overlap": needs_review,
            "Screening Result": screening_result,
        })

        # Draw box + label on the overlay image
        is_normal = screening_result in ("Normal RBC", "Leukocyte (WBC)")
        color = (0, 200, 0) if is_normal else (0, 0, 255)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            overlay, f"{det['class_name']}", (x1, max(y1 - 5, 0)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1
        )

    status.success("Screening complete")

    # -------------------------------------------------
    # Step 4: Results
    # -------------------------------------------------
    st.subheader("Segmentation Overlay")
    st.image(
        cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB),
        use_container_width=True
    )

    st.subheader("Results")

    healthy_count = sum(1 for r in rows if r["Screening Result"] in ("Normal RBC", "Leukocyte (WBC)"))
    overlap_count = sum(1 for r in rows if r["Possible Overlap"])
    review_count = sum(1 for r in rows if r["Screening Result"].startswith("RBC Review"))
    abnormal_count = sum(1 for r in rows if r["Screening Result"].startswith("RBC Abnormal"))

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Healthy Cells", healthy_count)
    with col2:
        st.metric("Review (borderline)", review_count)
    with col3:
        st.metric("Abnormal", abnormal_count)
    with col4:
        st.metric("Needs Segmentation Review", overlap_count)

    st.dataframe(rows, use_container_width=True)

    if overlap_count > 0:
        st.info(
            f"{overlap_count} cell(s) are too close to a neighbor for reliable shape "
            "analysis and were skipped — likely touching/overlapping cells in the original image."
        )
    if abnormal_count > 0:
        st.warning(f"{abnormal_count} cell(s) flagged for review. This is a screening aid, not a diagnosis.")
    elif overlap_count == 0:
        st.success("No abnormalities flagged.")

    # -------------------------------------------------
    # Step 5: Image-level summary report
    # -------------------------------------------------
    st.subheader("Image Summary Report")

    valid_circ = [r["Circularity"] for r in rows if r["Circularity"] is not None]
    valid_solidity = [r["Solidity"] for r in rows if r["Solidity"] is not None]
    valid_eccentricity = [r["Eccentricity"] for r in rows if r["Eccentricity"] is not None]

    avg_circ = sum(valid_circ) / len(valid_circ) if valid_circ else None
    avg_solidity = sum(valid_solidity) / len(valid_solidity) if valid_solidity else None
    avg_eccentricity = sum(valid_eccentricity) / len(valid_eccentricity) if valid_eccentricity else None

    flagged_fraction = (abnormal_count + overlap_count) / len(rows) if rows else 0
    if flagged_fraction < 0.15:
        quality_label = "Good"
    elif flagged_fraction < 0.35:
        quality_label = "Fair"
    else:
        quality_label = "Needs Review"

    summary_lines = [
        f"**Detected RBCs:** {len(rows)}",
        f"**Healthy:** {healthy_count}",
        f"**Flagged (Abnormal):** {abnormal_count}",
        f"**Needs Segmentation Review:** {overlap_count}",
        f"**Average Circularity:** {avg_circ:.2f}" if avg_circ is not None else "**Average Circularity:** N/A",
        f"**Average Solidity:** {avg_solidity:.2f}" if avg_solidity is not None else "**Average Solidity:** N/A",
        f"**Average Eccentricity:** {avg_eccentricity:.2f}" if avg_eccentricity is not None else "**Average Eccentricity:** N/A",
        f"**Overall Image Quality:** {quality_label}",
    ]
    st.markdown("\n\n".join(summary_lines))
    st.caption(
        "Image Quality is based on the fraction of flagged/review cells in THIS image "
        "(an exploratory heuristic, not a validated clinical quality score)."
    )