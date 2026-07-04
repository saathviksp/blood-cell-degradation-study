import os
import sys
import datetime
import pandas as pd

import cv2
import numpy as np
import streamlit as st

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(ROOT_DIR, "src", "preprocessing"))
sys.path.append(os.path.join(ROOT_DIR, "src", "morphology"))
sys.path.append(os.path.join(ROOT_DIR, "segmentation"))

from preprocess import preprocess_image
from morphology import extract_features, flag_overlapping_cells
from screening import classify_cell
from yolo_segment import segment_image


# ---------------------------------------------------------------
# Blood smear heuristic validator
# ---------------------------------------------------------------
def is_blood_smear(image, min_cell_blobs=5):
    """
    Checks whether an image looks like a stained blood smear using 4 signals:
      1. Stain color presence (pink/purple or blue-grey)
      2. Pale background (large bright region)
      3. Cell-sized circular blobs
      4. Stain blob median size (rules out screenshots with tiny colored pixels)

    Returns (is_valid: bool, reason: str)
    """
    if image is None or image.size == 0:
        return False, "Could not read image."

    h, w = image.shape[:2]
    total_pixels = h * w

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Signal 1: stain color
    stain_pink = cv2.inRange(hsv, np.array([120, 20, 60]),  np.array([180, 255, 255]))
    stain_red  = cv2.inRange(hsv, np.array([0,   20, 80]),  np.array([15,  255, 255]))
    stain_blue = cv2.inRange(hsv, np.array([85,  15, 50]),  np.array([130, 220, 240]))
    combined_stain = cv2.bitwise_or(cv2.bitwise_or(stain_pink, stain_red), stain_blue)
    stain_fraction = cv2.countNonZero(combined_stain) / total_pixels

    if stain_fraction < 0.04:
        return False, (
            f"No stained cell colors detected (coverage {stain_fraction:.3f}). "
            "Please upload a Giemsa or Wright-stained blood smear image."
        )

    # Signal 2: pale background
    bright_fraction = np.sum(gray > 180) / total_pixels
    if bright_fraction < 0.08:
        return False, (
            f"Image background too dark (bright fraction {bright_fraction:.3f}). "
            "Ensure the slide background is visible."
        )

    # Signal 3: circular cell-sized blobs
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    adaptive = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 21, 4
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(adaptive, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    cell_like_count = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (total_pixels * 0.0001 < area < total_pixels * 0.03):
            continue
        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            continue
        if 4 * np.pi * area / (perimeter ** 2) > 0.35:
            cell_like_count += 1

    if cell_like_count < min_cell_blobs:
        return False, (
            f"Only {cell_like_count} cell-like objects found (need ≥{min_cell_blobs}). "
            "This may not be a blood smear."
        )

    # Signal 4: stain blob median size (rejects screenshots with tiny colored pixels)
    stain_contours, _ = cv2.findContours(
        combined_stain, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    stain_areas = [cv2.contourArea(c) for c in stain_contours if cv2.contourArea(c) > 10]
    if stain_areas:
        median_stain_blob = float(np.median(stain_areas)) / total_pixels
        if median_stain_blob < 0.0003:
            return False, (
                "Image does not appear to be a raw microscope capture — "
                "stain-colored regions are too small (possibly a screenshot or thumbnail). "
                "Please upload a direct microscope image."
            )

    return True, (
        f"Blood smear confirmed "
        f"(stain={stain_fraction:.3f}, bright={bright_fraction:.3f}, cells={cell_like_count})"
    )


# ---------------------------------------------------------------
# Zoom-in: crop + annotate a single flagged cell
# ---------------------------------------------------------------
def crop_cell(image, box, cell_num, screening_result, pad=20):
    """
    Returns a padded, annotated RGB crop around a cell box.
    Draws a coloured border and a label showing cell number + result.
    """
    x1, y1, x2, y2 = box
    h, w = image.shape[:2]

    # Pad the crop
    x1p = max(x1 - pad, 0)
    y1p = max(y1 - pad, 0)
    x2p = min(x2 + pad, w)
    y2p = min(y2 + pad, h)

    crop = image[y1p:y2p, x1p:x2p].copy()

    # Colour: red for abnormal, orange for review
    if "Abnormal" in screening_result:
        border_color = (0, 0, 255)
    elif "Review" in screening_result:
        border_color = (0, 140, 255)
    else:
        border_color = (0, 180, 0)

    # Draw a thick coloured border around the actual cell within the crop
    bx1 = x1 - x1p
    by1 = y1 - y1p
    bx2 = x2 - x1p
    by2 = y2 - y1p
    cv2.rectangle(crop, (bx1, by1), (bx2, by2), border_color, 3)

    # Label at top
    label = f"#{cell_num}: {screening_result}"
    cv2.putText(crop, label, (bx1, max(by1 - 8, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, border_color, 2)

    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------
# App layout
# ---------------------------------------------------------------
st.set_page_config(page_title="Blood Smear Screening", layout="wide")
st.title("🩸 Low-Cost AI Blood Smear Screening")

uploaded_file = st.file_uploader(
    "Upload Blood Smear Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    # Initialize session state for expert reviews
    if "reviewed_cells" not in st.session_state:
        st.session_state.reviewed_cells = {}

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
    # Step 0: Human blood / blood smear check
    # -------------------------------------------------
    status.info("Checking image is a blood smear...")
    is_smear, smear_reason = is_blood_smear(original_image)

    if not is_smear:
        st.error(f"❌ **Not a blood smear image**\n\n{smear_reason}")
        st.stop()

    st.success(f"✅ Blood smear detected — proceeding with analysis.")

    # -------------------------------------------------
    # Step 0.5: Blur/focus quality check
    # -------------------------------------------------
    gray_for_blur = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
    blur_score = cv2.Laplacian(gray_for_blur, cv2.CV_64F).var()
    blur_threshold = 100.0
    if blur_score < blur_threshold:
        st.warning(f"⚠️ **Image appears out of focus (Blur score: {blur_score:.1f} < {blur_threshold}) — results may be unreliable.**")
    else:
        st.info(f"🔍 Focus quality check: Good (Blur score: {blur_score:.1f})")

    # -------------------------------------------------
    # Step 1: Preprocessing
    # -------------------------------------------------
    status.info("Running preprocessing...")
    processed_image = preprocess_image(original_image)
    st.success("Preprocessing complete")

    # -------------------------------------------------
    # Step 2: YOLOv8-Seg inference
    # -------------------------------------------------
    status.info("Running segmentation...")
    detections = segment_image(processed_image)

    if not detections:
        st.warning("No cells detected in this image.")
        st.stop()

    st.success(f"Segmentation complete — {len(detections)} cell(s) detected")

    # -------------------------------------------------
    # Step 3: Morphology + Screening
    # -------------------------------------------------
    status.info("Running morphological analysis and screening...")

    all_masks = [det["mask"] for det in detections]
    overlap_results = flag_overlapping_cells(all_masks)

    rows = []
    overlay = processed_image.copy()

    # Store per-detection data for the zoom-in feature
    detection_details = []

    for i, det in enumerate(detections):
        x1, y1, x2, y2 = det["box"]
        x1c, y1c = max(x1, 0), max(y1, 0)
        x2c, y2c = min(x2, processed_image.shape[1]), min(y2, processed_image.shape[0])
        color_crop = processed_image[y1c:y2c, x1c:x2c]
        mask_crop  = det["mask"][y1c:y2c, x1c:x2c]

        features = extract_features(mask_crop, color_crop=color_crop) if color_crop.size > 0 else None

        overlap_info = overlap_results[i]
        needs_review = overlap_info["flagged"]

        # Determine confidence band
        conf_val = det["confidence"]
        if conf_val >= 0.8:
            conf_band = "High confidence"
        elif conf_val >= 0.5:
            conf_band = "Moderate"
        else:
            conf_band = "Low — verify manually"

        screening_result = classify_cell(
            features,
            yolo_class_name=det["class_name"],
            needs_review=needs_review,
            confidence=conf_val
        )

        nearest_dist = overlap_info["nearest_distance_px"]
        expected_dist = overlap_info["expected_min_distance_px"]

        rows.append({
            "Cell #": i + 1,
            "YOLO Class": det["class_name"],
            "Confidence": round(det["confidence"], 2),
            "Confidence Band": conf_band,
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

        # Store everything needed for zoom-in later
        detection_details.append({
            "cell_num": i + 1,
            "box": (x1, y1, x2, y2),
            "class_name": det["class_name"],
            "screening_result": screening_result,
            "is_flagged": not (screening_result in ("Normal RBC", "Leukocyte (WBC)"))
        })

        # Overlay: green = normal, red = flagged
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
        use_container_width=True,
        caption="Green = Normal  |  Red = Flagged"
    )

    # Zoom-in: clickable selector
    st.subheader("🔍 Cell Zoom-In")
    flagged_cells = [d for d in detection_details if d["is_flagged"]]
    all_cells = detection_details

    zoom_mode = st.radio(
        "Show zoom crops for:",
        ["Flagged / Abnormal cells only", "All cells"],
        horizontal=True
    )
    cells_to_show = flagged_cells if zoom_mode.startswith("Flagged") else all_cells

    if not cells_to_show:
        st.info("No cells to display for the selected filter.")
    else:
        # Clickable cell selector
        cell_options = {
            f"Cell #{d['cell_num']} — {d['screening_result']}": d
            for d in cells_to_show
        }
        selected_label = st.selectbox(
            "Select a cell to zoom in on:",
            list(cell_options.keys())
        )
        selected = cell_options[selected_label]
        zoom_crop = crop_cell(
            processed_image,
            selected["box"],
            selected["cell_num"],
            selected["screening_result"]
        )
        col_zoom, col_info = st.columns([1, 1])
        with col_zoom:
            st.image(zoom_crop, caption=f"Zoom: Cell #{selected['cell_num']}", use_container_width=True)
        with col_info:
            row = rows[selected["cell_num"] - 1]
            st.markdown(f"**YOLO Class:** {row['YOLO Class']}")
            st.markdown(f"**Confidence:** {row['Confidence']} ({row['Confidence Band']})")
            st.markdown(f"**Circularity:** {row['Circularity']}")
            st.markdown(f"**Solidity:** {row['Solidity']}")
            st.markdown(f"**Eccentricity:** {row['Eccentricity']}")
            st.markdown(f"**Pallor Ratio:** {row['Pallor Ratio']}")
            st.markdown(f"**Screening Result:** {row['Screening Result']}")

            # -------------------------------------------------
            # Expert Review Section inside zoom details
            # -------------------------------------------------
            st.write("---")
            st.markdown("### 🛠️ Expert Review")
            image_name = uploaded_file.name
            review_key = (image_name, selected["cell_num"])
            current_review = st.session_state.reviewed_cells.get(review_key)

            # Helper function for logging validation to CSV
            def log_validation(cell_num, label):
                csv_path = os.path.join(ROOT_DIR, "data", "expert_validation.csv")
                os.makedirs(os.path.dirname(csv_path), exist_ok=True)
                row_data = rows[cell_num - 1]
                new_entry = {
                    "Timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Image Name": image_name,
                    "Cell #": cell_num,
                    "YOLO Class": row_data.get("YOLO Class"),
                    "Confidence": row_data.get("Confidence"),
                    "Confidence Band": row_data.get("Confidence Band"),
                    "Area": row_data.get("Area"),
                    "Circularity": row_data.get("Circularity"),
                    "Aspect Ratio": row_data.get("Aspect Ratio"),
                    "Solidity": row_data.get("Solidity"),
                    "Convexity": row_data.get("Convexity"),
                    "Eccentricity": row_data.get("Eccentricity"),
                    "Pallor Ratio": row_data.get("Pallor Ratio"),
                    "Screening Result": row_data.get("Screening Result"),
                    "Expert Label": label
                }
                df = pd.DataFrame([new_entry])
                if not os.path.exists(csv_path):
                    df.to_csv(csv_path, index=False)
                else:
                    df.to_csv(csv_path, mode='a', header=False, index=False)

            if current_review:
                st.info(f"✅ Reviewed: **{current_review}**")
                if st.button("🔄 Change Decision", key=f"change_{selected['cell_num']}"):
                    del st.session_state.reviewed_cells[review_key]
                    st.rerun()
            else:
                col_btn1, col_btn2 = st.columns(2)
                with col_btn1:
                    if st.button("👍 Confirm Abnormal", key=f"confirm_{selected['cell_num']}", use_container_width=True):
                        log_validation(selected["cell_num"], "Confirmed Abnormal")
                        st.session_state.reviewed_cells[review_key] = "Confirmed Abnormal"
                        st.rerun()
                with col_btn2:
                    if st.button("👎 False Positive", key=f"fp_{selected['cell_num']}", use_container_width=True):
                        log_validation(selected["cell_num"], "False Positive")
                        st.session_state.reviewed_cells[review_key] = "False Positive"
                        st.rerun()

            # Display running total of reviewed cells
            csv_path = os.path.join(ROOT_DIR, "data", "expert_validation.csv")
            total_logged = 0
            if os.path.exists(csv_path):
                try:
                    total_logged = sum(1 for _ in open(csv_path, 'r', encoding='utf-8')) - 1
                except Exception:
                    pass
            st.caption(f"📊 Manually reviewed cells logged in database: **{total_logged}** (target: 50-100)")

        # Auto-grid: all flagged cell crops displayed at once below
        st.markdown("---")
        st.markdown(f"**All {len(cells_to_show)} cell(s) — thumbnail grid:**")
        cols_per_row = 6
        for start in range(0, len(cells_to_show), cols_per_row):
            batch = cells_to_show[start:start + cols_per_row]
            cols = st.columns(len(batch))
            for col, d in zip(cols, batch):
                crop = crop_cell(
                    processed_image, d["box"],
                    d["cell_num"], d["screening_result"], pad=10
                )
                with col:
                    st.image(crop, caption=f"#{d['cell_num']}", use_container_width=True)

    # -------------------------------------------------
    # Step 5: Results table + metrics
    # -------------------------------------------------
    st.subheader("Results")

    healthy_count  = sum(1 for r in rows if r["Screening Result"] in ("Normal RBC", "Leukocyte (WBC)"))
    overlap_count  = sum(1 for r in rows if r["Possible Overlap"])
    review_count   = sum(1 for r in rows if r["Screening Result"].startswith("RBC Review"))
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
    # Step 6: Image summary report
    # -------------------------------------------------
    st.subheader("Image Summary Report")

    valid_circ = [r["Circularity"] for r in rows if r["Circularity"] is not None]
    valid_sol  = [r["Solidity"] for r in rows if r["Solidity"] is not None]
    valid_ecc  = [r["Eccentricity"] for r in rows if r["Eccentricity"] is not None]

    avg_circ = sum(valid_circ) / len(valid_circ) if valid_circ else None
    avg_sol  = sum(valid_sol)  / len(valid_sol)  if valid_sol  else None
    avg_ecc  = sum(valid_ecc)  / len(valid_ecc)  if valid_ecc  else None

    flagged_fraction = (abnormal_count + overlap_count) / len(rows) if rows else 0
    quality_label = "Good" if flagged_fraction < 0.15 else ("Fair" if flagged_fraction < 0.35 else "Needs Review")

    summary_lines = [
        f"**Detected RBCs:** {len(rows)}",
        f"**Healthy:** {healthy_count}",
        f"**Flagged (Abnormal):** {abnormal_count}",
        f"**Needs Segmentation Review:** {overlap_count}",
        f"**Average Circularity:** {avg_circ:.2f}" if avg_circ else "**Average Circularity:** N/A",
        f"**Average Solidity:** {avg_sol:.2f}"     if avg_sol  else "**Average Solidity:** N/A",
        f"**Average Eccentricity:** {avg_ecc:.2f}" if avg_ecc  else "**Average Eccentricity:** N/A",
        f"**Overall Image Quality:** {quality_label}",
    ]
    st.markdown("\n\n".join(summary_lines))
    st.caption(
        "Image Quality is based on the fraction of flagged/review cells "
        "(an exploratory heuristic, not a validated clinical quality score)."
    )

    # -------------------------------------------------
    # Step 7: Expert Validation Log Viewer
    # -------------------------------------------------
    st.markdown("---")
    st.subheader("📁 Expert Validation Database")
    csv_path = os.path.join(ROOT_DIR, "data", "expert_validation.csv")
    if os.path.exists(csv_path):
        try:
            val_df = pd.read_csv(csv_path)
            with st.expander(f"View Validation Log ({len(val_df)} entries)"):
                st.dataframe(val_df, use_container_width=True)
                
                # Download button
                csv_data = val_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Validation Log (CSV)",
                    data=csv_data,
                    file_name="expert_validation_log.csv",
                    mime="text/csv",
                    key="download_validation_log"
                )
        except Exception as e:
            st.error(f"Error loading validation log: {e}")
    else:
        st.info("No validation entries logged yet. Review flagged cells above to start building your database.")