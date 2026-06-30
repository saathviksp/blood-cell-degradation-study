import cv2
import numpy as np


def extract_pallor_ratio(mask, color_crop):
    """
    Central pallor ratio: the fraction of a cell's area occupied by its
    pale center. Healthy RBCs have a visible pale center (~1/3 of the
    cell diameter); spherocytes lack a pale center; hypochromic cells
    have an oversized pale center.

    Args:
        mask: binary mask (uint8, 0/255), same size as color_crop.
        color_crop: the ORIGINAL color (BGR) image, cropped to the same
            region as mask. This must be real pixel data, not derived
            from the mask alone — pallor is a brightness property of
            the actual stained cell, not a shape property.

    Returns:
        dict with:
            "pallor_ratio": float 0-1, or None if it can't be computed
            "interpretation": one of "Normal", "Possible spherocyte"
                (no pale center), "Possible hypochromia" (oversized
                pale center), or "Unknown" (mask too small/empty).

    NOTE ON THRESHOLDS: the 0.25-0.40 "normal" band and the
    brightness percentile used to define "pale" below are starting
    points, not clinically validated cutoffs — same caveat as the
    morphology score thresholds elsewhere in this file. They depend
    on staining, lighting, and camera, so validate against your own
    labeled samples before trusting this beyond a demo.
    """
    if mask is None or color_crop is None:
        return {"pallor_ratio": None, "interpretation": "Unknown"}

    if mask.shape[:2] != color_crop.shape[:2]:
        # Caller passed mismatched crops — fail safely rather than
        # silently measuring the wrong region.
        return {"pallor_ratio": None, "interpretation": "Unknown"}

    cell_pixel_count = int(np.count_nonzero(mask))
    if cell_pixel_count < 10:
        return {"pallor_ratio": None, "interpretation": "Unknown"}

    gray = cv2.cvtColor(color_crop, cv2.COLOR_BGR2GRAY)

    # Only look at pixels inside the cell's own mask
    cell_pixels = gray[mask > 0]

    # "Pale" = brighter than most of the rest of the cell. Using a
    # percentile of the cell's OWN pixels (not a fixed global
    # brightness value) makes this somewhat robust to stain/lighting
    # differences between images.
    brightness_threshold = np.percentile(cell_pixels, 70)
    pale_mask = (gray > brightness_threshold) & (mask > 0)

    pale_pixel_count = int(np.count_nonzero(pale_mask))
    pallor_ratio = pale_pixel_count / cell_pixel_count

    if pallor_ratio < 0.15:
        interpretation = "Possible spherocyte"
    elif pallor_ratio > 0.45:
        interpretation = "Possible hypochromia"
    else:
        interpretation = "Normal"

    return {"pallor_ratio": pallor_ratio, "interpretation": interpretation}


def extract_features(mask, color_crop=None):

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None

    cnt = max(contours, key=cv2.contourArea)

    area = cv2.contourArea(cnt)

    perimeter = cv2.arcLength(
        cnt,
        True
    )

    circularity = (
        4 * np.pi * area /
        (perimeter ** 2)
    ) if perimeter > 0 else 0

    x, y, w, h = cv2.boundingRect(cnt)

    aspect_ratio = w / h

    # Direction-independent elongation: always >= 1, regardless of
    # whether the cell's long axis happens to be horizontal or
    # vertical. aspect_ratio (w/h) alone misses elongated cells
    # oriented vertically (e.g. w/h = 0.2 is just as elongated as
    # w/h = 5.0, but a "> 1.25" check only catches one direction).
    elongation = max(w, h) / min(w, h) if min(w, h) > 0 else 1.0

    # ---------------------------------------------------------
    # Solidity: area / convex hull area.
    # Drops below 1.0 when the cell has dents, fragments, or
    # an irregular (non-convex) outline.
    # ---------------------------------------------------------
    hull = cv2.convexHull(cnt)
    hull_area = cv2.contourArea(hull)
    solidity = (area / hull_area) if hull_area > 0 else 0

    # ---------------------------------------------------------
    # Convexity: convex hull perimeter / actual perimeter.
    # Drops below 1.0 for spiky/bumpy edges (e.g. echinocytes).
    # ---------------------------------------------------------
    hull_perimeter = cv2.arcLength(hull, True)
    convexity = (hull_perimeter / perimeter) if perimeter > 0 else 0

    # ---------------------------------------------------------
    # Eccentricity: from a fitted ellipse. 0 = perfect circle,
    # closer to 1 = elongated. cv2.fitEllipse needs >= 5 points,
    # so guard against small/noisy contours instead of crashing.
    # ---------------------------------------------------------
    eccentricity = None
    major_axis = None
    minor_axis = None

    if len(cnt) >= 5:
        ellipse = cv2.fitEllipse(cnt)
        (_, _), (axis1, axis2), _ = ellipse
        major_axis = max(axis1, axis2)
        minor_axis = min(axis1, axis2)

        if major_axis > 0:
            ratio_sq = (minor_axis / major_axis) ** 2
            # clip to avoid a tiny float overshoot past 1.0 -> sqrt of negative
            ratio_sq = min(ratio_sq, 1.0)
            eccentricity = np.sqrt(1 - ratio_sq)

    pallor_result = (
        extract_pallor_ratio(mask, color_crop)
        if color_crop is not None
        else {"pallor_ratio": None, "interpretation": None}
    )

    return {
        "area": area,
        "perimeter": perimeter,
        "circularity": circularity,
        "aspect_ratio": aspect_ratio,
        "elongation": elongation,
        "solidity": solidity,
        "convexity": convexity,
        "eccentricity": eccentricity,
        "major_axis": major_axis,
        "minor_axis": minor_axis,
        "pallor_ratio": pallor_result["pallor_ratio"],
        "pallor_interpretation": pallor_result["interpretation"],
    }


def get_centroid_and_diameter(mask):
    """
    Returns (cx, cy, equivalent_diameter) for the largest contour in mask,
    or None if no contour is found. Equivalent diameter is the diameter
    of a circle with the same area as the cell — used as a size reference
    for the neighbor-overlap check below.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    cnt = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    if area <= 0:
        return None

    M = cv2.moments(cnt)
    if M["m00"] == 0:
        return None

    cx = M["m10"] / M["m00"]
    cy = M["m01"] / M["m00"]
    equivalent_diameter = np.sqrt(4 * area / np.pi)

    return (cx, cy, equivalent_diameter)


def flag_overlapping_cells(masks, overlap_ratio=0.8):
    """
    Cross-cell check: flags cells whose centroid is suspiciously close to
    a neighbor's centroid relative to their size, suggesting the
    segmentation may not have cleanly separated two touching/overlapping
    cells. Shape-based morphology (circularity, solidity, etc.) is
    unreliable for such cells, since the mask boundary may be wrong.

    Args:
        masks: list of binary masks (uint8, 0/255), one per detection,
               in the same order as your detections list.
        overlap_ratio: if distance between two centroids is less than
               this fraction of their average diameter, flag both as
               needing segmentation review rather than morphology scoring.

    Returns:
        List of dicts, same length and order as `masks`. Each dict has:
            "flagged": bool — True means "possible overlap".
            "nearest_distance_px": float or None — distance in pixels to
                the closest neighbor's centroid, regardless of flag status.
            "expected_min_distance_px": float or None — the threshold
                (overlap_ratio * average diameter with that neighbor)
                this cell needed to clear to NOT be flagged.
    """
    n = len(masks)
    results = [
        {"flagged": False, "nearest_distance_px": None, "expected_min_distance_px": None}
        for _ in range(n)
    ]

    centroids_and_diameters = [get_centroid_and_diameter(m) for m in masks]

    for i in range(n):
        info_i = centroids_and_diameters[i]
        if info_i is None:
            continue
        cx_i, cy_i, diam_i = info_i

        for j in range(i + 1, n):
            info_j = centroids_and_diameters[j]
            if info_j is None:
                continue
            cx_j, cy_j, diam_j = info_j

            distance = np.sqrt((cx_i - cx_j) ** 2 + (cy_i - cy_j) ** 2)
            avg_diameter = (diam_i + diam_j) / 2
            min_required = overlap_ratio * avg_diameter

            # Track nearest neighbor distance for EACH of the two cells,
            # independent of whether this particular pair triggers a flag —
            # useful for showing "Neighbor Distance = 18px" in the UI even
            # for cells that end up not flagged.
            for idx, dist_val in ((i, distance), (j, distance)):
                current = results[idx]["nearest_distance_px"]
                if current is None or distance < current:
                    results[idx]["nearest_distance_px"] = distance
                    results[idx]["expected_min_distance_px"] = min_required

            if avg_diameter > 0 and distance < min_required:
                results[i]["flagged"] = True
                results[j]["flagged"] = True

    return results