def compute_morphology_score(features):
    """
    Combines several shape features into a single "abnormality score"
    instead of relying on one threshold (e.g. circularity alone).

    IMPORTANT: the specific cutoffs below (0.58, 1.25, 0.95, 0.75) are
    NOT clinically validated values — there is no universally accepted
    threshold for these features in hematology literature. They are
    starting points only, picked to be directionally reasonable (e.g.
    a perfect circle scores 0 on every term). Before relying on this
    for anything beyond a demo, validate against a manually-labeled
    sample of your own segmented cells and adjust the cutoffs to match
    what your dataset/segmentation pipeline actually produces — the
    same way we recalibrated the circularity-only threshold earlier.

    Args:
        features: dict from extract_features(), or None.

    Returns:
        (score, reasons) tuple. score is an int >= 0. reasons is a list
        of short strings explaining which terms contributed, useful for
        showing *why* a cell was flagged rather than just that it was.
    """
    if features is None:
        return 0, []

    score = 0
    reasons = []

    circularity = features.get("circularity")
    if circularity is not None and circularity < 0.58:
        score += 2
        reasons.append(f"low circularity ({circularity:.2f})")

    elongation = features.get("elongation")
    if elongation is not None and elongation > 1.25:
        score += 1
        reasons.append(f"elongated ({elongation:.2f}x)")

    solidity = features.get("solidity")
    if solidity is not None and solidity < 0.95:
        score += 1
        reasons.append(f"low solidity ({solidity:.2f})")

    eccentricity = features.get("eccentricity")
    if eccentricity is not None and eccentricity > 0.75:
        score += 1
        reasons.append(f"high eccentricity ({eccentricity:.2f})")

    convexity = features.get("convexity")
    if convexity is not None and convexity < 0.95:
        score += 1
        reasons.append(f"low convexity ({convexity:.2f})")

    pallor_interp = features.get("pallor_interpretation")
    if pallor_interp == "Possible spherocyte":
        score += 1
        reasons.append("absent central pallor (possible spherocyte)")
    elif pallor_interp == "Possible hypochromia":
        score += 1
        reasons.append("oversized central pallor (possible hypochromia)")

    return score, reasons


def score_to_tier(score):
    """
    Maps a raw compute_morphology_score() total to a 3-band tier, per
    the team's requested Healthy / Review / Abnormal split.
    Same validation caveat as compute_morphology_score(): these band
    edges (0-2 / 3-4 / 5+) are starting points, not clinically proven.
    """
    if score <= 2:
        return "Healthy"
    elif score <= 4:
        return "Review"
    else:
        return "Abnormal"


def classify_cell(features, yolo_class_name=None, needs_review=False, score_threshold=3, confidence=None):
    """
    Combines YOLO's class prediction with a multi-feature shape score.

    Args:
        features: dict from extract_features(), or None.
        yolo_class_name: the class name YOLO assigned to this detection
            (e.g. "trophozoite", "ring", "red blood cell"). If None,
            falls back to old circularity-only behavior for backward
            compatibility with code that doesn't pass it.
        needs_review: bool from flag_overlapping_cells()['flagged'] for
            this cell. If True, this cell's centroid was suspiciously
            close to a neighbor's — its mask boundary (and therefore
            every shape feature derived from it) may be unreliable, so
            morphology scoring is skipped in favor of a segmentation-
            review flag.
        score_threshold: UNUSED when yolo_class_name is given — kept
            only for the old backward-compat path. RBC classification
            now uses the 3-tier score_to_tier() bands instead.
        confidence: optional float confidence score of the YOLO detection.

    Returns:
        A human-readable screening label.
    """

    if needs_review:
        return "Needs segmentation review (possible overlap)"

    # No model class info available — fall back to old circularity-only
    # behavior, kept for backward compatibility with older call sites.
    if yolo_class_name is None:
        if features is None:
            return "Unknown"
        if features["circularity"] < 0.65:
            return "Possible Sickle RBC"
        return "Normal RBC"

    normalized = yolo_class_name.strip().lower().replace(" ", "_")

    # Healthy red blood cell
    if normalized in ("red_blood_cell", "rbc"):
        score, reasons = compute_morphology_score(features)
        tier = score_to_tier(score)
        if tier == "Healthy":
            return "Normal RBC"
        reason_text = ", ".join(reasons) if reasons else "shape score"
        return f"RBC {tier} (score={score}: {reason_text})"

    # Malaria parasite life-cycle stages — pass YOLO's label straight through
    malaria_stages = {
        "trophozoite": "Trophozoite (malaria)",
        "ring": "Ring stage (malaria)",
        "schizont": "Schizont (malaria)",
        "gametocyte": "Gametocyte (malaria)",
    }
    if normalized in malaria_stages:
        base_label = malaria_stages[normalized]
        if confidence is not None:
            if confidence >= 0.8:
                band = "High confidence"
            elif confidence >= 0.5:
                band = "Moderate"
            else:
                band = "Low — verify manually"
            return f"{base_label} ({band})"
        return base_label

    if normalized == "leukocyte":
        return "Leukocyte (WBC)"

    if normalized == "difficult":
        return "Difficult / Unclear"

    # Unknown class name — show it rather than silently mislabeling
    return f"Unrecognized class: {yolo_class_name}"