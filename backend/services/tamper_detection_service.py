import io
import re
import hashlib
import logging
from typing import Dict, Any, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ExifTags

logger = logging.getLogger(__name__)

# Known image-editing and AI-generation software/provenance markers
_SUSPICIOUS_SOFTWARE_KEYWORDS = (
    "photoshop",
    "adobe",
    "gimp",
    "canva",
    "snapseed",
    "picsart",
    "lightroom",
    "pixlr",
    "photopea",
    "paint.net",
    "corel",
    "affinity",
    "midjourney",
    "stable diffusion",
    "stablediffusion",
    "dall-e",
    "dalle",
    "firefly",
    "imagen",
    "synthid",
    "c2pa",
    "generative",
    "ai generated",
    "comfyui",
    "automatic1111",
    "novelai",
    "leonardo.ai",
    "ideogram",
    "flux",
)

_DEFAULT_MAX_MARKS = {
    "1a": 2.0,
    "1b": 2.0,
    "1c": 2.0,
    "1d": 2.0,
    "1e": 2.0,
    "1f": 2.0,
    "2a": 5.0,
    "2b": 5.0,
    "3a": 5.0,
    "3b": 5.0,
    "total": 20.0,
}


def compute_sha256(data: bytes) -> str:
    """Computes SHA-256 hex digest of raw bytes."""
    if not data:
        return ""
    return hashlib.sha256(data).hexdigest()


def _parse_mark_value(raw: Any) -> Optional[float]:
    """Safely parses marks including fractions like '3 1/2', '1/2', or '14/20'."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s == "-":
        return None

    # Take numerator if written like '18/20' (except pure fraction '1/2' or '3 1/2')
    if "/" in s and not re.match(r"^\s*(\d+\s+)?1\s*/\s*2\s*$", s):
        s = s.split("/", 1)[0].strip()

    # Handle '3 1/2' or '1/2'
    mixed = re.match(r"^\s*(\d+)\s+(\d+)\s*/\s*(\d+)\s*$", s)
    if mixed:
        whole, num, den = float(mixed.group(1)), float(mixed.group(2)), float(mixed.group(3))
        if den != 0:
            return whole + (num / den)

    frac = re.match(r"^\s*(\d+)\s*/\s*(\d+)\s*$", s)
    if frac:
        num, den = float(frac.group(1)), float(frac.group(2))
        if den != 0:
            return num / den

    cleaned = re.sub(r"[^0-9.]", "", s)
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def analyze_raw_file_metadata(file_bytes: bytes, filename: str = "") -> Dict[str, Any]:
    """
    Inspects original uploaded file bytes for EXIF camera metadata, editing software
    signatures, AI generation tags, and provenance headers (C2PA/SynthID).
    Must be run BEFORE re-encoding the image.
    """
    sha256 = compute_sha256(file_bytes)
    lower_name = (filename or "").lower()
    is_pdf = lower_name.endswith(".pdf") or file_bytes[:4] == b"%PDF"

    result: Dict[str, Any] = {
        "score": 0,
        "reasons": [],
        "sha256": sha256,
        "filename": filename,
        "is_pdf": is_pdf,
        "format": "PDF" if is_pdf else "UNKNOWN",
        "has_camera_exif": False,
        "camera_make": "",
        "camera_model": "",
        "software": "",
        "matched_keywords": [],
    }

    if not file_bytes:
        return result

    # 1. Scan initial header + small metadata tail for AI / editor signatures
    head_bytes = file_bytes[:65536]
    tail_bytes = file_bytes[-32768:] if len(file_bytes) > 65536 else b""
    searchable_text = (head_bytes + b" " + tail_bytes).decode("latin-1", errors="ignore").lower()

    matched: List[str] = []
    for kw in _SUSPICIOUS_SOFTWARE_KEYWORDS:
        if kw in searchable_text:
            matched.append(kw)

    if is_pdf:
        # Check PDF Producer/Creator metadata inside raw header
        if matched:
            result["matched_keywords"] = sorted(set(matched))
            result["score"] += 35
            result["reasons"].append(
                f"Editing/AI signature detected in PDF metadata ({', '.join(result['matched_keywords'][:3])})."
            )
        else:
            result["score"] += 10
            result["reasons"].append("Uploaded as PDF rather than direct live camera photo.")
        return result

    # 2. Inspect image format & EXIF via Pillow
    try:
        with Image.open(io.BytesIO(file_bytes)) as pil_img:
            result["format"] = (pil_img.format or "UNKNOWN").upper()

            exif_data = {}
            try:
                raw_exif = pil_img.getexif()
                if raw_exif:
                    for tag_id, val in raw_exif.items():
                        tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                        exif_data[tag_name] = str(val).strip()
            except Exception:
                pass

            make = exif_data.get("Make", "")
            model = exif_data.get("Model", "")
            software = exif_data.get("Software", "")
            result["camera_make"] = make
            result["camera_model"] = model
            result["software"] = software
            result["has_camera_exif"] = bool(make or model)

            # Inspect PNG/info chunks (often contain Stable Diffusion / Canva / editor info)
            info_text_parts = [software, exif_data.get("Artist", ""), exif_data.get("ImageDescription", "")]
            if isinstance(pil_img.info, dict):
                for k, v in pil_img.info.items():
                    if isinstance(v, (str, bytes)):
                        v_str = v.decode("latin-1", errors="ignore") if isinstance(v, bytes) else v
                        info_text_parts.append(f"{k}:{v_str[:500]}")

            combined_info = " ".join(info_text_parts).lower()
            for kw in _SUSPICIOUS_SOFTWARE_KEYWORDS:
                if kw in combined_info:
                    matched.append(kw)

            # Scoring heuristics
            if matched:
                unique_kw = sorted(set(matched))
                result["matched_keywords"] = unique_kw
                result["score"] += 45
                result["reasons"].append(
                    f"Editing/AI tool signature found in metadata ({', '.join(unique_kw[:3])})."
                )
            elif not result["has_camera_exif"]:
                if result["format"] in ("PNG", "WEBP", "BMP"):
                    result["score"] += 20
                    result["reasons"].append(
                        f"No camera EXIF metadata and image is {result['format']} (typical of screenshots or edited exports)."
                    )
                else:
                    result["score"] += 10
                    result["reasons"].append(
                        "Camera EXIF metadata is missing or stripped (may be re-saved via messaging app or editor)."
                    )
    except Exception as exc:
        logger.debug(f"[TamperDetection] Metadata inspection skipped: {exc}")

    return result


def run_ela_analysis(cv2_img: np.ndarray, quality: int = 90, grid_size: int = 8) -> Dict[str, Any]:
    """
    Performs Error Level Analysis (ELA) by re-encoding the image at a fixed JPEG
    quality in memory and comparing local compression error variance across tiles.
    Localized high-error patches can indicate edited/inpainted digits (e.g. 10 -> 18).
    """
    result: Dict[str, Any] = {
        "score": 0,
        "reasons": [],
        "ela_mean_error": 0.0,
        "ela_max_error": 0.0,
        "ela_ratio": 1.0,
        "ela_flagged_tiles": 0,
        "ela_hotspot": None,
    }

    if cv2_img is None or not hasattr(cv2_img, "shape") or cv2_img.size == 0:
        return result

    try:
        # Ensure 3-channel BGR
        if len(cv2_img.shape) == 2:
            img_bgr = cv2.cvtColor(cv2_img, cv2.COLOR_GRAY2BGR)
        else:
            img_bgr = cv2_img

        # Resize down if huge for consistent speed on serverless
        h, w = img_bgr.shape[:2]
        max_dim = 1024
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        ok, enc = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok or enc is None:
            return result

        recompressed = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        if recompressed is None:
            return result

        diff = cv2.absdiff(img_bgr, recompressed)
        gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY).astype(np.float32)

        gh, gw = gray_diff.shape
        if gh < grid_size * 4 or gw < grid_size * 4:
            return result

        tile_means: List[Tuple[float, int, int]] = []
        th = gh // grid_size
        tw = gw // grid_size

        for r in range(grid_size):
            for c in range(grid_size):
                patch = gray_diff[r * th:(r + 1) * th, c * tw:(c + 1) * tw]
                tile_means.append((float(np.mean(patch)), r, c))

        values = np.array([t[0] for t in tile_means], dtype=np.float32)
        median_err = float(np.median(values))
        mean_err = float(np.mean(values))
        max_val, max_r, max_c = max(tile_means, key=lambda x: x[0])

        # Ignore completely uniform / low-noise images
        ratio = max_val / max(median_err, 0.35)
        std_err = float(np.std(values))
        z_threshold = median_err + (3.0 * max(std_err, 0.25))
        flagged_tiles = int(np.sum(values > z_threshold))

        result["ela_mean_error"] = round(mean_err, 3)
        result["ela_max_error"] = round(max_val, 3)
        result["ela_ratio"] = round(ratio, 2)
        result["ela_flagged_tiles"] = flagged_tiles
        result["ela_hotspot"] = {"row": max_r, "col": max_c, "grid": grid_size}

        # Flag localized compression anomalies (characteristic of pasted/inpainted patches)
        if ratio >= 4.5 and max_val >= 3.0:
            result["score"] = 30
            result["reasons"].append(
                f"Strong localized compression anomaly detected via ELA (ratio {ratio:.1f}x, {flagged_tiles} unusual region(s))."
            )
        elif ratio >= 3.2 and max_val >= 2.2:
            result["score"] = 18
            result["reasons"].append(
                f"Moderate localized compression inconsistency detected via ELA (ratio {ratio:.1f}x)."
            )
    except Exception as exc:
        logger.debug(f"[TamperDetection] ELA analysis skipped: {exc}")

    return result


def check_arithmetic_consistency(
    marks_data: Optional[Dict[str, Any]] = None,
    sections: Optional[List[Dict[str, Any]]] = None,
    max_marks_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Verifies internal mathematical consistency between extracted sub-question marks
    and the printed total. Catches edits where only the Total box is inflated
    (e.g. 10/20 -> 18/20) or a question exceeds its max marks.
    """
    result: Dict[str, Any] = {
        "score": 0,
        "reasons": [],
        "calculated_sum": None,
        "reported_total": None,
        "difference": 0.0,
        "max_total": 20.0,
    }

    parsed_marks: Dict[str, float] = {}
    reported_total: Optional[float] = None

    # Build max marks map
    max_map = dict(_DEFAULT_MAX_MARKS)
    if max_marks_config:
        for k, v in max_marks_config.items():
            pv = _parse_mark_value(v)
            if pv is not None:
                max_map[str(k).strip().lower()] = pv

    # 1. Extract from flat marks_data if provided
    if marks_data and isinstance(marks_data, dict):
        for k, v in marks_data.items():
            nk = str(k).strip().lower()
            pv = _parse_mark_value(v)
            if pv is None:
                continue
            if nk == "total":
                reported_total = pv
            elif re.match(r"^[123][a-f]$", nk):
                parsed_marks[nk] = pv

    # 2. Otherwise extract from sections list
    elif sections and isinstance(sections, list):
        for sec in sections:
            headers = sec.get("headers") or []
            rows = sec.get("rows") or []
            if len(rows) < 2:
                continue
            # Look for Max Marks row and Mark Awarded row
            max_row = rows[0] if len(rows) >= 1 else []
            award_row = rows[1] if len(rows) >= 2 else []

            for idx, h in enumerate(headers):
                nh = str(h).strip().lower()
                # Extract dynamic max marks if present
                if idx < len(max_row):
                    mval = max_row[idx].get("value") if isinstance(max_row[idx], dict) else max_row[idx]
                    pm = _parse_mark_value(mval)
                    if pm is not None and (nh == "total" or re.match(r"^[123][a-f]$", nh)):
                        max_map[nh] = pm

                if idx < len(award_row):
                    aval = award_row[idx].get("value") if isinstance(award_row[idx], dict) else award_row[idx]
                    pa = _parse_mark_value(aval)
                    if pa is None:
                        continue
                    if nh == "total":
                        reported_total = pa
                    elif re.match(r"^[123][a-f]$", nh):
                        parsed_marks[nh] = pa
            break

    max_total = max_map.get("total", 20.0)
    result["max_total"] = max_total
    result["reported_total"] = reported_total

    # Check individual question max bounds
    exceeded_questions = []
    for q_key, q_val in parsed_marks.items():
        q_max = max_map.get(q_key)
        if q_max is not None and q_val > q_max + 0.01:
            exceeded_questions.append(f"{q_key.upper()} ({q_val:g} > max {q_max:g})")

    if exceeded_questions:
        result["score"] += 25
        result["reasons"].append(
            f"Question mark(s) exceed maximum allowed: {', '.join(exceeded_questions)}."
        )

    # Check total > max total
    if reported_total is not None and reported_total > max_total + 0.01:
        result["score"] += 35
        result["reasons"].append(
            f"Reported total ({reported_total:g}) exceeds exam maximum ({max_total:g})."
        )

    # Check sum vs reported total
    if parsed_marks:
        calc_sum = round(sum(parsed_marks.values()), 2)
        result["calculated_sum"] = calc_sum
        if reported_total is not None:
            diff = round(reported_total - calc_sum, 2)
            result["difference"] = diff
            if diff > 0.5:
                # Reported total is HIGHER than sum of sub-questions (classic lazy inflation!)
                result["score"] += 40
                result["reasons"].append(
                    f"Total mismatch: reported {reported_total:g} is higher than sum of question marks ({calc_sum:g})."
                )
            elif diff < -0.5:
                # Could be optional/best-of questions attempted — gentle flag for faculty review
                result["score"] += 10
                result["reasons"].append(
                    f"Sum of question marks ({calc_sum:g}) exceeds reported total ({reported_total:g}); verify optional questions."
                )

    return result


def analyze_marksheet_integrity(
    cv2_img: Optional[np.ndarray] = None,
    file_metadata: Optional[Dict[str, Any]] = None,
    marks_data: Optional[Dict[str, Any]] = None,
    sections: Optional[List[Dict[str, Any]]] = None,
    max_marks_config: Optional[Dict[str, Any]] = None,
    visual_forensics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Combines metadata forensics, ELA compression analysis, arithmetic consistency,
    and optional Gemini Vision visual tampering flags into a unified 0-100 risk score.
    """
    reasons: List[str] = []
    total_score = 0

    meta_check = file_metadata if isinstance(file_metadata, dict) else {"score": 0, "reasons": []}
    total_score += int(meta_check.get("score", 0) or 0)
    reasons.extend(meta_check.get("reasons") or [])

    ela_check = run_ela_analysis(cv2_img) if cv2_img is not None else {"score": 0, "reasons": []}
    total_score += int(ela_check.get("score", 0) or 0)
    reasons.extend(ela_check.get("reasons") or [])

    arith_check = check_arithmetic_consistency(
        marks_data=marks_data,
        sections=sections,
        max_marks_config=max_marks_config,
    )
    total_score += int(arith_check.get("score", 0) or 0)
    reasons.extend(arith_check.get("reasons") or [])

    visual_check: Dict[str, Any] = {"score": 0, "reasons": [], "suspicious": False, "notes": ""}
    if isinstance(visual_forensics, dict):
        is_suspicious = bool(visual_forensics.get("tampering_suspected", False))
        notes = str(visual_forensics.get("notes", "") or "").strip()
        indicators = visual_forensics.get("indicators") or []
        visual_check["suspicious"] = is_suspicious
        visual_check["notes"] = notes
        visual_check["indicators"] = indicators
        if is_suspicious:
            visual_check["score"] = 35
            detail = notes or (", ".join(str(x) for x in indicators[:3]) if indicators else "Visual editing artifact noticed.")
            visual_check["reasons"] = [f"Vision AI tamper check flagged: {detail}"]
            total_score += 35
            reasons.extend(visual_check["reasons"])

    risk_score = max(0, min(100, total_score))

    if risk_score >= 60:
        status = "high_risk"
        label = "High Risk (Tamper Alert)"
    elif risk_score >= 25:
        status = "needs_review"
        label = "Review Required"
    else:
        status = "verified"
        label = "Verified (Low Risk)"

    return {
        "risk_score": risk_score,
        "status": status,
        "label": label,
        "reasons": reasons,
        "image_sha256": meta_check.get("sha256", ""),
        "checks": {
            "metadata": {
                "score": meta_check.get("score", 0),
                "format": meta_check.get("format", "UNKNOWN"),
                "has_camera_exif": meta_check.get("has_camera_exif", False),
                "software": meta_check.get("software", ""),
                "matched_keywords": meta_check.get("matched_keywords", []),
            },
            "ela": {
                "score": ela_check.get("score", 0),
                "ela_ratio": ela_check.get("ela_ratio", 1.0),
                "ela_max_error": ela_check.get("ela_max_error", 0.0),
                "ela_flagged_tiles": ela_check.get("ela_flagged_tiles", 0),
                "ela_hotspot": ela_check.get("ela_hotspot"),
            },
            "arithmetic": {
                "score": arith_check.get("score", 0),
                "calculated_sum": arith_check.get("calculated_sum"),
                "reported_total": arith_check.get("reported_total"),
                "difference": arith_check.get("difference", 0.0),
                "max_total": arith_check.get("max_total", 20.0),
            },
            "visual": {
                "score": visual_check.get("score", 0),
                "suspicious": visual_check.get("suspicious", False),
                "notes": visual_check.get("notes", ""),
            },
        },
    }
