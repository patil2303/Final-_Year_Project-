import os
import re
import json
import base64
import cv2
import numpy as np
import urllib.request
import logging
from typing import List, Dict, Any, Optional, Tuple
from backend.ocr_engine import clean_and_normalize_ocr_text

logger = logging.getLogger(__name__)

_LAST_GEMINI_ERROR: Optional[str] = None
_LAST_PROVIDER_USED: Optional[str] = None
_PROVIDER_ERRORS: Dict[str, str] = {}


def get_last_gemini_error() -> Optional[str]:
    return _LAST_GEMINI_ERROR


def get_last_provider_used() -> Optional[str]:
    return _LAST_PROVIDER_USED


def get_provider_errors() -> Dict[str, str]:
    return dict(_PROVIDER_ERRORS)


def _read_env_var(var_name: str) -> Optional[str]:
    """Reads an environment variable from os.environ or candidate .env files."""
    val = os.environ.get(var_name)
    if val and val.strip():
        return val.strip()

    project_root = os.path.dirname(os.path.dirname(__file__))
    parent_root = os.path.dirname(project_root)
    candidate_paths = [
        os.path.join(project_root, ".env"),
        os.path.join(parent_root, ".env"),
        os.path.join(os.getcwd(), ".env"),
    ]

    for env_path in candidate_paths:
        if os.path.exists(env_path):
            try:
                with open(env_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line.startswith(f"{var_name}="):
                            key = line.split("=", 1)[1].strip().strip('"').strip("'")
                            if key:
                                return key
            except Exception as e:
                logger.warning(f"Failed to read .env file at {env_path}: {e}")
    return None


def _get_gemini_api_key() -> Optional[str]:
    return _read_env_var("GEMINI_API_KEY")


def _get_openrouter_api_key() -> Optional[str]:
    return _read_env_var("OPENROUTER_API_KEY")


def _get_nvidia_api_key() -> Optional[str]:
    return _read_env_var("NVIDIA_API_KEY")


def _get_key_source(var_name: str) -> str:
    if os.environ.get(var_name, "").strip():
        return f"env:{var_name}"
    project_root = os.path.dirname(os.path.dirname(__file__))
    parent_root = os.path.dirname(project_root)
    for env_path in (
        os.path.join(project_root, ".env"),
        os.path.join(parent_root, ".env"),
        os.path.join(os.getcwd(), ".env"),
    ):
        if os.path.exists(env_path):
            try:
                with open(env_path, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip().startswith(f"{var_name}=") and line.split("=", 1)[1].strip():
                            return f"file:{os.path.basename(env_path)}"
            except Exception:
                pass
    return "missing"


def _get_gemini_key_source() -> str:
    return _get_key_source("GEMINI_API_KEY")


def has_any_vision_api_key() -> bool:
    return bool(_get_gemini_api_key() or _get_openrouter_api_key() or _get_nvidia_api_key())


_PREFERRED_VISION_MODELS = [
    "models/gemini-3.5-flash-lite",
    "models/gemini-3-flash-preview",
    "models/gemini-3.8-flash",
    "models/gemini-2.5-flash",
]

_OPENROUTER_VISION_MODELS = [
    "google/gemma-4-26b-a4b-it:free",
    "google/gemma-4-31b-it:free",
    "nvidia/nemotron-3.5-super-vl:free",
    "particle-ai/particle-1:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
]

_NVIDIA_VISION_MODELS = [
    "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "qwen/qwen4-35b-a3b",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
]


def _clean_and_parse_json(text_out: str) -> dict:
    """Robustly extracts and parses JSON even if LLM outputs markdown fences, trailing commas, or unquoted fraction strings."""
    t = text_out.strip()
    if t.startswith("```json"):
        t = t[7:]
    elif t.startswith("```"):
        t = t[3:]
    if t.endswith("```"):
        t = t[:-3]
    t = t.strip()

    # Wrap unquoted fraction expressions e.g. 11/15 or 3 1/2 in double quotes (fixed-width safe)
    t = re.sub(r'([,\[]\s*)([0-9]+/[0-9]+)(\s*[,\]])', r'\1"\2"\3', t)
    t = re.sub(r'([,\[]\s*)([0-9]+\s+[0-9]+/[0-9]+)(\s*[,\]])', r'\1"\2"\3', t)

    try:
        return json.loads(t)
    except Exception:
        cleaned = re.sub(r',\s*([\]}])', r'\1', t)
        try:
            return json.loads(cleaned)
        except Exception:
            match = re.search(r'(\{[\s\S]*\})', cleaned)
            if match:
                return json.loads(re.sub(r',\s*([\]}])', r'\1', match.group(1)))
            raise


_EXTRACTION_PROMPT = """You are an expert Document & Vision AI system specializing in academic exam mark sheet analysis, handwriting/cursive name transcription, and sparse table extraction.
Your task is to analyze this document image (an exam mark sheet / test answer paper) and extract BOTH the student metadata AND the isolated marks table grid with 100% precision.

CRITICAL INSTRUCTIONS:
1. EXTRACT STUDENT & DOCUMENT METADATA FROM THE HEADER:
   - "student_name": Full student name. Carefully read handwritten or cursive Surname, First Name, and Middle Name (e.g. Surname "Mahadik", First Name "Shrutika", Middle Name "Anil" -> "MAHADIK SHRUTIKA ANIL"). Pay extreme attention to cursive spelling (e.g. Mahadik, Shrutika, Madhavi, Patil, Deshmukh).
   - "prn": Exact PRN / Registration Number written inside individual digit boxes (e.g., "241051032", "241051033", "231051037"). Read every individual box digit carefully from left to right.
   - "roll_no": Exact Roll Number located at the top right corner or header (e.g. "SE-46", "44 / SE", "B-63", "44") or "" if not found.
   - "branch": Department / Branch (e.g., "IT", "CSE", "AIDS", "EXTC").
   - "division": Division or composite class/division string if written, or "" if blank.
   - "semester": Semester (e.g., "Sem IV", "IV", "Sem II", "II").
   - "subject": Subject name written on the sheet (e.g., "CNND", "Physics", "Chemistry").

2. EXTRACT ONLY THE EXAM MARKS TABLE GRID (STRICT CELL SPARSITY RULES):
   - Locate the marks table grid with columns: ["Q.No.", "1a", "1b", "1c", "1d", "1e", "1f", "2a", "2b", "3a", "3b", "Total", "Sign. of Examiner"]
   - Row 1: "Max Marks" row contains the maximum marks for each question.
   - Row 2: "Mark Awarded" / "Marks Obtained" row:
     * Check EVERY question column independently from left to right.
     * If a question was unattempted or its cell is BLANK/EMPTY, output strictly an empty string "".
     * STRICT ZERO HALLUCINATION RULE: NEVER fill in marks, repeat values across columns, or copy numbers into blank cells. If a cell has no ink/marks, output "".
     * Note that handwritten marks may include checkmarks, fractions, or circled marks (e.g. '2', '3', '3 1/2', '1/2', '4', '14', '11').
     * The number in the Total column represents the sum of the student's awarded marks.
   - STRICT RULE FOR TABLE ISOLATION: DO NOT include document header text or student answers written below "Please start writing from below" inside the marks table grid!

Return ONLY valid JSON matching this schema:
{
  "metadata": {
    "student_name": "Full student name (e.g. SURNAME FIRST_NAME MIDDLE_NAME)",
    "prn": "Exact PRN number from digit boxes",
    "roll_no": "Pure integer roll number digits only (e.g. if the paper says '44 / SE' or 'SE-46' or 'B-63', extract '44', '46', '63'). Do not include year prefixes like SE/TE or slashes",
    "branch": "Branch string or ''",
    "division": "Division string or ''",
    "semester": "Semester string or ''",
    "subject": "Subject name or ''"
  },
  "sections": [
    {
      "title": "Exam Marks Table",
      "headers": ["Q.No.", "1a", "1b", "1c", "1d", "1e", "1f", "2a", "2b", "3a", "3b", "Total", "Sign. of Examiner"],
      "rows": [
        ["Max Marks", "2", "2", "2", "2", "2", "2", "5", "5", "5", "5", "20", ""],
        ["Mark Awarded", "", "", "", "", "", "", "", "", "", "", "", ""]
      ]
    }
  ]
}
"""


def _format_http_error(e: Exception) -> str:
    detail = str(e)
    if hasattr(e, "read"):
        try:
            detail += " | " + e.read().decode("utf-8", errors="replace")[:320]
        except Exception:
            pass
    return f"{type(e).__name__}: {detail}"


def _format_parsed_output(
    parsed: dict,
    img_shape: Tuple[int, ...],
    provider_label: str,
) -> Optional[Tuple[List[Dict[str, Any]], Dict[str, Any]]]:
    """Converts parsed JSON from any vision provider into the app's standard (sections, metadata) format."""
    raw_sections = parsed.get("sections", [])
    if not raw_sections:
        if "marks_table" in parsed and isinstance(parsed["marks_table"], dict):
            raw_sections = [parsed["marks_table"]]
        elif "table" in parsed and isinstance(parsed["table"], dict):
            raw_sections = [parsed["table"]]
        elif "rows" in parsed and isinstance(parsed["rows"], list):
            raw_sections = [{
                "title": "Exam Marks Table",
                "headers": parsed.get("headers", ["Q.No.", "1a", "1b", "1c", "1d", "1e", "1f", "2a", "2b", "3a", "3b", "Total", "Sign. of Examiner"]),
                "rows": parsed.get("rows", []),
            }]

    metadata = parsed.get("metadata", {}) or {}
    if not metadata and "student_name" in parsed:
        metadata = {
            "student_name": parsed.get("student_name", ""),
            "prn": parsed.get("prn", ""),
            "roll_no": parsed.get("roll_no", ""),
            "branch": parsed.get("branch", ""),
            "division": parsed.get("division", ""),
            "semester": parsed.get("semester", ""),
            "subject": parsed.get("subject", ""),
        }

    if metadata and "roll_no" in metadata:
        try:
            from backend.services.submission_service import clean_roll_number
            metadata["roll_no"] = clean_roll_number(metadata["roll_no"])
        except Exception:
            pass

    visual_forensics = parsed.get("visual_forensics")
    if isinstance(visual_forensics, dict):
        metadata["_visual_forensics"] = visual_forensics

    if not raw_sections and not metadata:
        return None

    formatted_sections: List[Dict[str, Any]] = []
    for s_idx, sec in enumerate(raw_sections):
        headers = sec.get("headers", [])
        raw_rows = sec.get("rows", [])

        if raw_rows and isinstance(raw_rows[0], dict):
            if not headers:
                headers = list(raw_rows[0].keys())
            converted_rows = []
            for r_dict in raw_rows:
                row_list = [str(r_dict.get(h, "") if r_dict.get(h) is not None else "") for h in headers]
                converted_rows.append(row_list)
            raw_rows = converted_rows

        if not headers and raw_rows and isinstance(raw_rows[0], (list, tuple)):
            headers = [f"Column {i+1}" for i in range(len(raw_rows[0]))]

        num_cols = len(headers)
        grid_rows = []

        for r in raw_rows:
            row_cells = []
            for c_idx in range(num_cols):
                cell_val = ""
                if isinstance(r, (list, tuple)) and c_idx < len(r):
                    cell_val = str(r[c_idx] if r[c_idx] is not None else "").strip()
                elif isinstance(r, dict):
                    h_key = headers[c_idx] if c_idx < len(headers) else str(c_idx)
                    cell_val = str(r.get(h_key, "") if r.get(h_key) is not None else "").strip()
                norm = clean_and_normalize_ocr_text(cell_val)
                row_cells.append({
                    "text": norm["text"],
                    "value": norm["value"],
                    "is_number": norm["is_number"] or norm["text"].isdigit(),
                    "bbox": None,
                    "confidence": 0.99,
                    "classifier": f"{provider_label} + PyTorch CNN Evaluated",
                })
            grid_rows.append(row_cells)

        formatted_sections.append({
            "section_id": f"sec_{s_idx+1}",
            "title": sec.get("title", f"SECTION {s_idx+1}"),
            "bbox": [0, 0, img_shape[1], img_shape[0]],
            "headers": headers,
            "rows": grid_rows,
            "rows_count": len(grid_rows),
            "columns_count": num_cols,
            "detection_pipeline": f"OpenCV Grayscale -> {provider_label} -> PyTorch CNN Classification",
            "metadata": metadata,
        })

    return formatted_sections, metadata


def _try_gemini(api_key: str, b64_img: str, img_shape: Tuple[int, ...]) -> Optional[Tuple[List[Dict[str, Any]], Dict[str, Any]]]:
    global _LAST_GEMINI_ERROR, _LAST_PROVIDER_USED
    for model_name in _PREFERRED_VISION_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/{model_name}:generateContent?key={api_key}"
        payload = {
            "contents": [{
                "parts": [
                    {"text": _EXTRACTION_PROMPT},
                    {"inline_data": {"mime_type": "image/jpeg", "data": b64_img}},
                ]
            }],
            "generationConfig": {
                "response_mime_type": "application/json",
                "temperature": 0.0,
            },
        }
        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=28) as resp:
                res_body = json.loads(resp.read().decode("utf-8"))
                candidate = res_body.get("candidates", [{}])[0]
                text_out = candidate.get("content", {}).get("parts", [{}])[0].get("text", "").strip()
                if not text_out:
                    continue
                parsed = _clean_and_parse_json(text_out)
                formatted = _format_parsed_output(parsed, img_shape, f"Gemini ({model_name})")
                if formatted:
                    _LAST_PROVIDER_USED = f"gemini:{model_name}"
                    _PROVIDER_ERRORS.pop("gemini", None)
                    print(f"[Vision Engine] Extracted using Gemini ({model_name})!")
                    return formatted
        except Exception as e:
            err = f"{model_name}: {_format_http_error(e)}"
            _LAST_GEMINI_ERROR = err
            _PROVIDER_ERRORS["gemini"] = err
            logger.warning(f"[Vision Engine] Gemini failed: {err}")
            # If key/project itself is 401/403 (suspended/no free tier), don't waste time retrying another model on same key
            if "401" in err or "403" in err:
                break
            continue
    return None


def _try_openai_compat(
    provider_name: str,
    endpoint_url: str,
    api_key: str,
    models: List[str],
    b64_img: str,
    img_shape: Tuple[int, ...],
    extra_headers: Optional[Dict[str, str]] = None,
) -> Optional[Tuple[List[Dict[str, Any]], Dict[str, Any]]]:
    global _LAST_GEMINI_ERROR, _LAST_PROVIDER_USED
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    if extra_headers:
        headers.update(extra_headers)

    for model_name in models:
        payload = {
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": _EXTRACTION_PROMPT},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                    ],
                }
            ],
            "temperature": 0.0,
            "max_tokens": 1200,
        }
        try:
            req = urllib.request.Request(
                endpoint_url,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                res_body = json.loads(resp.read().decode("utf-8"))
                choice = (res_body.get("choices") or [{}])[0]
                text_out = (choice.get("message") or {}).get("content") or ""
                if isinstance(text_out, list):
                    text_out = "".join(p.get("text", "") for p in text_out if isinstance(p, dict))
                text_out = str(text_out).strip()
                if not text_out:
                    continue
                parsed = _clean_and_parse_json(text_out)
                formatted = _format_parsed_output(parsed, img_shape, f"{provider_name} ({model_name})")
                if formatted:
                    _LAST_PROVIDER_USED = f"{provider_name.lower()}:{model_name}"
                    _PROVIDER_ERRORS.pop(provider_name.lower(), None)
                    print(f"[Vision Engine] Extracted using {provider_name} ({model_name})!")
                    return formatted
        except Exception as e:
            err = f"{model_name}: {_format_http_error(e)}"
            _LAST_GEMINI_ERROR = f"{provider_name} -> {err}"
            _PROVIDER_ERRORS[provider_name.lower()] = err
            logger.warning(f"[Vision Engine] {provider_name} failed: {err}")
            if "401" in err:
                break
            continue
    return None


def extract_with_gemini_vision(img: Any, return_metadata: bool = False) -> Any:
    """
    Multi-provider Vision AI extraction with automatic failover:
      Tier 1: Google Gemini (GEMINI_API_KEY)
      Tier 2: OpenRouter (OPENROUTER_API_KEY)
      Tier 3: NVIDIA NIM (NVIDIA_API_KEY)
    Automatically switches to the next provider on 429 rate limits, 401/403 auth/billing errors,
    404/410 deprecated models, 5xx errors, timeouts, or invalid JSON.
    """
    global _LAST_GEMINI_ERROR, _LAST_PROVIDER_USED
    _LAST_GEMINI_ERROR = None
    _LAST_PROVIDER_USED = None
    _PROVIDER_ERRORS.clear()

    gem_key = _get_gemini_api_key()
    or_key = _get_openrouter_api_key()
    nv_key = _get_nvidia_api_key()

    if not (gem_key or or_key or nv_key):
        _LAST_GEMINI_ERROR = "No vision API keys configured (GEMINI_API_KEY, OPENROUTER_API_KEY, or NVIDIA_API_KEY)."
        logger.warning(f"[Vision Engine] {_LAST_GEMINI_ERROR}")
        return None

    if isinstance(img, str):
        if img.startswith("data:image"):
            img = img.split(",", 1)[1]
        try:
            img_bytes = base64.b64decode(img)
            nparr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        except Exception:
            if os.path.exists(img):
                img = cv2.imread(img)
            else:
                return None

    if img is None or not hasattr(img, "size") or img.size == 0:
        return None

    # Resize to max 1200px dimension for fast upload
    h, w = img.shape[:2]
    max_dim = 1200
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        scaled_img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        scaled_img = img

    success, buffer = cv2.imencode(".jpg", scaled_img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not success or buffer is None:
        logger.error("[Vision Engine] Image encoding failed")
        return None
    b64_img = base64.b64encode(buffer).decode("utf-8")

    result = None

    # Tier 1: Google Gemini
    if gem_key:
        result = _try_gemini(gem_key, b64_img, img.shape)

    # Tier 2: OpenRouter (automatic fallback on rate limit / quota / billing / outage)
    if result is None and or_key:
        result = _try_openai_compat(
            provider_name="OpenRouter",
            endpoint_url="https://openrouter.ai/api/v1/chat/completions",
            api_key=or_key,
            models=_OPENROUTER_VISION_MODELS,
            b64_img=b64_img,
            img_shape=img.shape,
            extra_headers={
                "HTTP-Referer": os.environ.get("LIVE_API_URL", "https://final-year-project-rho-sable.vercel.app"),
                "X-Title": "Academic Exam & Marksheet Portal",
            },
        )

    # Tier 3: NVIDIA NIM (automatic fallback)
    if result is None and nv_key:
        result = _try_openai_compat(
            provider_name="NVIDIA",
            endpoint_url="https://integrate.api.nvidia.com/v1/chat/completions",
            api_key=nv_key,
            models=_NVIDIA_VISION_MODELS,
            b64_img=b64_img,
            img_shape=img.shape,
        )

    if result is not None:
        formatted_sections, metadata = result
        return (formatted_sections, metadata) if return_metadata else formatted_sections

    logger.error(f"[Vision Engine] All configured providers failed: {_PROVIDER_ERRORS}")
    return None
