"""WinterShield AI - Ticket PDF / Image / Text extraction & parser.

Privacy rule: masks PNR (keeps last 4 digits only) and never returns passenger names,
phone numbers, or IDs. Resolves train numbers and station codes against network.db.
"""
import base64
import re
from datetime import datetime
from pathlib import Path

import data

PNR_RE = re.compile(r"\bPNR(?:\s*NO\.?|\s*NUMBER)?\s*[:\-]?\s*(\d{3}[\s\-]?\d{3}[\s\-]?\d{4}|\d{10})\b", re.I)
TRAIN_LABELED_RE = re.compile(r"(?:TRAIN\s*(?:NO\.?|NUMBER|NAME)?\s*[:\-/]?\s*)(\d{5})\s*[/\-]?\s*([A-Z][A-Z0-9\s\-]{2,32})?", re.I)
FIVE_DIGIT_RE = re.compile(r"\b([012]\d{4})\b")
DATE_DMY_NUM_RE = re.compile(r"\b(\d{1,2})[\-/](\d{1,2})[\-/](20\d{2})\b")
DATE_DMY_MON_RE = re.compile(r"\b(\d{1,2})[\-\s](Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\-\s,]+(20\d{2})\b", re.I)
DATE_YMD_RE = re.compile(r"\b(20\d{2})[\-/](\d{1,2})[\-/](\d{1,2})\b")
STATION_PAREN_RE = re.compile(r"([A-Z][A-Z\s\.]{2,30}?)\s*\(([A-Z]{2,5})\)")
FROM_RE = re.compile(r"(?:FROM|BOARDING(?:\s*AT)?)\s*[:\-]?\s*([A-Z][A-Z\s\.]{1,28}?)(?:\(([A-Z]{2,5})\))?(?:\s+(?:TO|DEST)|$|\n)", re.I)
TO_RE = re.compile(r"(?:TO|DESTINATION|UPTO)\s*[:\-]?\s*([A-Z][A-Z\s\.]{1,28}?)(?:\(([A-Z]{2,5})\))?(?:\s|$|\n)", re.I)
CLASS_RE = re.compile(r"\b(1A|2A|3A|3E|SL|CC|EC|2S|FC)\b")
QUOTA_RE = re.compile(r"\b(GN|TQ|PT|LD|SS|HO|DF|PH|GENERAL|TATKAL)\b", re.I)
STATUS_RE = re.compile(r"\b(CNF|CONFIRMED|RAC|WL\d+|RLWL\d+|PQWL\d+|GNWL\d+)\b", re.I)


def capabilities():
    has_pdf = False
    has_ocr = False
    try:
        import pymupdf  # noqa: F401
        has_pdf = True
    except Exception:
        pass
    try:
        import shutil
        import pytesseract
        if shutil.which("tesseract") or Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe").exists():
            has_ocr = True
    except Exception:
        pass
    return {"pdfText": has_pdf, "imageOcr": has_ocr}


def _mask_pnr(raw):
    digits = re.sub(r"\D", "", raw)
    return ("X" * max(0, len(digits) - 4)) + digits[-4:] if len(digits) >= 4 else "XXXX"


def _parse_date(text):
    for m in DATE_DMY_MON_RE.finditer(text):
        try:
            return datetime.strptime(f"{m.group(1)}-{m.group(2)[:3]}-{m.group(3)}", "%d-%b-%Y").date().isoformat()
        except ValueError:
            pass
    for m in DATE_YMD_RE.finditer(text):
        try:
            return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3))).date().isoformat()
        except ValueError:
            pass
    for m in DATE_DMY_NUM_RE.finditer(text):
        try:
            return datetime(int(m.group(3)), int(m.group(2)), int(m.group(1))).date().isoformat()
        except ValueError:
            pass
    return None


def _lookup_station(raw_text):
    if not raw_text:
        return None, None
    s = raw_text.strip().upper()
    hits = data.list_stations(s, limit=5)
    for h in hits:
        if h["station"] == s:
            return h["station"], h["name"]
    if hits:
        return hits[0]["station"], hits[0]["name"]
    return None, raw_text.strip()


def parse_ticket(req):
    """Extract journey fields from raw ticket `text` OR base64 `contentBase64` (`filename`)."""
    raw_text = (req.get("text") or "").strip()
    filename = (req.get("filename") or "").strip()
    b64 = req.get("contentBase64") or ""
    engine = "text_paste"
    warnings = []

    if not raw_text and b64:
        if "," in b64 and b64.startswith("data:"):
            b64 = b64.split(",", 1)[1]
        try:
            blob = base64.b64decode(b64)
        except Exception:
            return {"status": "extraction_failed", "warnings": ["Invalid base64 file content."]}

        ext = Path(filename).suffix.lower()
        if ext == ".pdf":
            try:
                import pymupdf
                doc = pymupdf.open(stream=blob, filetype="pdf")
                raw_text = "\n".join(page.get_text("text") or "" for page in doc).strip()
                doc.close()
                engine = "pymupdf_native"
                if len(raw_text) < 20:
                    warnings.append("PDF has little embedded text (likely scanned image). Paste ticket text or verify fields manually.")
            except Exception as e:
                return {"status": "ocr_unavailable", "engine": "unavailable", "warnings": [f"PDF extraction failed: {e}"]}
        elif ext in (".png", ".jpg", ".jpeg"):
            try:
                import io
                import shutil
                import pytesseract
                from PIL import Image, ImageOps
                win_tess = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
                if not shutil.which("tesseract") and win_tess.exists():
                    pytesseract.pytesseract.tesseract_cmd = str(win_tess)
                img = ImageOps.autocontrast(ImageOps.grayscale(Image.open(io.BytesIO(blob))))
                raw_text = pytesseract.image_to_string(img, config="--psm 6").strip()
                engine = "tesseract_ocr"
            except Exception:
                return {
                    "status": "ocr_unavailable",
                    "engine": "ocr_unavailable",
                    "warnings": ["Image OCR requires Tesseract OCR installed on Windows. Upload a digital IRCTC PDF or paste ticket text instead."],
                }
        else:
            raw_text = blob.decode("utf-8", errors="ignore").strip()
            engine = "plain_file"

    if not raw_text:
        return {"status": "extraction_failed", "engine": engine, "warnings": warnings or ["No readable text found in ticket."]}

    pnr_m = PNR_RE.search(raw_text)
    pnr_masked = _mask_pnr(pnr_m.group(1)) if pnr_m else None
    j_date = _parse_date(raw_text)
    cls_m = CLASS_RE.search(raw_text)
    quota_m = QUOTA_RE.search(raw_text)
    status_m = STATUS_RE.search(raw_text)

    train_num, train_name = None, None
    for m in TRAIN_LABELED_RE.finditer(raw_text):
        train_num = m.group(1)
        train_name = m.group(2).strip() if m.group(2) else None
        break
    if not train_num:
        for m in FIVE_DIGIT_RE.finditer(raw_text):
            cand = m.group(1)
            meta = data.get_train_meta(cand)
            if meta.get("name"):
                train_num, train_name = cand, meta["name"]
                break
    if train_num:
        meta_name = data.get_train_meta(train_num).get("name")
        if meta_name:
            train_name = meta_name
        elif train_name:
            train_name = re.sub(r"\s+(?:From|To|Date|Class).*$", "", train_name, flags=re.I).strip()

    # Stations: prefer parenthesized station codes like "PRAYAGRAJ JN (PRYJ)"
    paren = []
    for m in STATION_PAREN_RE.finditer(raw_text):
        code = m.group(2).strip().upper()
        hits = data.list_stations(code, limit=3)
        if any(h["station"] == code for h in hits):
            paren.append((code, m.group(1).strip()))

    src_code, src_name, dst_code, dst_name = None, None, None, None
    if len(paren) >= 2:
        src_code, src_name = paren[0]
        dst_code, dst_name = paren[1]
    else:
        fm = FROM_RE.search(raw_text)
        tm = TO_RE.search(raw_text)
        if fm:
            src_code, src_name = _lookup_station(fm.group(2) or fm.group(1))
        if tm:
            dst_code, dst_name = _lookup_station(tm.group(2) or tm.group(1))

    return {
        "status": "extraction_completed",
        "engine": engine,
        "pnrMasked": pnr_masked,
        "trainNumber": train_num,
        "trainName": train_name,
        "source": src_code,
        "sourceName": src_name,
        "destination": dst_code,
        "destinationName": dst_name,
        "date": j_date,
        "travelClass": cls_m.group(1).upper() if cls_m else None,
        "quota": quota_m.group(1).upper() if quota_m else None,
        "bookingStatus": status_m.group(1).upper() if status_m else None,
        "warnings": warnings,
        "requiresConfirmation": True,
    }
