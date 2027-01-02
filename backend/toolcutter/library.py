"""Tool library: single tools photographed one by one on the phone, kept per job / customer.

Contract: docs/tool-library.md. Storage (under `root`, i.e. `TC_LIBRARY_DIR` or backend/library):

    <job_id>/job.json
    <job_id>/<tool_id>/tool.json, photo.jpg, thumb.jpg[, mask.png]

Ids are 12 lowercase hex. The phone generates tool ids so a retried upload replaces instead of duplicating.
All writes are atomic (temp file + os.replace) and every mutation of a job's directory runs under that job's lock.
Errors are raised as `LibraryError(message, status)`; the Flask layer turns them into `{"error": ...}` responses.
"""
from __future__ import annotations

import json
import math
import os
import re
import secrets
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from shapely.geometry import MultiPolygon, Polygon

ID_RE = re.compile(r"[0-9a-f]{12}")
NAME_MAX = 80
NOTES_MAX = 2000
MIN_AREA_MM2 = 25.0
MAX_THICKNESS_MM = 300.0
THUMB_SIDE = 320
JPEG_QUALITY = 85
SOURCE = "phone_photo"


class LibraryError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


# ----------------------------------------------------------------------------- ids, locks, files

def new_id() -> str:
    return secrets.token_hex(6)


def check_id(value: Any, what: str = "id") -> str:
    """A 12-hex id or a 400. Also the path-traversal guard: nothing else ever reaches the filesystem."""
    if not isinstance(value, str) or not ID_RE.fullmatch(value):
        raise LibraryError(f"Not a {what} (12 lowercase hex characters)")
    return value


_LOCKS: Dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


def job_lock(job_id: str) -> threading.RLock:
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(job_id, threading.RLock())


def _write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _write_json(path: Path, obj: Dict[str, Any]) -> None:
    _write_bytes(path, json.dumps(obj, indent=1).encode())


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _job_dir(root: Path, job_id: str) -> Path:
    d = root / Path(check_id(job_id, "job id")).name
    if d.parent != root:
        raise LibraryError("Not a job id")
    return d


# ----------------------------------------------------------------------------- validation

def _clean_name(value: Any, required: bool) -> Optional[str]:
    if value is None:
        if required:
            raise LibraryError("name is required")
        return None
    if not isinstance(value, str):
        raise LibraryError("name must be a string")
    name = value.strip()
    if not name:
        if required:
            raise LibraryError("name is required")
        return None
    if len(name) > NAME_MAX:
        raise LibraryError(f"name must be at most {NAME_MAX} characters")
    return name


def _clean_thickness(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LibraryError("thickness_mm must be a number or null")
    t = float(value)
    if not math.isfinite(t) or t <= 0 or t > MAX_THICKNESS_MM:
        raise LibraryError(f"thickness_mm must be > 0 and <= {MAX_THICKNESS_MM:g}")
    return t


def _clean_notes(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise LibraryError("notes must be a string")
    if len(value) > NOTES_MAX:
        raise LibraryError(f"notes must be at most {NOTES_MAX} characters")
    return value


def normalise_polygon(value: Any) -> Tuple[List[List[float]], float, List[float]]:
    """-> (polygon_mm, area_mm2, bbox_mm). >= 3 finite points; buffer(0) repairs self-intersections and the
    largest part is kept; translated so min x = min y = 0; no repeated closing point."""
    return _normalise(value)[:3]


def _normalise(value: Any) -> Tuple[List[List[float]], float, List[float], Tuple[float, float]]:
    """normalise_polygon + the origin (min x, min y) that was subtracted."""
    if not isinstance(value, (list, tuple)):
        raise LibraryError("polygon_mm must be a list of [x, y] points")
    pts: List[Tuple[float, float]] = []
    for p in value:
        if not isinstance(p, (list, tuple)) or len(p) != 2 or any(isinstance(c, bool) or not isinstance(c, (int, float)) for c in p):
            raise LibraryError("polygon_mm points must be [x, y] numbers")
        x, y = float(p[0]), float(p[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise LibraryError("polygon_mm points must be finite")
        pts.append((x, y))
    if len(pts) >= 2 and pts[0] == pts[-1]:
        pts = pts[:-1]
    if len(pts) < 3:
        raise LibraryError("polygon_mm needs at least 3 points")
    try:
        geom = Polygon(pts).buffer(0)
    except Exception as exc:  # noqa: BLE001
        raise LibraryError(f"polygon_mm is not a valid polygon: {exc}")
    if isinstance(geom, MultiPolygon):
        geom = max(geom.geoms, key=lambda g: g.area)
    if geom.is_empty or not isinstance(geom, Polygon):
        raise LibraryError("polygon_mm is not a valid polygon")
    ring = list(geom.exterior.coords)[:-1]
    if len(ring) < 3:
        raise LibraryError("polygon_mm is not a valid polygon")
    minx = min(x for x, _ in ring)
    miny = min(y for _, y in ring)
    out = [[round(x - minx, 3), round(y - miny, 3)] for x, y in ring]
    # rounding can make neighbours equal; drop consecutive duplicates (and a closing repeat)
    dedup: List[List[float]] = []
    for p in out:
        if not dedup or dedup[-1] != p:
            dedup.append(p)
    if len(dedup) > 1 and dedup[0] == dedup[-1]:
        dedup.pop()
    stored = Polygon(dedup)
    area = float(stored.area)
    if len(dedup) < 3 or not math.isfinite(area) or area < MIN_AREA_MM2:
        raise LibraryError(f"polygon_mm area must be at least {MIN_AREA_MM2:g} mm2")
    w = max(x for x, _ in dedup)
    h = max(y for _, y in dedup)
    return dedup, round(area, 3), [round(w, 3), round(h, 3)], (minx, miny)


# ----------------------------------------------------------------------------- photo <-> millimetres
# A photo of a flat surface maps to millimetres on it by a HOMOGRAPHY. The phone sends the outline twice — in photo
# pixels (`outline_px`) and in mm (`polygon_mm`), same points, same order — and the 3x3 matrix is fitted from the
# pairs. With it the website can draw the outline on the photo and turn an outline edited there back into mm.

def _points(value: Any, what: str) -> np.ndarray:
    try:
        a = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise LibraryError(f"{what} must be a list of [x, y] points") from None
    if a.ndim != 2 or a.shape[1] != 2 or len(a) < 3 or not np.isfinite(a).all():
        raise LibraryError(f"{what} must be at least 3 finite [x, y] points")
    return a


def fit_photo_to_mm(outline_px: Any, polygon_mm: Any, origin: Tuple[float, float]) -> Optional[List[List[float]]]:
    """3x3 homography photo px -> stored (normalised) mm, or None when the two rings do not pair up."""
    try:
        px, mm = _points(outline_px, "outline_px"), _points(polygon_mm, "polygon_mm")
    except LibraryError:
        return None
    if len(px) != len(mm) and len(px) + 1 == len(mm):
        mm = mm[:-1]                                    # the mm ring came with its closing point repeated
    if len(px) != len(mm) or len(px) < 4:
        return None
    H, _ = cv2.findHomography(px, mm - np.asarray(origin), 0)
    if H is None or not np.isfinite(H).all() or abs(H[2, 2]) < 1e-12:
        return None
    return (H / H[2, 2]).tolist()


def apply_h(H: Any, pts: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2), np.asarray(H, dtype=np.float64)).reshape(-1, 2)


def estimate_photo_to_mm(rec: Dict[str, Any], img: np.ndarray) -> Optional[List[List[float]]]:
    """For tools saved before the phone sent `outline_px`: the outline's SIZE in pixels is known from the capture's
    mm-per-pixel, only its position on the photo is not — slide it over the photo's edges and take the best fit.
    An estimate (it ignores the few degrees of camera tilt); good enough to edit on, and marked as such."""
    mmpp = float(((rec.get("scale") or {}).get("mm_per_px")) or 0)
    if not (mmpp > 0):
        return None
    h, w = img.shape[:2]
    # mm_per_px is per pixel of the phone's working image (longest side <= 2048); the stored photo is <= 2000
    f = 2000.0 / 2048.0 if max(w, h) == 2000 else 1.0
    px_per_mm = f / mmpp
    ring = np.asarray(rec["polygon_mm"], dtype=np.float64) * px_per_mm
    k = max(1.0, max(w, h) / 500.0)                    # search at ~500 px
    small = cv2.resize(img, (int(round(w / k)), int(round(h / k))), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (0, 0), 1.5).astype(np.float32)
    grad = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    r = ring / k
    tw, th = int(math.ceil(r[:, 0].max())) + 3, int(math.ceil(r[:, 1].max())) + 3
    if tw >= grad.shape[1] or th >= grad.shape[0]:
        return None
    templ = np.zeros((th, tw), np.float32)
    cv2.polylines(templ, [np.int32(np.round(r + 1))], True, 1.0, 2)
    score = cv2.matchTemplate(grad, templ, cv2.TM_CCORR)
    _, _, _, (bx, by) = cv2.minMaxLoc(score)
    tx, ty = (bx - 1) * k, (by - 1) * k
    s = 1.0 / px_per_mm
    return [[s, 0.0, -tx * s], [0.0, s, -ty * s], [0.0, 0.0, 1.0]]


def tool_outline(root: Path, tool_id: str) -> Dict[str, Any]:
    """The outline in the photo's pixels, for editing on the website. Fits (and stores) an estimated mapping for a
    tool that has none."""
    td, rec = find_tool(root, tool_id)
    img = _decode((td / "photo.jpg").read_bytes()) if (td / "photo.jpg").is_file() else None
    if img is None:
        raise LibraryError("This tool has no photo", 404)
    H = rec.get("photo_to_mm")
    if H is None:
        with job_lock(td.parent.name):
            td, rec = find_tool(root, tool_id)
            H = estimate_photo_to_mm(rec, img)
            if H is None:
                raise LibraryError("This tool was saved without a scale — retake it to edit its outline on the photo", 409)
            rec["photo_to_mm"] = H
            rec["photo_to_mm_estimated"] = True
            _write_json(td / "tool.json", rec)
    px = apply_h(np.linalg.inv(np.asarray(H, dtype=np.float64)), np.asarray(rec["polygon_mm"], dtype=np.float64))
    return {"id": rec["id"], "name": rec["name"], "photo_size": [int(img.shape[1]), int(img.shape[0])],
            "outline_px": np.round(px, 3).tolist(), "estimated": bool(rec.get("photo_to_mm_estimated")),
            "photo_to_mm": H, "scale_method": (rec.get("scale") or {}).get("method"),
            "photo_url": f"/api/library/tools/{rec['id']}/photo"}


def _decode(data: bytes, flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
    if not data:
        return None
    img = cv2.imdecode(np.frombuffer(data, np.uint8), flags)
    return img


def make_thumb(img: np.ndarray) -> bytes:
    h, w = img.shape[:2]
    s = THUMB_SIDE / max(h, w)
    if s < 1:
        img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise LibraryError("Could not encode the thumbnail", 500)
    return buf.tobytes()


# ----------------------------------------------------------------------------- records

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def tool_view(rec: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(rec)
    # The bounding box remains in board axes for placement. Use the tool's
    # own length and width on cards, matching the capture review.
    if rec.get("polygon_mm"):
        sides = cv2.minAreaRect(np.asarray(rec["polygon_mm"], dtype=np.float32))[1]
        out["tool_size_mm"] = sorted([round(float(x), 2) for x in sides], reverse=True)
    out["photo_url"] = f"/api/library/tools/{rec['id']}/photo"
    out["thumb_url"] = f"/api/library/tools/{rec['id']}/thumb"
    return out


def _tool_dirs(job_dir: Path) -> List[Path]:
    if not job_dir.is_dir():
        return []
    return [d for d in job_dir.iterdir() if d.is_dir() and ID_RE.fullmatch(d.name) and (d / "tool.json").is_file()]


def _job_view(job_dir: Path, job: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(job)
    out["tool_count"] = len(_tool_dirs(job_dir))
    return out


def _load_job(root: Path, job_id: str) -> Tuple[Path, Dict[str, Any]]:
    d = _job_dir(root, job_id)
    job = _read_json(d / "job.json") if d.is_dir() else None
    if job is None:
        raise LibraryError(f"No job {job_id}", 404)
    return d, job


def _touch_job(job_dir: Path, job: Dict[str, Any]) -> None:
    job["updated"] = time.time()
    _write_json(job_dir / "job.json", job)


def find_tool(root: Path, tool_id: str) -> Tuple[Path, Dict[str, Any]]:
    """-> (tool dir, record). Searches every job; tool ids are unique across the library."""
    check_id(tool_id, "tool id")
    if root.is_dir():
        for jd in root.iterdir():
            if not (jd.is_dir() and ID_RE.fullmatch(jd.name)):
                continue
            td = jd / tool_id
            if td.parent.parent == root and (td / "tool.json").is_file():
                rec = _read_json(td / "tool.json")
                if rec is not None:
                    return td, rec
    raise LibraryError(f"No tool {tool_id}", 404)


# ----------------------------------------------------------------------------- jobs

def list_jobs(root: Path) -> List[Dict[str, Any]]:
    jobs = []
    if root.is_dir():
        for d in root.iterdir():
            if d.is_dir() and ID_RE.fullmatch(d.name):
                job = _read_json(d / "job.json")
                if job is not None:
                    jobs.append(_job_view(d, job))
    jobs.sort(key=lambda j: (j.get("created", 0), j.get("id", "")), reverse=True)
    return jobs


def create_job(root: Path, body: Dict[str, Any]) -> Dict[str, Any]:
    name = _clean_name(body.get("name"), required=True)
    root.mkdir(parents=True, exist_ok=True)
    for _ in range(10):
        job_id = new_id()
        d = root / job_id
        try:
            d.mkdir()
            break
        except FileExistsError:
            continue
    else:
        raise LibraryError("Could not allocate a job id", 500)
    now = time.time()
    job = {"id": job_id, "name": name, "created": now, "updated": now}
    with job_lock(job_id):
        _write_json(d / "job.json", job)
    return _job_view(d, job)


def get_job(root: Path, job_id: str) -> Dict[str, Any]:
    d, job = _load_job(root, job_id)
    return _job_view(d, job)


def update_job(root: Path, job_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
    with job_lock(check_id(job_id, "job id")):
        d, job = _load_job(root, job_id)
        if "name" in body:
            job["name"] = _clean_name(body.get("name"), required=True)
        _touch_job(d, job)
        return _job_view(d, job)


def delete_job(root: Path, job_id: str) -> None:
    with job_lock(check_id(job_id, "job id")):
        d, _ = _load_job(root, job_id)
        if d.parent != root:
            raise LibraryError("Not a job id")
        shutil.rmtree(d)


# ----------------------------------------------------------------------------- the toolset

DEFAULT_TOOLSET_NAME = "My toolset"


def default_job(root: Path) -> Dict[str, Any]:
    """The toolset new tools go into. One per library, remembered in `default.json`; the first call adopts the job
    that already holds the most tools (newest on a tie) or makes "My toolset"."""
    root.mkdir(parents=True, exist_ok=True)
    with job_lock("default"):
        ref = _read_json(root / "default.json") or {}
        jid = ref.get("job_id")
        if isinstance(jid, str) and ID_RE.fullmatch(jid) and (root / jid / "job.json").is_file():
            return get_job(root, jid)
        jobs = list_jobs(root)
        job = max(jobs, key=lambda j: (j.get("tool_count", 0), j.get("created", 0))) if jobs \
            else create_job(root, {"name": DEFAULT_TOOLSET_NAME})
        _write_json(root / "default.json", {"job_id": job["id"]})
        return job


def list_all_tools(root: Path) -> List[Dict[str, Any]]:
    """Every tool in the library, newest first — the toolset the website shows."""
    tools: List[Dict[str, Any]] = []
    for job in list_jobs(root):
        tools.extend(list_tools(root, job["id"]))
    tools.sort(key=lambda t: (t.get("created", 0), t.get("id", "")), reverse=True)
    return tools


# ----------------------------------------------------------------------------- tools

def list_tools(root: Path, job_id: str) -> List[Dict[str, Any]]:
    d, _ = _load_job(root, job_id)
    tools = []
    for td in _tool_dirs(d):
        rec = _read_json(td / "tool.json")
        if rec is not None:
            tools.append(tool_view(rec))
    tools.sort(key=lambda t: (t.get("created", 0), t.get("id", "")), reverse=True)
    return tools


def upload_tool(root: Path, job_id: str, tool_json: Optional[str], photo: Optional[bytes],
                mask: Optional[bytes] = None) -> Tuple[Dict[str, Any], bool]:
    """Multipart upload -> (ToolRecord, created). An existing id in this job is replaced; an id that lives in
    another job is a 409."""
    check_id(job_id, "job id")
    if not tool_json:
        raise LibraryError('Send the tool as multipart field "tool" (a JSON string)')
    try:
        meta = json.loads(tool_json)
    except ValueError as exc:
        raise LibraryError(f"tool is not valid JSON: {exc}")
    if not isinstance(meta, dict):
        raise LibraryError("tool must be a JSON object")
    if not photo:
        raise LibraryError('Send the photo as multipart field "photo" (JPEG)')
    img = _decode(photo)
    if img is None:
        raise LibraryError("photo is not a readable image")
    if photo[:3] != b"\xff\xd8\xff":                 # not a JPEG: store a JPEG anyway, the routes serve image/jpeg
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        photo = buf.tobytes()
    if mask:
        if _decode(mask, cv2.IMREAD_UNCHANGED) is None:
            raise LibraryError("mask is not a readable PNG")
        if mask[:8] != b"\x89PNG\r\n\x1a\n":
            raise LibraryError("mask must be a PNG")

    polygon, area, bbox, origin = _normalise(meta.get("polygon_mm"))
    photo_to_mm = fit_photo_to_mm(meta["outline_px"], meta.get("polygon_mm"), origin) if meta.get("outline_px") is not None else None
    thickness = _clean_thickness(meta.get("thickness_mm"))
    name = _clean_name(meta.get("name"), required=False)
    notes = _clean_notes(meta.get("notes"))
    edited = meta.get("edited", False)
    if not isinstance(edited, bool):
        raise LibraryError("edited must be true or false")
    scale = meta.get("scale")
    if scale is not None and not isinstance(scale, dict):
        raise LibraryError("scale must be an object or null")
    captured_at = meta.get("captured_at")
    if captured_at is not None and not isinstance(captured_at, str):
        raise LibraryError("captured_at must be an ISO 8601 string")
    tool_id = meta.get("id")
    if tool_id is not None:
        check_id(tool_id, "tool id")
    thumb = make_thumb(img)

    with job_lock(job_id):
        jd, job = _load_job(root, job_id)
        existing: Optional[Dict[str, Any]] = None
        if tool_id is not None:
            try:
                td_found, rec_found = find_tool(root, tool_id)
            except LibraryError:
                td_found = None
            if td_found is not None:
                if td_found.parent != jd:
                    raise LibraryError(f"Tool {tool_id} belongs to another job ({td_found.parent.name})", 409)
                existing = rec_found
        else:
            for _ in range(10):
                tool_id = new_id()
                try:
                    find_tool(root, tool_id)
                except LibraryError:
                    break
        now = time.time()
        if name is None:
            name = existing["name"] if existing else f"Tool {len(_tool_dirs(jd)) + 1}"
        rec = {
            "id": tool_id, "job_id": job_id, "name": name, "thickness_mm": thickness,
            "polygon_mm": polygon, "area_mm2": area, "bbox_mm": bbox,
            "captured_at": captured_at or (existing or {}).get("captured_at") or _now_iso(),
            "source": SOURCE, "scale": scale, "edited": edited, "notes": notes,
            "created": existing["created"] if existing else now, "updated": now,
        }
        if photo_to_mm is not None:
            rec["photo_to_mm"] = photo_to_mm
        td = jd / tool_id
        td.mkdir(exist_ok=True)
        _write_bytes(td / "photo.jpg", photo)
        _write_bytes(td / "thumb.jpg", thumb)
        if mask:
            _write_bytes(td / "mask.png", mask)
        elif (td / "mask.png").exists():
            (td / "mask.png").unlink()                # a replacement without a mask must not keep the old one
        _write_json(td / "tool.json", rec)            # last: a tool is visible only once its files are in place
        _touch_job(jd, job)
        return tool_view(rec), existing is None


def get_tool(root: Path, tool_id: str) -> Dict[str, Any]:
    return tool_view(find_tool(root, tool_id)[1])


def update_tool(root: Path, tool_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(body, dict):
        raise LibraryError("Send a JSON object")
    td, rec = find_tool(root, tool_id)
    src_job = td.parent.name
    dst_job = src_job
    if body.get("job_id") is not None:
        dst_job = check_id(body["job_id"], "job id")
    locks = [job_lock(j) for j in sorted({src_job, dst_job})]
    for lk in locks:
        lk.acquire()
    try:
        td, rec = find_tool(root, tool_id)        # re-read under the lock
        if td.parent.name != src_job:
            raise LibraryError("The tool moved while this request ran; retry", 409)
        if "name" in body:
            rec["name"] = _clean_name(body.get("name"), required=True)
        if "thickness_mm" in body:
            rec["thickness_mm"] = _clean_thickness(body.get("thickness_mm"))
        if "notes" in body:
            rec["notes"] = _clean_notes(body.get("notes"))
        if "polygon_mm" in body:
            rec["polygon_mm"], rec["area_mm2"], rec["bbox_mm"] = normalise_polygon(body.get("polygon_mm"))
            rec.pop("photo_to_mm", None)              # mm typed directly: the photo mapping no longer describes it
            rec.pop("photo_to_mm_estimated", None)
        if "outline_px" in body:
            # an outline redrawn on the photo (website editor): through the photo's mapping into mm, re-normalised,
            # and the mapping shifted by the same origin so the photo and the outline stay in step
            H = rec.get("photo_to_mm")
            if H is None:
                raise LibraryError("Open the tool's outline first (GET .../outline) so its photo mapping exists", 409)
            mm = apply_h(H, _points(body.get("outline_px"), "outline_px"))
            rec["polygon_mm"], rec["area_mm2"], rec["bbox_mm"], (ox, oy) = _normalise(mm.tolist())
            shift = np.array([[1.0, 0.0, -ox], [0.0, 1.0, -oy], [0.0, 0.0, 1.0]])
            rec["photo_to_mm"] = (shift @ np.asarray(H, dtype=np.float64)).tolist()
            rec["edited"] = True
        if "length_mm" in body:
            # Measure after a simultaneous redraw. Uniformly rescale the entire
            # homography, including translation, so reopening keeps the same pixels.
            length = body["length_mm"]
            if (isinstance(length, bool) or not isinstance(length, (float, int))
                    or not math.isfinite(length) or not 0 < length <= 10000):
                raise LibraryError("Enter a length over 0 and up to 10,000 mm")
            H = rec.get("photo_to_mm")
            if H is None:
                raise LibraryError("Open the outline before setting its length", 409)
            mm = np.asarray(rec["polygon_mm"], dtype=np.float64)
            span = max(cv2.minAreaRect(mm.astype(np.float32))[1])
            if span <= 0:
                raise LibraryError("This outline has no measurable length")
            factor = length / span
            rec["polygon_mm"], rec["area_mm2"], rec["bbox_mm"] = normalise_polygon((mm * factor).tolist())
            rec["photo_to_mm"] = (np.diag([factor, factor, 1.0]) @ np.asarray(H)).tolist()
            scale = rec.get("scale") or {}
            if scale.get("method") == "assumed_distance":
                scale.pop("distance_mm", None)
            if isinstance(scale.get("mm_per_px"), (int, float)):
                scale["mm_per_px"] *= factor
            scale.update(method="manual_length", longest_side_mm=length)
            rec["scale"] = scale
            rec["edited"] = True
        src_dir, src = _load_job(root, src_job)
        if dst_job != src_job:
            dst_dir, dst = _load_job(root, dst_job)
            target = dst_dir / tool_id
            if target.exists():
                raise LibraryError(f"Job {dst_job} already has a tool {tool_id}", 409)
            rec["job_id"] = dst_job
            rec["updated"] = time.time()
            _write_json(td / "tool.json", rec)
            os.replace(td, target)
            _touch_job(dst_dir, dst)
        else:
            rec["updated"] = time.time()
            _write_json(td / "tool.json", rec)
        _touch_job(src_dir, src)
        return tool_view(rec)
    finally:
        for lk in reversed(locks):
            lk.release()


def delete_tool(root: Path, tool_id: str) -> None:
    td, _ = find_tool(root, tool_id)
    job_id = td.parent.name
    with job_lock(job_id):
        td, _ = find_tool(root, tool_id)
        if td.parent.parent != root:
            raise LibraryError("Not a tool id")
        shutil.rmtree(td)
        job = _read_json(td.parent / "job.json")
        if job is not None:
            _touch_job(td.parent, job)


def tool_file(root: Path, tool_id: str, kind: str) -> bytes:
    td, _ = find_tool(root, tool_id)
    name = {"photo": "photo.jpg", "thumb": "thumb.jpg"}[kind]
    p = td / name
    if not p.is_file():
        raise LibraryError(f"No {kind} for tool {tool_id}", 404)
    return p.read_bytes()
