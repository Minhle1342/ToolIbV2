import base64
import hashlib
import io
import json
import os
import threading
import zipfile
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import cv2
import requests
from flask import Blueprint, current_app, jsonify, request, send_file
from openpyxl import load_workbook
from PIL import Image as PillowImage, ImageOps
from eventlet import tpool
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import deferred

from models import Image, Project, db
import utils


jev_review_bp = Blueprint("jev_review", __name__, url_prefix="/jev-review")
MODEL = "typesafe/jev-1.14"
ENDPOINT = "https://openrouter.ai/api/alpha/decisions"
SOURCE_GROUPS = {"Colgate_Other": "TP", "TB_Other": "TB"}
MAX_BATCH_BOXES = 12
MAX_REQUEST_BYTES = 32 * 1024 * 1024
REVIEW_CLASSES_LOCK = threading.Lock()
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
CHOICES = {
    "outside_catalog": "The center product is visible but its exact variant, size or pack count is not in the listed SKUs.",
    "insufficient_detail": "The crop lacks visible detail to identify the exact product variant, size or pack count.",
}


class JevSuggestion(db.Model):
    __tablename__ = "jev_suggestions"

    id = db.Column(db.Integer, primary_key=True)
    image_id = db.Column(db.Integer, db.ForeignKey("images.id", ondelete="CASCADE"), nullable=False, index=True)
    image_version = db.Column(db.String(64), nullable=False)
    source_class = db.Column(db.String(100), nullable=False)
    position = db.Column(db.JSON, nullable=False)
    result = db.Column(db.JSON, nullable=False)
    crop = deferred(db.Column(db.LargeBinary, nullable=False))
    selected_barcode = db.Column(db.String(13), nullable=True)
    selected_name = db.Column(db.String(250), nullable=True)
    created_at = db.Column(db.DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)


def image_version_for(image, project):
    path = utils.resolve_image_path(project.root_path, image.filename)
    stat = os.stat(path)
    version = f"{stat.st_size}:{stat.st_mtime_ns}"
    return path, version


def catalog_paths():
    configured = current_app.config.get("JEV_REFERENCE_DIR") or os.environ.get("JEV_REFERENCE_DIR")
    root = Path(configured) if configured else Path(current_app.root_path) / "doc" / "21SKUs"
    workbook = root / "Must Sell List _SVT.xlsx"
    files = (workbook, *sorted(root.glob("*.zip")))
    signature = tuple((path, path.stat().st_mtime_ns, path.stat().st_size) for path in files)
    return signature


def open_workbook_for_read(path):
    try:
        return path.open("rb")
    except PermissionError:
        if os.name != "nt":
            raise

    # Excel can keep a write handle open while still allowing shared reads.
    import ctypes
    from ctypes import wintypes
    import msvcrt

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    open_file = kernel.CreateFileW
    open_file.argtypes = (
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    )
    open_file.restype = wintypes.HANDLE
    generic_read, share_read_write_delete, open_existing, normal_file = 0x80000000, 7, 3, 128
    handle = open_file(str(path), generic_read, share_read_write_delete, None, open_existing, normal_file, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except OSError:
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel.CloseHandle(handle)
        raise
    return os.fdopen(descriptor, "rb")


@lru_cache(maxsize=2)
def load_catalog(signature):
    workbook_path, *archives = [entry[0] for entry in signature]
    by_barcode = {path.name.split("-")[0]: path for path in archives}
    catalog = {}
    with open_workbook_for_read(workbook_path) as source:
        workbook = load_workbook(source, read_only=True, data_only=True)
        try:
            rows = list(workbook["Winmart +"].iter_rows(min_row=2, max_col=2, values_only=True))
        finally:
            workbook.close()
    for barcode, name in rows:
        if barcode is None and name is None:
            continue
        barcode = str(barcode).strip()
        name = str(name or "").strip()
        if not name or barcode not in by_barcode or barcode in catalog:
            raise ValueError("Catalog barcode mapping is invalid.")
        if name.split()[0] not in SOURCE_GROUPS.values():
            continue
        path = by_barcode[barcode]
        with zipfile.ZipFile(path) as archive:
            entries = tuple(sorted(
                item for item in archive.namelist()
                if Path(item).suffix.lower() in IMAGE_SUFFIXES
            ))
        if not entries:
            raise ValueError("SKU archive contains no reference images.")
        catalog[barcode] = (name, path, entries)
    version = hashlib.sha256(repr(signature).encode()).hexdigest()[:16]
    return catalog, version


def get_catalog():
    return load_catalog(catalog_paths())


def get_api_key():
    key = current_app.config.get("OPENROUTER_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
    if not key:
        key_path = current_app.config.get("OPENROUTER_API_KEY_FILE") or os.environ.get("OPENROUTER_API_KEY_FILE")
        local_pointer = Path(current_app.instance_path) / ".env.jev-key-path"
        if not key_path and local_pointer.is_file():
            key_path = local_pointer.read_text(encoding="utf-8-sig").strip()
        if key_path:
            key = Path(key_path).read_text(encoding="utf-8-sig")
    return key.strip() if key else ""


def jpeg_bytes(image, *, max_side=1568, min_side=280, quality=95):
    image = ImageOps.exif_transpose(image).convert("RGBA")
    image.thumbnail((max_side, max_side), PillowImage.Resampling.LANCZOS)
    width, height = image.size
    background = PillowImage.new("RGB", (max(width, min_side), max(height, min_side)), "white")
    offset = ((background.width - width) // 2, (background.height - height) // 2)
    background.paste(image, offset, image.getchannel("A"))
    output = io.BytesIO()
    background.save(output, "JPEG", quality=quality, subsampling=0)
    return output.getvalue()


def image_asset(raw):
    return {"type": "image", "format": "jpg", "data_base64": base64.b64encode(raw).decode("ascii")}


@lru_cache(maxsize=128)
def reference_assets(archive_path, modified_ns, entries):
    with zipfile.ZipFile(archive_path) as archive:
        return tuple(
            image_asset(jpeg_bytes(PillowImage.open(io.BytesIO(archive.read(entry)))))
            for entry in entries
        )


def get_class_names(project):
    classes_file = Path(project.root_path) / "classes.txt"
    if not classes_file.is_file():
        return []
    return [line.strip() for line in classes_file.read_text(encoding="utf-8").splitlines() if line.strip()]


def sku_class_name(barcode, name):
    return f"{barcode} | {name}"


def build_request(crop, catalog, group):
    query_ref = "jev_image_query"
    assets = {query_ref: image_asset(jpeg_bytes(crop))}
    criteria = dict(CHOICES)
    candidates = []
    for barcode, (name, path, entries) in catalog.items():
        if not name.startswith(group + " "):
            continue
        keys = []
        for i, asset in enumerate(reference_assets(path, path.stat().st_mtime_ns, entries)):
            ref = f"jev_image_reference_{barcode}_{i}"
            assets[ref] = asset
            keys.append(ref)
        criteria[barcode] = {"product_name": name, "examples": keys}
        candidates.append({"barcode": barcode, "name": name, "views": len(entries)})
    payload = {
        "model": MODEL,
        "state": {"query_crop": query_ref},
        "questions": {
            "sku": {
                "type": "choice",
                "instructions": (
                    "Identify the exact SKU of the product at the center of query_crop. "
                    "Compare visible packaging, color, wording, size and pack count with the reference views. "
                    "Use outside_catalog or insufficient_detail when appropriate."
                ),
                "criteria": criteria,
            },
        },
        "assets": assets,
    }
    return payload, candidates


def build_batch_request(crops, catalog, group):
    payload, candidates = build_request(crops[0], catalog, group)
    assets = payload["assets"]
    first_crop = assets.pop("jev_image_query")
    original = payload["questions"]["sku"]["criteria"]
    references = {code: value for code, value in original.items() if code not in CHOICES}
    criteria = {**CHOICES, **{code: value["product_name"] for code, value in references.items()}}
    targets = {}
    questions = {}
    for index, crop in enumerate(crops, 1):
        question = f"box_{index}"
        asset = f"jev_target_crop_{question}"
        assets[asset] = first_crop if index == 1 else image_asset(jpeg_bytes(crop))
        targets[question] = asset
        questions[question] = {
            "type": "choice",
            "instructions": (
                f"Classify only the center product in `target_crops.{question}`. "
                "Compare packaging, color, wording, size, and pack count with the examples for each matching barcode "
                "in `sku_reference_catalog`. Ignore the other target crops in this request. "
                "Use outside_catalog or insufficient_detail when appropriate."
            ),
            "criteria": criteria,
        }
    payload["state"] = {"sku_reference_catalog": references, "target_crops": targets}
    payload["questions"] = questions
    return payload, candidates


def run_provider_work(function, *args, **kwargs):
    socketio = current_app.extensions.get("socketio")
    if socketio is not None and socketio.async_mode == "eventlet":
        # Synchronous image processing and HTTP I/O must leave the WSGI hub free.
        return tpool.execute(function, *args, **kwargs)
    return function(*args, **kwargs)


def prepare_suggestions(image_path, boxes, catalog, group):
    pixels = utils.imread_with_exif(image_path)
    if pixels is None:
        raise ValueError("The source image could not be read.")
    height, width = pixels.shape[:2]
    crops = []
    for box in boxes:
        bounds = utils.yolo_box_to_pixel_bounds(box, width, height)
        crop = utils.crop_bgr_with_bounds(pixels, bounds)
        if crop is None:
            raise ValueError("A crop has no pixels.")
        crops.append(PillowImage.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
    payload, candidates = (
        build_request(crops[0], catalog, group) if len(crops) == 1
        else build_batch_request(crops, catalog, group)
    )
    previews = [jpeg_bytes(crop, max_side=440, min_side=0) for crop in crops]
    body = json.dumps(payload, separators=(",", ":")).encode()
    return body, payload["questions"], candidates, previews


def suggest_boxes(image_id, raw_boxes, *, batch=False):
    image = db.get_or_404(Image, image_id)
    project = db.get_or_404(Project, image.project_id)
    if not isinstance(raw_boxes, list) or not 1 <= len(raw_boxes) <= MAX_BATCH_BOXES:
        return jsonify(error=f"Send between 1 and {MAX_BATCH_BOXES} boxes."), 422
    try:
        boxes = utils.normalize_yolo_labels(raw_boxes)
        class_names = get_class_names(project)
        sources = {class_names[box["class_id"]] if box["class_id"] < len(class_names) else None for box in boxes}
        if len(sources) != 1 or not sources.issubset(SOURCE_GROUPS):
            return jsonify(error="Use one Jev review class per request."), 422
        source = sources.pop()
        key = get_api_key()
        if not key:
            return jsonify(error="The backend is missing the OpenRouter API key."), 503
        catalog, version = get_catalog()
        image_path, image_version = image_version_for(image, project)
        body, questions, candidates, previews = run_provider_work(
            prepare_suggestions, image_path, boxes, catalog, SOURCE_GROUPS[source]
        )
    except (ValueError, TypeError) as exc:
        current_app.logger.warning("Invalid Jev request or catalog for image %s (%s)", image_id, type(exc).__name__)
        return jsonify(error="The box or SKU catalog is invalid."), 422
    except (OSError, KeyError, zipfile.BadZipFile) as exc:
        current_app.logger.warning("Jev inputs unavailable for image %s (%s)", image_id, type(exc).__name__)
        return jsonify(error="The credential file or SKU catalog could not be read."), 503

    if len(body) > MAX_REQUEST_BYTES:
        return jsonify(error="The request is too large. Use a smaller group."), 413
    try:
        response = run_provider_work(
            requests.post,
            ENDPOINT,
            data=body,
            headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
            timeout=(8, 45),
        )
        if response.status_code == 429:
            return jsonify(error="OpenRouter is busy. Retry this box shortly."), 429
        if response.status_code == 413:
            return jsonify(error="The request is too large. Use a smaller group."), 413
        if not response.ok:
            current_app.logger.warning("Jev upstream HTTP %s for image %s", response.status_code, image_id)
            return jsonify(error=f"OpenRouter returned HTTP {response.status_code}.", retryable=response.status_code >= 500), 502
        result = response.json()
    except requests.Timeout:
        return jsonify(error="OpenRouter did not answer in time."), 504
    except (requests.RequestException, ValueError):
        return jsonify(error="The OpenRouter response could not be read.", retryable=True), 502

    answers = result.get("answers") or {}
    items = []
    records = []
    for index, (question, box, preview) in enumerate(zip(questions, boxes, previews)):
        answer = answers.get(question) or {}
        criteria = questions[question]["criteria"]
        choice = answer.get("choice")
        if answer.get("type") != "choice" or not isinstance(choice, str) or choice not in criteria:
            if batch:
                items.append({"index": index, "error": "OpenRouter did not return a valid answer for this box."})
                continue
            choice = "insufficient_detail"
        probabilities = answer.get("probabilities") or {}
        suggestion = {
            "choice": choice,
            "probabilities": {option: probabilities[option] for option in criteria if option in probabilities},
            "candidates": candidates,
            "reference_version": version,
            "model": result.get("model"),
        }
        history = JevSuggestion(
            image_id=image_id,
            image_version=image_version,
            source_class=source,
            position={"x": box["x"] - box["w"] / 2, "y": box["y"] - box["h"] / 2, "w": box["w"], "h": box["h"]},
            result=suggestion,
            crop=preview,
        )
        items.append({"index": index, "result": {**suggestion, "crop": "data:image/jpeg;base64," + base64.b64encode(preview).decode("ascii")}})
        records.append((history, items[-1]["result"]))
    try:
        if records:
            db.session.add_all(history for history, _ in records)
            db.session.flush()
            for history, item in records:
                item["history_id"] = history.id
            db.session.commit()
    except SQLAlchemyError:
        db.session.rollback()
        current_app.logger.exception("Could not save Jev history for image %s", image_id)
        return jsonify(error="Could not save the Jev result to history."), 500
    return jsonify(items=items) if batch else jsonify(items[0]["result"])


@jev_review_bp.post("/images/<int:image_id>/suggest")
def suggest_sku(image_id):
    data = request.get_json(silent=True)
    return suggest_boxes(image_id, [data.get("box") if isinstance(data, dict) else None])


@jev_review_bp.post("/images/<int:image_id>/suggest-batch")
def suggest_sku_batch(image_id):
    data = request.get_json(silent=True)
    return suggest_boxes(image_id, data.get("boxes") if isinstance(data, dict) else None, batch=True)


@jev_review_bp.get("/images/<int:image_id>/history")
def review_history(image_id):
    image = db.get_or_404(Image, image_id)
    project = db.get_or_404(Project, image.project_id)
    try:
        _, version = image_version_for(image, project)
    except OSError:
        version = None
    records = JevSuggestion.query.filter_by(image_id=image_id).order_by(JevSuggestion.id.desc()).all()
    return jsonify(items=[{
        "id": record.id,
        "source_class": record.source_class,
        "position": record.position,
        "result": record.result,
        "selected_barcode": record.selected_barcode,
        "selected_name": record.selected_name,
        "created_at": record.created_at.replace(tzinfo=record.created_at.tzinfo or timezone.utc).isoformat(),
        "image_matches": record.image_version == version,
    } for record in records])


@jev_review_bp.get("/images/<int:image_id>/history/<int:history_id>/crop")
def history_crop(image_id, history_id):
    record = JevSuggestion.query.filter_by(id=history_id, image_id=image_id).first_or_404()
    return send_file(io.BytesIO(record.crop), mimetype="image/jpeg", max_age=300)


def reference_preview(barcode, view, catalog, version):
    _, path, entries = catalog[barcode]
    if len(barcode) != 13 or not barcode.isascii() or not barcode.isdecimal():
        raise ValueError("Invalid reference barcode.")
    entry = entries[view]
    preview_path = (
        Path(current_app.instance_path) / "jev-reference-previews" / version / barcode / f"{view}.jpg"
    )
    if preview_path.is_file():
        return preview_path
    with zipfile.ZipFile(path) as archive, archive.open(entry) as original:
        with PillowImage.open(original) as image:
            preview = jpeg_bytes(image, max_side=440, min_side=0)
    try:
        utils.atomic_write_bytes(preview_path, preview)
    except OSError:
        if not preview_path.is_file():
            return io.BytesIO(preview)
    return preview_path


@jev_review_bp.get("/references/<string:barcode>/<int:view>")
def sku_reference(barcode, view):
    try:
        catalog, version = get_catalog()
        preview = reference_preview(barcode, view, catalog, version)
    except (IndexError, KeyError, OSError, ValueError, zipfile.BadZipFile):
        return jsonify(error="Reference image not found."), 404
    return send_file(preview, mimetype="image/jpeg", max_age=300)


@jev_review_bp.post("/images/<int:image_id>/classes")
def register_review_class(image_id):
    image = db.get_or_404(Image, image_id)
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="A barcode and reference version are required."), 400
    barcode = data.get("barcode")
    source = data.get("source")
    if not isinstance(barcode, str) or not isinstance(source, str):
        return jsonify(error="A barcode and source class are required."), 400
    try:
        catalog, version = get_catalog()
        if data.get("reference_version") != version:
            return jsonify(error="The reference catalog changed. Run review again."), 409
        if source not in SOURCE_GROUPS or barcode not in catalog:
            return jsonify(error="The SKU is outside the review catalog."), 422
        name = catalog[barcode][0]
        if not name.startswith(SOURCE_GROUPS[source] + " "):
            return jsonify(error="The SKU does not match the source class."), 422
        history_ids = data.get("history_ids", [])
        if not isinstance(history_ids, list) or any(type(item) is not int for item in history_ids):
            return jsonify(error="Invalid Jev history IDs."), 400
        history = JevSuggestion.query.filter(
            JevSuggestion.image_id == image_id,
            JevSuggestion.id.in_(history_ids),
            JevSuggestion.source_class == source,
        ).all() if history_ids else []
        if len(history) != len(set(history_ids)) or any(
            record.result["reference_version"] != version for record in history
        ):
            return jsonify(error="The selected history no longer matches this review."), 409
        return save_review_class(image.project_id, barcode, name, history, source)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile, SQLAlchemyError) as exc:
        db.session.rollback()
        current_app.logger.warning("Jev class registration failed for image %s (%s)", image_id, type(exc).__name__)
        return jsonify(error="The project catalog could not be saved."), 503


def save_review_class(project_id, barcode, sku_name, history, source=None):
    with REVIEW_CLASSES_LOCK:
        project = Project.query.filter_by(id=project_id).with_for_update().first_or_404()
        classes = get_class_names(project)
        if not classes or (source and source not in classes):
            return jsonify(error="The project classes changed. Reload the project."), 409
        class_name = sku_class_name(barcode, sku_name)
        if class_name not in classes:
            existing = [name for name in classes if name.startswith(f"{barcode} | ")]
            if len(existing) > 1:
                return jsonify(error="Several classes already use this barcode."), 409
            if existing:
                class_name = existing[0]
            else:
                classes.append(class_name)
                utils.save_classes(project, classes)
                if get_class_names(project) != classes:
                    return jsonify(error="The project class could not be saved."), 500
        for record in history:
            record.selected_barcode = barcode
            record.selected_name = sku_name
        db.session.commit()
    return jsonify(class_id=classes.index(class_name), classes=classes, class_name=class_name)


@jev_review_bp.post("/images/<int:image_id>/history/<int:history_id>/class")
def reuse_history_class(image_id, history_id):
    image = db.get_or_404(Image, image_id)
    record = JevSuggestion.query.filter_by(id=history_id, image_id=image_id).first_or_404()
    project = db.get_or_404(Project, image.project_id)
    try:
        _, version = image_version_for(image, project)
        if record.image_version != version:
            return jsonify(error="The source image changed since this result was saved."), 409
        barcode = record.selected_barcode or record.result["choice"]
        candidate = next((sku for sku in record.result["candidates"] if sku["barcode"] == barcode), None)
        if not candidate:
            return jsonify(error="This result has no SKU to reapply."), 422
        return save_review_class(project.id, barcode, record.selected_name or candidate["name"], [record])
    except (OSError, ValueError, SQLAlchemyError) as exc:
        db.session.rollback()
        current_app.logger.warning("Jev history reapply failed for image %s (%s)", image_id, type(exc).__name__)
        return jsonify(error="The historical SKU could not be loaded."), 503
