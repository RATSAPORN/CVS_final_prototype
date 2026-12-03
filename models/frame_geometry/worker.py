"""Authenticated OWLv2 endpoint for a separate GPU machine."""

import json
import os
import secrets
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from fastapi import FastAPI, Form, Header, HTTPException, UploadFile
from fastapi.responses import Response

from .detections import MAX_MEDIA_BYTES, pack_detections

app = FastAPI()
_detector = None
_detector_lock = Lock()


def detect(path, queries):
    global _detector
    from .detect import OwlDetector, load_video_dets, run_video

    output = path.parent / "detections.npz"
    with _detector_lock:
        if _detector is None:
            _detector = OwlDetector()
        meta = run_video(_detector, str(path), queries, output)
    if not meta["ok"]:
        raise HTTPException(422, "No frames could be decoded.")
    return load_video_dets(output)


@app.post("/detect")
def detect_media(
    media: UploadFile,
    kind: str = Form(...),
    queries: str = Form(...),
    authorization: str = Header(""),
):
    token = os.environ.get("FRAME_GEOMETRY_TOKEN")
    if not token:
        raise HTTPException(503, "The detector token is not configured.")
    if not secrets.compare_digest(authorization.encode(), f"Bearer {token}".encode()):
        raise HTTPException(401, "Invalid detector token.")
    try:
        names = json.loads(queries)
    except json.JSONDecodeError:
        raise HTTPException(422, "Expected a JSON array of detector queries.") from None
    if (
        kind not in {"video", "image"} or not isinstance(names, list) or not 1 <= len(names) <= 32
        or any(not isinstance(name, str) or not name.strip() or len(name) > 200 for name in names)
    ):
        raise HTTPException(422, "Invalid media kind or detector queries.")

    with TemporaryDirectory(prefix="frame-geometry-") as directory:
        suffix = Path(media.filename or "").suffix
        path = Path(directory) / ("input" + suffix)
        size = 0
        with path.open("wb") as output:
            while chunk := media.file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_MEDIA_BYTES:
                    raise HTTPException(413, "Media exceeds the detector upload limit.")
                output.write(chunk)
        if not size:
            raise HTTPException(422, "No media was uploaded.")
        meta, detections = detect(path, names)
    return Response(pack_detections(meta, detections), media_type="application/octet-stream")
