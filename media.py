"""Input media (a video or a single picture) and helpers to turn it into model input."""
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ._paths import UPLOAD_DIR

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".webm", ".mkv", ".m4v"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@dataclass
class MediaInput:
    kind: Literal["video", "image"]
    path: Path
    fps: float | None = None  # videos only; QuantiPhy annotates it per question


def kind_from_path(path):
    suffix = Path(path).suffix.lower()
    if suffix in VIDEO_EXTS:
        return "video"
    if suffix in IMAGE_EXTS:
        return "image"
    raise ValueError(f"Unsupported file type {suffix!r}; use one of {sorted(VIDEO_EXTS | IMAGE_EXTS)}")


def save_upload(name, data: bytes):
    """Write uploaded bytes to prototype/.uploads/<hash><ext> (once) and return the path."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(data).hexdigest()[:16]
    path = UPLOAD_DIR / f"{digest}{Path(name).suffix.lower()}"
    if not path.exists():
        path.write_bytes(data)
    return path


def probe_fps(path):
    """Average frame rate of a video file, or None if it can't be read."""
    try:
        import av

        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            rate = stream.average_rate or stream.guessed_rate
            return float(rate) if rate else None
    except Exception:
        return None


BROWSER_CODECS = {"h264", "vp8", "vp9", "av1"}
PREVIEW_DIR = UPLOAD_DIR.parent / ".preview"


def browser_playable(path):
    """Path to a copy of the video that browsers can play (for display only).

    QuantiPhy videos are MPEG-4 Part 2, which browsers can't decode, so those are re-encoded once
    to H.264 into prototype/.preview/. Models always read the original file.
    """
    import av

    path = Path(path)
    try:
        with av.open(str(path)) as src:
            if src.streams.video[0].codec_context.name in BROWSER_CODECS:
                return path
    except Exception:
        return path
    key = hashlib.sha1(f"{path.resolve()}|{path.stat().st_mtime_ns}".encode()).hexdigest()[:16]
    out_path = PREVIEW_DIR / f"{key}.mp4"
    if out_path.exists():
        return out_path
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + "_tmp.mp4")
    try:
        _transcode_h264(path, tmp)
    except Exception:
        tmp.unlink(missing_ok=True)
        return path  # show the original; the browser may only play its audio
    tmp.replace(out_path)
    return out_path


def _transcode_h264(src_path, dst_path):
    from fractions import Fraction

    import av

    with av.open(str(src_path)) as src, av.open(str(dst_path), "w") as dst:
        in_stream = src.streams.video[0]
        rate = in_stream.average_rate or Fraction(25)
        out_stream = dst.add_stream("libx264", rate=rate)
        out_stream.width = in_stream.codec_context.width // 2 * 2
        out_stream.height = in_stream.codec_context.height // 2 * 2
        out_stream.pix_fmt = "yuv420p"
        out_stream.codec_context.time_base = 1 / Fraction(rate)
        out_stream.options = {"preset": "veryfast", "crf": "23", "movflags": "+faststart"}
        for i, frame in enumerate(src.decode(in_stream)):
            frame = frame.reformat(width=out_stream.width, height=out_stream.height, format="yuv420p")
            frame.pts = i
            frame.time_base = out_stream.codec_context.time_base
            dst.mux(out_stream.encode(frame))
        dst.mux(out_stream.encode())


def image_as_video(path, num_frames=2, min_pixels=0, max_pixels=262144):
    """A still picture as a short 'video' in the same format qp.data.sample_video returns.

    Qwen-style video processors need an even number of frames (temporal patch of 2), so the
    picture is repeated `num_frames` times. Resizing goes through qwen_vl_utils exactly like videos.
    """
    from PIL import Image
    from qwen_vl_utils.vision_process import fetch_video

    image = Image.open(path).convert("RGB")
    video = fetch_video(
        {"video": [image] * num_frames, "min_pixels": min_pixels, "max_pixels": max_pixels},
        return_video_metadata=False,
    )
    if isinstance(video, tuple):  # some qwen_vl_utils versions always return extras
        video = video[0]
    metadata = {"fps": 1.0, "frames_indices": list(range(len(video))), "total_num_frames": len(video)}
    return video, metadata
