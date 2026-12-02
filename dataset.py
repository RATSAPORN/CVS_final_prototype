"""QuantiPhy validation split: questions, local videos and the MRA score."""
import math

from ._paths import QUANTIPHY_ROOT

VALIDATION_VIDEO_DIR = QUANTIPHY_ROOT / "data" / "validation"
MRA_THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]  # as in QuantiPhy/evaluator.py


def load_validation():
    """One row per validation question: id, video_id, ..., question, prior, depth_info,
    ground_truth_posterior (see qp.data.load_questions)."""
    from qp.data import load_questions

    return load_questions("validation")


def local_validation_videos():
    """{video_id: path} for validation videos already on disk (names can have stray spaces)."""
    return {p.stem.strip(): p for p in VALIDATION_VIDEO_DIR.rglob("*.mp4")}


def download_validation_videos():
    from qp.data import ensure_videos

    return ensure_videos("validation")


def mra(pred, gt):
    """Mean relative accuracy for one question, same formula as QuantiPhy/evaluator.py."""
    if pred is None or gt is None or math.isnan(pred) or math.isnan(gt) or gt == 0:
        return math.nan
    rel_err = abs(abs(pred) - gt) / gt  # the evaluator scores abs() of parsed values
    return sum(rel_err < 1 - theta for theta in MRA_THRESHOLDS) / len(MRA_THRESHOLDS)
