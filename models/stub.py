"""A model with no ML in it, for testing the app end to end and as a template."""
import re

from . import Answer, PhysicsQAModel, guess_unit, register

_NUMBER_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


@register("stub")
class StubModel(PhysicsQAModel):
    """Stub: echoes the first number in the prior (no GPU, instant)."""

    def answer(self, media, prior, question, depth_info=""):
        numbers = _NUMBER_RE.findall(prior or "")
        value = float(numbers[0]) if numbers else 1.0
        unit = guess_unit(prior) or ""
        text = f"[stub] {value:g} {unit}".strip()
        return Answer(
            value=value,
            unit=unit or None,
            raw_text=text,
            extra={"media": f"{media.kind}: {media.path.name}", "fps": media.fps},
        )
