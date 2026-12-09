# Physics QA prototype

> **Just want to try it?** See [DEMO.md](DEMO.md) for simple setup steps.

A Streamlit app that answers a physics question about a **video or picture**, given a **prior**
(a known physical quantity in the scene). It is the QuantiPhy task, shown one question at a time.

- **Input**: a QuantiPhy validation question picked in the UI (video, prior, depth info, question
  are pre-filled and editable), or your own uploaded video / picture with your own prior and question.
- **Output**: the model's numeric answer and unit, its raw reply and the prompt it saw. For
  validation questions it also shows the ground truth and MRA (same formula as `QuantiPhy/evaluator.py`).

## Folder layout

The app expects a `QuantiPhy` folder **next to** `prototype` (paths are set in `_paths.py`):

```
CVS_final_project/
├── prototype/        ← this repo
└── QuantiPhy/
    ├── qp/           ← code the app imports (backends, data, prompting)
    ├── configs/      ← one YAML per qp:* model (Qwen3.5-4B, Code-as-World 4B/9B, ...)
    ├── quantiphy_validation.csv
    └── data/validation/   ← validation videos (downloaded from Hugging Face by the app)
```

`qp/` and `configs/` are **not** in the public QuantiPhy repo, so cloning it is not enough.
Copy those folders from a teammate's checkout.

What works without it:

| `QuantiPhy/` folder                   | Models in the dropdown          | Inputs                                 |
| ------------------------------------- | ------------------------------- | -------------------------------------- |
| Missing                               | `stub`, `Frame geometry`        | Upload my own                          |
| Present with `qp/` and `configs/`     | the above + every `qp:<name>`   | Upload my own + QuantiPhy validation   |

If the Qwen / Code-as-World models are missing from the dropdown, `QuantiPhy/configs/` was
not found. The app hides those models without showing an error. Running them also needs the
`quantiphy` conda env (torch, transformers, qwen-vl-utils, ...) and an NVIDIA GPU.

## Run

From `CVS_final_project/`, in the `quantiphy` conda env (which already has torch, transformers ≥ 5.11,
qwen-vl-utils, PyAV, ...):

```powershell
conda activate quantiphy
pip install -r prototype/requirements.txt
streamlit run prototype/app.py
```

QuantiPhy videos are MPEG-4 Part 2, which browsers can't play. For display only, the app re-encodes
them once to H.264 in `prototype/.preview/`. Models always read the original file.

## Models

The model dropdown lists everything registered in `prototype/models/`:

| Name               | What it is                                                                                                                                       |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| `Frame geometry` | Automatically identifies objects named in the question and prior, then measures them from frame detections and applies the physical scale.       |
| `stub`           | No ML: echoes the first number in the prior. For testing the UI and as a template.                                                               |
| `qp:<name>`      | One per `QuantiPhy/configs/*.yaml` (Qwen3.5-4B, Code-as-World 4B/9B, ...), run through `qp.backends`. Add a YAML there and it shows up here. |

Pictures are fed to video models as a 2-frame clip of the same image (Qwen's video processor needs
an even number of frames), with a note in the prompt that it is a still image.

## Frame geometry without local model weights

Clone this repository into a folder named `prototype`. From its parent, use Python 3.10 or newer:

```sh
python -m pip install -r prototype/requirements.txt
python -m streamlit run prototype/app.py
```

Select **Frame geometry**, provide the same video, prior and question as in QuantiPhy,
and add depth information where available. The parser automatically identifies the query
objects and quantity. Supported geometry includes object extent, distance, displacement,
path length, speed, acceleration and orbital extent when the required tracks and prior
can be measured. The Details section identifies any fallback and shows the measurements
and calibration. Existing `qp:*` options are still discovered from the sibling
`QuantiPhy/configs` directory when present.

The app can replay a detection cache through `FRAME_GEOMETRY_CACHE`. With a remote
detector configured, successful responses are saved there and keyed by media content
and the ordered queries from that question. Renaming a media file does not change its cache key. For an uncached upload, the configured worker receives
the original media and only this question's object queries.

Run the worker from the checkout's parent **on a separate CUDA machine**:

```sh
python -m pip install -r prototype/requirements-geometry-worker.txt
# Set FRAME_GEOMETRY_TOKEN to a shared secret on the worker and the app.
python -m uvicorn prototype.models.frame_geometry.worker:app --host 127.0.0.1 --port 8000
```

On the app machine, set `FRAME_GEOMETRY_URL` to the worker's HTTPS `/detect` address,
or use `http://127.0.0.1:8000/detect` over an SSH tunnel. Start the app with the
same `FRAME_GEOMETRY_TOKEN`. The worker loads the pinned OWLv2 model on the first
detection request. Model weights are required only in the worker environment.

The detector, parser and geometric solver are adapted from
[quantiphy-geo-vlm](https://github.com/kuotunyu/quantiphy-geo-vlm/tree/f71a046b61f6e396bf4066f4567e571eaad8593a/methods/geometry),
with its MIT notice in [models/frame_geometry/LICENSE](models/frame_geometry/LICENSE).
The added 2D visibility filter uses the earlier validation experiment's edge-contact and
box-width checks. It filters speed and acceleration target tracks while preserving prior
calibration and explicitly requested times. When it applies to an untimed question, the
Details section shows the retained time interval. The app measures the supplied media,
so replaying a segmented clip requires that clip and its own detections.

From the checkout's parent, run the model-free smoke tests with:

```sh
python -m unittest discover -s prototype/tests -v
```

### Adding a model

```python
# prototype/models/my_model.py
from . import Answer, PhysicsQAModel, register

@register("my_model")
class MyModel(PhysicsQAModel):
    """One-line description shown in the sidebar."""

    def __init__(self):
        ...  # load weights here; called once, when the model is first used

    def answer(self, media, prior, question, depth_info=""):
        # media.kind is "video" or "image", media.path is the file, media.fps the frame rate
        return Answer(value=3.2, unit="m", raw_text="3.2 m", extra={"anything": "shown in Details"})
```

Then add `from . import my_model` at the bottom of `prototype/models/__init__.py`.

## Use without the UI

```python
from prototype.models import build_model
from prototype.media import MediaInput
from pathlib import Path

model = build_model("stub")
ans = model.answer(MediaInput("video", Path("QuantiPhy/data/validation/validation_videos/internet_0004.mp4"), 25),
                   prior="ruler calibre = 1 cm", question="What is the length of the wood block in cm?")
print(ans.value, ans.unit, ans.raw_text)
```
