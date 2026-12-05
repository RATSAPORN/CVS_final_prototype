# Demo guide (for testers)

Thanks for trying this! It's a small web app: you give it a **video or picture**, one
**known fact** about the scene (the "prior", e.g. *the boat is 3.62 m long*), and a
**question** (e.g. *how wide is the pier?*). The selected model answers with a number.

You only need **Part 1**. Part 2 is optional and needs a GPU.

---

## Part 1: Quick start (any PC, no GPU)

You need **Python 3.10–3.12** and **git**.

**1. Download the project.** The folder **must** be named `prototype`.

```powershell
mkdir physics-demo
cd physics-demo
git clone https://github.com/kan15051/CVS_final_prototype prototype
```

**2. (Optional) Make a clean Python environment.**

```powershell
python -m venv .venv
.venv\Scripts\activate
```

On macOS/Linux, use `source .venv/bin/activate` instead.

**3. Install the dependencies.** Stay in the `physics-demo` folder, not inside `prototype`.

```powershell
python -m pip install -r prototype/requirements.txt
```

**4. Start the app.**

```powershell
python -m streamlit run prototype/app.py
```

Your browser opens at <http://localhost:8501>. If it doesn't, open that address yourself.
Press `Ctrl+C` in the terminal to stop the app.

### Try it

1. In the left sidebar, set **Model** to `stub`.
2. Set **Input** to `Upload my own` and upload any short video (`.mp4`, `.mov`, …) or a photo.
3. Fill in the fields, for example:
   - Prior: `length of boat = 3.62 m`
   - Question: `What is the width of the pier in meters?`
4. Click **Answer**. The answer, its latency and a raw-output panel appear below.

> `stub` is a dummy model with no AI. It just repeats the first number in the prior.
> It's there so you can test the app's flow and layout without a GPU. A "wrong" answer from it is expected.

---

## Part 2: Real models (optional, needs an NVIDIA GPU)

| Model in the dropdown | What it needs |
|---|---|
| `qp:...` (Qwen, Code-as-World) | A `QuantiPhy` folder **next to** `prototype`, plus a GPU. Ask me for this folder: the public QuantiPhy repo doesn't include the `qp/` and `configs/` parts the app uses. Install its Python environment, then run the same start command as in Part 1. |
| `Frame geometry` | A separate GPU "detector worker". See *Frame geometry without local model weights* in [README.md](README.md). |

With the `QuantiPhy` folder in place, the sidebar also offers **Input → QuantiPhy validation**.
It lets you pick benchmark questions and shows the **ground truth** and a score (**MRA**, from 0 to 1, where higher is better).
If no videos are found, click **Download validation videos from Hugging Face**.

Folder layout for Part 2:

```
physics-demo/
├── prototype/    ← this repo
└── QuantiPhy/    ← from me
```

---

## Messages you may see (these are normal)

| Message | Why |
|---|---|
| `ValueError: No cached detections for this video and question...` | You picked **Frame geometry** without its GPU worker. Switch to `stub`. |
| `qp:...` models are missing from the dropdown | There's no `QuantiPhy` folder next to `prototype`. |
| `ModuleNotFoundError: No module named 'prototype'` | The cloned folder isn't named `prototype`. Rename it, or clone again with `prototype` at the end. |
| `No such file or directory: 'prototype/requirements.txt'` | You're inside the `prototype` folder. Run `cd ..` first. |
| `stub` answer doesn't match the question | Expected (see the note above). |

---

## Feedback I'd love

- **Setup:** Did the steps work as written? Where did you get stuck, and how long did it take?
- **First look:** Without reading this guide, was it clear what to do on the page?
- **Inputs:** Were *prior*, *depth info* and *question* easy to understand? Were the examples helpful?
- **Results:** Was the output (answer, model output, details) easy to read?
- **Bugs:** Please send a screenshot plus the text from the red error box (click **Traceback**).
- **Anything else:** What's confusing, what's missing, and what you'd change first.
