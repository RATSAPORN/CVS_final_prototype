"""Keep at most one model in memory, inside dedicated GPU memory.

Two things went wrong without this:
- Switching models left the previous one's tensors (and PyTorch's cached blocks) on the GPU, so
  every switch stacked another model on top.
- On Windows the NVIDIA driver lets a process allocate past the card's VRAM and quietly backs the
  excess with system RAM ("shared GPU memory"). Nothing fails, but RAM fills up and inference gets
  10-50x slower. Capping PyTorch at the free dedicated VRAM turns that into a clear out-of-memory
  error instead (same idea as physmeasure/physmeasure/gpu.py).
"""
import gc
import threading

from .models import build_model

VRAM_MARGIN_MB = 768  # left free for the CUDA context and allocations PyTorch doesn't track


def _torch_cuda():
    try:
        import torch
    except ImportError:
        return None
    return torch if torch.cuda.is_available() else None


def is_out_of_memory(exc):
    return type(exc).__name__ == "OutOfMemoryError" or "out of memory" in str(exc).lower()


class ModelSlot:
    """Holds one loaded model. Loading another unloads the current one first.

    One lock covers loading and answering, so two browser tabs never use the GPU at the same time.
    """

    def __init__(self):
        self.name = None
        self.model = None
        self.vram_cap_gb = None
        self._lock = threading.Lock()

    def load(self, name):
        with self._lock:
            return self._load(name)

    def answer(self, name, *args, **kwargs):
        with self._lock:
            model = self._load(name)
            try:
                return model.answer(*args, **kwargs)
            except Exception as exc:
                if is_out_of_memory(exc):
                    self._free_cache()
                raise

    def unload(self):
        with self._lock:
            self._unload()

    def gpu_status(self):
        """(reserved by this process, dedicated total) in GB, or None without a GPU."""
        torch = _torch_cuda()
        if torch is None:
            return None
        _, total = torch.cuda.mem_get_info()
        return torch.cuda.memory_reserved() / 1e9, total / 1e9

    # internals (call with the lock held)
    def _load(self, name):
        if self.name == name and self.model is not None:
            return self.model
        self._unload()
        self._cap_vram()
        self.model = build_model(name)
        self.name = name
        return self.model

    def _unload(self):
        self.model = None
        self.name = None
        self._free_cache()

    @staticmethod
    def _free_cache():
        gc.collect()  # HF models hold reference cycles; collect them before emptying the cache
        torch = _torch_cuda()
        if torch is not None:
            torch.cuda.empty_cache()

    def _cap_vram(self):
        """Limit PyTorch to the dedicated VRAM that is free right now (nothing of ours is loaded)."""
        torch = _torch_cuda()
        if torch is None:
            return
        free, total = torch.cuda.mem_get_info()
        budget = max(free - VRAM_MARGIN_MB * 2**20, 0.1 * total)
        torch.cuda.set_per_process_memory_fraction(min(budget / total, 1.0))
        self.vram_cap_gb = budget / 1e9
