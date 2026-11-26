"""
Inference service for the Math2LaTeX backend.

Handles:
- Loading model weights and vocabulary from checkpoint
- Rendering raw input strokes to image using the exact pipeline as training
- Single-instance concurrency control via threading.Semaphore
- Explicit mock mode (MOCK_MODEL=1 or missing checkpoint)
"""

import os
import sys
import gc
import threading
import logging
from typing import List, Tuple, Optional

# Add repo root to sys.path
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch
from PIL import Image

from model.math2latex import Math2LaTeX
from model.inference import LaTeXGenerator
from data.stroke_renderer import shift_to_origin, scale_to_height, compute_width, rasterize
from data.vocab import Vocabulary
from data.normalize_latex import normalize_latex
from backend.examples import EXAMPLES

logger = logging.getLogger(__name__)


class InferenceService:
    """Singleton inference service wrapping the trained Math2LaTeX model."""

    _instance = None
    _lock = threading.Lock()

    def __init__(self, checkpoint_path: Optional[str] = None):
        self.device = torch.device("cpu")
        concurrency = int(os.environ.get("CONCURRENT_WORKERS", "2"))
        self.semaphore = threading.Semaphore(concurrency)  # Protect CPU from thrashing while allowing concurrent requests
        self.model: Optional[Math2LaTeX] = None
        self.vocab: Optional[Vocabulary] = None
        self.checkpoint_path = checkpoint_path or os.environ.get("CHECKPOINT_PATH", "checkpoints/best.pt")
        self.is_mock: bool = False
        self._generators: dict = {}

        # Set PyTorch CPU threads
        n_threads = int(os.environ.get("TORCH_NUM_THREADS", "2"))
        torch.set_num_threads(n_threads)

        self._load()

    def _load(self) -> None:
        """Loads model checkpoint or falls back to mock mode."""
        if os.environ.get("MOCK_MODEL", "0") == "1":
            logger.warning("[MODE] MOCK_MODEL=1 set in environment. Running in MOCK MODE.")
            self.is_mock = True
            return

        if not os.path.isfile(self.checkpoint_path):
            logger.warning(
                f"[MODE] No checkpoint found at '{self.checkpoint_path}'. "
                "Running in MOCK MODE until model is trained."
            )
            self.is_mock = True
            return

        try:
            logger.info(f"Loading checkpoint from {self.checkpoint_path}...")
            ckpt = torch.load(self.checkpoint_path, map_location=self.device)

            if "config" not in ckpt:
                raise KeyError("Checkpoint missing embedded 'config'.")

            # Load vocabulary embedded in checkpoint or from data/cached
            if "vocab" in ckpt:
                self.vocab = ckpt["vocab"]
            else:
                vocab_path = os.path.join(REPO_ROOT, "data", "cached", "vocab.json")
                if not os.path.exists(vocab_path):
                    raise FileNotFoundError(f"Vocabulary not found in checkpoint or at {vocab_path}")
                self.vocab = Vocabulary.load(vocab_path)

            self.model = Math2LaTeX.from_config(ckpt["config"], vocab_size=len(self.vocab)).to(self.device)
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.model.eval()
            self._generators.clear()
            self.is_mock = False
            logger.info(f"Successfully loaded Math2LaTeX model (vocab_size={len(self.vocab)}) on {self.device}.")

        except Exception as e:
            logger.error(f"Failed to load checkpoint: {e}. Falling back to MOCK MODE.")
            self.is_mock = True

    def strokes_to_tensor(
        self,
        raw_strokes: List[List[List[float]]],
        height: int = 128,
        line_frac: float = 0.02,
        pad: int = 8,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Converts raw canvas strokes to (1, 1, H, W) normalized tensor and width."""
        np_strokes = [np.array(s, dtype=np.float32) for s in raw_strokes]

        # Shift to origin & scale to target height
        shifted = shift_to_origin(np_strokes)
        scaled = scale_to_height(shifted, target_height=height)

        # Compute width & rasterize
        w = compute_width(scaled)
        img_np = rasterize(
            scaled,
            height=height,
            width=w,
            line_px=line_frac * height,
            pad=pad,
        )

        # Convert to tensor normalized [0, 1]
        try:
            img_tensor = torch.from_numpy(img_np).float().unsqueeze(0).unsqueeze(0) / 255.0
        except RuntimeError:
            # Resilient fallback: converts raw byte buffer if PyTorch C-API rejects NumPy 2.x ABI
            t = torch.frombuffer(bytearray(img_np.tobytes()), dtype=torch.uint8).reshape(img_np.shape).float()
            img_tensor = t.unsqueeze(0).unsqueeze(0) / 255.0

        width_tensor = torch.tensor([img_tensor.shape[3]], dtype=torch.long)
        return img_tensor, width_tensor

    def _get_generator(self, beam_size: int = 1) -> LaTeXGenerator:
        """Retrieves or creates a cached LaTeXGenerator instance for the specified beam size."""
        if beam_size not in self._generators:
            self._generators[beam_size] = LaTeXGenerator(
                model=self.model,
                vocab=self.vocab,
                beam_size=beam_size,
                max_decode_len=200,
            )
        return self._generators[beam_size]

    def predict_strokes(
        self,
        raw_strokes: List[List[List[float]]],
        beam_size: int = 1,
    ) -> Tuple[str, bool]:
        """Runs prediction on raw stroke coordinates.

        Returns:
            Tuple of (latex_string, is_mock_boolean).
        """
        if self.is_mock or self.model is None or self.vocab is None:
            # Deterministic mock response based on stroke count
            num_strokes = len(raw_strokes)
            if num_strokes <= 2:
                mock_latex = "x"
            elif num_strokes <= 4:
                mock_latex = "x + 1"
            elif num_strokes <= 7:
                mock_latex = "\\frac{a}{b}"
            else:
                mock_latex = "E = m c^{2}"
            return mock_latex, True

        # Synchronous inference wrapped with Semaphore to prevent CPU thrashing
        with self.semaphore, torch.inference_mode():
            img_tensor, width_tensor = self.strokes_to_tensor(raw_strokes)
            img_tensor = img_tensor.to(self.device)
            width_tensor = width_tensor.to(self.device)

            generator = self._get_generator(beam_size=beam_size)
            predictions = generator.generate(img_tensor, widths=width_tensor)
            raw_latex = predictions[0] if predictions else ""
            latex = normalize_latex(raw_latex)

            # Clean memory immediately
            del img_tensor, width_tensor
            gc.collect()

            return latex, False


# Global service instance
_service_instance: Optional[InferenceService] = None

def get_service() -> InferenceService:
    global _service_instance
    if _service_instance is None:
        _service_instance = InferenceService()
    return _service_instance