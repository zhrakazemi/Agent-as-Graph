"""Run a pinned all-MiniLM-L6-v2 encoder locally, using CPU inference."""

import hashlib
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray
from tokenizers import Tokenizer

REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
BASE = f"https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/{REVISION}"
FILES = {
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    "onnx/model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
}


def sha256(file: Path) -> str:
    """Return a file's SHA-256 digest without loading it into memory."""
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_files(directory: Path, *, download: bool = False) -> None:
    """Verify local model assets or explicitly download their pinned revisions.

    Parameters
    ----------
    directory : Path
        Directory containing tokenizer.json and model.onnx.
    download : bool, optional
        Allow HTTPS only for missing files. Inference never sets this flag.
    """
    for remote, expected in FILES.items():
        path = directory / Path(remote).name
        if not path.exists() and download:
            directory.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(".part")
            with urlopen(f"{BASE}/{remote}", timeout=240) as response, partial.open("wb") as file:
                copyfileobj(response, file)
            if sha256(partial) != expected:
                raise ValueError(f"Bad download: {remote}")
            partial.replace(path)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; run aag download first")
        if sha256(path) != expected:
            raise ValueError(f"Unexpected digest for {path}")


class MiniLM:
    """Encode short texts with attention-masked mean pooling and L2 normalization."""

    def __init__(self, directory: Path) -> None:
        """Load verified model and tokenizer with a 256 word-piece limit."""
        model_files(directory)
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(
            str(directory / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
        )

    def encode(self, texts: list[str], batch_size: int = 16) -> NDArray[np.float32]:
        """Produce unit vectors for dot-product retrieval.

        Parameters
        ----------
        texts : list of str
            Node descriptions or user queries.
        batch_size : int, optional
            Maximum number of sequences padded together.

        Returns
        -------
        numpy.ndarray
            Array of shape (number of texts, 384) in input order.
        """
        if not texts or batch_size < 1:
            raise ValueError("Provide texts and a positive batch size")
        result = []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenizer.encode_batch(texts[start : start + batch_size])
            mask = np.array([b.attention_mask for b in batch], dtype=np.int64)
            inputs = {
                "input_ids": np.array([b.ids for b in batch], dtype=np.int64),
                "token_type_ids": np.zeros_like(mask),
                "attention_mask": mask,
            }
            hidden = self.session.run(["last_hidden_state"], inputs)[0]
            weights = mask.astype(np.float32)[..., None]
            pooled = (hidden * weights).sum(axis=1) / weights.sum(axis=1)
            vectors = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
            if not np.isfinite(vectors).all():
                raise ValueError("Non-finite embedding")
            result.append(vectors)
        return np.vstack(result)
