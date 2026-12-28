"""multilingual-e5-small on the CPU through onnxruntime. Downloaded once, checked by hash, then offline."""
from __future__ import annotations

import hashlib
import os
import shutil
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

REPO = "https://huggingface.co/intfloat/multilingual-e5-small/resolve/614241f622f53c4eeff9890bdc4f31cfecc418b3/onnx/"
FILES = {
    "model.onnx": ("model.onnx", "ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665"),
    "words.model": ("sentencepiece.bpe.model", "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865"),
}


AGAIN = 600  # seconds to leave the network alone after a failed download


def download(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, (remote, sha) in FILES.items():
        if (folder / name).exists():
            continue  # only complete, checked files get their final name
        part = folder / f"{name}.{os.getpid()}.part"
        digest = hashlib.sha256()
        try:
            with urllib.request.urlopen(REPO + remote, timeout=60) as src, open(part, "wb") as out:
                while chunk := src.read(1 << 20):
                    digest.update(chunk)
                    out.write(chunk)
            if digest.hexdigest() != sha:
                raise RuntimeError(f"{name}: the downloaded file does not match its checksum")
            part.replace(folder / name)
        finally:
            part.unlink(missing_ok=True)


def _options(threads: int):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
    options.enable_cpu_mem_arena = False  # long-lived process: give memory back between batches
    return options


def prepare(folder: Path) -> None:
    """Download, then store the weights as a plain file next to the graph. Mapped from disk, the model takes about
    200 MB of memory instead of 1.2 GB, with the same numbers out."""
    if (folder / "graph.onnx").exists():
        return
    import onnxruntime as ort

    download(folder)
    mine = folder / f"{os.getpid()}.part"  # another Hermes process may be doing the same, or already reading the result
    mine.mkdir(exist_ok=True)
    try:
        options = _options(1)
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        options.optimized_model_filepath = str(mine / "graph.onnx")
        options.add_session_config_entry("session.optimized_model_external_initializers_file_name", "weights.bin")
        options.add_session_config_entry("session.optimized_model_external_initializers_min_size_in_bytes", "1024")
        ort.InferenceSession(str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"])
        for name in ("weights.bin", "graph.onnx"):  # the graph last: it is what says the model is ready
            (mine / name).replace(folder / name)
        (folder / "model.onnx").unlink(missing_ok=True)
    finally:
        shutil.rmtree(mine, ignore_errors=True)


class Embedder:
    def __init__(self, folder: Path, threads: int = 2) -> None:
        self.folder, self.threads = Path(folder), threads
        self._lock, self._session, self._words = threading.Lock(), None, None
        self.again = 0.0  # after a failure, when to try next

    def ready(self) -> bool:
        return self._session is not None

    def load(self) -> None:
        with self._lock:
            if self._session is not None:
                return
            import onnxruntime as ort
            import sentencepiece

            self.again = time.monotonic() + AGAIN
            prepare(self.folder)
            self._words = sentencepiece.SentencePieceProcessor(model_file=str(self.folder / "words.model"))
            session = ort.InferenceSession(str(self.folder / "graph.onnx"), _options(self.threads), providers=["CPUExecutionProvider"])
            self._inputs = {i.name for i in session.get_inputs()}
            self._session, self.again = session, 0.0

    def _ids(self, text: str) -> list[int]:
        """XLM-R numbering: 0 opens, 2 closes, 3 is unknown, the pieces are shifted by one."""
        return [0] + [i + 1 if i else 3 for i in self._words.encode(text.strip()[:20000])][:510] + [2]

    def _embed(self, texts: list[str]) -> np.ndarray:
        self.load()
        out = np.zeros((len(texts), 384), np.float32)
        for n, text in enumerate(texts):  # one at a time: as fast as batches on a CPU, and a fifth of the memory
            ids = np.array([self._ids(text)], np.int64)
            feed = {"input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids)}
            mean = self._session.run(None, {k: v for k, v in feed.items() if k in self._inputs})[0][0].mean(0)
            out[n] = mean / np.linalg.norm(mean)
        return out

    def passages(self, texts: list[str]) -> np.ndarray:
        return self._embed(["passage: " + t for t in texts])

    def query(self, text: str) -> np.ndarray:
        return self._embed(["query: " + text])[0]
