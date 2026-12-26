"""multilingual-e5-small on the CPU through onnxruntime. Downloaded once, checked by hash, then offline."""
from __future__ import annotations

import hashlib
import os
import threading
import urllib.request
from pathlib import Path

import numpy as np

REPO = "https://huggingface.co/intfloat/multilingual-e5-small/resolve/614241f622f53c4eeff9890bdc4f31cfecc418b3/onnx/"
FILES = {
    "model.onnx": ("model.onnx", "ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665"),
    "words.model": ("sentencepiece.bpe.model", "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865"),
}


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
    options = _options(1)
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    options.optimized_model_filepath = str(folder / "graph.part")
    options.add_session_config_entry("session.optimized_model_external_initializers_file_name", "weights.bin")
    options.add_session_config_entry("session.optimized_model_external_initializers_min_size_in_bytes", "1024")
    ort.InferenceSession(str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"])
    (folder / "graph.part").replace(folder / "graph.onnx")
    (folder / "model.onnx").unlink()


class Embedder:
    def __init__(self, folder: Path, threads: int = 2) -> None:
        self.folder, self.threads = Path(folder), threads
        self._lock, self._session, self._words = threading.Lock(), None, None

    def ready(self) -> bool:
        return self._session is not None

    def load(self) -> None:
        with self._lock:
            if self._session is not None:
                return
            import onnxruntime as ort
            import sentencepiece

            prepare(self.folder)
            self._words = sentencepiece.SentencePieceProcessor(model_file=str(self.folder / "words.model"))
            session = ort.InferenceSession(str(self.folder / "graph.onnx"), _options(self.threads), providers=["CPUExecutionProvider"])
            self._inputs = {i.name for i in session.get_inputs()}
            self._session = session

    def _ids(self, text: str) -> list[int]:
        """XLM-R numbering: 0 opens, 2 closes, 3 is unknown, the pieces are shifted by one."""
        return [0] + [i + 1 if i else 3 for i in self._words.encode(text.strip()[:20000])][:510] + [2]

    def _embed(self, texts: list[str]) -> np.ndarray:
        self.load()
        enc = [self._ids(t) for t in texts]
        out = np.zeros((len(texts), 384), np.float32)
        order = sorted(range(len(texts)), key=lambda n: len(enc[n]))
        for part in (order[i:i + 16] for i in range(0, len(order), 16)):  # similar lengths together: less padding
            width = max(len(enc[n]) for n in part)
            ids = np.full((len(part), width), 1, np.int64)
            mask = np.zeros_like(ids)
            for row, n in enumerate(part):
                ids[row, :len(enc[n])], mask[row, :len(enc[n])] = enc[n], 1
            feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
            hidden = self._session.run(None, {k: v for k, v in feed.items() if k in self._inputs})[0]
            mean = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
            out[part] = mean / np.linalg.norm(mean, axis=1, keepdims=True)
        return out

    def passages(self, texts: list[str]) -> np.ndarray:
        return self._embed(["passage: " + t for t in texts])

    def query(self, text: str) -> np.ndarray:
        return self._embed(["query: " + text])[0]
