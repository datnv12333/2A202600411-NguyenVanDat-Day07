from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path

LOCAL_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_PROVIDER_ENV = "EMBEDDING_PROVIDER"


class MockEmbedder:
    """Deterministic embedding backend used by tests and default classroom runs."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self.embedding_dim = dim
        self._backend_name = "mock embeddings fallback"

    def __call__(self, text: str) -> list[float]:
        digest = hashlib.md5(text.encode()).hexdigest()
        seed = int(digest, 16)
        vector = []
        for _ in range(self.dim):
            seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
            vector.append((seed / 0xFFFFFFFF) * 2 - 1)
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


class LocalEmbedder:
    """Local embedder (Sentence Transformers if available, otherwise Transformers)."""

    def __init__(self, model_name: str = LOCAL_EMBEDDING_MODEL) -> None:
        self.device = None
        self.dtype = None
        self.model_name = model_name
        self._backend_name = model_name
        self.embedding_dim = None
        self._st_model = None
        self._hf_model = None
        self._hf_tokenizer = None
        self._hf_device = None

        try:
            import torch

            if torch.cuda.is_available():
                self.device = "cuda"
                self.dtype = torch.bfloat16
            elif torch.backends.mps.is_available():
                self.device = "mps"
                self.dtype = torch.float32
            else:
                self.device = "cpu"
                self.dtype = torch.float32
        except Exception:
            self.device = "cpu"
            self.dtype = None

        try:
            from sentence_transformers import SentenceTransformer

            trust_remote_code = bool(model_name.startswith("Qwen/"))
            model_kwargs = {}
            if self.dtype is not None:
                model_kwargs["dtype"] = self.dtype
                model_kwargs["attn_implementation"] = "sdpa"

            tokenizer_kwargs = {"padding_side": "left", "model_max_length": 1024}

            self._st_model = SentenceTransformer(
                model_name,
                device=self.device,
                model_kwargs=model_kwargs or None,
                tokenizer_kwargs=tokenizer_kwargs,
                trust_remote_code=trust_remote_code,
                backend="torch",
            )
            try:
                self.embedding_dim = int(self._st_model.get_sentence_embedding_dimension())
            except Exception:
                self.embedding_dim = None
            return
        except Exception:
            pass

        try:
            import torch
            from transformers import AutoModel, AutoTokenizer

            trust_remote_code = bool(model_name.startswith("Qwen/"))
            self._hf_tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
            self._hf_model = AutoModel.from_pretrained(
                model_name,
                trust_remote_code=trust_remote_code,
                torch_dtype=self.dtype if self.dtype is not None else None,
            )
            self._hf_model.eval()

            if torch.cuda.is_available():
                self._hf_device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self._hf_device = torch.device("mps")
            else:
                self._hf_device = torch.device("cpu")
            self._hf_model.to(self._hf_device)
            try:
                self.embedding_dim = int(getattr(self._hf_model.config, "hidden_size"))
            except Exception:
                self.embedding_dim = None
        except Exception as exc:
            raise RuntimeError(
                "LocalEmbedder requires either sentence-transformers or transformers+torch installed."
            ) from exc

    def __call__(self, text: str) -> list[float]:
        if self._st_model is not None:
            embedding = self._st_model.encode(text, normalize_embeddings=True, precision="float32")
            if hasattr(embedding, "tolist"):
                return embedding.tolist()
            return [float(value) for value in embedding]

        if self._hf_model is None or self._hf_tokenizer is None or self._hf_device is None:
            raise RuntimeError("LocalEmbedder is not initialized.")

        import torch

        inputs = self._hf_tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=1024,
            return_tensors="pt",
        )
        inputs = {key: value.to(self._hf_device) for key, value in inputs.items()}

        with torch.no_grad():
            outputs = self._hf_model(**inputs)

        if hasattr(outputs, "sentence_embedding") and outputs.sentence_embedding is not None:
            embedding = outputs.sentence_embedding
        else:
            last_hidden = outputs.last_hidden_state
            attention_mask = inputs.get("attention_mask")
            if attention_mask is None:
                embedding = last_hidden.mean(dim=1)
            else:
                mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
                summed = (last_hidden * mask).sum(dim=1)
                counts = mask.sum(dim=1).clamp(min=1.0)
                embedding = summed / counts

        embedding = torch.nn.functional.normalize(embedding, p=2, dim=-1)
        return [float(value) for value in embedding[0].detach().cpu().tolist()]

    def embed_many(self, texts: list[str], batch_size: int = 128) -> list[list[float]]:
        if not texts:
            return []
        if self._st_model is not None:
            embeddings = self._st_model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
                precision="float32",
            )
            if hasattr(embeddings, "tolist"):
                return embeddings.tolist()
            return [[float(value) for value in row] for row in embeddings]

        if self._hf_model is None or self._hf_tokenizer is None or self._hf_device is None:
            raise RuntimeError("LocalEmbedder is not initialized.")

        import torch

        outputs: list[list[float]] = []
        for start in range(0, len(texts), max(1, int(batch_size))):
            batch = texts[start : start + max(1, int(batch_size))]
            inputs = self._hf_tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            inputs = {key: value.to(self._hf_device) for key, value in inputs.items()}

            with torch.no_grad():
                model_out = self._hf_model(**inputs)

            if hasattr(model_out, "sentence_embedding") and model_out.sentence_embedding is not None:
                emb = model_out.sentence_embedding
            else:
                last_hidden = model_out.last_hidden_state
                attention_mask = inputs.get("attention_mask")
                if attention_mask is None:
                    emb = last_hidden.mean(dim=1)
                else:
                    mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
                    summed = (last_hidden * mask).sum(dim=1)
                    counts = mask.sum(dim=1).clamp(min=1.0)
                    emb = summed / counts

            emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
            outputs.extend([[float(value) for value in row] for row in emb.detach().cpu().tolist()])
        return outputs


class OpenAIEmbedder:
    """OpenAI embeddings API-backed embedder."""

    def __init__(self, model_name: str = OPENAI_EMBEDDING_MODEL) -> None:
        from openai import OpenAI

        _load_env_file_if_present()
        self.model_name = model_name
        self._backend_name = model_name
        self.embedding_dim = self._infer_dim(model_name)
        self.client = OpenAI()

    def __call__(self, text: str) -> list[float]:
        response = self.client.embeddings.create(model=self.model_name, input=text)
        return [float(value) for value in response.data[0].embedding]

    @staticmethod
    def _infer_dim(model_name: str) -> int | None:
        dims = {
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072,
            "text-embedding-ada-002": 1536,
        }
        return dims.get(model_name)


def _load_env_file_if_present() -> None:
    if os.getenv("OPENAI_API_KEY"):
        return

    env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.exists() or not env_path.is_file():
        return

    try:
        raw = env_path.read_text(encoding="utf-8")
    except Exception:
        return

    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key:
            os.environ.setdefault(key, value)


_mock_embed = MockEmbedder()
