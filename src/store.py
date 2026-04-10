from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from .chunking import _dot, compute_similarity
from .embeddings import _mock_embed
from .models import Document


class EmbeddingStore:
    """
    A vector store for text chunks.

    Tries to use ChromaDB if available; falls back to an in-memory store.
    The embedding_fn parameter allows injection of mock embeddings for tests.
    """

    def __init__(
        self,
        collection_name: str = "documents",
        embedding_fn: Callable[[str], list[float]] | None = None,
        persist_directory: str | Path | None = None,
    ) -> None:
        self._embedding_fn = embedding_fn or _mock_embed
        self._collection_name = collection_name
        self._use_chroma = False
        self._store: list[dict[str, Any]] = []
        self._collection = None
        self._next_index = 0
        self._persist_directory = Path(persist_directory).expanduser().resolve() if persist_directory else None

        if self._persist_directory:
            try:
                import chromadb

                client = chromadb.PersistentClient(path=str(self._persist_directory))
                self._collection = client.get_or_create_collection(name=self._collection_name)
                self._use_chroma = True
                try:
                    self._next_index = int(self._collection.count())
                except Exception:
                    self._next_index = 0

                if self._next_index > 0:
                    stored_dim = None
                    try:
                        got = self._collection.get(include=["embeddings"], limit=1)
                        embeddings = got.get("embeddings")
                        if embeddings:
                            stored_dim = len(embeddings[0])
                    except Exception:
                        stored_dim = None

                    if stored_dim is not None:
                        embedder_dim = getattr(self._embedding_fn, "embedding_dim", None)
                        if embedder_dim is None:
                            embedder_dim = getattr(self._embedding_fn, "dim", None)
                        if embedder_dim is not None and stored_dim != int(embedder_dim):
                            raise ValueError(
                                f"Embedding dimension mismatch for collection '{self._collection_name}': "
                                f"stored_dim={stored_dim} vs embedder_dim={int(embedder_dim)}. "
                                "Use a different collection_name or rebuild the collection."
                            )
            except Exception:
                self._use_chroma = False
                self._collection = None

    def _make_record(self, doc: Document) -> dict[str, Any]:
        embedding = self._embedding_fn(doc.content)
        metadata = dict(doc.metadata or {})
        metadata["doc_id"] = doc.id

        record_id = str(self._next_index)
        self._next_index += 1

        return {
            "id": record_id,
            "content": doc.content,
            "embedding": embedding,
            "metadata": metadata,
        }

    def _search_records(self, query: str, records: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        k = max(0, int(top_k))
        if k == 0 or not records:
            return []

        query_embedding = self._embedding_fn(query)
        scored: list[dict[str, Any]] = []
        for record in records:
            raw_similarity = compute_similarity(query_embedding, record.get("embedding") or [])
            score = (raw_similarity + 1.0) / 2.0
            scored.append(
                {
                    "id": record.get("id"),
                    "content": record.get("content"),
                    "metadata": record.get("metadata"),
                    "score": score,
                }
            )

        scored.sort(key=lambda r: r["score"], reverse=True)
        return scored[:k]

    def add_documents(self, docs: list[Document]) -> None:
        """
        Embed each document's content and store it.

        For ChromaDB: use collection.add(ids=[...], documents=[...], embeddings=[...])
        For in-memory: append dicts to self._store
        """
        if not docs:
            return

        embed_many = getattr(self._embedding_fn, "embed_many", None)
        contents = [doc.content for doc in docs]
        embeddings = None
        if callable(embed_many):
            try:
                embeddings = embed_many(contents)
            except Exception:
                embeddings = None

        if not isinstance(embeddings, list) or len(embeddings) != len(docs):
            embeddings = [self._embedding_fn(content) for content in contents]

        records: list[dict[str, Any]] = []
        for doc, embedding in zip(docs, embeddings):
            metadata = dict(doc.metadata or {})
            metadata["doc_id"] = doc.id

            record_id = str(self._next_index)
            self._next_index += 1

            records.append(
                {
                    "id": record_id,
                    "content": doc.content,
                    "embedding": embedding,
                    "metadata": metadata,
                }
            )

        if self._use_chroma and self._collection is not None:
            ids = [r["id"] for r in records]
            documents = [r["content"] for r in records]
            embeddings = [r["embedding"] for r in records]
            metadatas = [r["metadata"] for r in records]
            self._collection.add(ids=ids, documents=documents, embeddings=embeddings, metadatas=metadatas)
            return

        self._store.extend(records)

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """
        Find the top_k most similar documents to query.

        For in-memory: compute dot product of query embedding vs all stored embeddings.
        """
        k = max(0, int(top_k))
        if k == 0:
            return []

        if self._use_chroma and self._collection is not None:
            try:
                query_embedding = self._embedding_fn(query)
                results = self._collection.query(
                    query_embeddings=[query_embedding],
                    n_results=k,
                    include=["documents", "metadatas", "distances"],
                )
                documents = (results.get("documents") or [[]])[0]
                metadatas = (results.get("metadatas") or [[]])[0]
                distances = (results.get("distances") or [[]])[0]
                output: list[dict[str, Any]] = []
                for content, metadata, distance in zip(documents, metadatas, distances):
                    if distance is None:
                        score = 0.0
                    else:
                        score = 1.0 / (1.0 + float(distance))
                    output.append({"content": content, "metadata": metadata, "score": score})
                output.sort(key=lambda r: r["score"], reverse=True)
                return output[:k]
            except Exception:
                pass

        return self._search_records(query, self._store, top_k=k)

    def get_collection_size(self) -> int:
        """Return the total number of stored chunks."""
        if self._use_chroma and self._collection is not None:
            try:
                return int(self._collection.count())
            except Exception:
                return 0
        return len(self._store)

    def search_with_filter(self, query: str, top_k: int = 3, metadata_filter: dict = None) -> list[dict]:
        """
        Search with optional metadata pre-filtering.

        First filter stored chunks by metadata_filter, then run similarity search.
        """
        if not metadata_filter:
            return self.search(query, top_k=top_k)

        if self._use_chroma and self._collection is not None:
            try:
                query_embedding = self._embedding_fn(query)
                results = self._collection.query(
                    query_embeddings=[query_embedding],
                    n_results=max(0, int(top_k)),
                    where=metadata_filter,
                    include=["documents", "metadatas", "distances"],
                )
                documents = (results.get("documents") or [[]])[0]
                metadatas = (results.get("metadatas") or [[]])[0]
                distances = (results.get("distances") or [[]])[0]
                output: list[dict[str, Any]] = []
                for content, metadata, distance in zip(documents, metadatas, distances):
                    if distance is None:
                        score = 0.0
                    else:
                        score = 1.0 / (1.0 + float(distance))
                    output.append({"content": content, "metadata": metadata, "score": score})
                output.sort(key=lambda r: r["score"], reverse=True)
                return output[: max(0, int(top_k))]
            except Exception:
                pass

        filtered_records: list[dict[str, Any]] = []
        for record in self._store:
            metadata = record.get("metadata") or {}
            if all(metadata.get(key) == value for key, value in metadata_filter.items()):
                filtered_records.append(record)

        return self._search_records(query, filtered_records, top_k=max(0, int(top_k)))

    def delete_document(self, doc_id: str) -> bool:
        """
        Remove all chunks belonging to a document.

        Returns True if any chunks were removed, False otherwise.
        """
        if self._use_chroma and self._collection is not None:
            try:
                before = int(self._collection.count())
                self._collection.delete(where={"doc_id": doc_id})
                after = int(self._collection.count())
                return after < before
            except Exception:
                pass

        before = len(self._store)
        self._store = [r for r in self._store if (r.get("metadata") or {}).get("doc_id") != doc_id]
        return len(self._store) != before
