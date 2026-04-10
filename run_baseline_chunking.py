from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv


def _ensure_project_on_syspath(project_root: Path) -> None:
    project_root_str = str(project_root)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _pick_files(data_dir: Path, limit: int) -> list[Path]:
    files = sorted(data_dir.glob("*.md"))
    n = int(limit)
    if n <= 0:
        return files
    return files[:n]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--n-files", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=10000)
    parser.add_argument("--output", default="baseline_chunks_output.md")
    parser.add_argument("--strategy", choices=["fixed_size", "by_sentences", "recursive"], default="by_sentences")
    parser.add_argument("--collection-name", default="medical_docs_openai")
    parser.add_argument("--persist-dir", default="vector_db_openai")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    _ensure_project_on_syspath(project_root)

    data_dir = (project_root / args.data_dir).resolve()
    if not data_dir.exists() or not data_dir.is_dir():
        print(f"[error] data dir not found: {data_dir}", file=sys.stderr)
        return 2

    files = _pick_files(data_dir, args.n_files)
    if not files:
        print(f"[error] no .md files found in: {data_dir}", file=sys.stderr)
        return 2

    from src.chunking import ChunkingStrategyComparator
    from src.embeddings import OPENAI_EMBEDDING_MODEL, OpenAIEmbedder

    comp = ChunkingStrategyComparator()
    output_path = Path(args.output)
    index_strategy = args.strategy
    collection_name = args.collection_name
    persist_dir = args.persist_dir.strip() or None
    persist_path = (project_root / persist_dir).resolve() if persist_dir else None
    if persist_path is not None:
        if persist_path.exists() and not persist_path.is_dir():
            print(f"[error] persist path is not a directory: {persist_path}", file=sys.stderr)
            return 2
        persist_path.mkdir(parents=True, exist_ok=True)

    load_dotenv(override=False)
    model_name = os.getenv("OPENAI_EMBEDDING_MODEL", OPENAI_EMBEDDING_MODEL).strip() or OPENAI_EMBEDDING_MODEL
    try:
        embedder = OpenAIEmbedder(model_name=model_name)
    except Exception as exc:
        print(f"[error] failed to load OpenAI embedder model='{model_name}': {exc}", file=sys.stderr)
        return 2

    lines: list[str] = []
    lines.append("# Baseline chunking output")
    lines.append("")
    lines.append(f"- Data dir: {data_dir}")
    lines.append(f"- Files: {[p.name for p in files]}")
    lines.append(f"- chunk_size: {args.chunk_size}")
    lines.append(f"- strategy_for_index: {index_strategy}")
    lines.append("")
    lines.append("| Tài liệu | Strategy | Chunk Count | Avg Length | Preserves Context? |")
    lines.append("|---|---|---:|---:|---|")

    all_docs = []
    for path in files:
        text = _read_text(path)
        result = comp.compare(text, chunk_size=args.chunk_size)

        for strategy_key, label in [
            ("fixed_size", "FixedSizeChunker (`fixed_size`)"),
            ("by_sentences", "SentenceChunker (`by_sentences`)"),
            ("recursive", "RecursiveChunker (`recursive`)"),
        ]:
            stats = result[strategy_key]
            lines.append(f"| {path.name} | {label} | {stats['count']} | {stats['avg_length']:.1f} |  |")

        lines.append("")
        lines.append(f"## {path.name}")
        lines.append("")
        lines.append(f"chunk_size={args.chunk_size}")
        lines.append("")

        for strategy_key in ["fixed_size", "by_sentences", "recursive"]:
            chunks = result[strategy_key]["chunks"]
            lines.append(f"### {strategy_key} (count={len(chunks)})")
            lines.append("")
            for index, chunk in enumerate(chunks, start=1):
                lines.append(f"#### Chunk {index} (len={len(chunk)})")
                lines.append("")
                lines.append("```text")
                lines.append(chunk)
                lines.append("```")
                lines.append("")

        chunks_for_index = result[index_strategy]["chunks"]
        for chunk_index, chunk in enumerate(chunks_for_index):
            all_docs.append(
                {
                    "id": f"{path.name}:{index_strategy}:{chunk_index}",
                    "content": chunk,
                    "metadata": {"source": path.name, "chunk_index": chunk_index, "strategy": index_strategy},
                }
            )

    output_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")

    print(f"Wrote: {output_path.resolve()}")
    print()
    print("\n".join(lines[:30]))

    from src.models import Document
    from src.store import EmbeddingStore

    store = EmbeddingStore(collection_name=collection_name, embedding_fn=embedder, persist_directory=persist_path)
    store.add_documents([Document(id=d["id"], content=d["content"], metadata=d["metadata"]) for d in all_docs])
    print()
    backend_name = getattr(embedder, "_backend_name", embedder.__class__.__name__)
    print(f"Embedding backend: {backend_name}")
    if persist_path:
        print(f"VectorDB (Chroma) persist_dir='{persist_path}'")
    print(f"VectorDB collection='{collection_name}' | indexed_strategy='{index_strategy}' | chunks_indexed={store.get_collection_size()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
