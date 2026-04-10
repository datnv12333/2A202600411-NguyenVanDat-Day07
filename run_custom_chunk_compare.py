from __future__ import annotations

import argparse
import json
import os
import re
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


class DocumentStructureChunker:
    def __init__(self, chunk_size: int = 800) -> None:
        self.chunk_size = int(chunk_size)

    def chunk(self, text: str) -> list[str]:
        if not text:
            return []
        blocks = self._split_by_headings(text)
        chunks = self._pack_blocks(blocks)
        return [c.strip() for c in chunks if c.strip()]

    def _split_by_headings(self, text: str) -> list[str]:
        blocks: list[str] = []
        current: list[str] = []
        for line in text.splitlines():
            is_heading = bool(re.match(r"^#{1,6}\s+\S", line.strip()))
            if is_heading and current:
                blocks.append("\n".join(current).strip())
                current = [line]
            else:
                current.append(line)
        if current:
            blocks.append("\n".join(current).strip())
        return [b for b in blocks if b]

    def _pack_blocks(self, blocks: list[str]) -> list[str]:
        if self.chunk_size <= 0:
            return blocks
        chunks: list[str] = []
        buf = ""
        for block in blocks:
            candidate = block if not buf else (buf + "\n\n" + block)
            if len(candidate) <= self.chunk_size:
                buf = candidate
                continue
            if buf:
                chunks.append(buf)
                buf = ""
            if len(block) <= self.chunk_size:
                buf = block
            else:
                for i in range(0, len(block), self.chunk_size):
                    chunks.append(block[i : i + self.chunk_size])
        if buf:
            chunks.append(buf)
        return chunks


def _load_embedder() -> object:
    from src.embeddings import OPENAI_EMBEDDING_MODEL, OpenAIEmbedder

    load_dotenv(override=False)
    model_name = os.getenv("OPENAI_EMBEDDING_MODEL", OPENAI_EMBEDDING_MODEL).strip() or OPENAI_EMBEDDING_MODEL
    return OpenAIEmbedder(model_name=model_name)


def _questions() -> list[dict[str, str]]:
    return [
        {
            "id": "1",
            "query": "Bệnh Amip ăn não (Naegleria fowleri) lây nhiễm vào cơ thể qua đường nào và thời gian ủ bệnh thường là bao lâu?",
            "gold_answer": "Amip xâm nhập vào cơ thể qua mũi khi tiếp xúc với nước hoặc bụi bẩn (thường ở ao, hồ nước ngọt ấm), sau đó đi dọc theo dây thần kinh khứu giác lên não. Các triệu chứng thường bắt đầu xuất hiện từ 2 đến 15 ngày sau khi nhiễm amip.",
            "expected_source": "amip-an-nao-3153.md",
        },
        {
            "id": "2",
            "query": "Những nguyên nhân nào khiến tình trạng áp xe hậu môn dễ bị tái phát sau khi đã tiến hành điều trị?",
            "gold_answer": "Áp xe hậu môn dễ tái phát do: (1) dùng kháng sinh chưa đủ mạnh để tiêu diệt mầm bệnh; (2) điều trị bằng bài thuốc dân gian nhưng không kiên trì; (3) phẫu thuật chưa đúng quy trình, chưa nạo vét hết ổ áp xe và dịch mủ; (4) hệ miễn dịch của người bệnh kém.",
            "expected_source": "ap-xe-hau-mon-3332.md",
        },
        {
            "id": "3",
            "query": "Tam chứng Fontam điển hình trong bệnh áp xe gan do amip bao gồm những biểu hiện lâm sàng nào?",
            "gold_answer": "Tam chứng Fontam bao gồm 3 triệu chứng chủ yếu: sốt (sốt nhẹ hoặc lên tới 39-40°C), đau hạ sườn phải và vùng gan (đau tức nặng, có thể xuyên lên vai phải), và gan to, đau (gan to 3-4 cm dưới sườn phải, ấn đau, làm nghiệm pháp rung gan dương tính).",
            "expected_source": "ap-xe-gan-do-amip-4748.md",
        },
        {
            "id": "4",
            "query": "Bệnh Alkapton niệu (nước tiểu sẫm màu) hình thành do đột biến gen nào và tại sao nước tiểu của người bệnh lại chuyển màu đen?",
            "gold_answer": "Bệnh hình thành do đột biến gen HGD làm giảm vai trò của enzyme homogentisate oxygenase. Sự thiếu hụt này làm axit homogentisic không bị phá vỡ mà tích tụ trong cơ thể. Khi axit này được bài tiết qua nước tiểu và tiếp xúc với không khí, nó sẽ bị oxy hóa và làm nước tiểu chuyển sang màu sẫm nâu đen.",
            "expected_source": "alkapton-nieu-4695.md",
        },
        {
            "id": "5",
            "query": "Các phương pháp chính được sử dụng để điều trị hội chứng rối loạn ám ảnh sợ hãi là gì?",
            "gold_answer": "Phương pháp điều trị chính bao gồm sử dụng thuốc (như thuốc an thần giải lo âu, thuốc SSRI để giảm hoảng sợ, giảm nhịp tim) kết hợp với liệu pháp hành vi (để người bệnh tưởng tượng tiếp xúc với sự vật gây sợ hãi). Ngoài ra, có thể áp dụng thêm thôi miên hoặc phản hồi sinh học.",
            "expected_source": "am-anh-so-hai-4678.md",
        },
    ]


def _delete_collection_if_exists(persist_path: Path, collection_name: str) -> None:
    import chromadb

    client = chromadb.PersistentClient(path=str(persist_path))
    for col in client.list_collections():
        if col.name == collection_name:
            client.delete_collection(name=collection_name)
            return


def _collection_exists(persist_path: Path, collection_name: str) -> bool:
    import chromadb

    client = chromadb.PersistentClient(path=str(persist_path))
    return any(col.name == collection_name for col in client.list_collections())


def _format_hits(hits: list[dict], truncate: int) -> list[dict[str, object]]:
    formatted: list[dict[str, object]] = []
    for rank, hit in enumerate(hits, start=1):
        metadata = hit.get("metadata") or {}
        content = hit.get("content") or ""
        preview = content[: max(0, int(truncate))].replace("\n", " ").strip()
        formatted.append(
            {
                "rank": rank,
                "score": hit.get("score"),
                "source": metadata.get("source"),
                "doc_id": metadata.get("doc_id"),
                "chunk_index": metadata.get("chunk_index"),
                "strategy": metadata.get("strategy"),
                "content_preview": preview,
                "content": content,
                "metadata": metadata,
            }
        )
    return formatted


def _reciprocal_rank(retrieved: list[dict[str, object]], expected_source: str) -> float:
    for hit in retrieved:
        if (hit.get("source") or "") == expected_source:
            rank = int(hit.get("rank") or 0)
            return 1.0 / rank if rank > 0 else 0.0
    return 0.0


def _hit_at_k(retrieved: list[dict[str, object]], expected_source: str, k: int) -> int:
    k_int = max(0, int(k))
    for hit in retrieved[:k_int]:
        if (hit.get("source") or "") == expected_source:
            return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--n-files", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--persist-dir", default="vector_db_openai")
    parser.add_argument("--baseline-collection", default="medical_docs_openai")
    parser.add_argument("--custom-collection", default="medical_docs_custom_openai")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--truncate", type=int, default=400)
    parser.add_argument("--reset-custom", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--output", default="chunk_compare_eval.json")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    _ensure_project_on_syspath(project_root)

    data_dir = (project_root / args.data_dir).resolve()
    if not data_dir.exists() or not data_dir.is_dir():
        print(f"[error] data dir not found: {data_dir}", file=sys.stderr)
        return 2

    persist_path = (project_root / args.persist_dir).resolve()
    if persist_path.exists() and not persist_path.is_dir():
        print(f"[error] persist path is not a directory: {persist_path}", file=sys.stderr)
        return 2
    persist_path.mkdir(parents=True, exist_ok=True)

    try:
        embedder = _load_embedder()
    except Exception as exc:
        print(f"[error] failed to load OpenAI embedder: {exc}", file=sys.stderr)
        return 2
    backend_name = getattr(embedder, "_backend_name", embedder.__class__.__name__)

    from src.models import Document
    from src.store import EmbeddingStore

    if args.eval_only and args.reset_custom:
        print("[error] --eval-only cannot be used with --reset-custom", file=sys.stderr)
        return 2

    if args.reset_custom and not args.eval_only:
        _delete_collection_if_exists(persist_path, args.custom_collection)

    if args.eval_only:
        missing: list[str] = []
        if not _collection_exists(persist_path, args.baseline_collection):
            missing.append(args.baseline_collection)
        if not _collection_exists(persist_path, args.custom_collection):
            missing.append(args.custom_collection)
        if missing:
            print(
                f"[error] missing collection(s) in {persist_path}: {', '.join(missing)}",
                file=sys.stderr,
            )
            return 2
    elif not _collection_exists(persist_path, args.custom_collection):
        files = _pick_files(data_dir, args.n_files)
        if not files:
            print(f"[error] no .md files found in: {data_dir}", file=sys.stderr)
            return 2

        chunker = DocumentStructureChunker(chunk_size=args.chunk_size)
        docs: list[Document] = []
        for path in files:
            text = _read_text(path)
            chunks = chunker.chunk(text)
            for idx, chunk in enumerate(chunks):
                doc_id = f"{path.name}:custom_structure:{idx}"
                docs.append(
                    Document(
                        id=doc_id,
                        content=chunk,
                        metadata={"source": path.name, "chunk_index": idx, "strategy": "custom_structure"},
                    )
                )

        custom_store = EmbeddingStore(
            collection_name=args.custom_collection,
            embedding_fn=embedder,
            persist_directory=persist_path,
        )
        custom_store.add_documents(docs)

    baseline_store = EmbeddingStore(
        collection_name=args.baseline_collection,
        embedding_fn=embedder,
        persist_directory=persist_path,
    )
    custom_store = EmbeddingStore(
        collection_name=args.custom_collection,
        embedding_fn=embedder,
        persist_directory=persist_path,
    )

    questions = _questions()
    top_k = int(args.top_k)

    results: list[dict[str, object]] = []
    baseline_hit = 0
    custom_hit = 0
    baseline_mrr = 0.0
    custom_mrr = 0.0

    for q in questions:
        qid = q["id"]
        query = q["query"]
        expected = q["expected_source"]

        baseline_hits = _format_hits(baseline_store.search(query, top_k=top_k), truncate=args.truncate)
        custom_hits = _format_hits(custom_store.search(query, top_k=top_k), truncate=args.truncate)

        b_hit = _hit_at_k(baseline_hits, expected, k=top_k)
        c_hit = _hit_at_k(custom_hits, expected, k=top_k)
        b_rr = _reciprocal_rank(baseline_hits, expected)
        c_rr = _reciprocal_rank(custom_hits, expected)

        baseline_hit += b_hit
        custom_hit += c_hit
        baseline_mrr += b_rr
        custom_mrr += c_rr

        b_top1 = baseline_hits[0] if baseline_hits else None
        c_top1 = custom_hits[0] if custom_hits else None
        print(
            f"[{qid}] expected={expected} | baseline_top1={None if b_top1 is None else b_top1.get('source')} | custom_top1={None if c_top1 is None else c_top1.get('source')}"
        )

        results.append(
            {
                "id": qid,
                "query": query,
                "gold_answer": q["gold_answer"],
                "expected_source": expected,
                "baseline": {"hit_at_k": b_hit, "rr": b_rr, "retrieved": baseline_hits},
                "custom": {"hit_at_k": c_hit, "rr": c_rr, "retrieved": custom_hits},
            }
        )

    n = max(1, len(questions))
    summary = {
        "hit_at_k": {
            "k": top_k,
            "baseline": baseline_hit / n,
            "custom": custom_hit / n,
        },
        "mrr": {
            "baseline": baseline_mrr / n,
            "custom": custom_mrr / n,
        },
    }

    output = {
        "persist_dir": str(persist_path),
        "embedding_backend": backend_name,
        "baseline_collection": args.baseline_collection,
        "custom_collection": args.custom_collection,
        "custom_chunker": {"name": "custom_structure", "chunk_size": int(args.chunk_size)},
        "summary": summary,
        "results": results,
    }

    out_path = Path(args.output)
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSummary hit@{top_k}: baseline={summary['hit_at_k']['baseline']:.3f} custom={summary['hit_at_k']['custom']:.3f}")
    print(f"Summary MRR: baseline={summary['mrr']['baseline']:.3f} custom={summary['mrr']['custom']:.3f}")
    print(f"Wrote: {out_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
