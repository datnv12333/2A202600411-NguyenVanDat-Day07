from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv


def _ensure_project_on_syspath(project_root: Path) -> None:
    project_root_str = str(project_root)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)


def _default_queries() -> list[dict[str, str]]:
    return [
        {
            "id": "1",
            "query": "Bệnh Amip ăn não (Naegleria fowleri) lây nhiễm vào cơ thể qua đường nào và thời gian ủ bệnh thường là bao lâu?",
            "gold_answer": "Amip xâm nhập vào cơ thể qua mũi khi tiếp xúc với nước hoặc bụi bẩn (thường ở ao, hồ nước ngọt ấm), sau đó đi dọc theo dây thần kinh khứu giác lên não. Các triệu chứng thường bắt đầu xuất hiện từ 2 đến 15 ngày sau khi nhiễm amip.",
        },
        {
            "id": "2",
            "query": "Những nguyên nhân nào khiến tình trạng áp xe hậu môn dễ bị tái phát sau khi đã tiến hành điều trị?",
            "gold_answer": "Áp xe hậu môn dễ tái phát do: (1) dùng kháng sinh chưa đủ mạnh để tiêu diệt mầm bệnh; (2) điều trị bằng bài thuốc dân gian nhưng không kiên trì; (3) phẫu thuật chưa đúng quy trình, chưa nạo vét hết ổ áp xe và dịch mủ; (4) hệ miễn dịch của người bệnh kém.",
        },
        {
            "id": "3",
            "query": "Tam chứng Fontam điển hình trong bệnh áp xe gan do amip bao gồm những biểu hiện lâm sàng nào?",
            "gold_answer": "Tam chứng Fontam bao gồm 3 triệu chứng chủ yếu: sốt (sốt nhẹ hoặc lên tới 39-40°C), đau hạ sườn phải và vùng gan (đau tức nặng, có thể xuyên lên vai phải), và gan to, đau (gan to 3-4 cm dưới sườn phải, ấn đau, làm nghiệm pháp rung gan dương tính).",
        },
        {
            "id": "4",
            "query": "Bệnh Alkapton niệu (nước tiểu sẫm màu) hình thành do đột biến gen nào và tại sao nước tiểu của người bệnh lại chuyển màu đen?",
            "gold_answer": "Bệnh hình thành do đột biến gen HGD làm giảm vai trò của enzyme homogentisate oxygenase. Sự thiếu hụt này làm axit homogentisic không bị phá vỡ mà tích tụ trong cơ thể. Khi axit này được bài tiết qua nước tiểu và tiếp xúc với không khí, nó sẽ bị oxy hóa và làm nước tiểu chuyển sang màu sẫm nâu đen.",
        },
        {
            "id": "5",
            "query": "Các phương pháp chính được sử dụng để điều trị hội chứng rối loạn ám ảnh sợ hãi là gì?",
            "gold_answer": "Phương pháp điều trị chính bao gồm sử dụng thuốc (như thuốc an thần giải lo âu, thuốc SSRI để giảm hoảng sợ, giảm nhịp tim) kết hợp với liệu pháp hành vi (để người bệnh tưởng tượng tiếp xúc với sự vật gây sợ hãi). Ngoài ra, có thể áp dụng thêm thôi miên hoặc phản hồi sinh học.",
        },
    ]


def _expected_sources() -> dict[str, str]:
    return {
        "1": "amip-an-nao-3153.md",
        "2": "ap-xe-hau-mon-3332.md",
        "3": "ap-xe-gan-do-amip-4748.md",
        "4": "alkapton-nieu-4695.md",
        "5": "am-anh-so-hai-4678.md",
    }


def _load_embedder() -> object:
    from src.embeddings import OPENAI_EMBEDDING_MODEL, OpenAIEmbedder

    load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env", override=False)
    model_name = os.getenv("OPENAI_EMBEDDING_MODEL", OPENAI_EMBEDDING_MODEL).strip() or OPENAI_EMBEDDING_MODEL
    return OpenAIEmbedder(model_name=model_name)


def _load_llm() -> object:
    from openai import OpenAI

    load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env", override=False)
    return OpenAI()


def _llm_fn(client: object, model: str):
    def call(prompt: str) -> str:
        try:
            resp = client.responses.create(model=model, input=prompt, temperature=0.2)
            out = getattr(resp, "output_text", None)
            if isinstance(out, str) and out.strip():
                return out.strip()
        except Exception:
            pass

        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        return (resp.choices[0].message.content or "").strip()

    return call


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--persist-dir", default="vector_db_openai")
    parser.add_argument("--collection-name", default="medical_docs_openai")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", default="retrieval_eval.json")
    parser.add_argument("--truncate", type=int, default=400)
    parser.add_argument("--with-agent", action="store_true")
    parser.add_argument("--chat-model", default=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"))
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    _ensure_project_on_syspath(project_root)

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

    from src.store import EmbeddingStore

    store = EmbeddingStore(
        collection_name=args.collection_name,
        embedding_fn=embedder,
        persist_directory=persist_path,
    )

    questions = _default_queries()
    expected = _expected_sources()
    output: dict[str, object] = {
        "persist_dir": str(persist_path),
        "collection_name": args.collection_name,
        "top_k": int(args.top_k),
        "embedding_backend": backend_name,
        "chat_model": str(args.chat_model),
        "results": [],
    }

    agent = None
    if bool(args.with_agent):
        from src.agent import KnowledgeBaseAgent

        client = _load_llm()
        llm_fn = _llm_fn(client, str(args.chat_model))
        agent = KnowledgeBaseAgent(store=store, llm_fn=llm_fn)

    for item in questions:
        query_id = item["id"]
        query = item["query"]
        gold_answer = item["gold_answer"]

        hits = store.search(query, top_k=int(args.top_k))
        formatted_hits: list[dict[str, object]] = []
        for rank, hit in enumerate(hits, start=1):
            metadata = hit.get("metadata") or {}
            content = hit.get("content") or ""
            preview = content[: max(0, int(args.truncate))].replace("\n", " ").strip()
            formatted_hits.append(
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

        expected_source = expected.get(str(query_id))
        relevant_top1 = False
        relevant_top3 = False
        if expected_source:
            top1 = formatted_hits[0] if formatted_hits else None
            if top1 is not None and (top1.get("source") or "") == expected_source:
                relevant_top1 = True
            for hit in formatted_hits[:3]:
                if (hit.get("source") or "") == expected_source:
                    relevant_top3 = True
                    break

        agent_answer = None
        if agent is not None:
            agent_answer = agent.answer(query, top_k=3)

        output["results"].append(
            {
                "id": query_id,
                "query": query,
                "gold_answer": gold_answer,
                "expected_source": expected_source,
                "relevant_top1": relevant_top1,
                "relevant_top3": relevant_top3,
                "retrieved": formatted_hits,
                "agent_answer": agent_answer,
            }
        )

        top1 = formatted_hits[0] if formatted_hits else None
        if top1 is None:
            print(f"[{query_id}] top1=(none)")
        else:
            print(
                f"[{query_id}] top1 source={top1.get('source')} score={top1.get('score')} preview={top1.get('content_preview')}"
            )

    out_path = Path(args.output)
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote: {out_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
