from __future__ import annotations

import argparse
import re
import sys
import unittest
from pathlib import Path


def _ensure_project_on_syspath(project_root: Path) -> None:
    project_root_str = str(project_root)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)


def _pick_files(data_dir: Path, limit: int) -> list[Path]:
    files = sorted(data_dir.glob("*.md"))
    return files[: max(0, int(limit))]


def _heading_count(text: str) -> int:
    return len(re.findall(r"^##\\s+.+$", text, flags=re.MULTILINE))


def _coherence_score(chunks: list[str]) -> str:
    if not chunks:
        return "N/A"
    multi_heading = sum(1 for c in chunks if _heading_count(c) > 1)
    score = (1.0 - (multi_heading / len(chunks))) * 10.0
    return f"{score:.1f}/10"


def _print_baseline_and_custom_table(files: list[Path], chunk_size: int) -> None:
    from src.chunking import FixedSizeChunker, RecursiveChunker, SentenceChunker

    class DocumentStructureChunker:
        def __init__(self, chunk_size: int = 200) -> None:
            self.chunk_size = chunk_size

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
                is_heading = bool(re.match(r"^#{1,6}\\s+\\S", line.strip()))
                if is_heading and current:
                    blocks.append("\\n".join(current).strip())
                    current = [line]
                else:
                    current.append(line)
            if current:
                blocks.append("\\n".join(current).strip())
            return [b for b in blocks if b]

        def _pack_blocks(self, blocks: list[str]) -> list[str]:
            if self.chunk_size <= 0:
                return blocks
            chunks: list[str] = []
            buf = ""
            for block in blocks:
                candidate = block if not buf else (buf + "\\n\\n" + block)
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

    def stats(chunks: list[str]) -> tuple[int, float]:
        count = len(chunks)
        avg_length = (sum(len(c) for c in chunks) / count) if count else 0.0
        return count, avg_length

    def score_value(score: str) -> float:
        if score == "N/A":
            return -1.0
        try:
            return float(score.split("/")[0])
        except Exception:
            return -1.0

    print("| Tài liệu | Strategy | Chunk Count | Avg Length | Retrieval Quality? |")
    print("|---|---|---:|---:|---:|")

    for path in files:
        text = path.read_text(encoding="utf-8", errors="ignore")

        baseline = {
            "FixedSizeChunker (`fixed_size`)": FixedSizeChunker(chunk_size=chunk_size, overlap=0).chunk(text),
            "SentenceChunker (`by_sentences`)": SentenceChunker(max_sentences_per_chunk=3).chunk(text),
            "RecursiveChunker (`recursive`)": RecursiveChunker(chunk_size=chunk_size).chunk(text),
        }

        best_label = max(
            baseline.keys(),
            key=lambda label: score_value(_coherence_score(baseline[label])),
        )
        best_chunks = baseline[best_label]
        best_count, best_avg = stats(best_chunks)
        best_rq = _coherence_score(best_chunks)
        print(f"| {path.name} | {best_label} | {best_count} | {best_avg:.1f} | {best_rq} |")

        custom_chunks = DocumentStructureChunker(chunk_size=chunk_size).chunk(text)
        custom_count, custom_avg = stats(custom_chunks)
        custom_rq = _coherence_score(custom_chunks)
        print(f"| {path.name} | **Document-structure (custom)** | {custom_count} | {custom_avg:.1f} | {custom_rq} |")


def _run_compare_chunking_tests(sample_text: str, verbosity: int = 2) -> unittest.result.TestResult:
    from tests.test_solution import TestCompareChunkingStrategies

    TestCompareChunkingStrategies.SAMPLE_TEXT = sample_text
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestCompareChunkingStrategies)
    runner = unittest.TextTestRunner(verbosity=verbosity)
    return runner.run(suite)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--n-files", type=int, default=3)
    parser.add_argument("--chunk-size", type=int, default=200)
    parser.add_argument("--run-tests", action="store_true")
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

    print(f"Data dir: {data_dir}")
    print(f"Files: {[p.name for p in files]}")
    print(f"chunk_size={args.chunk_size}")
    print()

    _print_baseline_and_custom_table(files, chunk_size=args.chunk_size)

    if not args.run_tests:
        return 0

    all_ok = True
    for path in files:
        text = path.read_text(encoding="utf-8", errors="ignore")
        print(f"\n=== Run tests with SAMPLE_TEXT = {path.name} ===")
        result = _run_compare_chunking_tests(text)
        ok = result.wasSuccessful()
        all_ok = all_ok and ok
        print(f"passed={ok} | ran={result.testsRun} | failures={len(result.failures)} | errors={len(result.errors)}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
