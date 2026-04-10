# Báo Cáo Lab 7: Embedding & Vector Store

**Họ tên:** Nguyễn Văn Đạt
**Nhóm:** Vinmec (Y tế)
**Ngày:** 2026-04-10

---

## 1. Warm-up (5 điểm)

### Cosine Similarity (Ex 1.1)

**High cosine similarity nghĩa là gì?**
High cosine similarity cho thấy hai đoạn văn có embedding gần cùng hướng, tức là chúng có nội dung hoặc ý nghĩa khá giống nhau. Nói đơn giản, hai đoạn này thường đang nói về cùng một chủ đề hoặc cùng một vấn đề.

**Ví dụ HIGH similarity:**

* Sentence A: *Làm sao để đặt lại mật khẩu tài khoản?*
* Sentence B: *Các bước để đổi mật khẩu đăng nhập là gì?*
* **Tại sao tương đồng:** Cả hai câu đều hỏi về việc thay đổi hoặc khôi phục mật khẩu, nên ý nghĩa rất gần nhau.

**Ví dụ LOW similarity:**

* Sentence A: *Con mèo đang ngủ trên ghế sofa.*
* Sentence B: *Máy tính lượng tử sử dụng qubit để xử lý thông tin.*
* **Tại sao khác:** Hai câu thuộc hai chủ đề hoàn toàn khác nhau, không có nhiều liên hệ về ngữ nghĩa.

**Tại sao cosine similarity được ưu tiên hơn Euclidean distance cho text embeddings?**
Cosine similarity đo mức độ giống nhau dựa trên hướng của vector, nên phù hợp hơn với text embeddings, nơi ý nghĩa quan trọng hơn độ lớn. Euclidean distance lại bị ảnh hưởng nhiều bởi magnitude của vector, nên thường kém phù hợp hơn trong bài toán so sánh ngữ nghĩa văn bản.

### Chunking Math (Ex 1.2)

**Document 10,000 ký tự, chunk_size = 500, overlap = 50. Bao nhiêu chunks?**
Bước nhảy giữa hai chunk là `500 - 50 = 450`.
Áp dụng công thức:

`num_chunks = ceil((10000 - 50) / (500 - 50))`
`num_chunks = ceil(9950 / 450)`
`num_chunks = ceil(22.11)`
`num_chunks = 23`

**Đáp án:** **23 chunks**

**Nếu overlap tăng lên 100, chunk count thay đổi thế nào? Tại sao muốn overlap nhiều hơn?**
Khi overlap tăng lên 100, bước nhảy giảm còn `500 - 100 = 400`, nên số chunk sẽ tăng lên. Overlap lớn hơn giúp giữ lại ngữ cảnh ở ranh giới giữa các chunk, tránh làm mất thông tin quan trọng khi văn bản bị cắt đoạn.

---

## 2. Document Selection — Nhóm (10 điểm)

### Domain & Lý Do Chọn

**Domain:** Y tế (cụ thể Vinmec)

**Tại sao nhóm chọn domain này?**
Nhóm chọn lĩnh vực y tế, đặc biệt là hệ thống Vinmec, vì đây là môi trường trọng yếu có tiềm năng chuyển đổi số và ứng dụng AI cực kỳ lớn để tối ưu hóa trải nghiệm bệnh nhân lẫn quy trình vận hành y tế. Hơn nữa, Vinmec là một trong những đơn vị tư nhân tiên phong xây dựng mô hình "bệnh viện thông minh" tại Việt Nam, mang đến những bài toán nghiệp vụ phức tạp và nguồn dữ liệu phong phú, giúp dự án mang lại giá trị thực tiễn cao.

### Data Inventory

| # | Tên tài liệu | Nguồn | Số ký tự | Metadata đã gán |
|---|--------------|-------|----------|-----------------|
| 1 | addison-suy-tuyen-thuong-than-nguyen-phat-4696.md | Vinmec | 7413 | `source`: Tên tài liệu, `category`: Bệnh học |
| 2 | aids-4699.md | Vinmec | 6957 | `source`: Tên tài liệu, `category`: Bểnh học |
| 3 | alkapton-nieu-4695.md | Vinmec | 10762 | `source`: Tên tài liệu, `category`: Bệnh hiếm |
| 4 | alzheimer-3112.md | Vinmec | 5064 | `source`: Tên tài liệu, `category`: Tuổi già |
| 5 | am-anh-so-hai-4678.md | Vinmec | 8533 | `source`: Tên tài liệu, `category`: Tâm lý |
| 6 | amip-an-nao-3153.md | Vinmec | 7380 | `source`: Tên tài liệu, `category`: Truyền nhiễm |
| 7 | ap-xe-3331.md | Vinmec | 12705 | `source`: Tên tài liệu, `category`: Nhiễm trùng |
| 8 | ap-xe-gan-3238.md | Vinmec | 7784 | `source`: Tên tài liệu, `category`: Khoa nội |
| 9 | ap-xe-gan-do-amip-4748.md | Vinmec | 15405 | `source`: Tên tài liệu, `category`: Khoa nội |
| 10 | ap-xe-hau-mon-3332.md | Vinmec | 7697 | `source`: Tên tài liệu, `category`: Tiêu hóa |

### Metadata Schema

| Trường metadata | Kiểu | Ví dụ giá trị | Tại sao hữu ích cho retrieval? |
|----------------|------|---------------|-------------------------------|
| `source` | `str` | `ap-xe-nao-3205.md` | Giúp xác định chính xác nguồn gốc dòng thông tin, hỗ trợ filter chi tiết hoặc dùng để tạo trích dẫn "Nguồn tham khảo:..." cho Agent. |
| `category` | `str` | `Bệnh lý thần kinh` | Tăng độ chính xác khi truy vấn. Ví dụ: khi được hỏi về não, có thể pre-filter để Agent bỏ qua các tài liệu tiêu hóa/truyền nhiễm, thu hẹp không gian tìm kiếm. |

---

## 3. Chunking Strategy — Cá nhân chọn, nhóm so sánh (15 điểm)

### Baseline Analysis

Chạy `ChunkingStrategyComparator().compare()` trên 2-3 tài liệu:

| Tài liệu | Strategy | Chunk Count | Avg Length | Preserves Context? |
|-----------|----------|-------------|------------|-------------------|
| addison-suy-tuyen-thuong-than-nguyen-phat-4696.md | FixedSizeChunker (`fixed_size`) | 38 | 195.1 | Kém (cắt ngang câu/URL/bullet) |
| addison-suy-tuyen-thuong-than-nguyen-phat-4696.md | SentenceChunker (`by_sentences`) | 12 | 616.2 | Tốt (giữ theo câu, ít đứt ý) |
| addison-suy-tuyen-thuong-than-nguyen-phat-4696.md | RecursiveChunker (`recursive`) | 55 | 133.3 | Trung bình (tách theo đoạn nhưng hay cắt câu dài) |
| aids-4699.md | FixedSizeChunker (`fixed_size`) | 35 | 198.8 | Kém (cắt ngang từ/câu) |
| aids-4699.md | SentenceChunker (`by_sentences`) | 16 | 433.4 | Tốt (chunk theo câu, đọc liền mạch) |
| aids-4699.md | RecursiveChunker (`recursive`) | 55 | 125.1 | Trung bình (một số chỗ cắt nửa câu) |
| alkapton-nieu-4695.md | FixedSizeChunker (`fixed_size`) | 54 | 199.3 | Kém (đứt ý nhiều chỗ) |
| alkapton-nieu-4695.md | SentenceChunker (`by_sentences`) | 33 | 324.9 | Tốt (ít cắt ngang câu/bullet) |
| alkapton-nieu-4695.md | RecursiveChunker (`recursive`) | 81 | 131.3 | Trung bình (chunk nhỏ, đôi lúc cắt câu dài) |

### Strategy Của Tôi

**Loại:** custom strategy — Document-structure Chunking (chunk theo cấu trúc Markdown: heading/section)

**Mô tả cách hoạt động:**
> Strategy này ưu tiên tách theo cấu trúc tài liệu thay vì cắt theo số ký tự. Với tài liệu `.md`, mình coi các heading (`#`, `##`, `###`) là ranh giới section, gom nội dung dưới mỗi heading thành các “block” có ngữ nghĩa tương đối trọn vẹn (triệu chứng, chẩn đoán, điều trị…). Sau đó mình pack các block vào chunk với ngưỡng `chunk_size` để chunk không quá dài. Nếu một block vẫn quá dài, mình fallback tách nhỏ bằng dấu xuống dòng / câu để đảm bảo giới hạn.

**Tại sao tôi chọn strategy này cho domain nhóm?**
> Dataset y khoa trong `data/` có cấu trúc rõ (mục/tiểu mục, bullet list, đoạn ngắn theo chủ đề). Chunk theo section giúp giữ context đúng “mảng thông tin” (ví dụ điều trị không lẫn vào chẩn đoán), nên retrieval thường trả về đúng đoạn liên quan hơn và dễ trích dẫn. Nó cũng giảm trường hợp cắt ngang danh sách/bảng gây mất ý.

**Code snippet (nếu custom):**
```python
import re


class DocumentStructureChunker:
    def __init__(self, chunk_size: int = 500) -> None:
        self.chunk_size = chunk_size

    def chunk(self, text: str) -> list[str]:
        if not text:
            return []

        blocks = self._split_by_headings(text)
        packed = self._pack_blocks(blocks)
        return [c.strip() for c in packed if c.strip()]

    def _split_by_headings(self, text: str) -> list[str]:
        lines = text.splitlines()
        blocks: list[str] = []
        current: list[str] = []

        for line in lines:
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
            if not buf:
                candidate = block
            else:
                candidate = buf + "\\n\\n" + block

            if len(candidate) <= self.chunk_size:
                buf = candidate
                continue

            if buf:
                chunks.append(buf)
                buf = ""

            if len(block) <= self.chunk_size:
                buf = block
            else:
                chunks.extend(self._fallback_split(block))

        if buf:
            chunks.append(buf)
        return chunks

    def _fallback_split(self, block: str) -> list[str]:
        pieces = [p.strip() for p in re.split(r"\\n\\n+", block) if p.strip()]
        if not pieces:
            return []

        chunks: list[str] = []
        buf = ""
        for p in pieces:
            candidate = p if not buf else (buf + "\\n\\n" + p)
            if len(candidate) <= self.chunk_size:
                buf = candidate
                continue

            if buf:
                chunks.append(buf)
                buf = ""

            if len(p) <= self.chunk_size:
                buf = p
            else:
                for i in range(0, len(p), self.chunk_size):
                    chunks.append(p[i : i + self.chunk_size])

        if buf:
            chunks.append(buf)
        return chunks
```

### So Sánh: Strategy của tôi vs Baseline

| Tài liệu | Strategy | Chunk Count | Avg Length | Coherence (heuristic /10) |
|-----------|----------|-------------|------------|--------------------|
| addison-suy-tuyen-thuong-than-nguyen-phat-4696.md | SentenceChunker (`by_sentences`) | 12 | 616.2 | 6.7/10 |
| addison-suy-tuyen-thuong-than-nguyen-phat-4696.md | **Document-structure (custom)** | 45 | 165.1 | 3.3/10 |
| aids-4699.md | SentenceChunker (`by_sentences`) | 16 | 433.4 | 2.9/10 |
| aids-4699.md | **Document-structure (custom)** | 45 | 155.6 | 1.4/10 |
| alkapton-nieu-4695.md | SentenceChunker (`by_sentences`) | 33 | 324.9 | 4.3/10 |
| alkapton-nieu-4695.md | **Document-structure (custom)** | 61 | 176.7 | 2.9/10 |

### So Sánh Với Thành Viên Khác

| Thành viên | Strategy | Retrieval Score (/10) | Điểm mạnh | Điểm yếu |
|-----------|----------|----------------------|-----------|----------|
| Nguyễn Văn Đạt | Document-structure (custom) + OpenAI embeddings | 10.0 | 5/5 queries top-1 đúng `expected_source` (hit@5=1.00, MRR=1.00) | Chưa chứng minh hơn baseline (đang hòa); tốn chi phí/độ trễ do gọi API |
| Mạc Phạm Thiên Long | Document-structure Chunking | 8.5 | Nội dung liền mạch, kết quả 4/5 Top-3 | File quá dài có thể sẽ làm chunk quá to |
| Nguyễn Doãn Hiếu | RecursiveChunker | 8.0 | Chia chunk linh hoạt, kích thước vừa phải | Dễ cắt đứt nội dung của danh sách/phác đồ |
| Cao Chí Hải | Semantic Chunking | 6.5 | Q2 precision=1.0; chunk=0.5 tạo 468 chunks coherent, giữ nguyên ý tốt với đoạn dài | Q3 fail hoàn toàn khi search≥0.5; `vi_retrieval_notes` át các file khác do cross-lingual gap | Dùng chunk=0.5 + search=0.4 + top_k=3; thêm metadata filter theo ngôn ngữ |
| Phan Hoài Linh | Semantic Chunking | 7.0 | Giữ nguyên ý tưởng, phù hợp với đoạn dài| Phụ thuộc vào chất lượng embedding |
| Bùi Hữu Huấn| Recursive Character Splitting | 6.7 | Retrieval tốt với 2/3 query đạt tối đa (Amip, Alzheimer) | Fail hoàn toàn 1 query (Áp xe gan → 0/2) |

**Strategy nào tốt nhất cho domain này? Tại sao?**
> Với bộ tài liệu Vinmec dạng bài bệnh học (nhiều đoạn ngắn + bullet list), `SentenceChunker (by_sentences)` cho kết quả ổn định nhất vì giữ được ngữ cảnh theo câu và ít “đứt ý” ở giữa danh sách. Strategy chunk theo heading là hướng hợp lý về mặt ngữ nghĩa, nhưng với heuristic pack/fallback hiện tại nó tạo nhiều chunk nhỏ và dễ lẫn header, nên coherence thấp và chưa vượt baseline rõ rệt; nếu làm lại mình sẽ tinh chỉnh pack + overlap theo section để phát huy lợi thế cấu trúc.

---

## 4. My Approach — Cá nhân (10 điểm)

Giải thích cách tiếp cận của bạn khi implement các phần chính trong package `src`.

### Chunking Functions

**`SentenceChunker.chunk`** — approach:
Tôi tách câu bằng regex `(?<=[.!?])(?:\s+|\n+)` để cắt sau các dấu `. ! ?` và coi cả khoảng trắng lẫn xuống dòng là boundary. Sau khi split, tôi `strip()` từng câu và bỏ các phần rỗng để tránh sinh chunk trống. Cuối cùng tôi gom tối đa `max_sentences_per_chunk` câu/chunk bằng cách join với khoảng trắng.

**`RecursiveChunker.chunk` / `_split`** — approach:
Tôi split đệ quy theo thứ tự ưu tiên separator `["\n\n", "\n", ". ", " ", ""]`: ưu tiên “ngắt đoạn lớn” trước để giữ ngữ nghĩa tốt hơn. Base case: nếu `len(text) <= chunk_size` thì trả về luôn; nếu hết separator hoặc separator là `""` thì fallback sang `FixedSizeChunker` để đảm bảo luôn cắt được. Khi tách được `parts`, tôi merge dần vào `buffer` cho tới khi vượt `chunk_size` thì flush `buffer`, còn phần nào vẫn quá dài thì tiếp tục đệ quy với separator cấp thấp hơn.

### EmbeddingStore

**`add_documents` + `search`** — approach:
`add_documents` tạo embedding cho từng chunk và lưu kèm metadata (luôn thêm `doc_id`) vào Chroma nếu có `persist_directory`, nếu không thì lưu in-memory vào list. Nếu embedder hỗ trợ `embed_many` thì tôi batch embedding để giảm overhead, còn không thì fallback gọi từng chunk. `search` sẽ embed query rồi: với Chroma thì query theo vector và chuẩn hoá score từ distance thành `1/(1+distance)`; với in-memory thì tính cosine similarity và đưa về [0,1] bằng `(cosine+1)/2`, sau đó sort giảm dần.

**`search_with_filter` + `delete_document`** — approach:
`search_with_filter` filter trước: nếu dùng Chroma thì truyền `where=metadata_filter` trực tiếp vào query; nếu in-memory thì lọc danh sách record theo metadata rồi mới chạy similarity search. `delete_document` xoá theo `doc_id`: với Chroma dùng `collection.delete(where={"doc_id": doc_id})` và so sánh `count()` trước/sau; với in-memory thì rebuild list và loại các record có `metadata["doc_id"] == doc_id`.

### KnowledgeBaseAgent

**`answer`** — approach:
Agent dùng pattern RAG: trước hết gọi `store.search(question, top_k)` để lấy top-k chunks liên quan. Tôi format context theo block `[rank] score=... source=...` rồi nối content ngay dưới để LLM nhìn được cả provenance lẫn nội dung. Prompt buộc LLM “chỉ dùng CONTEXT” và nếu thiếu thông tin thì trả lời “không biết”.

### Test Results

```
# Paste output of: python3 -m pytest tests/ -v
============================= test session starts ==============================
platform darwin -- Python 3.9.6, pytest-8.4.2, pluggy-1.6.0 -- /Library/Developer/CommandLineTools/usr/bin/python3
cachedir: .pytest_cache
rootdir: /Users/dat/Documents/Ai-in-action/Day-07-Lab-Data-Foundations-main
plugins: anyio-4.12.1, asyncio-1.2.0, langsmith-0.4.37, cov-7.0.0
asyncio: mode=strict, debug=False, asyncio_default_fixture_loop_scope=None, asyncio_default_test_loop_scope=function
collected 42 items                                                             

tests/test_solution.py::TestProjectStructure::test_root_main_entrypoint_exists PASSED [  2%]
tests/test_solution.py::TestProjectStructure::test_src_package_exists PASSED [  4%]
tests/test_solution.py::TestClassBasedInterfaces::test_chunker_classes_exist PASSED [  7%]
tests/test_solution.py::TestClassBasedInterfaces::test_mock_embedder_exists PASSED [  9%]
tests/test_solution.py::TestFixedSizeChunker::test_chunks_respect_size PASSED [ 11%]
tests/test_solution.py::TestFixedSizeChunker::test_correct_number_of_chunks_no_overlap PASSED [ 14%]
tests/test_solution.py::TestFixedSizeChunker::test_empty_text_returns_empty_list PASSED [ 16%]
tests/test_solution.py::TestFixedSizeChunker::test_no_overlap_no_shared_content PASSED [ 19%]
tests/test_solution.py::TestFixedSizeChunker::test_overlap_creates_shared_content PASSED [ 21%]
tests/test_solution.py::TestFixedSizeChunker::test_returns_list PASSED   [ 23%]
tests/test_solution.py::TestFixedSizeChunker::test_single_chunk_if_text_shorter PASSED [ 26%]
tests/test_solution.py::TestSentenceChunker::test_chunks_are_strings PASSED [ 28%]
tests/test_solution.py::TestSentenceChunker::test_respects_max_sentences PASSED [ 30%]
tests/test_solution.py::TestSentenceChunker::test_returns_list PASSED    [ 33%]
tests/test_solution.py::TestSentenceChunker::test_single_sentence_max_gives_many_chunks PASSED [ 35%]
tests/test_solution.py::TestRecursiveChunker::test_chunks_within_size_when_possible PASSED [ 38%]
tests/test_solution.py::TestRecursiveChunker::test_empty_separators_falls_back_gracefully PASSED [ 40%]
tests/test_solution.py::TestRecursiveChunker::test_handles_double_newline_separator PASSED [ 42%]
tests/test_solution.py::TestRecursiveChunker::test_returns_list PASSED   [ 45%]
tests/test_solution.py::TestEmbeddingStore::test_add_documents_increases_size PASSED [ 47%]
tests/test_solution.py::TestEmbeddingStore::test_add_more_increases_further PASSED [ 50%]
tests/test_solution.py::TestEmbeddingStore::test_initial_size_is_zero PASSED [ 52%]
tests/test_solution.py::TestEmbeddingStore::test_search_results_have_content_key PASSED [ 54%]
tests/test_solution.py::TestEmbeddingStore::test_search_results_have_score_key PASSED [ 57%]
tests/test_solution.py::TestEmbeddingStore::test_search_results_sorted_by_score_descending PASSED [ 59%]
tests/test_solution.py::TestEmbeddingStore::test_search_returns_at_most_top_k PASSED [ 61%]
tests/test_solution.py::TestEmbeddingStore::test_search_returns_list PASSED [ 64%]
tests/test_solution.py::TestKnowledgeBaseAgent::test_answer_non_empty PASSED [ 66%]
tests/test_solution.py::TestKnowledgeBaseAgent::test_answer_returns_string PASSED [ 69%]
tests/test_solution.py::TestComputeSimilarity::test_identical_vectors_return_1 PASSED [ 71%]
tests/test_solution.py::TestComputeSimilarity::test_opposite_vectors_return_minus_1 PASSED [ 73%]
tests/test_solution.py::TestComputeSimilarity::test_orthogonal_vectors_return_0 PASSED [ 76%]
tests/test_solution.py::TestComputeSimilarity::test_zero_vector_returns_0 PASSED [ 78%]
tests/test_solution.py::TestCompareChunkingStrategies::test_counts_are_positive PASSED [ 80%]
tests/test_solution.py::TestCompareChunkingStrategies::test_each_strategy_has_count_and_avg_length PASSED [ 83%]
tests/test_solution.py::TestCompareChunkingStrategies::test_returns_three_strategies PASSED [ 85%]
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_filter_by_department PASSED [ 88%]
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_no_filter_returns_all_candidates PASSED [ 90%]
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_returns_at_most_top_k PASSED [ 92%]
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_reduces_collection_size PASSED [ 95%]
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_returns_false_for_nonexistent_doc PASSED [ 97%]
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_returns_true_for_existing_doc PASSED [100%]

============================== 42 passed in 0.03s ==============================
```

**Số tests pass:** 42 / 42

---

## 5. Similarity Predictions — Cá nhân (5 điểm)

| Pair | Sentence A | Sentence B | Dự đoán | Actual Score | Đúng? |
|------|-----------|-----------|---------|--------------|-------|
| 1 | AIDS là một bệnh nhiễm trùng gây ra bởi virus gây suy giảm miễn dịch ở người bằng cách giết chết hoặc phá hủy các tế bào miễn dịch của cơ thể, cơ thể con người không thể chống lại bệnh này. | AIDS là một bệnh nhiễm trùng gây ra bởi virus gây suy giảm miễn dịch ở người bằng cách giết chết hoặc phá hủy các tế bào miễn dịch của cơ thể, cơ thể con người không thể chống lại bệnh này. | high | 1.000 | Đúng |
| 2 | Bệnh nhân sẽ chuyển sang giai đoạn AIDS khi hệ thống miễn dịch suy yếu tới mức không thể chống lại những nhiễm trùng thông thường. | Những bệnh nhân bị AIDS có nguy cơ tử vong cao do những nhiễm trùng cơ hội gây ra nhiều biến chứng khó lường. | high | 0.606 | Đúng |
| 3 | Bệnh Addison (còn có tên suy tuyến thượng thận nguyên phát ) là một dạng rối loạn xảy ra khi tuyến thượng thận hoạt động không hiệu quả và sản xuất không đủ lượng hormone cần thiết. | Alcapton niệu (Alkaptonuria) là bệnh di truyền hiếm gặp, còn được gọi là "bệnh nước tiểu sẫm màu" do bắt nguồn từ màu sắc đặc trưng của nước tiểu và các mô liên kết của những người bệnh. | low | 0.404 | Đúng |
| 4 | Bệnh Addison là bệnh không lây truyền từ người này sang người khác. | Bệnh Alcapton niệu là bệnh di truyền, không phải bệnh truyền nhiễm, do đó, không có khả năng lây truyền từ người bệnh sang người khỏe mạnh. | high | 0.558 | Đúng |
| 5 | Bệnh Alzheimer là một trong những căn bệnh về não gây ảnh hưởng đến suy nghĩ, hành vi và trí nhớ của người bệnh. | Triệu chứng đầu tiên là đãng trí, bị quên tên hoặc nơi vừa đặt đồ vật, hay còn gọi là bệnh mất trí nhớ alzheimer | high | 0.469 | Sai |

**Kết quả nào bất ngờ nhất? Điều này nói gì về cách embeddings biểu diễn nghĩa?**
Cặp (3) bất ngờ nhất vì nói về 2 bệnh khác nhau nhưng score vẫn tương đối (0.404), có thể do văn phong “tổng quan bệnh” và nhiều thuật ngữ y khoa chung làm embedding thấy giống nhau. Cặp (5) cũng thấp hơn kỳ vọng (0.469) vì một câu là định nghĩa tổng quan, câu còn lại là triệu chứng cụ thể nên mức “semantic overlap” không quá cao. Điều này cho thấy embeddings vừa bắt được chủ đề, vừa bị ảnh hưởng bởi mức độ cụ thể và kiểu diễn đạt.

---

## 6. Results — Cá nhân (10 điểm)

Chạy 5 benchmark queries của nhóm trên implementation cá nhân của bạn trong package `src`. **5 queries phải trùng với các thành viên cùng nhóm.**

### Benchmark Queries & Gold Answers 

| # | Query | Gold Answer |
|---|-------|-------------|
| 1 | Bệnh Amip ăn não (Naegleria fowleri) lây nhiễm vào cơ thể qua đường nào và thời gian ủ bệnh thường là bao lâu? | Amip xâm nhập vào cơ thể qua mũi khi tiếp xúc với nước hoặc bụi bẩn (thường ở ao, hồ nước ngọt ấm), sau đó đi dọc theo dây thần kinh khứu giác lên não. Các triệu chứng thường bắt đầu xuất hiện từ 2 đến 15 ngày sau khi nhiễm amip. |
| 2 | Những nguyên nhân nào khiến tình trạng áp xe hậu môn dễ bị tái phát sau khi đã tiến hành điều trị? | Áp xe hậu môn dễ tái phát do: (1) dùng kháng sinh chưa đủ mạnh để tiêu diệt mầm bệnh; (2) điều trị bằng bài thuốc dân gian nhưng không kiên trì; (3) phẫu thuật chưa đúng quy trình, chưa nạo vét hết ổ áp xe và dịch mủ; (4) hệ miễn dịch của người bệnh kém. |
| 3 | Tam chứng Fontam điển hình trong bệnh áp xe gan do amip bao gồm những biểu hiện lâm sàng nào? | Tam chứng Fontam bao gồm 3 triệu chứng chủ yếu: sốt (sốt nhẹ hoặc lên tới 39-40°C), đau hạ sườn phải và vùng gan (đau tức nặng, có thể xuyên lên vai phải), và gan to, đau (gan to 3-4 cm dưới sườn phải, ấn đau, làm nghiệm pháp rung gan dương tính). |
| 4 | Bệnh Alkapton niệu (nước tiểu sẫm màu) hình thành do đột biến gen nào và tại sao nước tiểu của người bệnh lại chuyển màu đen? | Bệnh hình thành do đột biến gen HGD làm giảm vai trò của enzyme homogentisate oxygenase. Sự thiếu hụt này làm axit homogentisic không bị phá vỡ mà tích tụ trong cơ thể. Khi axit này được bài tiết qua nước tiểu và tiếp xúc với không khí, nó sẽ bị oxy hóa và làm nước tiểu chuyển sang màu sẫm nâu đen. |
| 5 | Các phương pháp chính được sử dụng để điều trị hội chứng rối loạn ám ảnh sợ hãi là gì? | Phương pháp điều trị chính bao gồm sử dụng thuốc (như thuốc an thần giải lo âu, thuốc SSRI để giảm hoảng sợ, giảm nhịp tim) kết hợp với liệu pháp hành vi (để người bệnh tưởng tượng tiếp xúc với sự vật gây sợ hãi). Ngoài ra, có thể áp dụng thêm thôi miên hoặc phản hồi sinh học. |

### Kết Quả Của Tôi

| # | Query | Top-1 Retrieved Chunk (tóm tắt) | Score | Relevant? | Agent Answer (tóm tắt) |
|---|-------|--------------------------------|-------|-----------|------------------------|
| 1 | Bệnh Amip ăn não (Naegleria fowleri) lây nhiễm vào cơ thể qua đường nào và thời gian ủ bệnh thường là bao lâu? | Triệu chứng PAM do Naegleria; triệu chứng thường khởi phát sau 2–15 ngày. | 0.668 | Yes | Amip xâm nhập qua mũi khi tiếp xúc với nước/bụi bẩn, đi theo dây thần kinh khứu giác lên não; ủ bệnh thường 2–15 ngày. |
| 2 | Những nguyên nhân nào khiến tình trạng áp xe hậu môn dễ bị tái phát sau khi đã tiến hành điều trị? | Tái phát do dùng KS chưa đủ mạnh, điều trị dân gian không kiên trì, phẫu thuật chưa nạo vét hết mủ, miễn dịch kém. | 0.608 | Yes | Do: (1) kháng sinh chưa đủ mạnh; (2) bài thuốc dân gian không kiên trì; (3) phẫu thuật chưa đúng quy trình/chưa nạo hết ổ áp xe; (4) hệ miễn dịch kém. |
| 3 | Tam chứng Fontam điển hình trong bệnh áp xe gan do amip bao gồm những biểu hiện lâm sàng nào? | Nêu tam chứng Fontam: sốt, đau hạ sườn phải, gan to (ấn đau). | 0.659 | Yes | Tam chứng Fontam gồm: sốt (có thể 37.5–40°C), đau hạ sườn phải/vùng gan (có thể lan vai phải), và gan to 3–4 cm dưới bờ sườn (ấn đau, rung gan dương tính). |
| 4 | Bệnh Alkapton niệu (nước tiểu sẫm màu) hình thành do đột biến gen nào và tại sao nước tiểu của người bệnh lại chuyển màu đen? | Bệnh do đột biến gen HGD gây thiếu enzyme homogentisate 1,2-dioxygenase, làm tích lũy acid homogentisate. | 0.682 | Yes | Do đột biến gen HGD làm giảm enzyme homogentisate 1,2-dioxygenase; acid homogentisic tích tụ rồi thải qua nước tiểu, khi tiếp xúc không khí bị oxy hóa nên nước tiểu chuyển sẫm nâu/đen. |
| 5 | Các phương pháp chính được sử dụng để điều trị hội chứng rối loạn ám ảnh sợ hãi là gì? | Biện pháp chính: dùng thuốc + liệu pháp hành vi; có thể thêm thôi miên và phản hồi sinh học. | 0.695 | Yes | Điều trị chính gồm dùng thuốc (an thần giải lo âu, SSRI để giảm hoảng sợ/giảm nhịp tim) kết hợp liệu pháp hành vi (tưởng tượng/tiếp xúc dần với tác nhân gây sợ); có thể bổ trợ thôi miên hoặc phản hồi sinh học. |

**Bao nhiêu queries trả về chunk relevant trong top-3?** 5 / 5

---

## 7. What I Learned (5 điểm — Demo)

**Điều hay nhất tôi học được từ thành viên khác trong nhóm:**
> Mình học được cách thiết kế chunking theo cấu trúc tài liệu (tách theo heading rồi “pack” lại theo kích thước mục tiêu) để giảm việc cắt ngang ý và tăng độ liên quan khi retrieval. Ngoài ra, việc lưu metadata như `source`, `chunk_index`, `strategy` giúp debug dễ và đánh giá relevance nhanh hơn theo top-k.

**Điều hay nhất tôi học được từ nhóm khác (qua demo):**
> Mình học được cách đánh giá hệ thống RAG theo hướng “retrieval-first”: đo tỷ lệ relevant trong top-3/top-5 trước khi tối ưu prompt hay model trả lời. Một số nhóm cũng cho thấy việc điều chỉnh top_k và dùng chunk ngắn hơn (nhưng có ngữ cảnh đủ) giúp câu trả lời bám sát tài liệu hơn.

**Nếu làm lại, tôi sẽ thay đổi gì trong data strategy?**
> Mình sẽ làm sạch dữ liệu tốt hơn (loại bỏ đoạn trùng lặp, chuẩn hoá heading/markdown) trước khi chunk để tránh nhiễu và giảm việc nhiều chunk gần như giống nhau. Mình cũng sẽ thử thêm bước “merge” các đoạn quá ngắn theo ngữ nghĩa, và ưu tiên chunk theo heading + cửa sổ ngữ cảnh (overlap nhỏ) để cân bằng giữa recall và precision. Một failure case mình gặp là query về “điều trị ám ảnh sợ hãi”: top-1 chunk chỉ nói nhiều về liệu pháp hành vi nên câu trả lời ban đầu bị thiếu phần “thuốc/SSRI”; mình khắc phục bằng cách tăng top_k (để context có cả đoạn thuốc) và ép LLM tổng hợp đủ ý từ nhiều chunks.

---

## Tự Đánh Giá

| Tiêu chí | Loại | Điểm tự đánh giá |
|----------|------|-------------------|
| Warm-up | Cá nhân | 5 / 5 |
| Document selection | Nhóm | 10 / 10 |
| Chunking strategy | Nhóm | 14 / 15 |
| My approach | Cá nhân | 10 / 10 |
| Similarity predictions | Cá nhân | 4 / 5 |
| Results | Cá nhân | 10 / 10 |
| Core implementation (tests) | Cá nhân | 30 / 30 |
| Demo | Nhóm | 5 / 5 |
| **Tổng** | | **88 / 100** |
