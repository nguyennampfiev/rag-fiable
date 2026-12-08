# Projet « RAG fiable » : đo, phân tích lỗi, sửa, rồi thay giám khảo lớn bằng SLM fine-tune

Chuẩn bị cho buổi phỏng vấn Hachette Livre, **thứ Hai 14/12 lúc 15:00 tại Vanves**, gặp Vincent (Responsable Pôle R&D Numérique) và Elise.

## 0. Câu chuyện cần kể được

> *« Un assistant RAG naïf répond souvent à côté ou invente. J'ai construit un jeu d'évaluation, mesuré une baseline, classé les erreurs, puis corrigé chaque type d'erreur avec un changement mesuré. Enfin, j'ai remplacé le juge LLM coûteux par un petit modèle fine-tuné en LoRA, et comparé précision, coût et latence. »*

Dự án khớp với tin tuyển dụng ở các điểm sau:

| Tin tuyển dụng | Phần trong dự án |
|---|---|
| RAG ở trình độ hiện đại | Bước 2–5 |
| LangGraph (bắt buộc) | Bước 5 |
| Qdrant | Bước 2, 4 |
| Fine-tune SLM bằng LoRA/PEFT, TRL | Bước 6 |
| Đánh giá, độ tin cậy, kiểm soát chi phí | Bước 3, 4, 6, 7 |
| FastAPI, Docker | Bước 7 |
| MCP (điểm cộng) | Bước 7, tùy chọn |

Bối cảnh Hachette nên nhắc trong buổi phỏng vấn: bộ phận IT của Hachette đã làm **HAMI** (đọc code mainframe và sinh tài liệu), và họ nói vẫn cần kiểm tra chất lượng nội dung sinh ra. Dự án này nhắm đúng vấn đề đó: **đo và giảm các câu trả lời không có căn cứ**.

---

## 1. Quy tắc (cho cả bạn và Claude Code)

- **Chỉ dùng dữ liệu thuộc phạm vi công cộng** (Project Gutenberg hoặc Wikisource, tiếng Pháp). Không dùng sách còn bản quyền. Trong README ghi rõ lý do: tôn trọng bản quyền, một chủ đề nhạy cảm với ngành xuất bản.
- **Chỉ báo số liệu thật**, có ghi kích thước tập đánh giá. Với tập nhỏ, kèm khoảng tin cậy 95% bằng bootstrap.
- **Mỗi lần chỉ thay đổi một yếu tố** khi so sánh (ablation). Cố định seed.
- **Không có rò rỉ dữ liệu:**
  - Câu hỏi dùng để tinh chỉnh tham số tách riêng với câu hỏi dùng để báo cáo kết quả.
  - Dữ liệu huấn luyện SLM giám khảo **tách theo sách**, so với dữ liệu dùng để kiểm tra nó.
- Kiểm tra phiên bản `langgraph`, `qdrant-client`, `langchain-*`, `transformers`, `peft`, `trl` đã cài, rồi chỉnh code cho khớp.
- Ghi mọi lệnh vào `COMMANDS.md`. Không commit API key, dùng `.env` cùng `.env.example`.
- Mỗi bước kết thúc bằng một commit Git có message rõ ràng, để lịch sử repo kể lại được quá trình làm.

---

## 2. Lịch làm việc

| Khi nào | Bước | Sản phẩm |
|---|---|---|
| Thứ Ba tối | 1. Setup + corpus + ingest | Qdrant chạy, khoảng 5 cuốn sách đã được index |
| Thứ Tư tối | 2–3. Tập đánh giá + baseline | `eval/questions.jsonl`, bảng baseline |
| Thứ Năm tối | 4. Phân tích lỗi + 2 cách sửa đầu tiên | `ERRORS.md`, bảng ablation v1 |
| Thứ Sáu tối | 5. LangGraph | Đồ thị có viết lại câu hỏi, kiểm tra căn cứ, từ chối trả lời |
| Thứ Bảy | 6. SLM giám khảo bằng LoRA | Model LoRA + so sánh với giám khảo lớn |
| Chủ Nhật | 7–8. API + Docker + README + tập nói | Repo hoàn chỉnh, tóm tắt 1 trang |
| Thứ Hai sáng | Đi tàu, đọc lại tóm tắt 1 trang | |

Nếu chậm tiến độ thì **giữ các bước 2–5**, vì đó là cốt lõi. Bước 6 có thể chỉ làm đến bước chuẩn bị dữ liệu, rồi trình bày như một kế hoạch đã có dữ liệu sẵn.

---

## 3. Chi tiết từng bước

### Bước 1. Setup và corpus
- Chạy `docker compose` với Qdrant (cổng 6333).
- Môi trường Python, chạy trên server có GPU (Slurm) cho embedding và fine-tune.
- **Corpus:** 5 cuốn tiểu thuyết tiếng Pháp thuộc phạm vi công cộng, đủ dài và nhiều nhân vật, ví dụ Verne *Le Tour du monde en 80 jours*, Dumas *Le Comte de Monte-Cristo* (hoặc vài tập), Hugo *Notre-Dame de Paris*, Maupassant *Bel-Ami*, Zola *Au Bonheur des Dames*.
- Bỏ header và license của Gutenberg. Tách theo chương, và lưu `titre`, `auteur`, `chapitre`.

### Bước 2. Ingest và baseline
- **Baseline cố ý đơn giản:**
  - Cắt đoạn cố định 500 token, chồng lấn 50.
  - Chỉ dùng **embedding dense** đa ngôn ngữ (ví dụ `intfloat/multilingual-e5-base` hoặc `BAAI/bge-m3`), tìm top-5.
  - Sinh câu trả lời bằng một LLM qua API (ghi rõ model và giá).
- Prompt yêu cầu trả lời bằng tiếng Pháp và trích dẫn `chunk_id`.

### Bước 3. Tập đánh giá (phần quan trọng nhất, đừng làm vội)
- **Khoảng 60 câu hỏi**, chia 4 loại, mỗi loại khoảng 15 câu:
  1. **Sự kiện có tên riêng:** « Quel est le nom du domestique de Phileas Fogg ? »
  2. **Cần ghép nhiều đoạn:** « Pourquoi Fix suit-il Fogg, et qu'arrive-t-il à la fin ? »
  3. **Theo chương:** « Que se passe-t-il au chapitre 12 ? »
  4. **Không có câu trả lời trong corpus** (để kiểm tra mô hình có bịa không): « Quel est le salaire de Passepartout ? »
- Cách tạo:
  - Dùng LLM sinh câu hỏi nháp từ các đoạn văn, rồi **tự đọc và sửa tay** từng câu.
  - Ghi cho mỗi câu: đáp án ngắn, các `chunk_id` chứa bằng chứng, loại câu hỏi, và `split` (khoảng 20 câu `dev` để tinh chỉnh, khoảng 40 câu `test` để báo cáo).
- **Chỉ số đo:**
  - Retrieval: **recall@5** (có ít nhất một đoạn bằng chứng nằm trong top-5) và MRR.
  - Câu trả lời:
    - **đúng** (so với đáp án);
    - **có căn cứ** (mọi khẳng định đều có trong các đoạn đã trích);
    - **từ chối đúng chỗ** với loại câu hỏi 4.
  - Chấm bằng **LLM giám khảo lớn** theo một rubric cố định. Kiểm tra tay khoảng 20 câu để biết giám khảo có đáng tin không, và báo tỷ lệ đồng thuận.
  - Ghi **chi phí** (token, €) và **độ trễ** của mỗi câu hỏi.

### Bước 4. Phân tích lỗi rồi sửa có mục tiêu
- Đọc toàn bộ lỗi của baseline trên tập `dev`, rồi xếp vào `ERRORS.md` với số lượng từng loại. Ví dụ:
  - tìm sai tên riêng;
  - đoạn văn mất ngữ cảnh chương hoặc nhân vật;
  - chỉ tìm được một phần bằng chứng khi cần nhiều đoạn;
  - trả lời bịa khi không có thông tin.
- **Mỗi cách sửa nhắm vào một loại lỗi**, và đo trên tập `test`:

| Version | Thay đổi | Nhắm vào lỗi |
|---|---|---|
| v0 | Baseline dense | (tham chiếu) |
| v1 | **Hybrid** dense + BM25 (Qdrant sparse, RRF) | Tên riêng |
| v2 | v1 + **contextual chunk**: thêm « Titre / Chapitre » vào đầu mỗi đoạn trước khi embed | Mất ngữ cảnh |
| v3 | v2 + **rerank** cross-encoder (ví dụ `BAAI/bge-reranker-v2-m3`), lấy top-20 rồi giữ 5 | Độ chính xác của top-5 |
| v4 | v3 + LangGraph (xem bước 5) | Câu cần nhiều đoạn, câu trả lời bịa |

- Bảng kết quả gồm recall@5, độ đúng, độ có căn cứ, tỷ lệ từ chối đúng, độ trễ và chi phí, kèm khoảng tin cậy.
- **Báo cáo trung thực cả những thay đổi không giúp ích.** Đó cũng là một kết quả.

### Bước 5. Đồ thị LangGraph
```
START → analyse (rewrite + extract title/chapter → Qdrant filter)
      → retrieve (hybrid + rerank)
      → grade (are the chunks relevant? if not, rewrite, at most 2 retries)
      → generate (with citations)
      → verify (is the answer grounded? if not, regenerate or abstain)
      → END
```
- State gồm `question`, `rewritten`, `filters`, `docs`, `answer`, `citations`, `grounded`, `retries` và `cost`.
- Router, grader và verifier dùng **model nhỏ, rẻ**. Chỉ bước generate dùng model lớn hơn. Ghi lại chi phí theo từng node.
- Giới hạn số lần thử lại để tránh lặp vô hạn.
- `MemorySaver` để giữ hội thoại nhiều lượt theo `thread_id`. (Tùy chọn) `interrupt()` để người duyệt trước khi trả kết quả cho câu hỏi nhạy cảm.

### Bước 6. Thay giám khảo lớn bằng SLM fine-tune LoRA (điểm khác biệt của bạn)
- **Bài toán:** đầu vào là (câu hỏi, các đoạn tài liệu, câu trả lời), đầu ra là `grounded` / `not_grounded` kèm một câu giải thích ngắn.
- **Dữ liệu:**
  - Chạy pipeline trên nhiều câu hỏi tự sinh (khoảng 1.000–2.000), lấy nhãn từ giám khảo lớn.
  - Thêm **ví dụ âm tổng hợp**: sửa câu trả lời đúng thành sai (đổi tên riêng, đổi con số, thêm chi tiết không có trong tài liệu).
  - **Tách theo sách:** train trên 4 cuốn, test trên cuốn thứ 5 cộng với khoảng 50 ví dụ đã kiểm tra tay.
- **Model:** Qwen nhỏ (khoảng 1,5B–3B, chọn bản instruct có sẵn), LoRA r=16, dùng `trl` SFTTrainer với `peft`, khoảng 1–3 epoch.
- **So sánh trên tập test:**

| Giám khảo | Độ chính xác so với nhãn tay | F1 với lớp `not_grounded` | Độ trễ | Chi phí cho 1.000 câu |
|---|---|---|---|---|
| LLM lớn qua API | | | | |
| Qwen nhỏ, prompt zero-shot | | | | |
| **Qwen nhỏ + LoRA** | | | | |

- Kết luận phải trung thực: SLM có đủ tốt để thay giám khảo lớn trong sản xuất hay không, và với ngưỡng nào.

### Bước 7. API, Docker, MCP (tùy chọn)
- FastAPI:
  - `POST /ask {question, thread_id}` trả về `{answer, citations, grounded, cost_eur, latency_ms}`;
  - `GET /health`.
- `docker compose up` chạy Qdrant và API. Model LoRA tải qua volume.
- (Tùy chọn) **MCP server** đưa ra tool `search_livres`, để một client tương thích MCP như Claude Desktop dùng được.

### Bước 8. README và tóm tắt 1 trang
- **README:**
  - vấn đề;
  - sơ đồ kiến trúc;
  - tập đánh giá: cách tạo, kích thước, các loại câu hỏi;
  - **bảng ablation**, bảng giám khảo;
  - hạn chế (tập nhỏ, giám khảo LLM có thể sai, corpus là văn học chứ không phải tài liệu nội bộ);
  - các bước tiếp theo, ví dụ áp dụng cho tài liệu SharePoint qua Microsoft Graph.
- **`ONE_PAGER.md`:** 5 con số quan trọng nhất cùng 3 bài học. Đây là thứ bạn đọc trên tàu và kể cho Vincent.

---

## 4. Chuẩn bị nói với Vincent

- **Mở đầu (30 giây):** câu chuyện ở mục 0, kèm 2–3 con số thật từ bảng kết quả.
- **Nếu Vincent hỏi "pourquoi ces choix ?":** mỗi thay đổi đều đi từ một loại lỗi đã được đếm. Không chọn theo xu hướng.
- **Nếu Vincent hỏi về việc áp dụng ở Hachette:**
  > *« Le même protocole s'applique à des documents internes, par exemple SharePoint via Microsoft Graph : on construit d'abord un petit jeu d'évaluation avec les métiers, puis on itère. »*
- **Nếu Vincent hỏi về HAMI:**
  > *« Le problème que vous décrivez, vérifier la qualité de ce qui est généré, c'est exactement ce que mesure le nœud de vérification, et le juge SLM rend cette vérification assez bon marché pour être systématique. »*
- **Thành thật về giới hạn:** tập đánh giá nhỏ, và corpus là văn học chứ không phải tài liệu thật của doanh nghiệp.

---

## 5. Lời dặn cho Claude Code trên server

> Build this project step by step, following sections 1–3. After each step, stop, show me the results, and commit. Check the installed library versions and adapt the code. Never invent numbers: every number in README.md and ONE_PAGER.md must come from a script in `eval/` that I can rerun. Use a multilingual embedding model suited to French. Keep the dev and test splits separate, and split the SLM judge data by book. Log all commands in COMMANDS.md. Do not commit API keys.

**Hãy tự đọc và tự chạy lại code**, vì Vincent có thể hỏi bạn chi tiết về bất kỳ dòng nào.
