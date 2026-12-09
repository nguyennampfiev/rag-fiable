# Tối 9/12 — Ôn RAG (đọc khoảng 60 phút)

> Cách đọc: đọc từ trên xuống. Mỗi mục có **ý chính**, **số liệu thật** (đo trong dự án) và **câu tiếng Pháp** để nói. Cuối file có **10 câu tự kiểm tra**: trả lời **không nhìn** tài liệu.
> ⚠️ Số liệu đánh dấu *(nháp)* là đo trên câu hỏi **chưa duyệt**: chỉ để hiểu, **chưa dùng để báo cáo**.

---

## 1. RAG là gì? Hai nửa

```
OFFLINE (làm 1 lần)                         ONLINE (mỗi câu hỏi)
sách → làm sạch → cắt chunk                 câu hỏi → encode → TÌM top-k trong Qdrant
     → embed (e5) → lưu Qdrant                       → LLM SINH câu trả lời + trích dẫn
```

- **R**etrieval (tìm) + **A**ugmented (đưa đoạn tìm được vào prompt) + **G**eneration (LLM viết câu trả lời).
- **Mắt xích quyết định = tìm kiếm.** Đoạn đúng không nằm trong top-k thì LLM giỏi đến đâu cũng chỉ còn 2 lựa chọn: **từ chối** hoặc **bịa**.

> 🇫🇷 « Hors ligne, on prépare : nettoyage, chunks, embeddings, Qdrant. En ligne, on **recherche** puis un LLM **génère** avec des citations. Le maillon critique, c'est la recherche. »

---

## 2. OFFLINE: chuẩn bị dữ liệu

### 2.1 Làm sạch và tách chương
- 5 tiểu thuyết Pháp **thuộc phạm vi công cộng** (Gutenberg): Verne, Hugo, Maupassant, Zola, Dumas. **159 chương, ~608 000 từ.**
- Tại sao công cộng? Hachette là **nhà xuất bản**: bản quyền là chuyện cốt lõi của họ.
- Tách theo **chương trước**, nên chunk không bao giờ vắt qua 2 chương. `chap_idx` (1…N) xử lý được chuyện sách đánh số lại từ đầu ở mỗi phần.

### 2.2 Cắt chunk: 500 token, chồng lấn 50
- **2 429 chunk.** Dài nhất 505 token (tính cả tiền tố) ≤ 512.
- **Tại sao 500?** e5 có **giới hạn kiến trúc 512 token**: bảng vị trí chỉ có 514 dòng. Chunk dài hơn bị **cắt âm thầm**: nửa sau không được encode nhưng vẫn được gửi cho LLM, và trở thành **không thể tìm thấy**.
- **Chọn kích thước phụ thuộc vào gì? M-Q-C:** **M**odèle (giới hạn), **Q**uestions (sự kiện nhỏ thì chunk nhỏ, tóm tắt thì chunk lớn), **C**oût. Không đoán, mà **đo trên dev**.
- **Chồng lấn 50:** câu trả lời nằm vắt ranh giới vẫn xuất hiện trọn trong ít nhất 1 chunk.
- **Phát hiện:** **21 %** chunk kết thúc **giữa một từ**, vì tokenizer chia từ thành mảnh. Ảnh hưởng nhỏ nhờ chồng lấn. **Không sửa**, để giữ `chunk_id` ổn định cho tập eval.
- **`chunk_id` ổn định** (`verne_tour_du_monde__c012__003`): mọi version v0…v4 dùng **cùng** bộ chunk, nên nhãn đánh giá vẫn đúng và so sánh được.

> 🇫🇷 « 500, c'est le maximum que permet e5. La bonne taille dépend du modèle, des questions et du coût : je la mesure sur le jeu dev. »

### 2.3 Embedding: e5 và tiền tố
- `multilingual-e5-base`: 768 chiều, tốt cho tiếng Pháp, chạy được trên CPU (embed 2 429 chunk mất **311 s**).
- **Tiền tố `query:` / `passage:`**: e5 được huấn luyện **bất đối xứng**. Tiền tố cho model biết **vai trò** của đoạn text.
- **Đã đo** *(nháp, n=40)*: recall@5 = **0,38** với `query:`, **0,30** không tiền tố, **0,20** nếu dùng sai `passage:`. Thiếu tiền tố thì không báo lỗi, chỉ **kém đi âm thầm**.

### 2.4 Qdrant: một điểm = 3 phần
```
id (UUID)  +  vecteur (768 số, "dấu vân tay ý nghĩa")  +  payload (JSON: titre, chapitre, chap_idx, text…)
```
- **e5 chỉ đọc text**, **không đọc payload**. Vecteur **không biết** đoạn văn thuộc chương mấy.
- **Payload** dùng để: (1) **lọc** trước khi xếp hạng, (2) **lấy text và chunk_id** để gửi cho LLM và trích dẫn.
- **Qdrant hay FAISS?** FAISS là **thư viện** (rất nhanh, chỉ có vecteur). Qdrant là **cơ sở dữ liệu**: payload, **lọc ngay trong lúc tìm**, hybrid BM25, API, tự host được (dữ liệu ở lại công ty). Có PostgreSQL rồi thì pgvector là lựa chọn nghiêm túc.
- Với 2 429 điểm, Qdrant **không xây HNSW** (`indexed_vectors_count: 0`) mà quét toàn bộ, tức tìm kiếm **chính xác**.

---

## 3. ONLINE: tìm kiếm và sinh câu trả lời

### 3.1 Vấn đề "chương 12"
| Tìm « Que se passe-t-il au chapitre 12 du Tour du monde ? » | Kết quả |
|---|---|
| dense, **không lọc** | chương 37, Monte-Cristo, Notre-Dame… chỉ 1/5 đúng, và do may mắn |
| dense, **lọc** `book=verne` + `chap_idx=12` | **5/5** đúng chương 12 |

**Bài học:** *thông tin có cấu trúc (số chương, tên sách) thì dùng **filtre**; ý nghĩa thì dùng **vecteur**.*

### 3.2 Ai tạo ra filtre? Nút `analyse` (`src/analyse.py`)
- **LLM nhỏ trích xuất** những gì người dùng nói: sách, phần, chương.
- **Code dịch** sang id nội bộ (`chap_idx`). LLM **không bao giờ** đoán id.
- Thử trên 7 câu: 3 thành công, 4 thất bại (id sai `"verne"`, bỏ sót "livre troisième", tự tin "haute" với câu mơ hồ).
- **Filtre của Qdrant luôn chính xác; cái có thể sai là bước LLM trích xuất.** **Filtre sai còn tệ hơn không có filtre**, vì nó loại hẳn câu trả lời đúng. Cách phòng: danh sách id đóng, chỉ lọc khi câu hỏi nói rõ, có đường lui (tìm lại không lọc), và **đo**.

### 3.3 Score cosinus **không phải** xác suất
- Câu **có** đáp án: 0,855. Câu **không có** đáp án (« salaire de Passepartout »): **0,82**. Chunk **sai** (chương 37): 0,816 > chunk **đúng**: 0,811.
- → **Không có ngưỡng nào** quyết định được việc từ chối trả lời. Phải **đọc nội dung**: LLM được dặn "nếu không đủ thì nói *Je ne sais pas*", cộng với nút **verify**.

### 3.4 Chọn bao nhiêu chunk (top-k)? *(nháp, n=60)*
| k | 1 | 3 | 5 | 10 | 20 |
|---|---|---|---|---|---|
| recall@k | 0,07 | 0,25 | **0,32** | 0,37 | **0,55** |

- Top-3 rẻ hơn nhưng **mất ~1/4** số câu trả lời đúng so với top-5.
- **recall@20 = 0,55**: rất nhiều đoạn đúng **được tìm thấy nhưng xếp hạng thấp**. Đó là lý do cần **rerank** (v3): tìm 20, xếp hạng lại, giữ 5.
- Chi phí sinh câu trả lời: **~0,0004 $/câu**, không đáng kể ở đây. **Vấn đề thật là recall.**

### 3.5 Pipeline v0 (`src/rag.py`)
dense top-5, rồi `mistral-small-2603` trả lời **bằng tiếng Pháp**, **trích dẫn `[chunk_id]`**, và nói « Je ne sais pas d'après les documents fournis » nếu không đủ thông tin.

---

## 4. ĐÁNH GIÁ: trái tim của dự án

### 4.1 Tại sao?
Không có đánh giá thì **không biết** sai ở **tìm kiếm** hay ở **sinh câu trả lời**, và mọi "cải tiến" chỉ là mò mẫm. Tin tuyển dụng ghi đúng điều này: *« enjeux d'évaluation, de fiabilité et de maîtrise des coûts »*.

### 4.2 Tập câu hỏi (60 câu sau khi duyệt, 4 loại × 15)
| Loại | Kiểm tra | Ví dụ |
|---|---|---|
| factuel | một chi tiết | « nom de l'archidiacre ? » |
| multi | ghép **2 đoạn** xa nhau | « pourquoi Fix suit Fogg, et la fin ? » |
| chapitre | tìm theo cấu trúc | « que se passe-t-il au chapitre 12 ? » |
| hors_corpus | **phải từ chối** | « salaire de Passepartout ? » |

- LLM **sinh nháp**, **con người duyệt**. Ví dụ lỗi đã thấy: câu q078 nói "tuổi Dantès không có trong sách", nhưng sách viết « **dix-neuf ans** ». Câu q032 hỏi về con dê Djali, mà sách có viết « Gringoire **parvint à sauver la chèvre** ».
- **dev (20)** để điều chỉnh, **test (40)** để báo cáo **một lần**. Chọn tham số trên test là **rò rỉ dữ liệu** (fuite).
- **Đặt KPI trước khi đo** để không "dời cột gôn". Ví dụ: ancré ≥ 90 %, refus correct ≥ 80 %, exact ≥ 70 %, < 3 s.

### 4.3 Chỉ số
- **Tìm kiếm:** recall@5 (ít nhất 1 chunk đúng trong top-5), MRR (chunk đúng đứng hạng mấy).
- **Câu trả lời** (LLM giám khảo, rubric cố định): **exact** (đúng), **ancré** (mọi khẳng định đều có trong các đoạn được trích), **refus correct** (từ chối đúng chỗ), **refus à tort** (từ chối sai chỗ).
- **Giám khảo = Mistral Large 4.** Đắt **gấp ~7 lần** bước sinh câu trả lời (~0,0027 $/câu), vì nó "suy nghĩ" khoảng 1 000 token, bị tính tiền. Phải **kiểm tra bằng tay ~20 câu** để biết giám khảo có đáng tin không.
- **Khoảng tin cậy 95 % (bootstrap):** với 40 câu, con số chỉ là **xấp xỉ**. Chỉ kết luận khi chênh lệch **lớn**.

> 🇫🇷 « Avec 40 questions, mes chiffres sont approximatifs : je donne un intervalle de confiance et je ne conclus que sur les grands écarts. »

### 4.4 Model đã "thuộc" các tác phẩm kinh điển
Không có RAG, Mistral vẫn trả lời đúng "Passepartout là ai". → **Đúng ≠ có căn cứ**, nên phải đo **riêng** hai thứ. Với tài liệu nội bộ (Hachette), trí nhớ của model không giúp được gì.

---

## 5. Thang cải tiến: mỗi bước nhắm vào một lỗi đã đếm

| Version | Thay đổi | Nhắm lỗi | Đã thấy gì |
|---|---|---|---|
| v0 | dense | (tham chiếu) | |
| v1 | **hybrid dense + BM25** (RRF) | tên riêng | |
| v2 | **ngữ cảnh** "Titre / Chapitre" trong text | mất ngữ cảnh | *(nháp)* chương **0,20 → 0,60**, nhưng sự kiện **0,38 → 0,28** ↓ |
| v3 | **rerank** top-20 → 5 | xếp hạng | được biện minh bởi recall@20 = 0,55 |
| v4 | **LangGraph** (analyse, grade, rewrite, verify) | multi-hop, bịa | |

**Bài học v2:** giả thuyết đầu tiên (chunk bị cắt cuối) là **sai**: đã kiểm tra, bằng chứng bị mất nằm ở token 28 và 76. Giả thuyết còn lại: tên sách trong mọi chunk **lấn át** độ tương đồng. → **Không có giải pháp duy nhất**, nên **định tuyến theo loại câu hỏi** (nút `analyse`).

> 🇫🇷 « Chaque changement part d'un type d'erreur que j'ai compté, pas d'une mode. Et je rapporte aussi ce qui n'aide pas. »

---

## 6. Rộng hơn dự án (đọc thêm `PANORAMA_RAG.md`)

- **Long context hay RAG?** Đưa cả cuốn sách (~200 k token) vào Large 4 tốn ≈ **0,14 $/câu**, so với ≈ **0,0004 $** của RAG: ~**350 ×**. Thêm: độ trễ, trích dẫn, quy mô, **quyền truy cập**.
- **Agentic RAG:** LLM **tự quyết** các bước (định tuyến, chấm độ liên quan, tìm lại, kiểm tra). Bước 5 của dự án chính là nó.
- **Multi-hop:** chia nhỏ câu hỏi, tìm nhiều vòng, GraphRAG.
- **10 nhóm vấn đề khi lên production:** đánh giá, hallucination, chi phí, dữ liệu cập nhật, **phân quyền** (SharePoint → payload Qdrant), RGPD, **prompt injection**, đọc PDF/bảng, độ trễ, bản quyền. Dự án làm sâu phần **đo lường**; các phần còn lại thì biết **gọi tên** và đề xuất làm tiếp.
- **SLM** (Small Language Model, ~0,5–10 tỷ tham số: Qwen, Gemma, Ministral…): rẻ, nhanh, tự host được. **Fine-tune LoRA cho một việc hẹp** (ví dụ giám khảo "có căn cứ / không") có thể thay LLM đắt tiền. Đó là bước 6.

---

## 7. Những bài học "thật" trong ngày (để kể)
1. **Ghim phiên bản model:** `mistral-large-latest` đã đổi thành model suy luận. Nếu alias đổi giữa các version thì ablation vô nghĩa.
2. **Model suy luận dùng hết `max_tokens` để "nghĩ"**, nên trả về text rỗng. Phải tăng giới hạn và **báo lỗi rõ ràng**.
3. **GitHub push protection** đã chặn một commit chứa key (file `:wq`). Từ đó thêm hook pre-commit.
4. **Kiểm soát chi phí:** key có trần chi tiêu + ngày hết hạn, mỗi lần gọi ghi lại chi phí thật, có cache, và giới hạn ngân sách trong code ($8). Tổng chi đến giờ: **~0,12 $**.

---

## 8. Tự kiểm tra: trả lời KHÔNG nhìn tài liệu (nói to bằng tiếng Pháp nếu được)

1. Hai nửa của RAG là gì? Mắt xích nào quyết định?
2. Tại sao 500 token? Nếu 1 000 thì chuyện gì xảy ra **âm thầm**?
3. Kích thước chunk phụ thuộc vào 3 điều gì? Chọn bằng cách nào, **trên tập nào**?
4. Tại sao cần tiền tố `query:`? Bạn đã đo được gì?
5. Một điểm Qdrant gồm những gì? e5 có đọc payload không?
6. Tại sao dense thất bại với « chapitre 12 »? Hai cách sửa?
7. Filtre có thể sai không? Sai ở đâu? Phòng tránh thế nào?
8. Score 0,82 có chứng minh đáp án nằm trong sách không?
9. Tại sao recall@20 = 0,55 lại biện minh cho reranker?
10. Tại sao phải đo **riêng** "đúng" và "có căn cứ"?

*(Đáp án: mục 1 → 4 ở trên, và `ORAL_entretien.md`.)*

---

## 9. Ngày mai: LangGraph + LangChain

**Ở session mới** (thư mục `agent-voyage`): làm theo `PROJET_AGENT_VOYAGE.md`.

Từ vựng cần biết trước (5 phút):
| Từ | Nghĩa |
|---|---|
| **LangChain** | bộ linh kiện: model, prompt, tool, retriever |
| **LangGraph** | khung điều phối: **đồ thị có trạng thái**, có vòng lặp |
| **State** | "bộ nhớ chung" mà mọi node đọc và ghi |
| **Node** | một hàm Python: nhận state, trả về phần cập nhật |
| **Edge / conditional edge** | đi tiếp cố định / **rẽ nhánh** theo một hàm |
| **Tool calling** | LLM trả về "hãy gọi tool X với tham số Y", code thực hiện rồi trả kết quả lại |
| **ReAct** | vòng lặp *suy nghĩ → hành động (tool) → quan sát → …* |
| **Checkpointer (`MemorySaver`)** | lưu state theo `thread_id`, cho hội thoại nhiều lượt |
| **`interrupt()`** | dừng lại để **người duyệt** trước một hành động quan trọng |

Sau khi quen LangGraph ở app du lịch, ta sẽ đưa nó vào **RAG (bước 5)**: `analyse → retrieve → grade → (rewrite) → generate → verify`.

---

**Thứ tự đọc tối nay:** file này (60') → `ORAL_entretien.md` (đọc to A1–A5, 20') → *(nếu còn sức)* `PANORAMA_RAG.md`.

---

## 10. Các kỹ thuật RAG chính (kiến thức đến giữa 2026)

> Không cần thuộc hết. Với mỗi kỹ thuật, nhớ **1 câu: nó sửa lỗi gì** và **khi nào dùng**. Năm và tên bài báo chỉ để tham khảo; nên kiểm tra lại cái mới nhất trước buổi phỏng vấn.

### A. Cắt và đánh chỉ mục (indexing)
| Kỹ thuật | Ý tưởng | Sửa lỗi gì | Dự án |
|---|---|---|---|
| Cắt cố định / đệ quy | cửa sổ token, hoặc chia theo đoạn rồi câu | đơn giản, làm baseline | v0 |
| Cắt theo **cấu trúc** | theo heading, bảng, hàm code | không cắt giữa một ý | đề xuất (code mainframe → cắt theo hàm) |
| **Semantic chunking** | cắt khi ý nghĩa thay đổi | chunk "trọn ý" | lợi ích **chưa ổn định**, phải đo |
| **Contextual retrieval** (Anthropic, 2024) | LLM viết 1–2 câu ngữ cảnh cho mỗi chunk trước khi embed và trước BM25 | chunk "mồ côi" ngữ cảnh | v2 (bản đơn giản: tiêu đề + chương) |
| **Late chunking** (Jina, 2024) | embed **cả tài liệu** trước, rồi mới cắt vecteur theo chunk | chunk vẫn "nhớ" ngữ cảnh xung quanh | cần model đọc dài |
| **Parent–child / small-to-big** | tìm trên chunk **nhỏ**, gửi đoạn **lớn** bao quanh | tìm chính xác mà vẫn đủ ngữ cảnh | ý tưởng tiếp theo |
| **RAPTOR** (2024) | cây tóm tắt nhiều tầng: chunk → tóm tắt nhóm → tóm tắt cả sách | câu hỏi **tổng quát** ("chủ đề của tiểu thuyết?") | — |
| **Multi-vector / ColBERT** | một vecteur **cho mỗi token**, so sánh chi tiết | độ chính xác cao hơn | tốn bộ nhớ |

### B. Phía câu hỏi (query)
| Kỹ thuật | Ý tưởng | Dự án |
|---|---|---|
| **Viết lại câu hỏi** | LLM diễn đạt lại cho dễ tìm | nút `rewrite` |
| **Multi-query** | sinh nhiều cách hỏi, gộp kết quả | — |
| **HyDE** (2022) | LLM viết một **câu trả lời giả định**, rồi tìm bằng nó (giống đoạn văn hơn là câu hỏi) | — |
| **Chia nhỏ câu hỏi** (decomposition) | câu multi-hop thành các câu con | loại `multi` |
| **Self-query / filtre metadata** | LLM trích sách, chương… thành filtre | `src/analyse.py` |
| **Định tuyến** (routing) | mỗi loại câu hỏi một chiến lược | kết luận của thí nghiệm v2 |

### C. Tìm kiếm và xếp hạng
| Kỹ thuật | Ý tưởng | Dự án |
|---|---|---|
| **Hybrid dense + BM25**, gộp bằng **RRF** | ý nghĩa + từ khóa chính xác (tên riêng, mã số) | v1 |
| **Sparse học được** (SPLADE, sparse của bge-m3) | BM25 "thông minh" hơn | phương án cho v1 |
| **Reranker cross-encoder** | đọc **cặp** (câu hỏi, đoạn) cùng lúc, chính xác hơn nhưng chậm hơn → chỉ dùng trên top-20 | v3 |
| **MMR** | đa dạng hóa top-k, tránh 5 đoạn giống hệt nhau | — |

### D. Phía sinh câu trả lời
- **Trích dẫn bắt buộc** + **cho phép từ chối** (« Je ne sais pas »): dự án đã làm.
- **"Lost in the middle"** (2023): LLM dễ bỏ qua thông tin nằm **giữa** ngữ cảnh dài. Nên đặt đoạn tốt nhất ở **đầu hoặc cuối**, và đừng nhồi quá nhiều chunk.
- **Nén ngữ cảnh** (context compression): chỉ giữ câu liên quan, nên rẻ hơn và ít nhiễu hơn.

### E. RAG "agentic" và thích ứng
| Kỹ thuật | Ý tưởng |
|---|---|
| **Self-RAG** (2023) | model tự quyết khi nào cần tìm và **tự đánh giá** câu trả lời |
| **Corrective RAG / CRAG** (2024) | **chấm** các đoạn tìm được; kém thì viết lại câu hỏi hoặc tìm nguồn khác |
| **Adaptive RAG** | định tuyến theo độ khó: không tìm / tìm 1 lần / tìm nhiều vòng |
| **Tìm nhiều vòng** (IRCoT…) | suy luận → tìm thêm → suy luận… cho multi-hop |
| **Agent có tool** | RAG trở thành **một tool** trong nhiều tool (app du lịch: `search_guide`) |

→ **Bước 5 của dự án** = CRAG + Adaptive + verify, viết bằng LangGraph.

### F. Dựa trên đồ thị
- **GraphRAG** (Microsoft, 2024): LLM trích **thực thể và quan hệ** thành đồ thị, rồi tóm tắt từng "cộng đồng". Mạnh với câu hỏi **toàn cục** ("các mối quan hệ của Fogg trong cả cuốn sách?"). Nhưng **xây đồ thị rất tốn** (gọi LLM trên mọi chunk).
- **LightRAG** (2024): phiên bản nhẹ hơn.

### G. Tài liệu nhiều hình ảnh, bảng, PDF
- **ColPali** (2024): embed **ảnh của trang PDF** trực tiếp, không cần OCR. Hợp với tài liệu có bảng, sơ đồ (rất phổ biến trong doanh nghiệp).

### H. Ngữ cảnh dài và cache
- **Long context:** model đọc 1 triệu token, nhưng đắt (~350 × so với RAG trong dự án), chậm, không có trích dẫn.
- **Prompt caching** / **CAG** (cache-augmented generation): với bộ tài liệu **nhỏ và ít thay đổi**, nạp sẵn vào cache của model thay vì tìm kiếm. Đây là lựa chọn thay thế RAG trong một số trường hợp.

### I. Đánh giá
- Kiểu **RAGAS**: *faithfulness* (= "ancré"), *answer relevancy*, *context precision / recall* (= recall@k).
- **LLM-as-judge** phải được **hiệu chỉnh** bằng nhãn của người. Có các thiên lệch: thích câu dài, thích văn phong của chính nó.
- **Giám khảo nhỏ fine-tune** (SLM + LoRA): rẻ, đủ để kiểm tra **mọi** câu trả lời. Đó là bước 6.

---

## 11. Các vấn đề khi đưa RAG vào thực tế, và hướng giải quyết

| # | Vấn đề | Biểu hiện | Hướng giải quyết | Dự án |
|---|---|---|---|---|
| 1 | **Không đo được** | sửa mò, không biết lỗi ở tìm kiếm hay sinh câu trả lời | tập eval + chỉ số tách riêng + KPI đặt trước | ✅ cốt lõi |
| 2 | **Bịa (hallucination)** | trả lời tự tin nhưng sai | trích dẫn, kiểm tra căn cứ, cho phép từ chối | ✅ |
| 3 | **Chi phí** | API, hạ tầng, **nhân sự** (MLE, DevOps, data) | đo chi phí mỗi câu, cache, model nhỏ cho bước dễ, SLM | ✅ |
| 4 | **Dữ liệu cũ** | tài liệu đổi mỗi ngày, bot lạc hậu | đánh chỉ mục **từng phần** (delta query của Microsoft Graph), xóa và cập nhật theo `doc_id` | ❌ → đề xuất |
| 5 | **Phân quyền** | người dùng thấy tài liệu không được phép xem | lưu **nhóm được phép** vào payload Qdrant, **lọc theo người dùng** | ❌ → đề xuất |
| 6 | **RGPD / GDPR** | quyền được xóa, dữ liệu cá nhân, nhật ký truy cập | xóa điểm theo `doc_id`, che dữ liệu cá nhân, log audit | ❌ → đề xuất |
| 7 | **Bảo mật** | **prompt injection** giấu trong tài liệu ("bỏ qua mọi chỉ dẫn…"), rò rỉ dữ liệu | coi tài liệu là **dữ liệu, không phải lệnh**; giới hạn tool; kiểm tra đầu ra | ❌ → biết gọi tên |
| 8 | **Đọc tài liệu khó** | PDF, bảng, ảnh scan | parser tốt, ColPali | ⚠️ |
| 9 | **Độ trễ và tải** | chậm khi nhiều người dùng | cache, model nhỏ, HNSW + quantization, streaming | ⚠️ đã đo độ trễ |
| 10 | **Bản quyền** | dùng nội dung không được phép | nguồn có giấy phép rõ ràng | ✅ phạm vi công cộng |

> 🇫🇷 « En production, le RAG, c'est 10 % de modèle et 90 % de données, de mesure et d'exploitation. Mon projet traite à fond la **mesure**, qui conditionne tout le reste ; pour Hachette, j'ajouterais la synchronisation SharePoint, les droits d'accès dans les métadonnées Qdrant, l'effacement RGPD et la protection contre l'injection de prompt. »
