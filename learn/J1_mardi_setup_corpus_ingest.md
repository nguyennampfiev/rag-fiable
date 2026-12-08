# Ngày 1 (Thứ Ba 8/12) — Setup, corpus, ingest

> Cách học: đọc phần 1–3, **tự chạy** phần 4, rồi trả lời phần 5 bằng lời của bạn (tiếng Việt hay tiếng Pháp đều được) trong chat với Claude. Claude sẽ chấm, hỏi lại chỗ còn mơ hồ, rồi mới chuyển sang ngày 2.

---

## 1. Bức tranh toàn cảnh: RAG có 2 nửa

```
 ───────── OFFLINE (làm 1 lần, hôm nay) ─────────          ─────── ONLINE (mỗi câu hỏi, từ mai) ───────

 Gutenberg .txt                                             question (FR)
     │  corpus.py : bỏ header/licence, tách chương              │  "query: " + e5  → vecteur 768d
     ▼                                                          ▼
 chapters.jsonl (159 chương + métadonnées)               Qdrant : top-5 cosinus   ← (v1: +BM25, v3: +rerank)
     │  ingest.py : cắt 500 token, chồng 50                     │
     ▼                                                          ▼
 chunks.jsonl (chunk_id ổn định)                         LLM : réponse + citations [chunk_id]
     │  "passage: " + e5  → vecteur 768d                        │
     ▼                                                          ▼
 Qdrant collection livres_v0_dense                       eval/ : recall@5, exact, grounded, refus, coût, latence
   (vecteur + payload: titre, chapitre, texte…)
```

**Ý chính:** chất lượng câu trả lời bị giới hạn bởi retrieval. Nếu đoạn đúng không nằm trong top-5, LLM giỏi đến đâu cũng chỉ có 2 lựa chọn: từ chối hoặc **bịa**. Vì vậy cả dự án xoay quanh việc *đo* retrieval và *đo* độ có căn cứ (grounded).

---

## 2. Hôm nay đã làm gì (và file nào)

| File | Vai trò |
|---|---|
| `src/config.py` | Mọi tham số ảnh hưởng kết quả ở 1 chỗ (model, 500/50, seed, tên collection) |
| `src/corpus.py` | Tải 5 sách, bỏ header/licence Gutenberg, tách chương → `data/chapters.jsonl` |
| `src/ingest.py` | Cắt chunk 500/50 → embed e5 → index Qdrant `livres_v0_dense` |
| `src/search.py` | Tìm kiếm bằng tay để *nhìn* retrieval |
| `scripts/qdrant_start.sh` | Chạy Qdrant bằng Apptainer (server không có Docker daemon) |
| `docker-compose.yml` | Cùng image Qdrant, cho máy có Docker (bước 7) |
| `COMMANDS.md` | Nhật ký lệnh để chạy lại toàn bộ |

Corpus (đếm chương khớp với mục lục của từng cuốn):

| Sách | Chương | Từ |
|---|---|---|
| Verne, *Le Tour du monde en 80 jours* | 37 | 66 371 |
| Hugo, *Notre-Dame de Paris* | 59 | 168 070 |
| Maupassant, *Bel-Ami* | 18 | 103 477 |
| Zola, *Au Bonheur des Dames* | 14 | 149 254 |
| Dumas, *Monte-Cristo* tome I | 31 | 121 293 |
| **Tổng** | **159** | **608 465** |

**2 429 chunks** (trung bình 489 token kể cả tiền tố, tối đa 505 ≤ 512 → không chunk nào bị cắt cụt; 22 chunk < 100 token = đuôi chương). Embed trên CPU (16 luồng): **311 s**.

---

## 3. Mỗi quyết định và **TẠI SAO** (đây là thứ Vincent sẽ hỏi)

### 3.1 Tại sao chỉ dùng sách thuộc phạm vi công cộng?
Hachette là **nhà xuất bản**: bản quyền là cốt lõi kinh doanh của họ. Đưa sách còn bản quyền vào một hệ thống AI là đúng chủ đề nhạy cảm nhất với họ (các vụ kiện giữa NXB và công ty AI). Chọn Gutenberg cho thấy bạn hiểu ngành.
> 🇫🇷 *« J'ai choisi uniquement des œuvres du domaine public : pour un éditeur, le respect du droit d'auteur n'est pas un détail technique. »*

### 3.2 Tại sao tách theo **chương** trước rồi mới cắt chunk?
- Chunk không bao giờ nằm vắt qua 2 chương → métadonnée `chapitre` luôn đúng.
- Có `chap_idx` toàn cục (1..N) vì Notre-Dame và Bel-Ami **đánh số lại từ I** ở mỗi phần: "chương XII" có thể mơ hồ, còn `chap_idx=12` thì không.
- Câu hỏi loại 3 (« Que se passe-t-il au chapitre 12 ? ») cần thông tin này. Ngày 5, nút `analyse` của LangGraph sẽ trích "chương 12" thành **filtre Qdrant** trên `chap_idx`.

### 3.3 Tại sao config tay cho từng sách thay vì 1 regex chung?
Mỗi file Gutenberg một kiểu (tiêu đề in hoa, tiêu đề thường, không tiêu đề, có "LIVRE", có "PARTIE", có chú thích `[12]`...). Config tường minh = **dễ kiểm chứng**: script tự kiểm tra số chương và báo lỗi nếu chương nào < 200 từ. Trong môi trường doanh nghiệp, *data cleaning* thường chiếm phần lớn công sức RAG.

### 3.4 Tại sao 500 token, chồng lấn 50?
- **Đây là baseline cố ý ngây thơ.** Mục tiêu: có điểm xuất phát để *đo* cải tiến, không phải tối ưu ngay.
- 500 không phải số ngẫu nhiên: **e5 cắt cụt ở 512 token**. 500 + `"passage: "` + 2 token đặc biệt ≈ 505 ≤ 512. Chunk lớn hơn sẽ bị cắt **âm thầm**: phần cuối không bao giờ được embed, nhưng vẫn gửi cho LLM. Đây là một lỗi kinh điển.
- Đo bằng **token của chính tokenizer e5**, không đo bằng từ, vì model tính theo token. Tiếng Pháp ≈ 1,3–1,5 token/từ.
- Chồng lấn 50: một câu trả lời nằm vắt qua ranh giới vẫn xuất hiện trọn trong ít nhất 1 chunk.
- **Đánh đổi:** chunk lớn → nhiều ngữ cảnh, nhưng vecteur "loãng" (trung bình nhiều ý), tìm kém chính xác và tốn token LLM hơn. Chunk nhỏ → chính xác hơn nhưng mất ngữ cảnh ("il" là ai?). Lỗi "mất ngữ cảnh" này là mục tiêu của v2.

### 3.5 Tại sao cắt bằng `offset_mapping`?
Để chunk là **đoạn văn gốc chính xác** (không phải text giải mã lại từ token). Trích dẫn cho người dùng phải đúng từng chữ: đó là nền tảng của "grounded".

### 3.6 Tại sao `chunk_id` dạng `verne_tour_du_monde__c012__003` và **không đổi giữa v0..v4**?
- Tập đánh giá (ngày mai) ghi: "bằng chứng nằm ở chunk X". Nếu v2 cắt chunk khác đi, nhãn của v0 thành vô nghĩa, và **không so sánh được** các version.
- → v1–v4 thay đổi *cách tìm* (BM25, tiền tố ngữ cảnh, rerank, graph), **không** thay đổi ranh giới chunk. Đây là nguyên tắc "mỗi lần chỉ đổi một yếu tố".
- Id dễ đọc → khi phân tích lỗi (ngày 4), nhìn là biết ngay chunk thuộc sách/chương nào.
- Qdrant chỉ nhận id là số nguyên hoặc UUID → `uuid5(chunk_id)`: **tất định**, nên index lại thì ghi đè chứ không nhân đôi.

### 3.7 Tại sao `multilingual-e5-base`, và các tiền tố `query:` / `passage:`?
- Đa ngôn ngữ, tốt cho tiếng Pháp, nhỏ (278M tham số, vecteur 768d), chạy được cả trên CPU.
- e5 được huấn luyện **bất đối xứng**: câu hỏi ngắn ≠ đoạn văn dài. Tiền tố cho model biết nó đang mã hóa cái gì. Quên tiền tố là lỗi phổ biến, làm giảm chất lượng mà không báo lỗi gì.
- Lựa chọn khác: `BAAI/bge-m3` (1024d, 8192 token, **sinh được cả dense lẫn sparse**). Đây là ứng viên tốt cho v1 hybrid. Câu trả lời tốt nếu bị hỏi: « e5-base comme baseline légère ; bge-m3 serait le candidat naturel pour l'hybride. »

### 3.8 Vecteur chuẩn hóa + cosinus
Vecteur có norme 1 → cosinus = tích vô hướng. Điểm `score` trong `search.py` là độ tương đồng (càng cao càng gần). **Chú ý:** điểm tuyệt đối khó diễn giải (e5 thường cho 0,75–0,90 với mọi thứ), nên **không** dùng ngưỡng điểm để quyết định từ chối trả lời. Đó là việc của nút `verify` ở ngày 5.

### 3.9 Qdrant: collection, point, payload, index
- **Point** = id + vecteur + **payload** (JSON: titre, chapitre, texte…).
- Tìm kiếm vecteur bằng **HNSW** (đồ thị lân cận gần đúng): nhanh, xấp xỉ. **Thực tế của ta:** `indexed_vectors_count: 0`. Với 2 429 điểm (dưới `full_scan_threshold`), Qdrant **không xây HNSW** mà quét toàn bộ, vì rẻ hơn. Kết quả là tìm kiếm **chính xác**, không xấp xỉ. Nếu bị hỏi về scale: lên hàng triệu chunk thì HNSW (tham số `m`, `ef`) + quantization mới quan trọng.
- **Payload index** trên `book` và `chap_idx`: để lọc *trong lúc* tìm (filtered search) mà không phải quét hết. Ngày 5 sẽ dùng.
- Tại sao Qdrant chứ không phải FAISS? FAISS chỉ là thư viện chỉ mục. Qdrant là **cơ sở dữ liệu**: payload, filtre, sparse vectors (BM25 cho v1), fusion RRF tích hợp, API, snapshot.

### 3.10 Hạ tầng: Apptainer, đĩa local
- Server HPC không cho chạy Docker daemon (lý do bảo mật: daemon chạy bằng root). **Apptainer** chạy cùng image Docker mà không cần root. Đây là chuẩn trong HPC.
- Dữ liệu Qdrant nằm trên **đĩa local** (`/var/tmp`) vì Qdrant khuyên không dùng NFS (mmap/khóa file). Mất cũng không sao: index là **dữ liệu dẫn xuất**, chạy lại `ingest.py` là có. Nguồn sự thật là `chunks.jsonl` + code.

---

## 4. Tự làm (bắt buộc, Vincent có thể hỏi bất kỳ dòng nào)

```bash
cd /nfs/scratch/ctluong/rag-qdrant
export HF_HOME=/nfs/scratch/ctluong/.hf-cache
./scripts/qdrant_start.sh

# a) Nhìn 1 chương và 1 chunk thật
head -c 600 data/chapters.jsonl; echo
sed -n '100p' data/chunks.jsonl | head -c 800; echo

# b) Tìm kiếm thử: 1 câu dễ, 1 câu "theo chương", 1 câu không có đáp án
.venv/bin/python src/search.py "Quel est le nom du domestique de Phileas Fogg ?"
.venv/bin/python src/search.py "Que se passe-t-il au chapitre 12 du Tour du monde ?"
.venv/bin/python src/search.py "Quel est le salaire de Passepartout ?"

# c) Giao diện web Qdrant (nếu có port-forward): ssh -L 6333:localhost:6333 cali3
#    rồi mở http://localhost:6333/dashboard
```

Ghi lại: với câu "chương 12", top-5 có đúng là chương 12 không? Tại sao (nghĩ về: vecteur có chứa thông tin "chương 12" không)?

---

## 5. Câu hỏi kiểm tra (trả lời cho Claude)

1. Vẽ lại (bằng lời) 2 nửa offline/online của RAG. Bước nào giới hạn chất lượng nhiều nhất, và tại sao?
2. Tại sao chunk 500 token chứ không phải 1000 với model này? Chuyện gì xảy ra *âm thầm* nếu dùng 1000?
3. Tại sao `chunk_id` phải giữ nguyên giữa v0 và v2? Nếu không thì cái gì bị hỏng?
4. Quên tiền tố `query:` thì sao? Có thông báo lỗi không?
5. Câu hỏi « Que se passe-t-il au chapitre 12 ? » : tại sao dense retrieval thuần túy gần như chắc chắn thất bại? Ngày nào, bằng cơ chế nào, ta sẽ sửa?
6. Vincent hỏi: « Pourquoi Qdrant et pas une simple librairie comme FAISS ? » → trả lời bằng 2–3 câu tiếng Pháp.
7. Vincent hỏi: « Pourquoi des livres du domaine public ? » → 1 câu tiếng Pháp.
8. (Bẫy) Score cosinus của top-1 là 0,82. Có thể kết luận câu trả lời nằm trong corpus không?

---

## 6. Kết quả thật của ngày 1

Ba câu thử với `src/search.py` (dense v0, top-5):

| Câu hỏi | Top-5 | Nhận xét |
|---|---|---|
| « Quel est le nom du domestique de Phileas Fogg ? » | #1 = Verne ch. I (0,855) | ✅ Đúng chương Passepartout được thuê. Câu dễ: từ vựng của câu hỏi giống đoạn văn. |
| « Que se passe-t-il au chapitre 12 du Tour du monde ? » | #1 = Verne ch. **XXXVII**; #2 **Monte-Cristo**; #4 Verne ch. XII; #5 **Notre-Dame** | ❌ Vecteur **không biết** "chương 12": số chương nằm trong payload, không nằm trong text được embed. Ch. XII ở #4 chỉ là may mắn. Có cả sách khác lọt vào dù câu hỏi ghi rõ tên sách. → sửa bằng **v2** (thêm "Titre/Chapitre" vào text embed) và **filtre Qdrant** ở nút `analyse` (ngày 5). |
| « Quel est le salaire de Passepartout ? » (không có trong sách, đã kiểm tra bằng grep) | 5 chunk Verne, score **0,81–0,82** | ⚠️ Điểm gần **bằng** câu có đáp án (0,855) → **không thể** dùng ngưỡng score để từ chối. Bẫy: ch. XIV có « Mr. Fogg lui régla **son salaire** » (lương của **người dẫn đường Parsi**, không phải Passepartout) → LLM có thể bịa. Đây chính là loại câu cho tập eval ngày mai. |

**Bài học của ngày 1:** dense retrieval giỏi về *ý nghĩa* ("domestique" ≈ "serviteur"), nhưng mù với *cấu trúc* (số chương, tên sách) và không có khái niệm "không có đáp án". Hai điểm yếu này xuất hiện ngay từ ngày đầu, *trước khi* có tập eval. Ngày mai ta sẽ **đếm** chúng thay vì chỉ kể chuyện.

---

## 7. Bonus (tối 8/12): test Mistral, 2 bài học quan trọng

**a) Không bao giờ dùng `-latest`.** `mistral-large-latest` hôm nay trỏ tới `mistral-large-4`, một model *suy luận*: nó trả về khối `thinking` và tiêu hết `max_tokens=60` để "nghĩ", không còn chỗ trả lời. Nếu alias đổi giữa v0 và v3, ta sẽ so sánh **2 model khác nhau** mà không biết → ablation vô giá trị. → `config.py` ghim `mistral-small-2603` (generate) và `mistral-large-2512` (giám khảo).

**b) Model đã "đọc" sách rồi!** Không có RAG, không có đoạn văn nào, `mistral-small` vẫn trả lời đúng « Passepartout est le valet français de Phileas Fogg ». Sách nổi tiếng thuộc phạm vi công cộng nằm sẵn trong dữ liệu huấn luyện. Hệ quả cho việc đánh giá:
- Câu trả lời **đúng** ≠ câu trả lời **dựa trên tài liệu**. Model có thể đúng nhờ trí nhớ, kể cả khi retrieval sai.
- → Vì vậy ta đo **riêng** "đúng" và "có căn cứ" (grounded = mọi khẳng định nằm trong các chunk được trích).
- → Ở Hachette, với tài liệu nội bộ (model chưa từng thấy), trí nhớ không cứu được: chỉ có retrieval. Corpus văn học nổi tiếng **dễ hơn** thực tế. Đây là một hạn chế cần nói thật.
> 🇫🇷 *« Sur des classiques, le modèle connaît souvent la réponse sans le contexte. C'est pour ça que je mesure séparément l'exactitude et l'ancrage dans les sources : sur des documents internes, la mémoire du modèle ne sauve rien. »*

**Câu hỏi 9:** Vì sao giám khảo (`mistral-large-2512`) nên **khác** model sinh câu trả lời (`mistral-small-2603`)?
