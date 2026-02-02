# Báo cáo quét & đánh giá dự án Movie AI Chatbot

> Đánh giá toàn diện sau khi mở lại dự án cũ – các vấn đề thiếu chuyên nghiệp và hướng cải thiện.

---

## 1. Tổng quan dự án

| Thành phần | Mô tả |
|------------|--------|
| **Mục đích** | Ứng dụng chatbot tư vấn phim: tìm kiếm ngữ nghĩa (RAG) + gợi ý phim tương tự (TF-IDF). |
| **Frontend** | HTML5, JavaScript, Tailwind CSS (CDN), Marked.js – giao diện Neon/Cyberpunk. |
| **Backend** | Flask (Python), API `/chat`, phục vụ `index.html`. |
| **AI/ML** | LangChain + Gemini 2.5 Flash, Pinecone, Sentence-Transformers, Helsinki-NLP (dịch), TF-IDF (Scikit-learn). |
| **Dữ liệu** | `tmdb_5000_movies.csv`, model đã train: `movie_recommender_2.pkl`. |

**Luồng chính:**
- **RAG:** Câu tiếng Việt → dịch (Helsinki-NLP) → embedding → Pinecone → context → Gemini → trả lời.
- **TF-IDF:** Tên phim → `MovieRecommender.recommend()` → 5 phim tương tự (không dùng LLM).

---

## 2. Cấu trúc thư mục hiện tại

```
Moviesproject-main/
├── .gitattributes
├── .gitignore              # Chỉ có .env
├── .ipynb_checkpoints/     # Checkpoint Jupyter (nên ignore hoặc dọn)
├── 1908.10084v1.pdf        # Paper – nên chuyển vào docs/ nếu cần
├── 211210740_ChuVanDung_RAGS.ipynb
├── Đề_xuất_phim.ipynb      # Tên tiếng Việt – dễ lỗi path/encoding
├── Sematic_Search.ipynb    # Sai chính tả: Sematic → Semantic
├── movie_recommender_2.pkl
├── tmdb_5000_movies.csv
├── README.md               # Chưa đủ bước cài đặt, lệnh cd sai tên thư mục
├── web/
│   ├── ap3.py              # Tên file không rõ nghĩa (nên app.py hoặc main.py)
│   ├── index.html
│   └── Moviesproject.code-workspace  # Chứa path tuyệt đối máy cá nhân
```

**Thiếu:**
- `requirements.txt` – không có danh sách dependency Python.
- `.env.example` – người mới clone không biết cần biến môi trường gì.
- Thư mục `tests/`, `docs/`, `scripts/`.
- File `LICENSE` (nếu muốn mở nguồn rõ ràng).

---

## 3. Các vấn đề thiếu chuyên nghiệp

### 3.1 Quản lý dependency & môi trường

| Vấn đề | Chi tiết |
|--------|----------|
| Không có `requirements.txt` | Không thể `pip install -r requirements.txt`, khó reproduce môi trường. |
| Không có `.env.example` | README không nêu rõ `PINECONE_API_KEY`, `GOOGLE_API_KEY`; người khác không biết tạo `.env` thế nào. |
| Không có virtualenv/venv trong README | Không hướng dẫn tạo môi trường ảo. |

### 3.2 Đặt tên & tổ chức file

| Vấn đề | Gợi ý |
|--------|--------|
| `web/ap3.py` | Đổi thành `app.py` hoặc `main.py` cho rõ. |
| `Sematic_Search.ipynb` | Đổi thành `Semantic_Search.ipynb`. |
| `Đề_xuất_phim.ipynb` | Cân nhắc tên ASCII (vd: `movie_recommendation_tfidf.ipynb`) để tránh lỗi encoding/path trên một số OS. |
| PDF trong root | Nếu là tài liệu tham khảo → chuyển vào `docs/`. |

### 3.3 Backend (`ap3.py`)

| Vấn đề | Chi tiết |
|--------|----------|
| Comment tiếng Việt + tiếng Anh lẫn lộn | Nên thống nhất một ngôn ngữ (hoặc toàn tiếng Anh cho code chuẩn quốc tế). |
| Comment dạng "Thêm thư viện này" | Không cần thiết; tên import đã đủ. |
| Dùng `print()` để log | Nên dùng module `logging` (levels: INFO, ERROR) để dễ bật/tắt và ghi file. |
| `app.run(debug=True, use_reloader=False)` | Debug=True không phù hợp production; port 5001 hardcode – nên đọc từ biến môi trường. |
| API key thiếu → `raise ValueError` khi import | Lỗi xảy ra ngay lúc start; có thể chuyển sang kiểm tra khi có request hoặc khi chạy lần đầu, kèm message rõ ràng. |
| Không có CORS config rõ ràng | `CORS(app)` mở toàn bộ; production nên giới hạn origin. |
| Không có health check | Thiếu endpoint kiểu `/health` hoặc `/` (chỉ serve HTML) cho monitoring. |

### 3.4 Frontend (`index.html`)

| Vấn đề | Chi tiết |
|--------|----------|
| API URL hardcode | `const API_BASE_URL = "http://127.0.0.1:5001"` – deploy lên domain khác sẽ sai; nên dùng relative URL hoặc biến cấu hình. |
| Tất cả trong một file HTML | HTML + CSS + JS dài; có thể tách CSS/JS ra file riêng để dễ bảo trì. |
| Không xử lý lỗi API chi tiết | Ví dụ khi backend trả 500, chỉ hiển thị message chung; có thể hiển thị thêm `data.response` nếu có. |

### 3.5 README

| Vấn đề | Chi tiết |
|--------|----------|
| Lệnh `cd` sai | Viết `cd movie-ai-chatbot` trong khi repo clone ra là `Moviesproject-main` (hoặc tên khác). |
| Thiếu bước cài đặt | Chưa có: tạo venv, `pip install -r requirements.txt`, tạo `.env` từ `.env.example`, chạy Flask. |
| Chưa nêu rõ yêu cầu | Python 3.x, tài khoản Pinecone, Google AI API. |
| Không có mục "Cấu trúc dự án" hoặc "Các chế độ chatbot". |

### 3.6 Notebooks

| Vấn đề | Chi tiết |
|--------|----------|
| RAGS notebook dùng Chroma + PyPDF2 + Google Embeddings | Trong khi app chính dùng Pinecone + Sentence-Transformers – khác stack, dễ gây nhầm lẫn. |
| Đề_xuất_phim.ipynb | Có đoạn markdown lặp/lỗi (ví dụ "$g tính phân biệt cao..."). |
| Output đã lưu trong notebook | Nên dọn output trước khi commit (Jupyter: Clear All Outputs) hoặc dùng `nbstripout`. |

### 3.7 Workspace & đường dẫn cá nhân

| Vấn đề | Chi tiết |
|--------|----------|
| `Moviesproject.code-workspace` | Chứa path tuyệt đối tới Dev2, HCSTT, BigData – chỉ đúng trên máy của bạn; người khác mở sẽ lỗi hoặc vô nghĩa. |

### 3.8 Bảo mật & vận hành

| Vấn đề | Chi tiết |
|--------|----------|
| `.env` đã được ignore | Tốt; cần thêm `.env.example` và không commit key thật. |
| Debug mode | Tắt trong production; dùng biến môi trường (vd: `FLASK_ENV=production`). |
| Secret trong code | Không hardcode API key trong repo – đã dùng `getenv`, ổn. |

---

## 4. Đề xuất cải thiện (theo mức độ ưu tiên)

### Mức cao (nên làm sớm)

1. **Thêm `requirements.txt`**  
   Liệt kê đủ: flask, flask-cors, python-dotenv, pandas, scikit-learn, dill, pinecone-client, transformers, sentence-transformers, langchain-google-genai, langchain-core, và các package đi kèm (torch nếu cần). Có thể tạo bằng `pip freeze` rồi gỡ bớt package không liên quan.

2. **Thêm `.env.example`**  
   Ví dụ:
   ```
   PINECONE_API_KEY=your_pinecone_key
   GOOGLE_API_KEY=your_google_ai_key
   ```
   Và trong README: "Sao chép `.env.example` thành `.env` và điền key."

3. **Sửa README**  
   - Sửa lệnh `cd` đúng tên thư mục sau khi clone.  
   - Thêm: Yêu cầu (Python, API), tạo venv, cài dependency, cấu hình `.env`, chạy server (vd: `python web/app.py` hoặc `flask run`).  
   - Có thể thêm mục "Cấu trúc dự án" và "Hai chế độ: Tìm kiếm ngữ nghĩa / Gợi ý phim tương tự".

4. **Đổi tên `ap3.py` → `app.py`**  
   Cập nhật mọi chỗ gọi (README, workspace, batch/shell nếu có).

### Mức trung bình

5. **Backend:**  
   - Dùng `logging` thay cho `print`.  
   - Đọc `PORT` và `FLASK_DEBUG` từ môi trường.  
   - Thêm endpoint `/health` trả về `{"status": "ok"}`.  
   - CORS: chỉ cho phép origin frontend (khi đã có domain cố định).

6. **Frontend:**  
   - API base URL: dùng `/api` hoặc relative URL (vd: `''`) nếu cùng host; hoặc biến cấu hình (vd: file `config.js` hoặc build-time env).

7. **Đổi tên notebook:**  
   - `Sematic_Search.ipynb` → `Semantic_Search.ipynb`.  
   - Cân nhắc đổi `Đề_xuất_phim.ipynb` sang tên ASCII.

8. **Workspace:**  
   - Xóa path cá nhân khỏi `Moviesproject.code-workspace` hoặc chỉ giữ `"path": ".."`; hoặc thêm `.code-workspace` vào phần "Lưu ý" trong README (chỉ dùng trên máy cá nhân).

### Mức thấp (khi có thời gian)

9. Tách CSS/JS trong `index.html` ra file riêng.  
10. Thêm vài test cơ bản (vd: test `/health`, test recommend với tên phim có trong CSV).  
11. Thêm `LICENSE` nếu muốn mở nguồn rõ ràng.  
12. Chuyển PDF vào `docs/` và dọn `.ipynb_checkpoints` (hoặc ignore trong `.gitignore`).

---

## 5. Tóm tắt

- **Ý tưởng và chức năng:** Rõ ràng, có RAG + TF-IDF, UI có ý tưởng.  
- **Thiếu chuyên nghiệp chủ yếu ở:**  
  - Quản lý dependency (requirements, .env.example),  
  - Đặt tên file và tổ chức thư mục,  
  - README và hướng dẫn chạy,  
  - Logging, cấu hình môi trường và CORS trong backend,  
  - URL và cấu hình phía frontend.  

Áp dụng lần lượt các mục "Mức cao" rồi "Mức trung bình" sẽ giúp dự án gọn và dễ bảo trì, dễ cho người khác clone và chạy đúng cách.

---

## 6. Đã thực hiện (cập nhật)

Các chỉnh sửa sau đã được áp dụng:

- **Backend:** `ap3.py` → `app.py`; thêm `logging`, endpoint `/health`, CORS từ biến `CORS_ORIGINS`, đọc `PORT`/`FLASK_DEBUG` từ env.
- **Frontend:** API dùng `window.location.origin` (relative); tách CSS → `web/static/css/style.css`, JS → `web/static/js/app.js`.
- **README:** Sửa lệnh chạy thành `python web/app.py`, thêm cấu trúc dự án, mục chạy test.
- **Workspace:** Chỉ giữ folder `..` (bỏ path cá nhân).
- **Notebook:** `Sematic_Search.ipynb` → `Semantic_Search.ipynb` (đã có sẵn).
- **Thêm:** `requirements.txt`, `.env.example`, `LICENSE` (MIT), `tests/test_app.py`, thư mục `docs/` và chuyển `1908.10084v1.pdf` vào `docs/`.
