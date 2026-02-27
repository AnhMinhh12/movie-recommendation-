# 🎬 Movie AI Chatbot

A hybrid movie assistant application featuring a futuristic Neon UI. This project combines modern **Generative AI (RAG)** with traditional **Machine Learning (TF-IDF)** to provide accurate movie recommendations.

## 🚀 Key Features

### 1. 🔍 Semantic Search (RAG)
Allows users to search for movies using natural language descriptions (e.g., *"movies about time travel paradox"*).
* **Workflow:** User Query (Vietnamese) → Translation (Helsinki-NLP) → Embedding (Sentence-Transformers) → Vector Search (Pinecone) → Answer Generation (Google Gemini).
* **Technology:** LangChain, Pinecone, Google Generative AI.

### 2. ⭐ Similarity Recommendation (TF-IDF)
Fast, content-based recommendation engine that suggests movies similar to a given title based on genres and keywords.
* **Workflow:** Mathematical calculation of cosine similarity between movie vectors.
* **Technology:** Scikit-learn, Pandas, Dill (No LLM required).

### 3. 🎨 Interactive UI
* **Design:** Cyberpunk/Neon aesthetic using Tailwind CSS.
* **UX:** Real-time typing effects, Markdown rendering (Marked.js), and responsive layout.

---

## 🛠 Tech Stack

* **Frontend:** HTML5, JavaScript, Tailwind CSS.
* **Backend:** Python, Flask.
* **AI & ML:**
    * **LLM:** Google Gemini 2.5 Flash.
    * **Vector Database:** Pinecone.
    * **Embeddings:** `sentence-transformers/paraphrase-multilingual-mpnet-base-v2`.
    * **Classic ML:** TF-IDF Vectorizer, Cosine Similarity.

---

## ⚙️ Cách chạy (Quick start)

**Yêu cầu:** Python 3.10+, API key [Pinecone](https://www.pinecone.io/) và [Google AI Studio](https://aistudio.google.com/) (Gemini).

```bash
# 1. Vào thư mục dự án
cd Moviesproject-main

# 2. Tạo môi trường ảo
python -m venv venv

# 3. Bật venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/macOS

# 4. Cài toàn bộ thư viện (bắt buộc trước khi chạy app)
pip install -r requirements.txt

# 5. Tạo file .env (copy từ .env.example rồi điền API key)
copy .env.example .env         # Windows
# cp .env.example .env        # Linux/macOS

# 6. Chạy server
python web/app.py
```

Mở trình duyệt: **http://127.0.0.1:5001**

---

## 📋 Installation & Setup (chi tiết)

1. **Clone và vào thư mục dự án**
   ```bash
   git clone https://github.com/VanDung104/Moviesproject.git
   cd Moviesproject
   ```

2. **Tạo môi trường ảo và cài dependency**
   ```bash
   python -m venv venv
   venv\Scripts\activate   # Windows
   # source venv/bin/activate   # Linux/macOS
   pip install -r requirements.txt
   ```

3. **Cấu hình biến môi trường**
   ```bash
   copy .env.example .env   # Windows
   # cp .env.example .env   # Linux/macOS
   ```
   Mở `.env` và điền `PINECONE_API_KEY`, `GOOGLE_API_KEY`.

4. **Chạy server**
   ```bash
   python web/app.py
   ```
   Mở trình duyệt: **http://127.0.0.1:5001**

   (Tùy chọn: `PORT=8080 FLASK_DEBUG=false python web/app.py` cho production.)

---

## 📁 Cấu trúc dự án

| Thư mục / File | Mô tả |
|----------------|--------|
| `web/app.py` | Backend Flask: API `/chat`, `/health`, RAG chain, TF-IDF recommend. |
| `web/index.html` | Giao diện chatbot (Neon UI). |
| `web/static/css/style.css` | Styles Neon/Cyberpunk. |
| `web/static/js/app.js` | Logic chat, gửi request API. |
| `movie_recommender_2.pkl` | Model TF-IDF đã train (cần có sẵn). |
| `tmdb_5000_movies.csv` | Dữ liệu phim TMDB. |
| `Đề_xuất_phim.ipynb` | Notebook xây dựng mô hình TF-IDF (có thể đổi tên thành `movie_recommendation_tfidf.ipynb`). |
| `211210740_ChuVanDung_RAGS.ipynb` | Notebook RAG / thử nghiệm. |
| `Semantic_Search.ipynb` | Notebook tìm kiếm ngữ nghĩa. |
| `docs/` | Tài liệu tham khảo (PDF). |

---

## 🧪 Chạy test

```bash
pip install pytest
python -m pytest tests/ -v
```

(Cần có `.env` với API key để load app; nếu không có sẽ skip test.)

---

## 📋 Đánh giá & cải thiện

Xem **[PROJECT_REVIEW.md](PROJECT_REVIEW.md)** để biết báo cáo quét toàn bộ dự án, các vấn đề thiếu chuyên nghiệp và danh sách đề xuất cải thiện (requirements, .env.example, đặt tên file, logging, README, v.v.).
