"""
Movie AI Chatbot - Flask backend.
RAG (Pinecone + Gemini) + TF-IDF recommendation.
"""
import os
import json
import logging

import dill
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from dotenv import load_dotenv

from pinecone import Pinecone
from transformers import pipeline
from sentence_transformers import SentenceTransformer
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

# -----------------------------------------------------------------------------
# Paths & env
# -----------------------------------------------------------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)

# .env: ưu tiên thư mục gốc dự án, không có thì đọc trong web/
DOTENV_ROOT = os.path.join(parent_dir, ".env")
DOTENV_WEB = os.path.join(current_dir, ".env")
if os.path.exists(DOTENV_ROOT):
    load_dotenv(dotenv_path=DOTENV_ROOT)
elif os.path.exists(DOTENV_WEB):
    load_dotenv(dotenv_path=DOTENV_WEB)
else:
    load_dotenv()

PICKLE_FILE_PATH = os.path.join(parent_dir, "movie_recommender_2.pkl")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not PINECONE_API_KEY or not GOOGLE_API_KEY:
    raise ValueError("Missing API keys. Copy .env.example to .env and set PINECONE_API_KEY, GOOGLE_API_KEY.")

# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# MovieRecommender (required for unpickling)
# -----------------------------------------------------------------------------
class MovieRecommender:
    def __init__(self, data_path):
        self.df = pd.read_csv(data_path)
        self.df["string"] = self.df.apply(self.genres_and_keywords_to_string, axis=1)
        self.tfidf = TfidfVectorizer(max_features=2000)
        self.X = self.tfidf.fit_transform(self.df["string"])
        self.movie_idx = pd.Series(self.df.index, index=self.df["title"])

    @staticmethod
    def genres_and_keywords_to_string(row):
        genres = json.loads(row["genres"])
        genres = " ".join("".join(j["name"].split()) for j in genres)
        keywords = json.loads(row["keywords"])
        keywords = " ".join("".join(j["name"].split()) for j in keywords)
        return "%s %s" % (genres, keywords)

    def recommend(self, title):
        if title not in self.movie_idx:
            return None
        idx = self.movie_idx[title]
        if isinstance(idx, pd.Series):
            idx = idx.iloc[0]
        query = self.X[idx]
        scores = cosine_similarity(query, self.X)
        scores = scores.flatten()
        recommended_idx = (-scores).argsort()[1:6]
        return self.df["title"].iloc[recommended_idx]


# -----------------------------------------------------------------------------
# Flask app & CORS
# -----------------------------------------------------------------------------
app = Flask(__name__)

cors_origins = os.getenv("CORS_ORIGINS", "")
if cors_origins:
    origins = [o.strip() for o in cors_origins.split(",") if o.strip()]
    CORS(app, origins=origins)
else:
    CORS(app)

logger.info("Initializing application...")

# Pinecone
index = None
try:
    pc = Pinecone(api_key=PINECONE_API_KEY)
    index_name = "movies"
    index = pc.Index(index_name)
    logger.info("Pinecone index connected: %s", index_name)
except Exception as e:
    logger.warning("Pinecone unavailable (app will still run): %s", e)

# Translation
logger.info("Loading translation model...")
TRANSLATION_MODEL = "Helsinki-NLP/opus-mt-vi-en"
translator = pipeline("translation", model=TRANSLATION_MODEL)
logger.info("Translation model ready.")

# Embedding
logger.info("Loading embedding model...")
embedding_model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
)
logger.info("Embedding model ready.")

# LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash", google_api_key=GOOGLE_API_KEY, temperature=0.7
)

# TF-IDF recommender
movie_recommender = None
try:
    if os.path.exists(PICKLE_FILE_PATH):
        with open(PICKLE_FILE_PATH, "rb") as f:
            movie_recommender = dill.load(f)
        logger.info("TF-IDF recommender loaded.")
    else:
        logger.warning("Pickle file not found: %s", PICKLE_FILE_PATH)
except Exception as e:
    logger.exception("Failed to load pickle: %s", e)

# -----------------------------------------------------------------------------
# RAG chain
# -----------------------------------------------------------------------------
def translate_query(vietnamese_query):
    if not vietnamese_query:
        return ""
    logger.debug("Translate: %s", vietnamese_query[:50])
    result = translator(vietnamese_query)
    return result[0]["translation_text"]


def get_embedding(english_query):
    return embedding_model.encode(english_query).tolist()


def query_pinecone(query_embedding):
    results = index.query(
        vector=query_embedding, top_k=5, include_metadata=True
    )
    return results["matches"]


def format_context_from_pinecone(matches):
    if not matches:
        return ""
    context = ""
    for i, match in enumerate(matches):
        score = match["score"]
        meta = match.get("metadata", {})
        context += f"--- Phim {i+1} ---\n"
        context += f"Tiêu đề: {meta.get('title', 'N/A')}\n"
        context += f"Điểm tương đồng: {score:.2f}\n"
        context += f"Thể loại: {meta.get('genres', 'N/A')}\n"
        context += f"Tóm tắt: {meta.get('overview', 'N/A')}\n\n"
    return context


retrieval_chain = (
    RunnableLambda(translate_query)
    | RunnableLambda(get_embedding)
    | RunnableLambda(query_pinecone)
    | RunnableLambda(format_context_from_pinecone)
)

prompt_template = """
Bạn là một trợ lý tư vấn phim ảnh chuyên nghiệp.
Người dùng đang tìm kiếm phim với mô tả: "{question}"

Đây là danh sách các phim phù hợp nhất tìm thấy từ cơ sở dữ liệu:
{context}

**NHIỆM VỤ:**
Nếu không có phim nào trong danh sách (context rỗng), hãy xin lỗi người dùng.
Nếu có phim, hãy viết câu trả lời thân thiện bằng Tiếng Việt:
1. Xác nhận nhu cầu tìm kiếm của họ.
2. Với mỗi phim, nêu rõ: Tên phim, Thể loại, Tóm tắt ngắn và LÝ DO tại sao nó phù hợp.
Nếu phim nào có điểm tương đồng dưới 0.6 thì trả lời không.
Hãy trả lời ngắn gọn, súc tích và trình bày đẹp (dùng Markdown).
"""
prompt = ChatPromptTemplate.from_template(prompt_template)
parser = StrOutputParser()
rag_chain = (
    {"context": retrieval_chain, "question": RunnablePassthrough()}
    | prompt
    | llm
    | parser
)

# -----------------------------------------------------------------------------
# Routes
# -----------------------------------------------------------------------------
@app.route("/health")
def health():
    return jsonify({"status": "ok"})


@app.route("/chat", methods=["POST"])
def chat():
    try:
        data = request.json or {}
        raw_query = data.get("query", "").strip()
        logger.info("Request: %s", raw_query[:80])

        response_text = ""
        tool_used = "none"

        if "[MODE: SEMANTIC_SEARCH]" in raw_query:
            real_query = raw_query.replace("[MODE: SEMANTIC_SEARCH]", "").strip()
            if real_query:
                response_text = rag_chain.invoke(real_query)
            else:
                response_text = "Bạn vui lòng nhập nội dung cần tìm kiếm nhé!"
            tool_used = "semantic"

        elif "[MODE: TFIDF_RECOMMEND]" in raw_query:
            movie_title = raw_query.replace("[MODE: TFIDF_RECOMMEND]", "").strip()
            if movie_recommender is None:
                response_text = "Hệ thống đang gặp sự cố tải dữ liệu gợi ý (file pickle không khả dụng)."
            else:
                logger.info("TF-IDF recommend for: %s", movie_title)

                # Tìm tên phim khớp: exact → case-insensitive → partial contains
                all_titles = movie_recommender.df["title"].tolist()
                matched_title = None

                if movie_title in all_titles:
                    matched_title = movie_title
                else:
                    lower_input = movie_title.lower()
                    ci_matches = [t for t in all_titles if t.lower() == lower_input]
                    if ci_matches:
                        matched_title = ci_matches[0]
                    else:
                        partial_matches = [t for t in all_titles if lower_input in t.lower()]
                        if partial_matches:
                            matched_title = partial_matches[0]

                if matched_title is None:
                    response_text = (
                        f"Xin lỗi, tôi không tìm thấy bộ phim **'{movie_title}'** "
                        "trong cơ sở dữ liệu để đưa ra gợi ý."
                    )
                else:
                    recommendations = movie_recommender.recommend(matched_title)
                    if recommendations is None:
                        response_text = (
                            f"Xin lỗi, tôi không tìm thấy bộ phim **'{matched_title}'** "
                            "trong cơ sở dữ liệu để đưa ra gợi ý."
                        )
                    else:
                        list_items = "\n".join([f"🎬 **{t}**" for t in recommendations])
                        note = f" *(tìm thấy: **{matched_title}**)*" if matched_title.lower() != movie_title.lower() else ""
                        response_text = (
                            f"Dựa trên thuật toán TF-IDF, dưới đây là 5 bộ phim có nội dung/thể loại "
                            f"tương tự với **{matched_title}**{note}:\n\n{list_items}"
                        )
            tool_used = "tfidf"

        else:
            response_text = "Hệ thống không nhận diện được chế độ. Vui lòng chọn chế độ tìm kiếm."

        return jsonify({"response": response_text, "tool_used": tool_used})

    except Exception as e:
        logger.exception("Chat error: %s", e)
        return jsonify(
            {"response": f"Đã xảy ra lỗi phía server: {str(e)}", "tool_used": "none"}
        ), 500


@app.route("/")
def home():
    return send_from_directory(current_dir, "index.html")


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5001))
    debug = os.getenv("FLASK_DEBUG", "true").lower() == "true"
    logger.info("Starting server on port %s (debug=%s)", port, debug)
    app.run(debug=debug, port=port, use_reloader=False)
