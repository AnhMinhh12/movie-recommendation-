"""
Tạo Pinecone index 'movies' và upload dữ liệu từ file PKL.
Chạy 1 lần duy nhất để chuẩn bị dữ liệu cho Semantic Search.

Usage:
    python setup_pinecone.py
"""
import os
import time
import dill
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

# Load .env
load_dotenv(dotenv_path=".env")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
if not PINECONE_API_KEY:
    raise ValueError("Thiếu PINECONE_API_KEY trong file .env")

PICKLE_FILE_PATH = "movie_recommender_2.pkl"
INDEX_NAME = "movies"
DIMENSION = 768       # paraphrase-multilingual-mpnet-base-v2
BATCH_SIZE = 100      # số vector upload mỗi lần

# ── 1. Load dữ liệu từ PKL ───────────────────────────────────────────────────
print("Đang đọc file PKL...")
with open(PICKLE_FILE_PATH, "rb") as f:
    recommender = dill.load(f)
df = recommender.df
print(f"✅ Đọc xong: {len(df)} phim")

# ── 2. Load embedding model ──────────────────────────────────────────────────
print("\nĐang tải embedding model (có thể mất vài phút lần đầu)...")
model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
print("✅ Model sẵn sàng")

# ── 3. Kết nối Pinecone ──────────────────────────────────────────────────────
pc = Pinecone(api_key=PINECONE_API_KEY)

# Tạo index nếu chưa có
existing = [idx.name for idx in pc.list_indexes()]
if INDEX_NAME not in existing:
    print(f"\nTạo index '{INDEX_NAME}' (dimension={DIMENSION})...")
    pc.create_index(
        name=INDEX_NAME,
        dimension=DIMENSION,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    # Đợi index sẵn sàng
    print("Đợi index khởi động...", end="", flush=True)
    while not pc.describe_index(INDEX_NAME).status["ready"]:
        print(".", end="", flush=True)
        time.sleep(2)
    print(" ✅")
else:
    print(f"\nIndex '{INDEX_NAME}' đã tồn tại, bỏ qua bước tạo.")

index = pc.Index(INDEX_NAME)

# ── 4. Upload vectors theo batch ─────────────────────────────────────────────
print(f"\nBắt đầu encode và upload {len(df)} phim (batch={BATCH_SIZE})...")
total = len(df)

for start in range(0, total, BATCH_SIZE):
    batch = df.iloc[start : start + BATCH_SIZE]

    # Tạo text để embed: title + overview
    texts = (
        batch["title"].fillna("") + " " + batch["overview"].fillna("")
    ).tolist()

    embeddings = model.encode(texts, show_progress_bar=False).tolist()

    vectors = []
    for i, (_, row) in enumerate(batch.iterrows()):
        vectors.append({
            "id": str(row.get("id", start + i)),
            "values": embeddings[i],
            "metadata": {
                "title":    str(row.get("title", "")),
                "overview": str(row.get("overview", ""))[:500],
                "genres":   str(row.get("genres", "")),
            },
        })

    index.upsert(vectors=vectors)
    end = min(start + BATCH_SIZE, total)
    print(f"  [{end}/{total}] uploaded")

print(f"\n🎉 Hoàn thành! Đã upload {total} phim lên Pinecone index '{INDEX_NAME}'.")
print("Giờ bạn có thể chạy: python web\\app.py")
