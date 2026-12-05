import sys
import chromadb
from chromadb.utils import embedding_functions

# Open the database built by step4_index.py, with the SAME embedding model
client = chromadb.PersistentClient(path="data/chroma")
collection = client.get_collection(
    name="immigration_docs",
    embedding_function=embedding_functions.DefaultEmbeddingFunction(),
)

# Question typed after the script name, e.g.: python step5_search.py "What is Day 1 CPT?"
question = " ".join(sys.argv[1:]) or "Can I work before my EAD arrives?"

results = collection.query(
    query_texts=[question],
    n_results=5,
    where={"status": {"$ne": "enjoined"}},   # skip rules blocked by a court
)

print(f"Question: {question}\n")
for rank, (text, meta, distance) in enumerate(
        zip(results["documents"][0], results["metadatas"][0], results["distances"][0]), start=1):
    similarity = 1 - distance / 2
    print(f"{rank}. {meta['title']} - page {meta['page']} [{meta['status']}]  similarity: {similarity:.2f}")
    print(f"   {text[:250]}...\n")