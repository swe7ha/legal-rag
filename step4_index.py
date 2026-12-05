import json
from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions

CHUNKS_FILE = Path("data/chunks.jsonl")
DB_FOLDER = "data/chroma"          # where the database is saved on your Mac
COLLECTION_NAME = "immigration_docs"
BATCH_SIZE = 100                   # how many chunks to embed and save at once

# 1. The same embedding model as in the demo
embed = embedding_functions.DefaultEmbeddingFunction()

# 2. Open a database that is saved to disk (it survives after the script ends)
client = chromadb.PersistentClient(path=DB_FOLDER)

# 3. Start fresh: delete the old collection if this script was run before
try:
    client.delete_collection(COLLECTION_NAME)
except Exception:
    pass
collection = client.create_collection(name=COLLECTION_NAME, embedding_function=embed)

# 4. Read all chunks created in the chunking step
chunks = [json.loads(line) for line in CHUNKS_FILE.open(encoding="utf-8")]
print(f"Loaded {len(chunks)} chunks. Embedding and saving...")

# 5. Add chunks in batches. ChromaDB embeds each chunk's text automatically.
for start in range(0, len(chunks), BATCH_SIZE):
    batch = chunks[start:start + BATCH_SIZE]
    collection.add(
        ids=[c["id"] for c in batch],
        documents=[c["text"] for c in batch],
        metadatas=[{
            "title": c["title"],
            "status": c["status"],
            "page": c["page"],
            "url": c["url"],
            "published": c["published"] or "unknown",   # the database can't store empty (None) values
            "source_file": c["source_file"],
        } for c in batch],
    )
    print(f"  saved {min(start + BATCH_SIZE, len(chunks))} / {len(chunks)}")

print(f"\nDone. Chunks in database: {collection.count()}")

# 6. One quick test search
question = "Can I work before my EAD arrives?"
results = collection.query(query_texts=[question], n_results=3)

print(f"\nTest question: {question}\nTop 3 matches:")
for text, meta, distance in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
    print(f"\n- {meta['title']} (page {meta['page']}, status: {meta['status']}, distance: {distance:.3f})")
    print(f"  {text[:200]}...")