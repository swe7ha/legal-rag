import sys
from dotenv import load_dotenv
import anthropic
import chromadb
from chromadb.utils import embedding_functions

load_dotenv()   # reads ANTHROPIC_API_KEY from your .env file

MODEL = "claude-sonnet-5-5"   # Claude model that writes the answer
TOP_K = 5                     # how many chunks to give Claude

# ---------- 1. SEARCH ----------
db = chromadb.PersistentClient(path="data/chroma")
collection = db.get_collection(
    name="immigration_docs",
    embedding_function=embedding_functions.DefaultEmbeddingFunction(),
)

question = " ".join(sys.argv[1:]) or "Can I work before my EAD arrives?"

results = collection.query(
    query_texts=[question],
    n_results=TOP_K,
    where={"status": {"$ne": "enjoined"}},   # skip rules blocked by a court
)
chunks = results["documents"][0]
metas = results["metadatas"][0]

# ---------- 2. BUILD THE PROMPT ----------
# Number each excerpt so Claude can cite it as [1], [2], ...
excerpts = ""
for n, (text, meta) in enumerate(zip(chunks, metas), start=1):
    excerpts += (
        f"[{n}] {meta['title']} - page {meta['page']} (status: {meta['status']})\n"
        f"{text}\n\n"
    )

SYSTEM_PROMPT = """You answer questions about U.S. immigration rules (F-1 OPT, CPT, H-1B change of status)
using ONLY the numbered excerpts provided.

Rules:
1. Use only information in the excerpts. Do not use outside knowledge.
2. Cite every fact with its excerpt number, like [1] or [2][4].
3. If the excerpts do not answer the question, say clearly: "The provided documents don't answer this."
   Then say what they do cover, if anything related.
4. Ignore excerpts that are not relevant to the question.
5. If a fact comes from an excerpt with status "proposed", say it is a proposed rule and not in effect.
6. Be concise and plain-spoken. Use short paragraphs or bullet points.
7. End with one line: "This is general information, not legal advice."
"""

user_message = f"Excerpts:\n\n{excerpts}\nQuestion: {question}"

# ---------- 3. ASK CLAUDE ----------
client = anthropic.Anthropic()   # finds ANTHROPIC_API_KEY automatically
response = client.messages.create(
    model=MODEL,
    max_tokens=4000,
    system=SYSTEM_PROMPT,
    messages=[{"role": "user", "content": user_message}],
)

# ---------- 4. SHOW THE RESULT ----------
print(f"\nQuestion: {question}\n")
answer = "".join(block.text for block in response.content if block.type == "text")
print(answer)
if response.stop_reason == "max_tokens":
    print("\n⚠️  Answer was cut off (hit max_tokens). Increase max_tokens.")

print("\nSources:")
for n, meta in enumerate(metas, start=1):
    print(f"  [{n}] {meta['title']}, page {meta['page']} - {meta['url']}")

print(f"\n(Tokens used: {response.usage.input_tokens} in, {response.usage.output_tokens} out)")