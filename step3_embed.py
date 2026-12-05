import numpy as np
from chromadb.utils import embedding_functions

# Load ChromaDB's built-in embedding model (downloads ~80 MB the first time)
embed = embedding_functions.DefaultEmbeddingFunction()

sentences = [
    "Can I work before my EAD arrives?",                       # your question
    "Employment may begin only after the EAD is approved.",    # same meaning, different words
    "The H-1B registration fee is $215.",                      # different topic
]

vectors = embed(sentences)

print("Numbers per sentence:", len(vectors[0]))
print("First 5 numbers of sentence 1:", np.round(vectors[0][:5], 3))

def similarity(a, b):
    # Cosine similarity: 1.0 = same meaning, near 0 = unrelated
    a, b = np.array(a), np.array(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

print("\nQuestion vs EAD sentence:", round(similarity(vectors[0], vectors[1]), 3))
print("Question vs H-1B fee:    ", round(similarity(vectors[0], vectors[2]), 3))