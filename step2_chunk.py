import json, re
from pathlib import Path
from pypdf import PdfReader

DOCS = Path("docs")
OUT = Path("data/chunks.jsonl")
MAX_CHARS = 1200        # target size of each chunk
OVERLAP_SENTENCES = 1   # sentences repeated at the start of the next chunk
MIN_CHARS = 100         # drop tiny scraps (page numbers, headers)

# 1. Load the labels in sources.json
sources = json.loads(Path("sources.json").read_text())

def clean(text):
    # Turn every dash/hyphen variant into a normal keyboard hyphen
    for dash in ["\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2212"]:
        text = text.replace(dash, "-")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)   # re-join words split across lines
    text = re.sub(r"\s+", " ", text)               # join short column lines into normal text
    return text.strip()

def split_sentences(text):
    # A sentence ends with . ; or : followed by a space and a capital letter or "("
    return [s for s in re.split(r"(?<=[.;:])\s+(?=[A-Z(])", text) if s.strip()]

def chunk_page(text):
    chunks, current = [], []
    for sentence in split_sentences(text):
        if current and len(" ".join(current)) + len(sentence) > MAX_CHARS:
            chunks.append(" ".join(current))
            current = current[-OVERLAP_SENTENCES:]   # carry the last sentence forward
        current.append(sentence)
    if current:
        chunks.append(" ".join(current))
    return [c for c in chunks if len(c) >= MIN_CHARS]

# 2. Go through every PDF, page by page
OUT.parent.mkdir(exist_ok=True)
total = 0
with OUT.open("w", encoding="utf-8") as out:
    for pdf in sorted(DOCS.glob("*.pdf")):
        meta = sources.get(pdf.name)
        if meta is None:
            print(f"⚠️  {pdf.name} is not in sources.json — add it there. Skipping.")
            continue
        count = 0
        for page_num, page in enumerate(PdfReader(pdf).pages, start=1):
            for i, text in enumerate(chunk_page(clean(page.extract_text() or ""))):
                record = {
                    "id": f"{pdf.stem}-p{page_num}-c{i}",
                    "text": text,
                    "source_file": pdf.name,
                    "title": meta["title"],
                    "status": meta["status"],
                    "published": meta["published"],
                    "url": meta["url"],
                    "page": page_num,
                }
                out.write(json.dumps(record) + "\n")
                count += 1
        total += count
        print(f"{meta['title']}: {count} chunks")

print(f"\nTotal: {total} chunks saved to {OUT}")