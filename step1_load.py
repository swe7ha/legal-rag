from pathlib import Path
from pypdf import PdfReader

files = sorted(Path("docs").glob("*.pdf"))
print(f"Found {len(files)} PDF files\n")

for f in files:
    pages = PdfReader(f).pages
    texts = [p.extract_text() or "" for p in pages]
    empty = sum(1 for t in texts if not t.strip())
    print(f"{f.name}: {len(pages)} pages, {empty} empty")

print("\n--- sample from", files[0].name, "---")
print((PdfReader(files[0]).pages[0].extract_text() or "")[:800])