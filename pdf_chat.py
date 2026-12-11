"""
PDF Q&A Chatbot — Project #1 of "Learn AI Engineering with Small Projects"

Ask questions about any PDF. The bot answers using only the PDF's content,
and shows which pages it used.

How it works (RAG = Retrieval-Augmented Generation):
  1. LOAD     – read text from every page of the PDF
  2. CHUNK    – split the text into small overlapping pieces
  3. RETRIEVE – for each question, find the most relevant chunks (TF-IDF search)
  4. GENERATE – send those chunks + the question to Claude, which writes the answer

Usage:
  python pdf_chat.py my_document.pdf
"""

import os
import sys

from anthropic import Anthropic
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODEL = "claude-sonnet-5-5"
CHUNK_SIZE = 800      # characters per chunk
CHUNK_OVERLAP = 150   # characters shared between neighbouring chunks
TOP_K = 4             # how many chunks to send to Claude per question
MIN_SCORE = 0.1       # ignore chunks that barely match the question


# ---------- 1. LOAD ----------
def load_pdf(path):
    """Return a list of (page_number, page_text)."""
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((i, text))
    return pages


# ---------- 2. CHUNK ----------
def chunk_pages(pages, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split each page into overlapping chunks, remembering the page number."""
    chunks = []
    for page_num, text in pages:
        start = 0
        while start < len(text):
            piece = text[start:start + size]
            chunks.append({"page": page_num, "text": piece})
            start += size - overlap
    return chunks


# ---------- 3. RETRIEVE ----------
class Retriever:
    """Simple keyword-based search using TF-IDF. No extra API needed.

    We compare 3-5 letter pieces of words ("char n-grams") instead of whole
    words, so "refund" still matches "Refunds" and small typos still work.
    """

    def __init__(self, chunks):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
        self.matrix = self.vectorizer.fit_transform(c["text"] for c in chunks)

    def search(self, question, k=TOP_K):
        q_vec = self.vectorizer.transform([question])
        scores = cosine_similarity(q_vec, self.matrix)[0]
        best = scores.argsort()[::-1][:k]
        return [self.chunks[i] for i in best if scores[i] > MIN_SCORE]


# ---------- 4. GENERATE ----------
def answer(client, question, context_chunks):
    if not context_chunks:
        return "I couldn't find anything in the PDF related to that question."

    context = "\n\n".join(
        f"[Page {c['page']}]\n{c['text']}" for c in context_chunks
    )
    prompt = (
        "Answer the question using ONLY the PDF excerpts below. "
        "Cite page numbers like (p. 3). If the answer isn't in the excerpts, "
        "say you don't know.\n\n"
        f"<excerpts>\n{context}\n</excerpts>\n\n"
        f"Question: {question}"
    )
    response = client.messages.create(
        model=MODEL,
        max_tokens=1000,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text


def main():
    if len(sys.argv) != 2:
        print("Usage: python pdf_chat.py <file.pdf>")
        sys.exit(1)
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("Please set your ANTHROPIC_API_KEY environment variable first.")
        sys.exit(1)

    pages = load_pdf(sys.argv[1])
    if not pages:
        print("No text found. (Scanned PDFs need OCR first.)")
        sys.exit(1)

    chunks = chunk_pages(pages)
    retriever = Retriever(chunks)
    client = Anthropic()

    print(f"Loaded {len(pages)} pages, {len(chunks)} chunks. Ask away! (type 'quit' to exit)\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in {"quit", "exit", "q"}:
            break
        if not question:
            continue
        hits = retriever.search(question)
        print("\nBot:", answer(client, question, hits))
        print("   (searched pages:", sorted({c["page"] for c in hits}), ")\n")


if __name__ == "__main__":
    main()
