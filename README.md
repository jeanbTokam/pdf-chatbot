# PDF Q&A Chatbot

**Project #1 of "Learn AI Engineering with Small Projects"**

Chat with any PDF. Ask a question, and the bot answers from the document and cites the page numbers it used.

## What you'll learn

- **RAG (Retrieval-Augmented Generation)**, the most common pattern in real AI products
- Splitting long documents into chunks
- Searching text with TF-IDF (using character n-grams, so "refund" matches "Refunds")
- Calling the Claude API with a grounded prompt that tells it not to make things up

## How it works

```
PDF ──► Load pages ──► Split into chunks ──► Search for relevant chunks ──► Claude writes answer
                                                    ▲
                                              your question
```

1. **Load**: read the text of every page with `pypdf`.
2. **Chunk**: split pages into overlapping pieces of about 800 characters, so each one is small and focused.
3. **Retrieve**: score every chunk against your question with TF-IDF and keep the top 4.
4. **Generate**: send those chunks and the question to Claude, with instructions to answer only from them and cite pages.

## Setup (5 minutes)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Add your API key (get one at console.anthropic.com)
export ANTHROPIC_API_KEY="your-key-here"      # Mac/Linux
setx ANTHROPIC_API_KEY "your-key-here"        # Windows (then reopen terminal)

# 3. Run it
python pdf_chat.py your_file.pdf
```

## Example

```
Loaded 12 pages, 31 chunks. Ask away! (type 'quit' to exit)

You: What is the refund policy?
Bot: Refunds are available within 30 days of purchase if the item is unused (p. 4).
   (searched pages: [4, 5] )
```

## Challenges to try next

1. **Better search:** replace TF-IDF with embeddings, such as `sentence-transformers` or the Voyage AI API, so the bot finds matches by meaning and not only by keywords.
2. **Chat memory:** keep earlier questions in the conversation so follow-ups like "what about returns?" work.
3. **Web UI:** wrap it in Streamlit or Gradio.
4. **Multiple PDFs:** load a whole folder and cite the file name as well as the page.
5. **Scanned PDFs:** add OCR with `pytesseract`.

## Files

| File | What it does |
|---|---|
| `pdf_chat.py` | The whole app, in about 130 commented lines |
| `requirements.txt` | Python packages |
