# PDF RAG with Web Search Fallback

A LangGraph assistant that answers questions about a PDF and cites page numbers.
If the PDF does not contain the answer, it asks for permission before searching the web.

## Files

- `pdf_rag.ipynb`: the notebook
- `app.py`: optional web UI (Streamlit)
- `rag.py`: the notebook's code as a module, used by the web UI
- `sample.pdf`: a 3-page guide to Mars, used by the tests
- `requirements.txt`: Python packages

## API keys

| Variable | Used for | Get it from |
|---|---|---|
| `GOOGLE_API_KEY` | Gemini LLM and embeddings | https://aistudio.google.com/apikey |
| `TAVILY_API_KEY` | Web search | https://app.tavily.com |

Create a file named `.env` next to the notebook:

```
GOOGLE_API_KEY=your-key
TAVILY_API_KEY=your-key
```

You can also set them as environment variables. If a key is missing, the notebook asks for it
in a hidden prompt. Never write keys in the notebook, and do not submit or share `.env`.

## Setup

Requires Python 3.10 or later.

With [uv](https://docs.astral.sh/uv/):

```
uv venv
uv pip install -r requirements.txt
```

Or with pip (on macOS/Linux, activate with `source .venv/bin/activate`):

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

1. Open `pdf_rag.ipynb` in VS Code or Jupyter and select the `.venv` kernel.
2. Run all cells. Tests T1 to T5 run on their own, using `sample.pdf`.
3. In section 9, enter the path to your own PDF, then type your questions. If an answer is not
   in the PDF, you are asked yes or no before any web search.

The notebook keeps the vector store in memory and rebuilds it on each run. The web UI saves its own in
`chroma_db/`, which is safe to delete.

## Web UI (optional)

With the environment activated, run:

```
streamlit run app.py
```

The app opens at http://localhost:8501. Upload a PDF in the sidebar and ask questions. If the
answer is not in the PDF, you get Yes and No buttons before any web search. Press Ctrl+C in the
terminal to stop the app. Only your own computer can open it.

## Rate limits

The Gemini free tier allows 15 requests per minute for `gemini-3.5-flash-lite`. One full run of
the notebook uses about 8. If you see a 429 error, wait a minute and run the cell again.

Embedding is limited to 100 chunks per minute on the free tier. The notebook embeds the whole PDF at
once, so use a PDF of up to about 10 full pages. For a longer one, use a larger `CHUNK_SIZE` (for
example 1000), which makes fewer chunks, or use the web UI, which waits a minute and continues by itself.
