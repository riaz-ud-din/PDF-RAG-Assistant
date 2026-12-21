# 📚 PDF RAG Assistant

An interactive PDF question-answering application built with Streamlit, FAISS, Sentence Transformers and Groq. Upload a PDF, index its text and ask questions grounded in retrieved passages.

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://pdf-rag-assisttantt.streamlit.app/)

**[Launch the live application](https://pdf-rag-assisttantt.streamlit.app/)**

## Features

- PDF text extraction with page tracking
- Overlapping text chunks and local embedding generation
- FAISS vector similarity search
- Groq-powered answer generation with page references
- Configurable model ID, chunk size, overlap and retrieval count
- Optional personal Groq API key override
- Chat history, session reset and responsive styled interface

## Architecture

```text
PDF upload → Text extraction → Chunking → Embeddings → FAISS index
                                                        ↓
Question → Query embedding → Similarity search → Retrieved passages
                                                        ↓
                                                 Groq LLM → Answer
```

The embedding model is `sentence-transformers/all-MiniLM-L6-v2`. FAISS uses normalized vectors for cosine-equivalent similarity search. The index is held in the Streamlit session, not in a persistent external database. Groq hosts the language model; available model IDs depend on the provider.

## Tech stack

| Component | Technology |
|---|---|
| Frontend | Streamlit |
| PDF parsing | pypdf |
| Embeddings | Sentence Transformers |
| Vector search | FAISS CPU |
| LLM inference | Groq API |
| Deployment | Streamlit Community Cloud |

## Getting started

### Prerequisites

- Python 3.11 (recommended)
- A Groq API key from the [Groq Console](https://console.groq.com/)
- Internet access for model download and Groq inference

### Local installation

Clone this repository or download its files, then run:

```bash
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed in the terminal. Enter your Groq key in the sidebar, or configure a default key using Streamlit secrets.

### Optional default API key

Create `.streamlit/secrets.toml` locally:

```toml
GROQ_API_KEY = "your_groq_api_key"
```

Never commit this file or your real key. Add `.streamlit/secrets.toml` and `.venv/` to `.gitignore`. For a public deployment, consider requiring users to supply their own keys to avoid consuming your quota.

## Usage

1. Open the app and enter a valid Groq model ID in the sidebar. Check the [supported models](https://console.groq.com/docs/models) for current availability.
2. Enter your own Groq API key if a default key is not configured or you want to override it.
3. Upload a text-based PDF and click **Process PDF**.
4. Wait for the indexing confirmation, then ask a question in the chat input.
5. Review the answer and retrieved page references. Use **Clear session** to reset.

Example questions:
- What are the main findings of this paper?
- Summarize the methodology.
- What limitations are discussed?

## Deploy on Streamlit Community Cloud

1. Push `app.py` and `requirements.txt` to the root of a GitHub repository.
2. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) and create an app.
3. Select the repository, branch and `app.py` as the entry point.
4. In **Advanced settings**, optionally add `GROQ_API_KEY = "your_groq_api_key"` in Secrets. Do not commit the key to GitHub.
5. Deploy and wait for dependencies and the embedding model to download.

See the [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) and [secrets documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management).

## Project structure

```text
pdf-rag-assistant/
├── app.py
├── requirements.txt
└── README.md
```

## Limitations and privacy

- Scanned PDFs require OCR before upload; encrypted PDFs must be unlocked.
- The first run may be slow while the embedding model downloads.
- Indexes and chat history are session-based, not permanent storage.
- Retrieved passages and questions are sent to Groq for inference. Avoid uploading sensitive documents without considering provider policies.
- Answers may be inaccurate; verify important claims against the cited pages.
- Model availability, API quotas and rate limits depend on Groq. A 404 / `NotFoundError` may indicate an unavailable model; check the exact model ID.

## Future improvements

- OCR for scanned PDFs
- Persistent vector storage and multi-document retrieval
- Conversational retrieval and reranking
- Retrieval and answer-quality evaluation

## Author

**Riaz Ud Din** — [LinkedIn](https://www.linkedin.com/in/riaz-ud-din-0918a3271/)

Feedback and contributions are welcome through GitHub issues and pull requests.
