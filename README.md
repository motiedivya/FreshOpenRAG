# FreshOpenRAG

Minimal local UI for one-document RAG with OpenRAG:

- upload a single PDF
- ingest it into OpenRAG
- auto-create a knowledge filter for that PDF
- chat only against that uploaded PDF
- click citations to open a highlighted preview plus the original PDF page

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `OPENRAG_API_KEY` in `.env`. Leave `OPENRAG_URL` as-is if your OpenRAG server is running on `http://localhost:3000`.

## Run

```bash
uvicorn app:app --reload
```

Open `http://127.0.0.1:8000`.

## Notes

- This is intentionally PDF-only because the citation preview depends on page numbers and text matching inside the original PDF.
- The UI first tries to create a reusable OpenRAG knowledge filter; if that fails, it falls back to direct document filters so the demo still works.


## Restart

```bash
./restart.sh
```

This stops any existing app server on port `8000`, starts the app again, and waits until `/api/status` is healthy.
