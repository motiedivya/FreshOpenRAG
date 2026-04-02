from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import quote
from uuid import uuid4

import fitz
import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from openrag_sdk import OpenRAGClient
from pydantic import BaseModel, Field

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
UPLOADS_DIR = BASE_DIR / "data" / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_OPENRAG_URL = "http://localhost:3000"
DEFAULT_LANGFLOW_URL = os.getenv("LANGFLOW_URL", "http://127.0.0.1:7860").rstrip("/")
DEFAULT_DOCLING_CANDIDATES = [
    os.getenv("DOCLING_SERVE_URL", "").rstrip("/"),
    "http://127.0.0.1:5001",
    "http://localhost:5001",
    "http://host.docker.internal:5001",
    "http://host.containers.internal:5001",
]
SUMMARY_HINTS = {"summary", "summarize", "overview", "highlights", "gist", "main", "key", "abstract"}
LOCAL_ONLY_FILTER_NAME = "__freshopenrag_local_only__"
MAX_LOCAL_HISTORY_MESSAGES = 6
MAX_PROMPT_CHUNKS = 5

_langflow_api_key_cache: str | None = None

app = FastAPI(title="FreshOpenRAG Demo")
app.mount("/assets", StaticFiles(directory=STATIC_DIR), name="assets")
app.mount("/uploads", StaticFiles(directory=UPLOADS_DIR), name="uploads")


class ChatRequest(BaseModel):
    kb_id: str
    message: str = Field(min_length=1)
    chat_id: str | None = None


class HighlightRequest(BaseModel):
    kb_id: str
    page: int = Field(ge=1)
    snippet: str = Field(min_length=1)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def api_status() -> dict[str, Any]:
    return {
        "configured": bool(os.getenv("OPENRAG_API_KEY")),
        "base_url": os.getenv("OPENRAG_URL", DEFAULT_OPENRAG_URL),
    }


@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)) -> dict[str, Any]:
    ensure_configured()

    filename = sanitize_filename(file.filename)
    if not filename:
        raise HTTPException(status_code=400, detail="Please choose a PDF file.")
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="This demo only supports PDF uploads so citations can link back to the PDF.",
        )

    kb_id = uuid4().hex
    kb_dir = UPLOADS_DIR / kb_id
    kb_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = kb_dir / filename

    content = await file.read()
    pdf_path.write_bytes(content)
    await file.close()

    local_chunks = extract_pdf_chunks(pdf_path)
    if local_chunks:
        save_chunks(kb_id, local_chunks)

    metadata = await build_knowledge_base(
        kb_id=kb_id,
        pdf_path=pdf_path,
        local_chunks=local_chunks,
    )
    save_metadata(kb_id, metadata)
    return metadata


@app.post("/api/chat")
async def chat_with_kb(request: ChatRequest) -> dict[str, Any]:
    ensure_configured()
    metadata = load_metadata(request.kb_id)

    if metadata.get("backend") == "openrag":
        return await openrag_chat_response(request=request, metadata=metadata)
    return await local_chat_response(request=request, metadata=metadata)


@app.post("/api/highlight")
def highlight_source(request: HighlightRequest) -> Response:
    metadata = load_metadata(request.kb_id)
    pdf_path = UPLOADS_DIR / request.kb_id / metadata["filename"]
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="The uploaded PDF is missing.")

    try:
        image_bytes, matched = render_highlight_preview(
            pdf_path=pdf_path,
            page_number=request.page,
            snippet=request.snippet,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return Response(
        content=image_bytes,
        media_type="image/png",
        headers={"X-Highlight-Matched": "true" if matched else "false"},
    )


async def build_knowledge_base(
    kb_id: str,
    pdf_path: Path,
    local_chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    chunk_count = len(local_chunks)
    base_metadata = {
        "kb_id": kb_id,
        "filename": pdf_path.name,
        "pdf_url": f"/uploads/{quote(kb_id)}/{quote(pdf_path.name)}",
        "chunk_count": chunk_count,
        "fallback_filters": {
            "data_sources": [pdf_path.name],
            "document_types": ["application/pdf"],
        },
    }

    openrag_result, openrag_warning = await try_openrag_knowledge_base(pdf_path=pdf_path)
    if openrag_result:
        metadata = {**base_metadata, **openrag_result}
        if openrag_warning and not metadata.get("ingest_warning"):
            metadata["ingest_warning"] = openrag_warning
        return metadata

    if not local_chunks:
        reason = openrag_warning or "No extractable text was found in the PDF."
        raise HTTPException(
            status_code=502,
            detail=(
                "OpenRAG ingestion failed and the app could not extract local text from the PDF. "
                f"Reason: {reason}"
            ),
        )

    return {
        **base_metadata,
        "backend": "local",
        "backend_label": "Local PDF knowledge base",
        "filter_id": None,
        "filter_name": None,
        "ingest_warning": openrag_warning,
        "filter_warning": None,
    }


async def try_openrag_knowledge_base(pdf_path: Path) -> tuple[dict[str, Any] | None, str | None]:
    notes: list[str] = []
    try:
        notes.extend(await autoheal_langflow_ingestion_flow())
    except Exception as exc:
        notes.append(f"Langflow auto-heal note: {compact_error(exc)}")

    try:
        async with build_client() as client:
            ingest_status = await client.documents.ingest(
                file_path=pdf_path,
                wait=True,
                timeout=600,
                poll_interval=1.5,
            )

            ingest_ok, ingest_warning, ingest_error = evaluate_ingest_status(
                ingest_status=ingest_status,
                filename=pdf_path.name,
            )
            if not ingest_ok:
                raise RuntimeError(ingest_error)

            filter_name = f"KB · {pdf_path.stem} · {uuid4().hex[:8]}"
            fallback_filters = {
                "data_sources": [pdf_path.name],
                "document_types": ["application/pdf"],
            }

            filter_id = None
            filter_warning = None
            try:
                filter_result = await client.knowledge_filters.create(
                    {
                        "name": filter_name,
                        "description": f"Auto-created filter for {pdf_path.name}",
                        "queryData": {
                            "filters": fallback_filters,
                            "limit": 10,
                            "scoreThreshold": 0,
                        },
                    }
                )
                if filter_result.success and filter_result.id:
                    filter_id = filter_result.id
                else:
                    filter_warning = (
                        "Knowledge filter creation failed, so the app will use direct document filters instead."
                    )
            except Exception as exc:
                filter_warning = f"Knowledge filter creation failed: {compact_error(exc)}"

            combined_warning = combine_warnings(notes, ingest_warning)
            return {
                "backend": "openrag",
                "backend_label": "OpenRAG indexed knowledge base",
                "filter_id": filter_id,
                "filter_name": filter_name if filter_id else None,
                "ingest_warning": combined_warning,
                "filter_warning": filter_warning,
                "fallback_filters": fallback_filters,
            }, combined_warning
    except Exception as exc:
        reason = compact_error(exc)
        warning = (
            "OpenRAG ingest is not healthy in this environment, so this upload is using the local PDF knowledge base instead."
        )
        if reason:
            warning = f"{warning} Reason: {reason}"
        if notes:
            warning = f"{warning} Auto-heal: {'; '.join(notes)}"
        return None, warning


async def openrag_chat_response(request: ChatRequest, metadata: dict[str, Any]) -> dict[str, Any]:
    async with build_client() as client:
        chat_kwargs: dict[str, Any] = {
            "message": request.message,
            "chat_id": request.chat_id,
            "limit": 5,
            "score_threshold": 0,
        }

        filter_id = metadata.get("filter_id")
        fallback_filters = metadata["fallback_filters"]

        if filter_id:
            chat_kwargs["filter_id"] = filter_id
        else:
            chat_kwargs["filters"] = fallback_filters

        response = await client.chat.create(**chat_kwargs)
        sources = [
            serialize_source(source, index)
            for index, source in enumerate(response.sources, start=1)
        ]

        if not sources:
            search_kwargs: dict[str, Any] = {
                "query": request.message,
                "limit": 5,
                "score_threshold": 0,
            }
            if filter_id:
                search_kwargs["filter_id"] = filter_id
            else:
                search_kwargs["filters"] = fallback_filters

            search_response = await client.search.query(**search_kwargs)
            sources = [
                serialize_source(result, index)
                for index, result in enumerate(search_response.results, start=1)
            ]

    return {
        "response": response.response,
        "chat_id": response.chat_id,
        "sources": sources,
    }


async def local_chat_response(request: ChatRequest, metadata: dict[str, Any]) -> dict[str, Any]:
    chunks = load_chunks(request.kb_id)
    if not chunks:
        raise HTTPException(
            status_code=500,
            detail="Local knowledge base chunks are missing for this upload.",
        )

    local_chat_id = request.chat_id or uuid4().hex
    history = load_local_chat_history(request.kb_id, local_chat_id)
    retrieval_query = build_retrieval_query(request.message, history)

    if is_summary_request(request.message):
        selected_chunks = select_summary_chunks(chunks, limit=MAX_PROMPT_CHUNKS)
    else:
        selected_chunks = search_local_chunks(retrieval_query, chunks, limit=MAX_PROMPT_CHUNKS)
        if not selected_chunks:
            selected_chunks = select_summary_chunks(chunks, limit=min(3, len(chunks)))

    sources = [
        serialize_chunk_source(chunk, index, filename=metadata["filename"])
        for index, chunk in enumerate(selected_chunks, start=1)
    ]
    answer = await generate_local_answer(
        filename=metadata["filename"],
        question=request.message,
        sources=sources,
        history=history,
        chat_scope=f"{LOCAL_ONLY_FILTER_NAME}-{request.kb_id}",
    )

    history.extend(
        [
            {"role": "user", "content": request.message},
            {"role": "assistant", "content": answer},
        ]
    )
    save_local_chat_history(request.kb_id, local_chat_id, history)

    return {
        "response": answer,
        "chat_id": local_chat_id,
        "sources": sources,
    }


async def generate_local_answer(
    filename: str,
    question: str,
    sources: list[dict[str, Any]],
    history: list[dict[str, str]],
    chat_scope: str,
) -> str:
    if not sources:
        return "I could not find relevant text in the uploaded PDF for that question."

    prompt = build_local_answer_prompt(
        filename=filename,
        question=question,
        sources=sources,
        history=history,
    )

    try:
        async with build_client() as client:
            response = await client.chat.create(
                message=prompt,
                filters={"data_sources": [f"{chat_scope}.pdf"]},
                limit=1,
                score_threshold=0,
            )
            text = (response.response or "").strip()
            if text:
                return text
    except Exception:
        pass

    return build_extract_answer(question=question, sources=sources)


async def autoheal_langflow_ingestion_flow() -> list[str]:
    docling_url = await discover_docling_url()
    api_key = await get_langflow_api_key()
    notes: list[str] = []

    async with httpx.AsyncClient(timeout=25.0) as client:
        headers = {"x-api-key": api_key, "Content-Type": "application/json"}
        flow_id = await get_ingestion_flow_id(client=client, headers=headers)

        flow_response = await client.get(f"{DEFAULT_LANGFLOW_URL}/api/v1/flows/{flow_id}", headers=headers)
        flow_response.raise_for_status()
        flow_data = flow_response.json()

        changed = False
        for node in flow_data.get("data", {}).get("nodes", []):
            node_data = node.get("data", {})
            node_template = node_data.get("node", {})
            display_name = node_template.get("display_name")
            template = node_template.get("template", {})

            if display_name == "Docling Serve":
                api_url_field = template.get("api_url")
                if api_url_field and api_url_field.get("value") != docling_url:
                    api_url_field["value"] = docling_url
                    changed = True
                    notes.append(f"Docling URL set to {docling_url}")

            if display_name == "OpenSearch (Multi-Model Multi-Embedding)":
                auth_mode = template.get("auth_mode")
                if auth_mode and auth_mode.get("value") != "basic":
                    auth_mode["value"] = "basic"
                    changed = True
                    notes.append("OpenSearch auth mode set to basic")

                username = template.get("username")
                if username and not username.get("value"):
                    username["value"] = "admin"
                    changed = True

                search_query = template.get("search_query")
                if search_query and search_query.get("value") is None:
                    search_query["value"] = ""
                    changed = True

                if node_data.get("selected_output") != "vectorstoreconnection":
                    node_data["selected_output"] = "vectorstoreconnection"
                    changed = True
                    notes.append("OpenSearch output set to vectorstoreconnection")

        if changed:
            patch_response = await client.patch(
                f"{DEFAULT_LANGFLOW_URL}/api/v1/flows/{flow_id}",
                headers=headers,
                json=flow_data,
            )
            patch_response.raise_for_status()
        else:
            notes.append("Langflow ingest flow already looked healthy")

    return notes


async def discover_docling_url() -> str:
    candidates = [candidate for candidate in DEFAULT_DOCLING_CANDIDATES if candidate]
    async with httpx.AsyncClient(timeout=3.0) as client:
        for base_url in candidates:
            try:
                response = await client.get(f"{base_url}/health")
                if response.status_code == 200:
                    return base_url
            except Exception:
                continue
    raise RuntimeError(
        "Docling Serve is not reachable on the expected local URLs (for example http://127.0.0.1:5001)."
    )


async def get_langflow_api_key() -> str:
    global _langflow_api_key_cache

    if _langflow_api_key_cache:
        return _langflow_api_key_cache

    for env_key in ("LANGFLOW_API_KEY", "LANGFLOW_KEY"):
        value = os.getenv(env_key)
        if value:
            _langflow_api_key_cache = value
            return value

    username = os.getenv("LANGFLOW_SUPERUSER") or os.getenv("LANGFLOW_USERNAME") or "langflow"
    password = os.getenv("LANGFLOW_SUPERUSER_PASSWORD") or os.getenv("LANGFLOW_PASSWORD") or "langflow"

    async with httpx.AsyncClient(timeout=15.0) as client:
        login_response = await client.post(
            f"{DEFAULT_LANGFLOW_URL}/api/v1/login",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            data={"username": username, "password": password},
        )
        login_response.raise_for_status()
        access_token = login_response.json()["access_token"]

        key_response = await client.post(
            f"{DEFAULT_LANGFLOW_URL}/api/v1/api_key/",
            headers={
                "Authorization": f"Bearer {access_token}",
                "Content-Type": "application/json",
            },
            json={"name": "freshopenrag-ui"},
        )
        key_response.raise_for_status()
        _langflow_api_key_cache = key_response.json()["api_key"]
        return _langflow_api_key_cache


async def get_ingestion_flow_id(client: httpx.AsyncClient, headers: dict[str, str]) -> str:
    response = await client.get(f"{DEFAULT_LANGFLOW_URL}/api/v1/flows/", headers=headers)
    response.raise_for_status()
    flows = response.json()

    for flow in flows:
        if flow.get("name") == "OpenSearch Ingestion Flow":
            return flow["id"]

    for flow in flows:
        if "ingestion" in (flow.get("name") or "").lower():
            return flow["id"]

    raise RuntimeError("Could not find the Langflow ingestion flow.")


def ensure_configured() -> None:
    if os.getenv("OPENRAG_API_KEY"):
        return
    raise HTTPException(
        status_code=500,
        detail=(
            "OPENRAG_API_KEY is missing. Add it to your shell or .env file, "
            "then restart the app."
        ),
    )


def build_client() -> OpenRAGClient:
    return OpenRAGClient(timeout=120)


def sanitize_filename(filename: str | None) -> str:
    if not filename:
        return ""
    cleaned = Path(filename).name.strip()
    if not cleaned:
        return ""
    return re.sub(r"[\x00-\x1f]", "", cleaned)


def metadata_path(kb_id: str) -> Path:
    return UPLOADS_DIR / kb_id / "metadata.json"


def chunks_path(kb_id: str) -> Path:
    return UPLOADS_DIR / kb_id / "chunks.json"


def local_chat_history_path(kb_id: str, chat_id: str) -> Path:
    history_dir = UPLOADS_DIR / kb_id / "chats"
    history_dir.mkdir(parents=True, exist_ok=True)
    return history_dir / f"{chat_id}.json"


def save_metadata(kb_id: str, metadata: dict[str, Any]) -> None:
    metadata_path(kb_id).write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def load_metadata(kb_id: str) -> dict[str, Any]:
    path = metadata_path(kb_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Knowledge base not found.")
    return json.loads(path.read_text(encoding="utf-8"))


def save_chunks(kb_id: str, chunks: list[dict[str, Any]]) -> None:
    chunks_path(kb_id).write_text(json.dumps(chunks, indent=2), encoding="utf-8")


def load_chunks(kb_id: str) -> list[dict[str, Any]]:
    path = chunks_path(kb_id)
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def load_local_chat_history(kb_id: str, chat_id: str) -> list[dict[str, str]]:
    path = local_chat_history_path(kb_id, chat_id)
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def save_local_chat_history(kb_id: str, chat_id: str, history: list[dict[str, str]]) -> None:
    trimmed_history = history[-MAX_LOCAL_HISTORY_MESSAGES:]
    local_chat_history_path(kb_id, chat_id).write_text(
        json.dumps(trimmed_history, indent=2),
        encoding="utf-8",
    )


def evaluate_ingest_status(ingest_status: Any, filename: str) -> tuple[bool, str | None, str | None]:
    if ingest_status.status != "completed":
        return False, None, format_ingest_failure(ingest_status, filename)

    file_entries = list((ingest_status.files or {}).values())
    file_statuses = [
        str(entry.get("status", "")).lower()
        for entry in file_entries
        if isinstance(entry, dict)
    ]
    file_errors = collect_ingest_errors(ingest_status.files or {}, filename)

    has_completed_file = any(status == "completed" for status in file_statuses)
    has_failed_file = any(status == "failed" for status in file_statuses)

    if ingest_status.failed_files > 0 or has_failed_file or file_errors:
        return False, None, format_ingest_failure(ingest_status, filename)

    if ingest_status.successful_files > 0:
        return True, None, None

    if has_completed_file:
        return (
            True,
            "OpenRAG marked the file task as completed but left the success counter at zero, so the app is proceeding.",
            None,
        )

    return (
        True,
        "OpenRAG marked the upload task as completed but did not report explicit success counts; no failed files were reported, so the app is proceeding.",
        None,
    )


def collect_ingest_errors(files: dict[str, Any], fallback_filename: str) -> list[str]:
    errors: list[str] = []
    for file_key, details in files.items():
        if not isinstance(details, dict):
            continue
        status = str(details.get("status", "")).lower()
        error = details.get("error") or details.get("error_message")
        if status != "failed" and not error:
            continue
        file_label = details.get("filename") or Path(file_key).name or fallback_filename
        if error:
            errors.append(f"{file_label}: {error}")
        else:
            errors.append(f"{file_label}: ingestion failed without an error message")
    return errors


def format_ingest_failure(ingest_status: Any, filename: str) -> str:
    counters = (
        f"Status: {ingest_status.status}. "
        f"Processed: {ingest_status.processed_files}/{ingest_status.total_files}. "
        f"Successful: {ingest_status.successful_files}. Failed: {ingest_status.failed_files}."
    )
    file_errors = collect_ingest_errors(ingest_status.files or {}, filename)
    if file_errors:
        return (
            f"OpenRAG finished the upload task for {filename}, but the file did not ingest successfully. "
            f"{counters} First error: {file_errors[0]}"
        )
    return (
        f"OpenRAG finished the upload task for {filename}, but it did not report any successful files. {counters} "
        "Check the OpenRAG Tasks or Knowledge pages for more detail."
    )


def extract_pdf_chunks(
    pdf_path: Path,
    *,
    words_per_chunk: int = 180,
    overlap: int = 40,
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    chunk_id = 1

    with fitz.open(pdf_path) as document:
        for page_index in range(document.page_count):
            page = document.load_page(page_index)
            text = normalize_whitespace(page.get_text("text"))
            if not text:
                continue

            page_chunks = split_text_into_chunks(
                text=text,
                words_per_chunk=words_per_chunk,
                overlap=overlap,
            )
            for page_chunk in page_chunks:
                chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "page": page_index + 1,
                        "text": page_chunk,
                    }
                )
                chunk_id += 1

    return chunks


def split_text_into_chunks(text: str, words_per_chunk: int, overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []

    if len(words) <= words_per_chunk:
        return [" ".join(words)]

    chunks: list[str] = []
    step = max(1, words_per_chunk - overlap)
    for start in range(0, len(words), step):
        end = start + words_per_chunk
        chunk_words = words[start:end]
        if not chunk_words:
            continue
        chunks.append(" ".join(chunk_words))
        if end >= len(words):
            break
    return chunks


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def is_summary_request(query: str) -> bool:
    query_tokens = set(tokenize(query))
    return bool(query_tokens & SUMMARY_HINTS)


def build_retrieval_query(message: str, history: list[dict[str, str]]) -> str:
    current_tokens = tokenize(message)
    if len(current_tokens) >= 8 or not history:
        return message

    previous_user_messages = [item["content"] for item in history if item.get("role") == "user"]
    if not previous_user_messages:
        return message

    return f"{previous_user_messages[-1]} {message}".strip()


def search_local_chunks(
    query: str,
    chunks: list[dict[str, Any]],
    *,
    limit: int,
) -> list[dict[str, Any]]:
    query_tokens = tokenize(query)
    if not query_tokens:
        return select_summary_chunks(chunks, limit=min(limit, len(chunks)))

    query_text = normalize_whitespace(query).lower()
    query_bigrams = set(zip(query_tokens, query_tokens[1:]))
    scored: list[tuple[float, dict[str, Any]]] = []

    for chunk in chunks:
        chunk_text = chunk["text"]
        text_lower = chunk_text.lower()
        chunk_tokens = tokenize(chunk_text)
        token_counts = Counter(chunk_tokens)

        score = 0.0
        if query_text and query_text in text_lower:
            score += 24.0

        overlap_terms = 0
        for term in set(query_tokens):
            term_count = token_counts.get(term, 0)
            if term_count:
                overlap_terms += 1
                score += 2.0 + min(term_count, 6)

        if overlap_terms:
            score += overlap_terms * 1.25

        if query_bigrams:
            chunk_bigrams = set(zip(chunk_tokens, chunk_tokens[1:]))
            score += 4.0 * sum(1 for bigram in query_bigrams if bigram in chunk_bigrams)

        if score > 0:
            scored.append((score, chunk))

    scored.sort(key=lambda item: (-item[0], item[1].get("page", 0), item[1].get("chunk_id", 0)))
    return [chunk for _, chunk in scored[:limit]]


def select_summary_chunks(chunks: list[dict[str, Any]], *, limit: int) -> list[dict[str, Any]]:
    if not chunks:
        return []

    selected: list[dict[str, Any]] = []
    seen_pages: set[int] = set()

    for chunk in chunks:
        page = chunk.get("page")
        if page in seen_pages:
            continue
        selected.append(chunk)
        seen_pages.add(page)
        if len(selected) >= limit:
            return selected

    return chunks[:limit]


def serialize_source(source: Any, index: int) -> dict[str, Any]:
    page_number = getattr(source, "page", None)
    if isinstance(page_number, int) and page_number < 1:
        page_number = 1

    return {
        "id": index,
        "filename": getattr(source, "filename", "Unknown source"),
        "page": page_number,
        "text": normalize_whitespace(getattr(source, "text", "")).strip(),
        "score": getattr(source, "score", None),
    }


def serialize_chunk_source(chunk: dict[str, Any], index: int, *, filename: str) -> dict[str, Any]:
    return {
        "id": index,
        "filename": filename,
        "page": chunk.get("page"),
        "text": normalize_whitespace(chunk.get("text", "")).strip(),
        "score": chunk.get("score", index),
    }


def build_local_answer_prompt(
    *,
    filename: str,
    question: str,
    sources: list[dict[str, Any]],
    history: list[dict[str, str]],
) -> str:
    recent_history = history[-4:]
    history_lines = []
    for item in recent_history:
        role = item.get("role", "user").capitalize()
        content = trim_for_prompt(item.get("content", ""), limit=500)
        if content:
            history_lines.append(f"{role}: {content}")

    excerpt_lines = []
    for source in sources:
        excerpt_lines.append(f"[{source['id']}] (page {source.get('page') or '?'}) {trim_for_prompt(source['text'], limit=1200)}")

    sections = [
        f"You are answering questions about a PDF named '{filename}'.",
        "Use only the document excerpts below.",
        "If the answer is not supported by the excerpts, say you could not find it in the uploaded PDF.",
        "When you reference evidence, cite it inline using the excerpt numbers like [1] or [2].",
    ]

    if history_lines:
        sections.append("Recent conversation:\n" + "\n".join(history_lines))

    sections.append("Document excerpts:\n" + "\n\n".join(excerpt_lines))
    sections.append(f"User question: {question}")
    return "\n\n".join(sections)


def build_extract_answer(question: str, sources: list[dict[str, Any]]) -> str:
    if not sources:
        return "I could not find relevant text in the uploaded PDF for that question."

    if is_summary_request(question):
        bullets = "\n".join(
            f"- [${source['id']}] {trim_for_prompt(source['text'], limit=220)}".replace("$", "")
            for source in sources[:3]
        )
        return f"I could not get a model-generated answer just now, but these are the most relevant excerpts I found:\n{bullets}"

    top = sources[0]
    return (
        "I could not get a model-generated answer just now, but this excerpt looks most relevant: "
        f"[{top['id']}] {trim_for_prompt(top['text'], limit=320)}"
    )


def trim_for_prompt(text: str, *, limit: int) -> str:
    normalized = normalize_whitespace(text)
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 1].rstrip() + "…"


def compact_error(error: Exception | str | None) -> str:
    if error is None:
        return ""
    text = normalize_whitespace(str(error))
    if len(text) <= 280:
        return text
    return text[:279] + "…"


def combine_warnings(parts: list[str], extra: str | None) -> str | None:
    combined = [part for part in parts if part]
    if extra:
        combined.append(extra)
    if not combined:
        return None
    return " ".join(combined)


def normalize_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def snippet_candidates(snippet: str) -> list[str]:
    cleaned = normalize_whitespace(snippet)
    if not cleaned:
        return []

    candidates: list[str] = [cleaned]
    sentences = [part.strip(" \"'“”‘’") for part in re.split(r"(?<=[.!?])\s+", cleaned)]
    candidates.extend(sentence for sentence in sentences if len(sentence) >= 20)

    for length in (220, 160, 120, 90, 60, 40):
        if len(cleaned) > length:
            midpoint = max(0, len(cleaned) // 2 - length // 2)
            candidates.extend(
                [
                    cleaned[:length],
                    cleaned[midpoint : midpoint + length],
                    cleaned[-length:],
                ]
            )

    words = cleaned.split()
    for size in (20, 15, 10, 6):
        if len(words) >= size:
            midpoint = max(0, len(words) // 2 - size // 2)
            candidates.extend(
                [
                    " ".join(words[:size]),
                    " ".join(words[midpoint : midpoint + size]),
                    " ".join(words[-size:]),
                ]
            )

    deduped: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        normalized = normalize_whitespace(candidate).strip(" \"'“”‘’")
        if len(normalized) < 12 or normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(normalized)
    return deduped


def find_matching_rects(page: fitz.Page, snippet: str) -> list[fitz.Rect]:
    for candidate in snippet_candidates(snippet):
        rects = page.search_for(candidate)
        if rects:
            return rects
    return []


def render_highlight_preview(
    pdf_path: Path,
    page_number: int,
    snippet: str,
) -> tuple[bytes, bool]:
    with fitz.open(pdf_path) as document:
        if page_number < 1 or page_number > document.page_count:
            raise ValueError(f"Page {page_number} is out of range for {pdf_path.name}.")

        page = document.load_page(page_number - 1)
        rects = find_matching_rects(page, snippet)
        matched = bool(rects)
        clip = page.rect

        if rects:
            focus_rect = fitz.Rect(rects[0])
            for rect in rects[1:]:
                focus_rect |= rect

            for rect in rects[:8]:
                highlight = page.add_highlight_annot(rect)
                highlight.set_colors(stroke=(1.0, 0.85, 0.1))
                highlight.set_opacity(0.35)
                highlight.update()

            margin = 72
            clip = fitz.Rect(
                max(page.rect.x0, focus_rect.x0 - margin),
                max(page.rect.y0, focus_rect.y0 - margin),
                min(page.rect.x1, focus_rect.x1 + margin),
                min(page.rect.y1, focus_rect.y1 + margin),
            )

        pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), clip=clip, alpha=False)
        return pixmap.tobytes("png"), matched


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
