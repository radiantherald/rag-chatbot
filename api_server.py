import base64
import hashlib
import hmac
import json
import os
import re
import shutil
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel

import auth
from bbps_agents import build_bbps_multi_agent_graph
from circular_registry import (
    ALL_KNOWN_TEAMS_AND_ENTITIES,
    enrich_documents_with_registry,
    load_circular_registry,
    save_circular_registry,
    update_registry_from_raw_documents,
)
from context_engine import (
    DEFAULT_CONTEXT_CHAR_BUDGET,
    build_document_store_from_raw_docs,
    load_document_store,
    migrate_chroma_dir_to_document_store,
    save_document_store,
)
from ingestion_service import (
    answer_tabular_analytics,
    append_kb_log,
    clean_history,
    get_chat_model,
    get_default_gemma4_model,
    get_response_style_instruction,
    get_standalone_question,
    is_tabular_analytics_question,
    load_tabular_data,
    parse_uploaded_files,
    save_tabular_data,
)


AUTH_SECRET = (os.environ.get("BBPS_AUTH_SECRET") or "bbps-local-context-secret").encode("utf-8")
TOKEN_TTL_SECONDS = 60 * 60 * 24 * 7  # 7 days


app = FastAPI(title="BBPS Circular Compliance API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs("static/images", exist_ok=True)
app.mount("/static/images", StaticFiles(directory="static/images"), name="static_images")


# --- Auth Helpers ---

def _create_token(username: str) -> str:
    payload = json.dumps({"u": username, "exp": int(time.time()) + TOKEN_TTL_SECONDS}).encode("utf-8")
    b64 = base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")
    sig = hmac.new(AUTH_SECRET, b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{b64}.{sig}"


def _verify_token(token: str) -> str:
    try:
        b64, sig = token.split(".", 1)
        expected = hmac.new(AUTH_SECRET, b64.encode("ascii"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected):
            raise ValueError("Invalid signature")
        padded = b64 + "=" * (-len(b64) % 4)
        data = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
        if int(data.get("exp", 0)) < int(time.time()):
            raise ValueError("Token expired")
        username = str(data.get("u") or "").strip()
        if not username:
            raise ValueError("Empty username")
        return username
    except Exception as exc:
        raise HTTPException(status_code=401, detail="Invalid or expired session token") from exc


def get_current_user(authorization: Optional[str] = Header(default=None)) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token")
    return _verify_token(authorization.split(" ", 1)[1].strip())


# --- Library Path Helpers ---

def _sanitize_kb_name(raw_name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", (raw_name or "").strip()) or "vision_kb"


def _user_paths(username: str, kb_name: str) -> Dict[str, str]:
    safe_user = re.sub(r"[^A-Za-z0-9_.-]", "_", username)
    kb = _sanitize_kb_name(kb_name)
    user_dir = os.path.join("user_data", safe_user)
    os.makedirs(user_dir, exist_ok=True)
    return {
        "user_dir": user_dir,
        "kb_name": kb,
        "doc_store": os.path.join(user_dir, f"documents_store_{kb}.json"),
        "registry": os.path.join(user_dir, f"circular_registry_{kb}.json"),
        "tabular": os.path.join(user_dir, f"tabular_data_{kb}.pkl"),
        "debug_images": os.path.join(user_dir, f"debug_images_{kb}.json"),
        "kb_log": os.path.join(user_dir, f"kb_log_{kb}.jsonl"),
        "chats": os.path.join(user_dir, f"chats_{kb}.json"),
        "legacy_db": os.path.join(user_dir, f"chroma_db_{kb}"),
        "legacy_cache": os.path.join(user_dir, f"chroma_cache_{kb}"),
    }


_CHATS_LOCK = threading.Lock()


def _load_chats(chats_path: str) -> List[Dict[str, Any]]:
    if not chats_path or not os.path.exists(chats_path):
        return []
    try:
        with open(chats_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_chats(chats_path: str, chats: List[Dict[str, Any]]) -> None:
    parent = os.path.dirname(chats_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(chats_path, "w", encoding="utf-8") as f:
        json.dump(chats, f, ensure_ascii=False, indent=2)


def _upsert_chat_turn(
    chats_path: str,
    kb_name: str,
    chat_id: Optional[str],
    user_message: str,
    assistant_payload: Dict[str, Any],
) -> Tuple[str, str]:
    now = time.time()
    clean_q = re.sub(r"\s+", " ", (user_message or "").strip())
    default_title = (clean_q[:54] + "...") if len(clean_q) > 57 else (clean_q or "New Chat")
    user_entry = {"role": "user", "content": user_message}
    assistant_entry = {
        "role": "assistant",
        "content": assistant_payload.get("answer") or "",
        "citations": assistant_payload.get("citations") or [],
        "execution_time_seconds": assistant_payload.get("execution_time_seconds"),
    }
    with _CHATS_LOCK:
        chats = _load_chats(chats_path)
        target = next((c for c in chats if chat_id and c.get("id") == chat_id), None)
        if target is None:
            new_id = chat_id or uuid.uuid4().hex[:12]
            target = {
                "id": new_id,
                "title": default_title,
                "kb_name": kb_name,
                "created_at": now,
                "updated_at": now,
                "messages": [user_entry, assistant_entry],
            }
            chats.insert(0, target)
        else:
            target["updated_at"] = now
            target.setdefault("messages", []).extend([user_entry, assistant_entry])
            chats = [target] + [c for c in chats if c.get("id") != target["id"]]
        chats = chats[:50]
        _save_chats(chats_path, chats)
        return target["id"], target["title"]


def list_user_libraries(username: str) -> List[str]:
    safe_user = re.sub(r"[^A-Za-z0-9_.-]", "_", username)
    user_dir = os.path.join("user_data", safe_user)
    if not os.path.exists(user_dir):
        return []
    libs = set()
    for entry in os.listdir(user_dir):
        full_path = os.path.join(user_dir, entry)
        if entry.startswith("documents_store_") and entry.endswith(".json") and os.path.isfile(full_path):
            name = entry[len("documents_store_"):-len(".json")]
            if name:
                libs.add(name)
        elif entry.startswith("chroma_db_") and os.path.isdir(full_path):
            name = entry[len("chroma_db_"):]
            if name:
                libs.add(name)
    return sorted(libs)


def _load_or_migrate_library(username: str, kb_name: str) -> Dict[str, Any]:
    paths = _user_paths(username, kb_name)
    doc_store = load_document_store(paths["doc_store"]) if os.path.exists(paths["doc_store"]) else {}
    registry = load_circular_registry(paths["registry"])

    if not doc_store and os.path.exists(paths["legacy_db"]):
        doc_store = migrate_chroma_dir_to_document_store(paths["legacy_db"])
        if doc_store:
            save_document_store(doc_store, paths["doc_store"])
            if not registry:
                mig_docs = [
                    Document(
                        page_content=pg.get("content", ""),
                        metadata={"source": src, "page": pg.get("page_num", 1), "type": (pg.get("types") or ["ocr_page"])[0]},
                    )
                    for src, rec in doc_store.items()
                    for pg in rec.get("pages", [])
                ]
                registry = update_registry_from_raw_documents(mig_docs, existing_registry=registry)
                save_circular_registry(registry, paths["registry"])

    tabular_data = load_tabular_data(paths["tabular"])
    return {
        "paths": paths,
        "doc_store": doc_store,
        "registry": registry,
        "tabular_data": tabular_data,
    }


def _format_sources_payload(doc_store: Dict[str, Any], registry: Dict[str, Any]) -> List[Dict[str, Any]]:
    items = []
    for src in sorted(doc_store.keys()):
        entry = registry.get(src, {})
        info = doc_store.get(src, {})
        headings_preview: List[str] = []
        for pg in info.get("pages", []) or []:
            for h in pg.get("headings") or []:
                if h and h not in headings_preview:
                    headings_preview.append(h)
                if len(headings_preview) >= 6:
                    break
            if len(headings_preview) >= 6:
                break
        items.append({
            "source": src,
            "circular_ref": entry.get("circular_ref") or "",
            "circular_date": entry.get("circular_date") or "",
            "effective_date": entry.get("effective_date") or "",
            "status": entry.get("status") or "Active",
            "superseded_by": entry.get("superseded_by") or "",
            "amended_by": entry.get("amended_by") or [],
            "supersedes_sources": entry.get("supersedes_sources") or [],
            "referenced_circulars": entry.get("referenced_circulars") or [],
            "subject": entry.get("subject") or "",
            "addressed_to": entry.get("addressed_to") or "",
            "applicable_entities": entry.get("primary_entities") or entry.get("applicable_entities") or [],
            "applicable_internal_teams": entry.get("applicable_internal_teams") or [],
            "applicable_biller_categories": entry.get("applicable_biller_categories") or [],
            "headings_preview": headings_preview,
            "total_pages": info.get("total_pages", 1),
            "total_chars": info.get("total_chars", 0),
        })
    return items


# --- Request Models ---

class AuthRequest(BaseModel):
    username: str
    password: str


class ChatMessageItem(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    kb_name: str = "vision_kb"
    message: str
    history: List[ChatMessageItem] = []
    chat_id: Optional[str] = None
    compare_sources: List[str] = []
    target_team: str = "Auto-detect"
    include_superseded: bool = True


# --- Auth Routes ---

@app.get("/api/health")
def health():
    return {"status": "ok", "model": get_default_gemma4_model(), "engine": "context_engineering"}


@app.post("/api/auth/login")
def api_login(req: AuthRequest):
    clean_user = (req.username or "").strip()
    if not clean_user or not auth.login_user(clean_user, req.password):
        raise HTTPException(status_code=401, detail="Invalid username or password")
    return {"token": _create_token(clean_user), "username": clean_user}


@app.post("/api/auth/register")
def api_register(req: AuthRequest):
    clean_user = (req.username or "").strip()
    if not clean_user:
        raise HTTPException(status_code=400, detail="Username cannot be empty")
    if not re.match(r"^[A-Za-z0-9_.-]+$", clean_user):
        raise HTTPException(status_code=400, detail="Username may only contain letters, numbers, dots, hyphens, and underscores")
    if len(req.password or "") < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters")
    success, msg = auth.create_user(clean_user, req.password)
    if not success:
        raise HTTPException(status_code=400, detail=msg)
    return {"message": msg}


@app.get("/api/auth/me")
def api_me(username: str = Depends(get_current_user)):
    return {"username": username}


# --- Library Routes ---

@app.get("/api/libraries")
def api_list_libraries(username: str = Depends(get_current_user)):
    return {"libraries": list_user_libraries(username), "teams": ["Auto-detect"] + ALL_KNOWN_TEAMS_AND_ENTITIES}


@app.get("/api/libraries/{kb_name}")
def api_get_library(kb_name: str, username: str = Depends(get_current_user)):
    loaded = _load_or_migrate_library(username, kb_name)
    return {
        "kb_name": loaded["paths"]["kb_name"],
        "sources": _format_sources_payload(loaded["doc_store"], loaded["registry"]),
        "teams": ["Auto-detect"] + ALL_KNOWN_TEAMS_AND_ENTITIES,
    }


@app.get("/api/libraries/{kb_name}/documents/{source_name}")
def api_get_document_detail(kb_name: str, source_name: str, username: str = Depends(get_current_user)):
    loaded = _load_or_migrate_library(username, kb_name)
    safe_src = os.path.basename(source_name)
    doc_info = loaded["doc_store"].get(safe_src)
    if not doc_info:
        raise HTTPException(status_code=404, detail="Document not found in library")
    entry = loaded["registry"].get(safe_src, {})
    return {
        "kb_name": loaded["paths"]["kb_name"],
        "source": safe_src,
        "registry": entry,
        "total_pages": doc_info.get("total_pages", 1),
        "total_chars": doc_info.get("total_chars", 0),
        "pages": [
            {
                "page_num": p.get("page_num", 1),
                "label": p.get("label", ""),
                "char_count": p.get("char_count", 0),
                "headings": p.get("headings") or [],
                "content": p.get("content", ""),
            }
            for p in (doc_info.get("pages") or [])
        ],
    }


@app.post("/api/libraries/{kb_name}/upload")
async def api_upload_to_library(
    kb_name: str,
    files: List[UploadFile] = File(...),
    username: str = Depends(get_current_user),
):
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")

    p_start = time.time()
    paths = _user_paths(username, kb_name)
    allowed_exts = {".pdf", ".docx", ".doc", ".txt", ".csv", ".xlsx", ".xls", ".png", ".jpg", ".jpeg"}

    file_tuples = []
    for f in files:
        ext = os.path.splitext(f.filename or "")[1].lower()
        if ext not in allowed_exts:
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {f.filename}")
        raw_bytes = await f.read()
        file_tuples.append((os.path.basename(f.filename or "document"), raw_bytes))

    model_name = get_default_gemma4_model()
    raw_docs, loaded_tabular, processed_images = parse_uploaded_files(
        file_tuples,
        vlm_model=model_name,
        ocr_model=model_name,
        scanned_pdf_mode="OCR + VLM hybrid",
    )
    if not raw_docs:
        raise HTTPException(status_code=422, detail="No text could be extracted from the uploaded files.")

    base_registry = load_circular_registry(paths["registry"])
    updated_registry = update_registry_from_raw_documents(raw_docs, existing_registry=base_registry)
    raw_docs = enrich_documents_with_registry(raw_docs, updated_registry)

    base_store = load_document_store(paths["doc_store"])
    replaced_names = [name for name, _ in file_tuples]
    updated_store = build_document_store_from_raw_docs(
        raw_docs,
        existing_store=base_store,
        replace_sources=replaced_names,
    )
    save_document_store(updated_store, paths["doc_store"])
    save_circular_registry(updated_registry, paths["registry"])

    merged_tabular = load_tabular_data(paths["tabular"])
    merged_tabular.update(loaded_tabular)
    save_tabular_data(merged_tabular, paths["tabular"])

    append_kb_log(
        paths["kb_log"],
        "ingestion",
        {
            "kb_name": paths["kb_name"],
            "user": username,
            "ingestion_mode": "Add / Update in Existing Library",
            "processing_time_seconds": round(time.time() - p_start, 2),
            "uploaded_files": replaced_names,
            "pipeline": "context_engineering",
            "documents_count": len(updated_store),
            "processed_images_count": len(processed_images),
        },
    )

    return {
        "kb_name": paths["kb_name"],
        "sources": _format_sources_payload(updated_store, updated_registry),
        "processed_files": replaced_names,
        "processing_time_seconds": round(time.time() - p_start, 2),
    }


@app.delete("/api/libraries/{kb_name}")
def api_delete_library(kb_name: str, username: str = Depends(get_current_user)):
    paths = _user_paths(username, kb_name)
    for folder in (paths["legacy_db"], paths["legacy_cache"]):
        if os.path.exists(folder):
            shutil.rmtree(folder, ignore_errors=True)
    for fpath in (paths["doc_store"], paths["registry"], paths["tabular"], paths["debug_images"], paths["kb_log"], paths["chats"]):
        if os.path.exists(fpath):
            os.remove(fpath)
    return {"deleted": paths["kb_name"]}


@app.get("/api/libraries/{kb_name}/chats")
def api_list_chats(kb_name: str, q: str = "", username: str = Depends(get_current_user)):
    paths = _user_paths(username, kb_name)
    with _CHATS_LOCK:
        chats = _load_chats(paths["chats"])
    q_clean = re.sub(r"\s+", " ", (q or "").strip().lower())
    terms = q_clean.split() if q_clean else []
    summaries = []
    for c in chats:
        title = c.get("title") or "Untitled Chat"
        msgs = c.get("messages") or []
        match_snippet = ""
        if terms:
            full_chat_text = "\n".join(
                [title] + [m.get("content") or "" for m in msgs]
            ).lower()
            if not all(term in full_chat_text for term in terms):
                continue
            matched_msg = next(
                (m.get("content", "") for m in msgs if q_clean in (m.get("content") or "").lower()),
                None,
            )
            anchor = q_clean
            if matched_msg is None:
                matched_msg = next(
                    (
                        m.get("content", "")
                        for m in msgs
                        if any(term in (m.get("content") or "").lower() for term in terms)
                    ),
                    None,
                )
                if matched_msg:
                    anchor = next(
                        (t for t in terms if t in matched_msg.lower()),
                        terms[0],
                    )
            if matched_msg:
                idx = matched_msg.lower().find(anchor)
                start = max(0, idx - 24)
                end = min(len(matched_msg), idx + len(anchor) + 46)
                prefix = "..." if start > 0 else ""
                suffix = "..." if end < len(matched_msg) else ""
                match_snippet = prefix + re.sub(r"\s+", " ", matched_msg[start:end]).strip() + suffix
        summaries.append({
            "id": c.get("id"),
            "title": title,
            "created_at": c.get("created_at"),
            "updated_at": c.get("updated_at"),
            "message_count": len(msgs),
            "match_snippet": match_snippet,
        })
    return {"kb_name": paths["kb_name"], "chats": summaries}


@app.get("/api/libraries/{kb_name}/chats/{chat_id}")
def api_get_chat(kb_name: str, chat_id: str, username: str = Depends(get_current_user)):
    paths = _user_paths(username, kb_name)
    with _CHATS_LOCK:
        chats = _load_chats(paths["chats"])
    chat = next((c for c in chats if c.get("id") == chat_id), None)
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    return {"chat": chat}


@app.delete("/api/libraries/{kb_name}/chats/{chat_id}")
def api_delete_chat(kb_name: str, chat_id: str, username: str = Depends(get_current_user)):
    paths = _user_paths(username, kb_name)
    with _CHATS_LOCK:
        chats = _load_chats(paths["chats"])
        filtered = [c for c in chats if c.get("id") != chat_id]
        if len(filtered) == len(chats):
            raise HTTPException(status_code=404, detail="Chat not found")
        _save_chats(paths["chats"], filtered)
    return {"deleted": chat_id}


# --- Chat Execution ---

def _parse_at_mentions(
    user_input: str,
    available_sources: List[str],
    registry: Dict[str, Any],
) -> Dict[str, Any]:
    mentioned_sources: List[str] = []
    unmatched: List[str] = []
    has_tag = False
    clean_input = user_input
    if "@" in user_input:
        non_tag_words = []
        for word in user_input.split():
            if word.startswith("@") and len(word) > 1:
                has_tag = True
                ref = word[1:].strip(",.;:?()[]{}").lower()
                tag_match = next((s for s in available_sources if ref in s.lower()), None)
                if not tag_match:
                    for s, entry in registry.items():
                        all_refs = [entry.get("circular_ref") or ""] + list(entry.get("all_header_refs") or [])
                        if any(ref in r.lower() for r in all_refs if r):
                            tag_match = s
                            break
                if tag_match:
                    if tag_match not in mentioned_sources:
                        mentioned_sources.append(tag_match)
                else:
                    unmatched.append(word)
            else:
                non_tag_words.append(word)
        clean_input = " ".join(non_tag_words).strip() or user_input
    return {
        "clean_input": clean_input,
        "mentioned_sources": mentioned_sources,
        "unmatched": unmatched,
        "has_tag": has_tag,
    }


def _to_lc_history(items: List[ChatMessageItem]) -> List[Any]:
    out = []
    for item in (items or [])[-10:]:
        if item.role == "user":
            out.append(HumanMessage(content=item.content))
        else:
            out.append(AIMessage(content=item.content))
    return clean_history(out)


def _is_meta_followup(text: str) -> bool:
    nq = (text or "").lower()
    meta_cues = [
        "point ", "bullet ", "above", "previous answer", "your last", "you just",
        "expand on", "elaborate on that", "summarize that", "first one", "second one",
    ]
    return any(c in nq for c in meta_cues)


def _run_chat_pipeline(username: str, req: ChatRequest, progress_cb=None) -> Dict[str, Any]:
    if not (req.message or "").strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")
    result = _run_chat_pipeline_core(username, req, progress_cb=progress_cb)
    paths = _user_paths(username, req.kb_name)
    saved_id, saved_title = _upsert_chat_turn(
        paths["chats"], paths["kb_name"], req.chat_id, req.message, result
    )
    result["chat_id"] = saved_id
    result["chat_title"] = saved_title
    return result


def _run_chat_pipeline_core(username: str, req: ChatRequest, progress_cb=None) -> Dict[str, Any]:
    start_time = time.time()
    loaded = _load_or_migrate_library(username, req.kb_name)
    doc_store = loaded["doc_store"]
    registry = loaded["registry"]
    tabular_data = loaded["tabular_data"]
    kb = loaded["paths"]["kb_name"]

    if not doc_store:
        raise HTTPException(status_code=400, detail="Please upload and process circulars in this library first.")

    available_sources = sorted(doc_store.keys())
    parsed = _parse_at_mentions(req.message, available_sources, registry)
    clean_input = parsed["clean_input"]
    mentioned_sources = parsed["mentioned_sources"]

    has_scope_overrides = bool(
        parsed["has_tag"]
        or req.compare_sources
        or (req.target_team and req.target_team != "Auto-detect")
        or (not req.include_superseded)
    )
    is_tabular = is_tabular_analytics_question(clean_input, tabular_data)

    model_name = get_default_gemma4_model()
    if progress_cb:
        progress_cb("Reformulating query...")
    lc_history = _to_lc_history(req.history)
    standalone_q = get_standalone_question(clean_input, lc_history, model_name)

    if is_tabular:
        tab_ans = answer_tabular_analytics(standalone_q, tabular_data)
        if tab_ans:
            elapsed = round(time.time() - start_time, 2)
            return {
                "answer": tab_ans,
                "thought_trace": "",
                "agent_trace": [{"agent": "Tabular Analytics Engine", "status": "completed"}],
                "citations": [],
                "supersession_alerts": [],
                "referenced_images": [],
                "intent": "tabular_analytics",
                "detected_team": "",
                "execution_time_seconds": elapsed,
                "mentioned_sources": mentioned_sources,
            }

    compiled_graph = build_bbps_multi_agent_graph(
        llm_factory=lambda temp: get_chat_model(model_name, temperature=temp),
        document_store=doc_store,
    )

    combined_selected = list(dict.fromkeys(mentioned_sources + list(req.compare_sources or [])))
    effective_compare = (
        mentioned_sources if len(mentioned_sources) >= 2
        else (list(req.compare_sources) if len(req.compare_sources or []) >= 2 else [])
    )

    initial_state = {
        "raw_query": req.message,
        "standalone_query": standalone_q,
        "response_style": get_response_style_instruction(req.message),
        "chat_history": lc_history,
        "selected_sources": combined_selected,
        "compare_sources": effective_compare,
        "target_team": req.target_team or "Auto-detect",
        "include_superseded": req.include_superseded,
        "circular_registry": registry,
        "document_store": doc_store,
        "max_context_chars": int(os.environ.get("BBPS_MAX_CONTEXT_CHARS", str(DEFAULT_CONTEXT_CHAR_BUDGET))),
        "available_sources": available_sources,
        "agent_trace": [],
    }

    final_state: Dict[str, Any] = {}
    if progress_cb:
        for chunk in compiled_graph.stream(initial_state):
            for node_name, node_update in chunk.items():
                final_state.update(node_update)
                if node_name == "supervisor":
                    progress_cb("Selecting relevant circulars...")
                elif node_name == "context_assembler":
                    if final_state.get("needs_comparison"):
                        progress_cb("Comparing circulars...")
                    elif final_state.get("needs_applicability"):
                        progress_cb("Evaluating team applicability...")
                    else:
                        progress_cb("Synthesizing compliance answer...")
                elif node_name == "comparison_agent":
                    if final_state.get("needs_applicability"):
                        progress_cb("Evaluating team applicability...")
                    else:
                        progress_cb("Synthesizing compliance answer...")
                elif node_name == "applicability_agent":
                    progress_cb("Synthesizing compliance answer...")
                else:
                    progress_cb(f"Completed: {node_name.replace('_', ' ').title()}")
    else:
        final_state = compiled_graph.invoke(initial_state)

    referenced_images = []
    for doc in final_state.get("retrieved_docs") or []:
        meta = getattr(doc, "metadata", {}) or {}
        if meta.get("type") == "image" and meta.get("image_path"):
            img_path = str(meta["image_path"]).replace("\\", "/")
            if os.path.exists(img_path) and img_path not in referenced_images:
                referenced_images.append("/" + img_path.lstrip("/"))

    elapsed = round(time.time() - start_time, 2)
    payload = {
        "answer": final_state.get("final_answer") or "",
        "thought_trace": final_state.get("thought_trace") or "",
        "agent_trace": final_state.get("agent_trace") or [],
        "citations": final_state.get("citations") or [],
        "supersession_alerts": final_state.get("supersession_alerts") or [],
        "referenced_images": referenced_images,
        "intent": final_state.get("intent") or "compliance_qa",
        "detected_team": final_state.get("detected_team") or "",
        "execution_time_seconds": elapsed,
        "mentioned_sources": mentioned_sources,
    }

    append_kb_log(
        loaded["paths"]["kb_log"],
        "query",
        {
            "kb_name": kb,
            "user": username,
            "query_time_seconds": elapsed,
            "question": req.message,
            "standalone_question": standalone_q,
            "intent": payload["intent"],
            "detected_team": payload["detected_team"],
            "retrieval_strategy": "fastapi_context_engineering",
        },
    )
    return payload


@app.post("/api/chat")
def api_chat(req: ChatRequest, username: str = Depends(get_current_user)):
    return _run_chat_pipeline(username, req)


@app.post("/api/chat/stream")
def api_chat_stream(req: ChatRequest, username: str = Depends(get_current_user)):
    import queue as _queue
    import threading as _threading

    q: _queue.Queue = _queue.Queue()

    def _worker():
        try:
            q.put({"type": "status", "message": "Assembling context..."})
            result = _run_chat_pipeline(
                username,
                req,
                progress_cb=lambda msg: q.put({"type": "status", "message": msg}),
            )
            q.put({"type": "result", "data": result})
        except HTTPException as he:
            q.put({"type": "error", "detail": he.detail})
        except Exception as exc:
            q.put({"type": "error", "detail": str(exc)})
        finally:
            q.put(None)

    _threading.Thread(target=_worker, daemon=True).start()

    def event_gen():
        started = time.time()
        while True:
            try:
                item = q.get(timeout=2.0)
            except _queue.Empty:
                elapsed_s = int(time.time() - started)
                yield f"data: {json.dumps({'type': 'heartbeat', 'elapsed': elapsed_s})}\n\n"
                continue
            if item is None:
                break
            yield f"data: {json.dumps(item)}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


# --- Serve Compiled React SPA if Present ---

FRONTEND_DIST = os.path.join(os.path.dirname(__file__), "frontend", "dist")
if os.path.isdir(FRONTEND_DIST):
    assets_dir = os.path.join(FRONTEND_DIST, "assets")
    if os.path.isdir(assets_dir):
        app.mount("/assets", StaticFiles(directory=assets_dir), name="frontend_assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        candidate = os.path.join(FRONTEND_DIST, full_path)
        if full_path and os.path.isfile(candidate):
            return FileResponse(candidate)
        return FileResponse(os.path.join(FRONTEND_DIST, "index.html"))
