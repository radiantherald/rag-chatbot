import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
import os
import pickle
import re
import tempfile
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

import fitz  # PyMuPDF
import pandas as pd
import requests
from langchain_community.chat_models import ChatOllama
from langchain_community.document_loaders import CSVLoader, Docx2txtLoader, PyPDFLoader
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI


def _load_local_env():
    env_path = os.path.join(os.path.dirname(__file__), ".env")
    if os.path.isfile(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v


_load_local_env()


os.environ["NO_PROXY"] = "127.0.0.1,localhost"
os.environ["no_proxy"] = "127.0.0.1,localhost"

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
FIXED_GEMMA4_MODEL = "gemma4:latest"

_OCR_CACHE_LOCK = threading.Lock()
_OCR_CACHE_PATH = os.path.join("static", "images", "ocr_cache.json")


def get_local_http_session() -> requests.Session:
    session = requests.Session()
    session.trust_env = False
    return session


def get_ollama_models() -> List[str]:
    """Fetches available Ollama models."""
    try:
        session = get_local_http_session()
        response = session.get(f"{OLLAMA_HOST}/api/tags", timeout=2)
        if response.status_code == 200:
            data = response.json()
            if "models" in data:
                return [m["name"] for m in data["models"]]
        return []
    except Exception as e:
        print(f"Error fetching Ollama models: {e}")
        return [FIXED_GEMMA4_MODEL]


def resolve_available_model(available_models: List[str], match_terms: List[str], fallback_name: str) -> str:
    lowered_terms = [term.lower() for term in match_terms]
    for model_name in available_models or []:
        if any(term in model_name.lower() for term in lowered_terms):
            return model_name
    return fallback_name


def get_default_gemma4_model() -> str:
    openrouter_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if openrouter_key:
        return os.environ.get("OPENROUTER_MODEL", "google/gemma-3-27b-it").strip()
    models = get_ollama_models()
    return resolve_available_model(models, ["gemma4"], FIXED_GEMMA4_MODEL)


class FastChatOllama(ChatOllama):
    """ChatOllama subclass that passes Ollama's top-level `think` flag via _default_params."""

    think: Optional[bool] = False

    @property
    def _default_params(self) -> Dict[str, Any]:
        params = super()._default_params
        if self.think is not None:
            params["think"] = self.think
        return params


def get_chat_model(model_name: str = FIXED_GEMMA4_MODEL, temperature: float = 0.0):
    openrouter_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if openrouter_key:
        or_model = os.environ.get("OPENROUTER_MODEL", "google/gemma-3-27b-it").strip()
        return ChatOpenAI(
            model=or_model,
            api_key=openrouter_key,
            base_url="https://openrouter.ai/api/v1",
            temperature=temperature,
            timeout=120,
        )
    clean_model = model_name.replace("[OpenAI] ", "").replace("[Ollama] ", "")
    enable_thinking = os.environ.get("BBPS_ENABLE_THINKING", "0").strip().lower() in {"1", "true", "yes"}
    num_ctx = int(os.environ.get("OLLAMA_NUM_CTX", "32768"))
    return FastChatOllama(
        model=clean_model,
        base_url=OLLAMA_HOST,
        temperature=temperature,
        num_ctx=num_ctx,
        think=True if enable_thinking else False,
    )


def clean_thinking_tags(text: str) -> str:
    """Removes DeepSeek-style and Gemma4-style reasoning blocks from text."""
    if not text:
        return ""
    cleaned = re.sub(
        r"(?:<think>|<\|think\|>|<\|channel>thought\n?)(.*?)(?:</think>|</\|think\|>|<\|/think\|>|<\|channel>(?:answer|model)\n?|<channel\|>|$)",
        "",
        text,
        flags=re.DOTALL,
    )
    return cleaned.strip()


def clean_history(history: List[Any]) -> List[Any]:
    """Strips appended footers and thinking blocks from AIMessages."""
    cleaned = []
    for msg in history or []:
        if isinstance(msg, AIMessage):
            content = msg.content.split("\n\n**Time taken:")[0]
            content = clean_thinking_tags(content)
            cleaned.append(AIMessage(content=content))
        else:
            cleaned.append(msg)
    return cleaned


def clean_extracted_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\x00", " ")
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def has_meaningful_native_pdf_text(text: str, min_chars: int = 80) -> bool:
    cleaned = clean_extracted_text(text)
    if not cleaned:
        return False
    compact = re.sub(r"\s+", " ", cleaned).strip()
    if not compact:
        return False
    words = re.findall(r"\b\w+\b", compact)
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    meaningful_lines = sum(1 for line in lines if len(re.findall(r"\w+", line)) >= 2)
    non_space_chars = sum(1 for ch in compact if not ch.isspace())
    alnum_chars = sum(1 for ch in compact if ch.isalnum())
    alnum_ratio = alnum_chars / max(non_space_chars, 1)

    if len(compact) >= 250 or len(words) >= 40:
        return True
    if len(compact) >= 120 and len(words) >= 20:
        return True
    if len(compact) >= min_chars and len(words) >= 12 and meaningful_lines >= 3 and alnum_ratio >= 0.55:
        return True
    if len(words) >= 8 and meaningful_lines >= 5 and alnum_ratio >= 0.6:
        return True
    return False


def run_vision_prompt(
    image_bytes: bytes,
    model_name: str,
    prompt: str,
    timeout: Tuple[int, int] = (10, 1800),
) -> str:
    b64_image = base64.b64encode(image_bytes).decode("ascii")
    openrouter_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if openrouter_key:
        or_model = os.environ.get("OPENROUTER_VISION_MODEL") or os.environ.get("OPENROUTER_MODEL", "google/gemini-3.8-flash")
        or_payload = {
            "model": or_model.strip(),
            "temperature": 0.0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_image}"}},
                    ],
                }
            ],
        }
        resp = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={"Authorization": f"Bearer {openrouter_key}", "Content-Type": "application/json"},
            json=or_payload,
            timeout=120,
        )
        resp.raise_for_status()
        choices = resp.json().get("choices") or []
        raw_or = (choices[0].get("message", {}).get("content", "") if choices else "") or ""
        return clean_thinking_tags(raw_or) or raw_or.strip()

    clean_model = model_name.replace("[OpenAI] ", "").replace("[Ollama] ", "")
    payload: Dict[str, Any] = {
        "model": clean_model,
        "stream": False,
        "think": False,
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [b64_image],
            }
        ],
    }
    session = get_local_http_session()
    try:
        response = session.post(f"{OLLAMA_HOST}/api/chat", json=payload, timeout=timeout)
        if response.status_code == 400:
            payload.pop("think", None)
            response = session.post(f"{OLLAMA_HOST}/api/chat", json=payload, timeout=timeout)
        response.raise_for_status()
        data = response.json()
        raw_content = data.get("message", {}).get("content", "")
        return clean_thinking_tags(raw_content) or raw_content.strip()
    except requests.exceptions.ReadTimeout as timeout_error:
        raise RuntimeError(
            f"Ollama request timed out for model `{model_name}`."
        ) from timeout_error


def _get_cached_ocr_vlm(cache_key: str) -> Optional[Dict[str, Any]]:
    with _OCR_CACHE_LOCK:
        if not os.path.exists(_OCR_CACHE_PATH):
            return None
        try:
            with open(_OCR_CACHE_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data.get(cache_key)
        except Exception:
            return None


def _set_cached_ocr_vlm(cache_key: str, ocr_text: Optional[str], vlm_text: Optional[str]) -> None:
    with _OCR_CACHE_LOCK:
        try:
            os.makedirs(os.path.dirname(_OCR_CACHE_PATH), exist_ok=True)
            data: Dict[str, Any] = {}
            if os.path.exists(_OCR_CACHE_PATH):
                try:
                    with open(_OCR_CACHE_PATH, "r", encoding="utf-8") as f:
                        loaded = json.load(f)
                    if isinstance(loaded, dict):
                        data = loaded
                except Exception:
                    data = {}
            data[cache_key] = {"ocr_text": ocr_text, "vlm_text": vlm_text}
            with open(_OCR_CACHE_PATH, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
        except Exception as e:
            print(f"OCR cache save error: {e}")


def generate_page_ocr_and_vlm(
    image_bytes: bytes,
    ocr_model_name: str,
    vlm_model_name: str,
    run_ocr: bool = True,
    run_vlm: bool = True,
) -> Tuple[Optional[str], Optional[str]]:
    """Runs OCR, VLM, or both against a rendered page image with SHA-256 caching."""
    img_hash = hashlib.sha256(image_bytes).hexdigest()
    cache_key = f"{img_hash}|{ocr_model_name}|{vlm_model_name}|{int(bool(run_ocr))}|{int(bool(run_vlm))}"
    cached = _get_cached_ocr_vlm(cache_key)
    if isinstance(cached, dict):
        return cached.get("ocr_text"), cached.get("vlm_text")

    ocr_text = None
    vlm_text = None

    if run_ocr:
        ocr_prompt = (
            "Extract all text visibly present in this document/circular image, including headers, "
            "circular reference numbers, dates, 'To:' addressees, headings, body clauses, footnotes, "
            "AND any diagonal stamps or watermarks (such as 'Superseded by ...' or 'Updated as on ...'). "
            "Do not summarize or infer missing words. Preserve line breaks and layout. "
            "If a word or line is unreadable, write [UNREADABLE]."
        )
        ocr_text = clean_extracted_text(run_vision_prompt(image_bytes, ocr_model_name, ocr_prompt))

    if ocr_text and len(ocr_text.strip()) > 500:
        run_vlm = False

    if run_vlm:
        vlm_prompt = (
            "Describe the visual structure of this page, including any stamped watermarks "
            "(e.g. 'Superseded by ...'), diagrams, flowcharts, tables, and relationships between elements. "
            "If the page is mostly text, note any stamps/watermarks verbatim and describe layout briefly. "
            "Do not hallucinate text that is not visible."
        )
        vlm_text = run_vision_prompt(image_bytes, vlm_model_name, vlm_prompt)

    if ocr_text or vlm_text:
        _set_cached_ocr_vlm(cache_key, ocr_text, vlm_text)

    return ocr_text, vlm_text


def parse_uploaded_files(
    files: List[Tuple[str, bytes]],
    vlm_model: str = FIXED_GEMMA4_MODEL,
    ocr_model: Optional[str] = None,
    scanned_pdf_mode: str = "OCR + VLM hybrid",
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> Tuple[List[Document], Dict[str, pd.DataFrame], List[Dict[str, Any]]]:
    """
    Streamlit-free parser for PDF, DOCX, DOC, CSV, XLSX, XLS, TXT, PNG, JPG, JPEG.
    `files` is a list of `(filename, raw_bytes)`.
    Returns `(documents, tabular_data, processed_images)`.
    """
    documents: List[Document] = []
    tabular_data: Dict[str, pd.DataFrame] = {}
    processed_images: List[Dict[str, Any]] = []
    deferred_image_tasks: List[Dict[str, Any]] = []

    os.makedirs("static/images", exist_ok=True)
    active_ocr_model = ocr_model or vlm_model
    total_files = max(len(files), 1)

    for file_index, (filename, raw_bytes) in enumerate(files, start=1):
        safe_name = os.path.basename(filename)
        file_ext = os.path.splitext(safe_name)[1].lower()
        if progress_callback:
            progress_callback(f"Processing {file_index}/{total_files}: {safe_name}", 0.60 * ((file_index - 1) / total_files))

        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp_file:
            tmp_file.write(raw_bytes)
            tmp_file_path = tmp_file.name

        pdf_document = None
        try:
            if file_ext == ".pdf":
                pdf_document = fitz.open(tmp_file_path)
                for page_num in range(len(pdf_document)):
                    page = pdf_document[page_num]
                    native_page_text = clean_extracted_text(page.get_text("text"))
                    has_native_text = has_meaningful_native_pdf_text(native_page_text)
                    image_list = page.get_images()
                    has_embedded_images = len(image_list) > 0

                    if has_native_text:
                        documents.append(Document(
                            page_content=native_page_text,
                            metadata={"source": safe_name, "page": page_num, "type": "pdf_text"},
                        ))

                    run_ocr = not has_native_text
                    run_vlm = has_embedded_images if has_native_text else True

                    if run_ocr:
                        if progress_callback:
                            progress_callback(
                                f"Running OCR on page {page_num + 1}/{len(pdf_document)} of {safe_name}",
                                0.60 * (((file_index - 1) + ((page_num + 0.35) / max(len(pdf_document), 1))) / total_files),
                            )
                        pix = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5))
                        image_bytes = pix.tobytes("png")
                        image_filename = f"{os.path.splitext(safe_name)[0]}_page_{page_num + 1}_fullpage.png"
                        image_save_path = os.path.join("static/images", image_filename)
                        with open(image_save_path, "wb") as img_file:
                            img_file.write(image_bytes)

                        page_ocr_text, page_vlm_text = generate_page_ocr_and_vlm(
                            image_bytes=image_bytes,
                            ocr_model_name=active_ocr_model,
                            vlm_model_name=vlm_model,
                            run_ocr=True,
                            run_vlm=run_vlm,
                        )
                        if page_ocr_text:
                            processed_images.append({
                                "source": safe_name,
                                "page": page_num + 1,
                                "image_path": image_save_path,
                                "description": f"[OCR]\n{page_ocr_text}",
                            })
                            documents.append(Document(
                                page_content=f"OCR Text (Page {page_num + 1}): {page_ocr_text}",
                                metadata={
                                    "source": safe_name,
                                    "page": page_num + 1,
                                    "type": "ocr_page",
                                    "image_path": image_save_path,
                                },
                            ))
                        if page_vlm_text:
                            processed_images.append({
                                "source": safe_name,
                                "page": page_num + 1,
                                "image_path": image_save_path,
                                "description": f"[VLM]\n{page_vlm_text}",
                            })
                            documents.append(Document(
                                page_content=f"Visual Description (Page {page_num + 1}): {page_vlm_text}",
                                metadata={
                                    "source": safe_name,
                                    "page": page_num + 1,
                                    "type": "vlm_page",
                                    "image_path": image_save_path,
                                },
                            ))
                    elif run_vlm:
                        vlm_prompt = (
                            "Describe this extracted diagram, table, or chart from a PDF page. "
                            "Include visible text and structure concisely. Do not hallucinate."
                        )
                        for img_index, img in enumerate(image_list):
                            try:
                                base_image = pdf_document.extract_image(img[0])
                            except Exception:
                                continue
                            image_bytes = base_image.get("image")
                            image_ext = base_image.get("ext", "png")
                            img_w = int(base_image.get("width") or 0)
                            img_h = int(base_image.get("height") or 0)
                            # Skip small decorative logos/emblems/signatures on pages that already have native text
                            if not image_bytes or len(image_bytes) < 6144 or (img_w and img_h and (img_w < 180 or img_h < 140)):
                                continue
                            image_filename = f"{os.path.splitext(safe_name)[0]}_p{page_num + 1}_i{img_index + 1}.{image_ext}"
                            image_save_path = os.path.join("static/images", image_filename)
                            with open(image_save_path, "wb") as img_file:
                                img_file.write(image_bytes)
                            try:
                                image_vlm_text = run_vision_prompt(image_bytes, vlm_model, vlm_prompt)
                            except Exception as vlm_err:
                                print(f"Skipping embedded image VLM on {safe_name} p{page_num + 1}: {vlm_err}")
                                continue
                            if not image_vlm_text:
                                continue
                            processed_images.append({
                                "source": safe_name,
                                "page": page_num + 1,
                                "image_path": image_save_path,
                                "description": f"[VLM]\n{image_vlm_text}",
                            })
                            documents.append(Document(
                                page_content=f"Visual Description (Page {page_num + 1}, Image {img_index + 1}): {image_vlm_text}",
                                metadata={
                                    "source": safe_name,
                                    "page": page_num + 1,
                                    "type": "vlm_image",
                                    "image_index": img_index + 1,
                                    "image_path": image_save_path,
                                },
                            ))

            elif file_ext in {".docx", ".doc"}:
                loader = Docx2txtLoader(tmp_file_path)
                docs = loader.load()
                for doc in docs:
                    doc.metadata["source"] = safe_name
                documents.extend(docs)
                if file_ext == ".docx":
                    import zipfile
                    try:
                        with zipfile.ZipFile(tmp_file_path, "r") as doc_zip:
                            img_index = 0
                            for info in doc_zip.infolist():
                                if info.filename.startswith("word/media/") and info.filename.lower().endswith(
                                    (".png", ".jpeg", ".jpg", ".gif", ".bmp", ".tiff")
                                ):
                                    image_bytes = doc_zip.read(info.filename)
                                    image_ext = os.path.splitext(info.filename)[1]
                                    image_filename = f"{os.path.splitext(safe_name)[0]}_docx_i{img_index + 1}{image_ext}"
                                    image_save_path = os.path.join("static/images", image_filename)
                                    with open(image_save_path, "wb") as img_file:
                                        img_file.write(image_bytes)
                                    desc = run_vision_prompt(
                                        image_bytes,
                                        vlm_model,
                                        "Describe this image in detail. Include any text, labels, charts, or visual information present.",
                                    )
                                    processed_images.append({
                                        "source": safe_name,
                                        "page": "N/A (DOCX)",
                                        "image_path": image_save_path,
                                        "description": desc,
                                    })
                                    documents.append(Document(
                                        page_content=f"Image Description (DOCX Image {img_index + 1}): {desc}",
                                        metadata={
                                            "source": safe_name,
                                            "page": "N/A",
                                            "type": "docx_image",
                                            "image_path": image_save_path,
                                        },
                                    ))
                                    img_index += 1
                    except Exception:
                        pass

            elif file_ext == ".csv":
                csv_encoding = "utf-8-sig"
                try:
                    df = pd.read_csv(tmp_file_path, encoding="utf-8-sig")
                except UnicodeDecodeError:
                    csv_encoding = "latin-1"
                    df = pd.read_csv(tmp_file_path, encoding="latin-1")
                tabular_data[safe_name] = df
                try:
                    docs = CSVLoader(file_path=tmp_file_path, encoding=csv_encoding).load()
                except Exception:
                    docs = CSVLoader(file_path=tmp_file_path, encoding="latin-1").load()
                for doc in docs:
                    doc.metadata["source"] = safe_name
                documents.extend(docs)

            elif file_ext in {".xlsx", ".xls"}:
                sheets_dict = pd.read_excel(tmp_file_path, sheet_name=None)
                non_empty_sheets = {k: v for k, v in (sheets_dict or {}).items() if v is not None and not v.empty}
                if len(non_empty_sheets) == 1:
                    tabular_data[safe_name] = next(iter(non_empty_sheets.values()))
                else:
                    for s_name, s_df in non_empty_sheets.items():
                        tabular_data[f"{safe_name} [{s_name}]"] = s_df
                for s_name, df in non_empty_sheets.items():
                    sheet_prefix = f"[Sheet: {s_name}] " if len(non_empty_sheets) > 1 else ""
                    group_size = 10
                    current_group: List[str] = []
                    start_row_idx = 1
                    for index, row in df.iterrows():
                        row_text = [f"{col}: {row[col]}" for col in df.columns if pd.notna(row[col])]
                        row_content = ", ".join(row_text)
                        if row_content.strip():
                            current_group.append(f"{sheet_prefix}[Row {index + 1}] {row_content}")
                        if len(current_group) >= group_size:
                            documents.append(Document(
                                page_content="\n".join(current_group),
                                metadata={
                                    "source": safe_name,
                                    "row_start": start_row_idx,
                                    "row_end": index + 1,
                                    "type": "excel_row_group",
                                },
                            ))
                            current_group = []
                            start_row_idx = index + 2
                    if current_group:
                        documents.append(Document(
                            page_content="\n".join(current_group),
                            metadata={
                                "source": safe_name,
                                "row_start": start_row_idx,
                                "row_end": len(df),
                                "type": "excel_row_group",
                            },
                        ))

            elif file_ext == ".txt":
                with open(tmp_file_path, "r", encoding="utf-8", errors="ignore") as txt_f:
                    txt_content = clean_extracted_text(txt_f.read())
                if txt_content:
                    documents.append(Document(
                        page_content=txt_content,
                        metadata={"source": safe_name, "page": 0, "type": "text"},
                    ))

            elif file_ext in {".png", ".jpg", ".jpeg"}:
                short_hash = hashlib.sha256(raw_bytes).hexdigest()[:8]
                stem, ext_part = os.path.splitext(safe_name)
                image_save_path = os.path.join("static/images", f"{stem}_{short_hash}{ext_part}")
                with open(image_save_path, "wb") as img_file:
                    img_file.write(raw_bytes)
                deferred_image_tasks.append({
                    "name": safe_name,
                    "bytes": raw_bytes,
                    "save_path": image_save_path,
                })

        finally:
            if pdf_document is not None:
                try:
                    pdf_document.close()
                except Exception:
                    pass
            try:
                os.remove(tmp_file_path)
            except Exception:
                pass

    if deferred_image_tasks:
        def _run_img_task(task: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
            return generate_page_ocr_and_vlm(
                image_bytes=task["bytes"],
                ocr_model_name=active_ocr_model,
                vlm_model_name=vlm_model,
                run_ocr=True,
                run_vlm=(scanned_pdf_mode in {"OCR + VLM hybrid", "VLM only"}),
            )

        workers = min(2, len(deferred_image_tasks))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_run_img_task, deferred_image_tasks))

        for task, (img_ocr_text, img_vlm_text) in zip(deferred_image_tasks, results):
            combined_img_desc = "\n".join(
                part for part in [img_ocr_text, img_vlm_text] if part and part.strip()
            ).strip()
            if combined_img_desc:
                processed_images.append({
                    "source": task["name"],
                    "page": 1,
                    "image_path": task["save_path"],
                    "description": combined_img_desc,
                })
                documents.append(Document(
                    page_content=combined_img_desc,
                    metadata={
                        "source": task["name"],
                        "page": 1,
                        "type": "image",
                        "image_path": task["save_path"],
                    },
                ))

    return documents, tabular_data, processed_images


# --- Tabular Analytics & Query Helpers ---

def normalize_text(value: Any) -> str:
    text = "" if value is None else str(value)
    text = text.replace("_", " ").replace("-", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def find_matching_column(columns: Any, aliases: List[str]) -> Optional[str]:
    normalized_map = {normalize_text(col): col for col in columns}
    for alias in aliases:
        na = normalize_text(alias)
        if na in normalized_map:
            return normalized_map[na]
    return None


def find_matching_value(query: str, series: pd.Series) -> Optional[str]:
    normalized_query = normalize_text(query)
    candidates = []
    for value in series.dropna().astype(str).unique():
        nv = normalize_text(value)
        if nv and nv in normalized_query:
            candidates.append((len(nv), value))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return str(candidates[0][1])


def is_tabular_analytics_question(question: str, tabular_data: Dict[str, pd.DataFrame]) -> bool:
    if not tabular_data:
        return False
    nq = normalize_text(question)
    phrases = [
        "success rate", "success percentage", "percentage of successful",
        "successful transaction", "failed transaction", "failure rate",
        "how many successful", "how many failed", "count of successful", "count of failed",
    ]
    return any(p in nq for p in phrases)


def answer_tabular_analytics(question: str, tabular_data: Dict[str, pd.DataFrame]) -> Optional[str]:
    nq = normalize_text(question)
    category_requested = "category" in nq
    category_aliases = ["blr category", "blr_category", "category", "biller category", "service category"]
    response_code_aliases = ["response code", "response_code", "resp code", "status code", "responsecode"]

    matched_sources: List[str] = []
    inferred_category_value: Optional[str] = None
    total_transactions = 0
    successful_transactions = 0

    for source_name, df in tabular_data.items():
        if df is None or df.empty:
            continue
        response_code_col = find_matching_column(df.columns, response_code_aliases)
        if response_code_col is None:
            continue
        category_col = find_matching_column(df.columns, category_aliases)
        working_df = df
        if category_col is not None:
            category_value = find_matching_value(question, df[category_col])
            if category_requested and category_value is None:
                continue
            if category_value is not None:
                inferred_category_value = inferred_category_value or category_value
                mask = df[category_col].fillna("").astype(str).map(normalize_text) == normalize_text(category_value)
                working_df = df[mask]
        if working_df.empty:
            continue
        response_codes = pd.to_numeric(working_df[response_code_col], errors="coerce")
        total_transactions += len(working_df)
        successful_transactions += int((response_codes == 0).sum())
        matched_sources.append(source_name)

    if total_transactions == 0:
        return None
    failed_transactions = total_transactions - successful_transactions
    success_rate = (successful_transactions / total_transactions) * 100
    category_phrase = f" in `{inferred_category_value}`" if inferred_category_value else ""
    source_phrase = ", ".join(sorted(set(matched_sources)))
    return (
        f"The success rate of transactions{category_phrase} is **{success_rate:.2f}%**.\n\n"
        f"- Total transactions: **{total_transactions}**\n"
        f"- Successful transactions (`response code = 0`): **{successful_transactions}**\n"
        f"- Failed transactions (`response code != 0`): **{failed_transactions}**\n"
        f"- Computed from structured tabular data in: `{source_phrase}`"
    )


def get_standalone_question(user_input: str, chat_history: List[Any], llm_model_name: str = FIXED_GEMMA4_MODEL) -> str:
    if not chat_history:
        return user_input
    recent_history = list(chat_history)[-6:]
    llm = get_chat_model(llm_model_name, temperature=0)
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a strict query reformulator.
Given a chat history and the latest user question, formulate a standalone question.
STRICT RULES:
1. NEVER answer the user's question or analyze the chat history.
2. Return ONLY the raw standalone question text.
3. If the user question is already standalone or unrelated to chat history, RETURN IT EXACTLY AS IS."""),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    try:
        out = (prompt | llm | StrOutputParser()).invoke({"chat_history": recent_history, "input": user_input})
        out = clean_thinking_tags(out)
        if not out or len(out) > 300 or out.lower().startswith("thinking..."):
            return user_input
        return out
    except Exception:
        return user_input


def get_response_style_instruction(question: str) -> str:
    nq = (question or "").lower()
    if "bullet points" in nq or "bullet" in nq:
        return "Return the answer as concise markdown bullet points without introductory fluff."
    if "step by step" in nq or "steps" in nq:
        return "Return the answer as a concise numbered list."
    if "table" in nq or "tabular" in nq:
        return "Return the answer as a clean markdown table when appropriate, with minimal prose."
    elaborate_cues = [
        "explain", "elaborate", "in detail", "detailed", "walk me through",
        "how does", "how do", "why ", "describe", "overview", "compare",
        "difference between", "expand on", "break down",
    ]
    if any(p in nq for p in elaborate_cues):
        return (
            "Provide a thorough, well-structured explanation with clear headings "
            "and relevant conditions/exceptions, without repeating inline bracket citations."
        )
    direct_words = ["do i", "should i", "can i", "is it", "does", "must i", "would i", "have to", "required to"]
    if any(p in nq for p in direct_words):
        return "Answer 'Yes' or 'No' first, followed by 1-2 concise sentences. No filler or inline bracket citations."
    return (
        "Be direct and concise. Lead immediately with the exact facts, numbers, or rules—no "
        "introductory fluff or unnecessary repetition. Use brief bullets only when multiple items are asked."
    )


def save_tabular_data(tabular_data: Dict[str, pd.DataFrame], save_path: str) -> None:
    try:
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(save_path, "wb") as f:
            pickle.dump(tabular_data, f)
    except Exception as e:
        print(f"Could not save tabular data: {e}")


def load_tabular_data(save_path: str) -> Dict[str, pd.DataFrame]:
    if not save_path or not os.path.exists(save_path):
        return {}
    try:
        with open(save_path, "rb") as f:
            data = pickle.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def append_kb_log(log_path: str, event_type: str, payload: Dict[str, Any]) -> None:
    event = {"timestamp": datetime.now().astimezone().isoformat(), "event_type": event_type, **payload}
    try:
        parent = os.path.dirname(log_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
    except Exception as e:
        print(f"Failed to append KB log: {e}")
