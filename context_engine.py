import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.documents import Document

from circular_registry import (
    _get_one_based_page,
    format_circular_badge,
)


DEFAULT_CONTEXT_CHAR_BUDGET = 90000  # ~22.5k tokens; fits comfortably in Gemma4 num_ctx=32768


def _extract_page_headings(text: str, max_headings: int = 4) -> List[str]:
    """Extracts likely section/clause headings from a page for outline indexing."""
    if not text:
        return []
    headings: List[str] = []
    for raw_line in text.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line or len(line) < 4 or len(line) > 110:
            continue
        is_md = line.startswith("#")
        is_numbered = bool(re.match(r"^(?:\d+(?:\.\d+)*\.?|[A-Z]\.)\s+[A-Za-z]", line))
        is_label = bool(re.match(r"^(?:Subject|Sub|Annex|Annexure|Appendix|Chapter|Section|Clause)\b", line, re.IGNORECASE))
        is_title_case = line.istitle() and len(line.split()) >= 2
        if is_md or is_numbered or is_label or is_title_case:
            cleaned = line.lstrip("#").strip()
            if cleaned and cleaned not in headings:
                headings.append(cleaned)
        if len(headings) >= max_headings:
            break
    return headings


def build_document_store_from_raw_docs(
    raw_docs: List[Document],
    existing_store: Optional[Dict[str, Dict[str, Any]]] = None,
    replace_sources: Optional[List[str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Converts raw extracted page/row Documents into a lossless, page-indexed document store
    without vector chunking or embeddings.
    """
    store: Dict[str, Dict[str, Any]] = dict(existing_store or {})
    if replace_sources:
        for src in replace_sources:
            store.pop(os.path.basename(src), None)

    grouped: Dict[str, List[Document]] = {}
    for doc in raw_docs or []:
        meta = getattr(doc, "metadata", {}) or {}
        src = os.path.basename(str(meta.get("source") or "Unknown"))
        content = (getattr(doc, "page_content", "") or "").strip()
        if not content:
            continue
        grouped.setdefault(src, []).append(doc)

    for src, docs in grouped.items():
        # Merge multiple extractions on the same page (e.g., native text + VLM image caption, or OCR + VLM)
        page_buckets: Dict[Tuple[int, str], Dict[str, Any]] = {}
        order_counter = 0
        for doc in docs:
            meta = getattr(doc, "metadata", {}) or {}
            doc_type = str(meta.get("type") or "text")
            if meta.get("row_start") is not None and meta.get("row_end") is not None:
                label = f"Rows {meta['row_start']}-{meta['row_end']}"
                sort_key = int(meta["row_start"])
            elif meta.get("row") is not None:
                try:
                    r_num = int(meta["row"]) + 1
                except (ValueError, TypeError):
                    r_num = 1
                label = f"Row {r_num}"
                sort_key = r_num
            else:
                p1 = _get_one_based_page(meta)
                if p1 is not None:
                    label = f"Page {p1}"
                    sort_key = p1
                else:
                    order_counter += 1
                    label = f"Section {order_counter}"
                    sort_key = order_counter

            bucket_key = (sort_key, label)
            if bucket_key not in page_buckets:
                page_buckets[bucket_key] = {
                    "page_num": sort_key,
                    "label": label,
                    "types": [],
                    "parts": [],
                    "image_paths": [],
                }
            bucket = page_buckets[bucket_key]
            if doc_type not in bucket["types"]:
                bucket["types"].append(doc_type)
            bucket["parts"].append(doc.page_content.strip())
            img_path = meta.get("image_path")
            if img_path and img_path not in bucket["image_paths"]:
                bucket["image_paths"].append(img_path)

        pages_list: List[Dict[str, Any]] = []
        total_chars = 0
        for _, bucket in sorted(page_buckets.items(), key=lambda kv: (kv[0][0], kv[0][1])):
            combined_content = "\n\n".join(bucket["parts"]).strip()
            total_chars += len(combined_content)
            pages_list.append({
                "page_num": bucket["page_num"],
                "label": bucket["label"],
                "types": bucket["types"],
                "content": combined_content,
                "char_count": len(combined_content),
                "headings": _extract_page_headings(combined_content),
                "image_paths": bucket["image_paths"],
            })

        store[src] = {
            "source": src,
            "total_pages": len(pages_list),
            "total_chars": total_chars,
            "pages": pages_list,
        }

    return store


def load_document_store(store_path: str) -> Dict[str, Dict[str, Any]]:
    if not store_path or not os.path.exists(store_path):
        return {}
    try:
        with open(store_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception as e:
        print(f"Failed to load document store: {e}")
        return {}


def save_document_store(store: Dict[str, Dict[str, Any]], store_path: str) -> None:
    if not store_path:
        return
    try:
        parent = os.path.dirname(store_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(store_path, "w", encoding="utf-8") as f:
            json.dump(store, f, indent=2, ensure_ascii=False, default=str)
    except Exception as e:
        print(f"Failed to save document store: {e}")


def migrate_chroma_dir_to_document_store(db_path: str, batch_size: int = 500) -> Dict[str, Dict[str, Any]]:
    """
    Fast, embedding-free migration: reads raw documents and metadatas directly from a
    Chroma persist directory via chromadb.PersistentClient without loading any embedding model.
    """
    if not db_path or not os.path.exists(db_path):
        return {}
    try:
        import chromadb

        client = chromadb.PersistentClient(path=db_path)
        collections = client.list_collections()
        if not collections:
            return {}

        raw_docs: List[Document] = []
        for col_info in collections:
            col_name = col_info.name if hasattr(col_info, "name") else str(col_info)
            collection = client.get_collection(name=col_name)
            total = collection.count()
            offset = 0
            while offset < total:
                data = collection.get(include=["documents", "metadatas"], limit=batch_size, offset=offset)
                contents = data.get("documents", []) if data else []
                metas = data.get("metadatas", []) if data else []
                if not contents:
                    break
                for content, meta in zip(contents, metas):
                    raw_docs.append(Document(page_content=content or "", metadata=dict(meta or {})))
                if len(contents) < batch_size:
                    break
                offset += batch_size
        return build_document_store_from_raw_docs(raw_docs)
    except Exception as e:
        print(f"Fast Chroma migration error for {db_path}: {e}")
        return {}


def migrate_vectorstore_to_document_store(vectorstore: Any, batch_size: int = 500) -> Dict[str, Dict[str, Any]]:
    """
    One-time lossless migration helper: reconstructs a page-indexed document store
    from an existing Chroma vectorstore so pre-existing libraries work seamlessly
    without re-uploading.
    """
    if vectorstore is None:
        return {}
    try:
        collection = vectorstore._collection
        total = collection.count()
    except Exception:
        return {}

    raw_docs: List[Document] = []
    offset = 0
    while offset < total:
        data = collection.get(include=["documents", "metadatas"], limit=batch_size, offset=offset)
        contents = data.get("documents", []) if data else []
        metas = data.get("metadatas", []) if data else []
        if not contents:
            break
        for content, meta in zip(contents, metas):
            raw_docs.append(Document(page_content=content or "", metadata=dict(meta or {})))
        if len(contents) < batch_size:
            break
        offset += batch_size

    return build_document_store_from_raw_docs(raw_docs)


def build_circular_manifest(
    doc_store: Dict[str, Dict[str, Any]],
    registry: Dict[str, Dict[str, Any]],
) -> str:
    """
    Tier-1 Always-On Context: Builds a compact, high-signal structured manifest of
    every circular/document in the library, including its ref, date, status,
    supersession links, addressee, and team applicability.
    """
    sources = sorted(set(doc_store.keys()) | set(registry.keys()))
    if not sources:
        return "<circular_manifest empty=\"true\" />"

    lines = [f"<circular_manifest total_documents=\"{len(sources)}\">"]
    for idx, src in enumerate(sources, start=1):
        entry = registry.get(src, {})
        doc_info = doc_store.get(src, {})
        ref = entry.get("circular_ref") or "N/A"
        dt = entry.get("circular_date") or entry.get("circular_date_raw") or "Date N/A"
        eff = entry.get("effective_date") or ""
        status = entry.get("status") or "Active"
        sup_by = entry.get("superseded_by") or ""
        amended_by = ", ".join(entry.get("amended_by") or [])
        supersedes = ", ".join(entry.get("supersedes_sources") or [])
        subject = entry.get("subject") or src
        addressed_to = entry.get("addressed_to") or ""
        entities = ", ".join(entry.get("primary_entities") or entry.get("applicable_entities") or [])
        teams = ", ".join(entry.get("applicable_internal_teams") or [])
        pages = doc_info.get("total_pages") or entry.get("max_page_seen") or 1
        chars = doc_info.get("total_chars") or 0

        meta_bits = [
            f"[{idx}] {src}",
            f"Ref: {ref}",
            f"Date: {dt}",
            f"Status: {status}",
            f"Pages: {pages} ({chars:,} chars)",
        ]
        if eff:
            meta_bits.append(f"Effective: {eff}")
        if sup_by:
            meta_bits.append(f"SupersededBy: {sup_by}")
        if amended_by:
            meta_bits.append(f"AmendedBy: {amended_by}")
        if supersedes:
            meta_bits.append(f"Supersedes: {supersedes}")
        lines.append("  - " + " | ".join(meta_bits))
        lines.append(f"    Subject: {subject}")
        if addressed_to:
            lines.append(f"    AddressedTo: {addressed_to}")
        if entities or teams:
            lines.append(f"    Scope: Entities=[{entities or 'N/A'}] | Teams=[{teams or 'N/A'}]")
    lines.append("</circular_manifest>")
    return "\n".join(lines)


def _score_text_relevance(query: str, text: str) -> float:
    """Fast lexical + phrase overlap score (zero embeddings required)."""
    if not query or not text:
        return 0.0
    q_tokens = [t for t in re.findall(r"[a-zA-Z0-9]{3,}", query.lower()) if t not in {
        "the", "and", "for", "with", "this", "that", "what", "which", "from", "are", "how",
        "when", "where", "who", "why", "does", "under", "into", "about", "only", "have", "has",
        "circular", "circulars", "bbps", "rule", "rules", "compare", "between",
    }]
    if not q_tokens:
        return 0.1
    t_lower = text.lower()
    hits = sum(1 for tok in set(q_tokens) if tok in t_lower)
    freq_bonus = sum(min(t_lower.count(tok), 4) * 0.15 for tok in set(q_tokens))
    return hits + freq_bonus


def plan_context_selection(
    query: str,
    doc_store: Dict[str, Dict[str, Any]],
    registry: Dict[str, Dict[str, Any]],
    resolved_sources: List[str],
    compare_sources: List[str],
    include_superseded: bool = True,
    max_context_chars: int = DEFAULT_CONTEXT_CHAR_BUDGET,
    manifest_router_fn: Optional[Any] = None,
) -> Tuple[List[str], str, List[Dict[str, Any]]]:
    """
    Context Planner: Decides which documents enter the context window and builds
    supersession alerts.
    Returns (selected_sources, selection_strategy, supersession_alerts).
    """
    available = sorted(doc_store.keys())
    if not available:
        return [], "empty_library", []

    total_library_chars = sum(doc_store[s].get("total_chars", 0) for s in available)
    selected: List[str] = []

    def _add(src: str):
        if src in doc_store and src not in selected:
            selected.append(src)

    if compare_sources and len(compare_sources) >= 2:
        for s in compare_sources:
            _add(s)
        strategy = "explicit_compare_full_context"
    elif resolved_sources:
        for s in resolved_sources:
            _add(s)
        strategy = "scoped_full_context"
    elif total_library_chars <= int(max_context_chars * 0.85):
        # All-Fit Fast Path: the entire library fits losslessly in the context window!
        for s in available:
            entry = registry.get(s, {})
            if not include_superseded and entry.get("status") == "Superseded":
                continue
            _add(s)
        if not selected:
            for s in available:
                _add(s)
        strategy = "all_fit_lossless_library"
    else:
        # Score each document by manifest + full-text relevance, prioritizing Active docs
        scored: List[Tuple[float, float, str]] = []
        for s in available:
            entry = registry.get(s, {})
            if not include_superseded and entry.get("status") == "Superseded":
                continue
            manifest_blob = " ".join([
                s,
                entry.get("circular_ref", ""),
                entry.get("subject", ""),
                entry.get("addressed_to", ""),
                " ".join(entry.get("applicable_entities", [])),
                " ".join(entry.get("applicable_internal_teams", [])),
            ])
            full_blob = " ".join(p.get("content", "") for p in doc_store[s].get("pages", []))
            content_score = _score_text_relevance(query, manifest_blob) * 2.5 + _score_text_relevance(query, full_blob)
            total_score = content_score + (0.5 if entry.get("status") == "Active" else 0.0)
            scored.append((content_score, total_score, s))
        scored.sort(key=lambda x: (x[0] > 0, x[1]), reverse=True)
        has_positive = any(cs > 0 for cs, _, _ in scored)
        filtered = [item for item in scored if (not has_positive or item[0] > 0)]
        for _, _, s in filtered[:4]:
            _add(s)
        strategy = "manifest_scored_context"

        # Optional LLM Manifest Router augmentation for synonym/semantic queries in large libraries
        # Skip the extra LLM round-trip when lexical scoring already found a strong, decisive match.
        top_content_score = scored[0][0] if scored else 0.0
        if manifest_router_fn is not None and len(available) > 3 and top_content_score < 4.5:
            try:
                manifest_xml = build_circular_manifest(doc_store, registry)
                routed_sources = manifest_router_fn(query, manifest_xml, available) or []
                valid_routed = [
                    s for s in routed_sources
                    if s in doc_store and (include_superseded or registry.get(s, {}).get("status") != "Superseded")
                ]
                if valid_routed:
                    selected = valid_routed[:3]
                    strategy = "manifest_llm_routed_context"
            except Exception as route_err:
                print(f"Manifest router fallback to lexical: {route_err}")

    # Supersession & Amendment Auto-Expansion + Alert Generation
    supersession_alerts: List[Dict[str, Any]] = []
    seen_alerts = set()
    for src in list(selected):
        entry = registry.get(src)
        if not entry:
            continue
        status = entry.get("status", "Active")
        sup_by = entry.get("superseded_by")
        amended_by = entry.get("amended_by") or []

        if status == "Superseded" and sup_by:
            if src not in seen_alerts:
                seen_alerts.add(src)
                sup_entry = registry.get(sup_by, {})
                supersession_alerts.append({
                    "type": "Superseded",
                    "older_source": src,
                    "older_ref": entry.get("circular_ref") or src,
                    "older_date": entry.get("circular_date") or "",
                    "newer_source": sup_by,
                    "newer_ref": sup_entry.get("circular_ref") or sup_by,
                    "newer_date": sup_entry.get("circular_date") or "",
                })
            if sup_by in doc_store:
                _add(sup_by)
        elif status == "Amended" and amended_by:
            if src not in seen_alerts:
                seen_alerts.add(src)
                supersession_alerts.append({
                    "type": "Amended",
                    "older_source": src,
                    "older_ref": entry.get("circular_ref") or src,
                    "older_date": entry.get("circular_date") or "",
                    "newer_source": ", ".join(amended_by),
                    "newer_ref": ", ".join(registry.get(a, {}).get("circular_ref") or a for a in amended_by),
                    "newer_date": ", ".join(registry.get(a, {}).get("circular_date") or "" for a in amended_by),
                })
            for a_src in amended_by:
                if a_src in doc_store:
                    _add(a_src)

    return selected, strategy, supersession_alerts


def assemble_engineered_context(
    query: str,
    selected_sources: List[str],
    doc_store: Dict[str, Dict[str, Any]],
    registry: Dict[str, Dict[str, Any]],
    max_context_chars: int = DEFAULT_CONTEXT_CHAR_BUDGET,
) -> Dict[str, Any]:
    """
    Budget-Aware Context Assembler:
    - Packs full page-by-page documents when they fit within `max_context_chars`.
    - Automatically switches to Section-Zoom mode (Cover/Header pages + highest-signal
      pages + omitted-page outline) for large multi-page manuals so nothing blows the budget.
    Returns structured context text, page-level Documents (for compatibility with specialists
    & citation drawers), and budget telemetry.
    """
    manifest_xml = build_circular_manifest(doc_store, registry)
    remaining_budget = max(8000, max_context_chars - len(manifest_xml))

    # Sort selected sources chronologically (older -> newer) for clear reasoning
    def _chrono_key(src_name: str) -> Tuple[int, str, str]:
        d = registry.get(src_name, {}).get("circular_date") or ""
        return (0 if d else 1, d or "9999-99-99", src_name)

    ordered_sources = sorted(selected_sources, key=_chrono_key)
    per_doc_cap = remaining_budget // max(len(ordered_sources), 1)

    rendered_sections: List[str] = []
    context_docs_by_source: Dict[str, List[Document]] = {}
    all_context_docs: List[Document] = []
    mode_by_source: Dict[str, str] = {}
    chars_used = len(manifest_xml)

    for src in ordered_sources:
        doc_rec = doc_store.get(src, {})
        pages = doc_rec.get("pages", [])
        entry = registry.get(src, {})
        ref = entry.get("circular_ref") or src
        dt = entry.get("circular_date") or "Date N/A"
        status = entry.get("status") or "Active"
        doc_total_chars = doc_rec.get("total_chars", 0)

        header = (
            f"<document source=\"{src}\" badge=\"{format_circular_badge(entry, src)}\" "
            f"pages=\"{len(pages)}\" chars=\"{doc_total_chars}\">\n"
            f"Subject: {entry.get('subject', 'N/A')}\n"
            f"Addressed To: {entry.get('addressed_to', 'N/A')}\n"
            f"Referenced Circulars: {', '.join(entry.get('referenced_circulars', [])) or 'None'}\n"
        )

        # Reserve fair share of remaining budget (allow unused budget from short docs to roll over)
        budget_for_this_doc = max(per_doc_cap, min(remaining_budget, doc_total_chars + 500))
        chosen_pages: List[Dict[str, Any]] = []
        omitted_outline: List[str] = []

        if doc_total_chars <= budget_for_this_doc:
            # Lossless full-document injection
            chosen_pages = list(pages)
            mode_by_source[src] = "full_document"
        else:
            # Section-Zoom: always include Page 1 (and Page 2 if available), then highest-scoring pages
            mode_by_source[src] = "section_zoom"
            must_include = {p["label"] for p in pages[:2]}
            scored_rest: List[Tuple[float, int, Dict[str, Any]]] = []
            for idx, p in enumerate(pages):
                if p["label"] in must_include:
                    continue
                sc = _score_text_relevance(query, p.get("content", ""))
                scored_rest.append((sc, idx, p))
            scored_rest.sort(key=lambda x: (x[0], -x[1]), reverse=True)

            used_doc_chars = 0
            selected_labels = set()
            for p in pages[:2]:
                chosen_pages.append(p)
                selected_labels.add(p["label"])
                used_doc_chars += p.get("char_count", 0)

            def _try_add_page(page_dict: Dict[str, Any]) -> bool:
                nonlocal used_doc_chars
                lbl = page_dict["label"]
                if lbl in selected_labels:
                    return False
                p_chars = page_dict.get("char_count", 0)
                if used_doc_chars + p_chars <= budget_for_this_doc:
                    chosen_pages.append(page_dict)
                    selected_labels.add(lbl)
                    used_doc_chars += p_chars
                    return True
                return False

            has_matching_page = any(sc > 0 for sc, _, _ in scored_rest)
            for sc, idx, p in scored_rest:
                if has_matching_page and sc <= 0:
                    break
                added_main = _try_add_page(p)
                # Neighbor (+/-1) expansion so multi-page clauses/tables aren't cut across page breaks
                if added_main and sc > 0:
                    if idx + 1 < len(pages):
                        _try_add_page(pages[idx + 1])
                    if idx - 1 >= 0:
                        _try_add_page(pages[idx - 1])

            # Re-sort chosen pages in original reading order
            chosen_pages.sort(key=lambda p: (p.get("page_num", 0), p.get("label", "")))
            for p in pages:
                if p["label"] not in selected_labels:
                    hd = "; ".join(p.get("headings") or []) or (p.get("content", "")[:80].replace("\n", " "))
                    omitted_outline.append(f"  - {p['label']}: {hd}")

        page_blocks: List[str] = []
        src_docs: List[Document] = []
        for p in chosen_pages:
            tag = f"[{ref} | {src} | {dt} | {status} | {p['label']}]"
            page_blocks.append(f"{tag}\n{p['content']}")
            doc_meta: Dict[str, Any] = {
                "source": src,
                "circular_ref": ref,
                "circular_date": dt,
                "circular_status": status,
                "type": p["types"][0] if p.get("types") else "text",
                "page": p.get("page_num", 1),
            }
            if doc_meta["type"] not in {"ocr_page", "vlm_page", "vlm_image", "image"} and isinstance(doc_meta["page"], int):
                # Keep 0-indexed convention for non-OCR docs when constructing Document objects
                doc_meta["page"] = max(0, doc_meta["page"] - 1)
            if p["label"].startswith("Rows "):
                try:
                    r_parts = p["label"].replace("Rows ", "").split("-")
                    doc_meta["row_start"] = int(r_parts[0])
                    doc_meta["row_end"] = int(r_parts[1])
                except Exception:
                    pass
            elif p["label"].startswith("Row "):
                try:
                    doc_meta["row"] = int(p["label"].replace("Row ", "")) - 1
                except Exception:
                    pass
            if p.get("image_paths"):
                doc_meta["image_path"] = p["image_paths"][0]
            doc_obj = Document(page_content=p["content"], metadata=doc_meta)
            src_docs.append(doc_obj)
            all_context_docs.append(doc_obj)

        outline_note = ""
        if omitted_outline:
            outline_note = "\n[Omitted Pages Outline — available if user asks about them:]\n" + "\n".join(omitted_outline[:25]) + "\n"

        section_text = header + "\n".join(page_blocks) + outline_note + "\n</document>"
        rendered_sections.append(section_text)
        context_docs_by_source[src] = src_docs
        chars_used += len(section_text)
        remaining_budget = max(0, max_context_chars - chars_used)

    documents_context = "\n\n".join(rendered_sections)
    return {
        "manifest_xml": manifest_xml,
        "documents_context": documents_context,
        "context_text": manifest_xml + "\n\n" + documents_context,
        "docs_by_source": context_docs_by_source,
        "all_docs": all_context_docs,
        "mode_by_source": mode_by_source,
        "chars_used": chars_used,
        "budget_chars": max_context_chars,
        "estimated_tokens": chars_used // 4,
    }
