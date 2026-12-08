import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple, TypedDict

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import END, StateGraph

from circular_registry import (
    ALL_KNOWN_TEAMS_AND_ENTITIES,
    BBPS_ENTITY_PATTERNS,
    BILLER_CATEGORY_PATTERNS,
    CIRCULAR_REF_REGEX,
    INTERNAL_TEAM_PATTERNS,
    format_circular_badge,
    normalize_circular_ref,
)
from context_engine import (
    DEFAULT_CONTEXT_CHAR_BUDGET,
    assemble_engineered_context,
    plan_context_selection,
)


# --- State Definition ---

class BBPSAgentState(TypedDict, total=False):
    raw_query: str
    standalone_query: str
    response_style: str
    chat_history: List[Any]
    selected_sources: List[str]
    compare_sources: List[str]
    target_team: str
    include_superseded: bool
    top_k: int
    use_reranker: bool
    circular_registry: Dict[str, Dict[str, Any]]
    document_store: Dict[str, Dict[str, Any]]
    max_context_chars: int
    available_sources: List[str]

    # Routing & Intermediate Outputs
    intent: str
    needs_comparison: bool
    needs_applicability: bool
    resolved_sources: List[str]
    detected_team: str
    sub_queries: List[str]
    retrieved_docs: List[Document]
    retrieved_by_source: Dict[str, List[Document]]
    manifest_xml: str
    documents_context: str
    engineered_context: str
    context_telemetry: Dict[str, Any]
    reranker_status: str
    supersession_alerts: List[Dict[str, Any]]
    comparison_analysis: str
    applicability_analysis: str
    grounding_result: Dict[str, Any]

    # Final Output
    final_answer: str
    thought_trace: str
    citations: List[Dict[str, Any]]
    agent_trace: List[Dict[str, Any]]


# --- Helpers ---

def strip_thinking_blocks(text: str) -> Tuple[str, str]:
    """
    Splits a model output into (thought_trace, visible_answer).
    Supports <think>...</think>, <|think|>...</|think|>, and Gemma <|channel>thought...<|channel>answer/model formats.
    """
    if not text:
        return "", ""

    start_match = re.search(r"(<think>|<\|think\|>|<\|channel>thought\n?)", text)
    if not start_match:
        return "", text.strip()

    prefix_before = text[: start_match.start()].strip()
    body = text[start_match.end():]
    end_match = re.search(r"(?:</think>|</\|think\|>|<\|/think\|>|<\|channel>(?:answer|model)\n?|<channel\|>)", body)
    if end_match:
        thought = body[: end_match.start()].strip()
        after = body[end_match.end():].strip()
        answer = "\n\n".join(part for part in [prefix_before, after] if part).strip()
        return thought, answer

    # Model placed everything inside thought block
    return body.strip(), prefix_before


def normalize_display_page(doc: Document) -> str:
    """Returns a clean 1-indexed page or row-range label for a Document."""
    meta = getattr(doc, "metadata", {}) or {}
    doc_type = meta.get("type", "")
    if meta.get("row_start") is not None and meta.get("row_end") is not None:
        return f"Rows {meta['row_start']}-{meta['row_end']}"
    if meta.get("row") is not None:
        try:
            return f"Row {int(meta['row']) + 1}"
        except (ValueError, TypeError):
            return f"Row {meta['row']}"
    page = meta.get("page")
    if page is None:
        return "N/A"
    if doc_type in {"ocr_page", "vlm_page", "vlm_image", "image"}:
        return str(page)
    try:
        return str(int(page) + 1)
    except Exception:
        return str(page)


def format_doc_citation_tag(doc: Document, registry: Dict[str, Dict[str, Any]]) -> str:
    meta = getattr(doc, "metadata", {}) or {}
    src = os.path.basename(meta.get("source", "Unknown"))
    entry = registry.get(src, {})
    ref = entry.get("circular_ref") or meta.get("circular_ref") or src
    date_str = entry.get("circular_date") or meta.get("circular_date") or "Date N/A"
    status = entry.get("status") or meta.get("circular_status") or "Active"
    page_label = normalize_display_page(doc)
    loc_label = page_label if str(page_label).startswith("Row") else f"Page {page_label}"
    return f"[{ref} | {src} | {date_str} | {status} | {loc_label}]"


def _detect_team_in_query(query: str, explicit_team: str = "") -> str:
    """Identifies the target internal department, OU type, or biller category."""
    if explicit_team and explicit_team not in {"Auto-detect", "All / None"}:
        return explicit_team

    q = query or ""
    matched: List[str] = []
    for group in (BBPS_ENTITY_PATTERNS, INTERNAL_TEAM_PATTERNS, BILLER_CATEGORY_PATTERNS):
        for label, patterns in group.items():
            if any(re.search(pat, q, re.IGNORECASE) for pat in patterns):
                matched.append(label)

    # Also capture free-form phrases like "for X team" or "applicable to X"
    m = re.search(
        r"(?:applicable\s+to|apply\s+to|applies\s+to|relevant\s+(?:to|for)|for\s+(?:the|our))\s+([A-Za-z0-9 &/-]{2,45}?)(?:\?|$|,|\.|and\b|in\b)",
        q,
        re.IGNORECASE,
    )
    if matched:
        return ", ".join(matched[:3])
    if m:
        candidate = m.group(1).strip()
        if candidate.lower() not in {"this", "that", "it", "us", "circular", "circulars", "rule", "rules"}:
            return candidate
    return ""


def _resolve_sources_from_query(
    query: str,
    available_sources: List[str],
    registry: Dict[str, Dict[str, Any]],
    selected_sources: Optional[List[str]] = None,
    compare_sources: Optional[List[str]] = None,
) -> Tuple[List[str], List[str]]:
    """
    Resolves ALL @mentions, circular reference numbers, and filename fragments
    against available sources & circular registry.
    Returns (resolved_sources, resolved_compare_sources).
    """
    resolved: List[str] = []
    resolved_compare: List[str] = []

    def _add_unique(lst: List[str], val: str):
        if val and val not in lst:
            lst.append(val)

    for src in compare_sources or []:
        if src in available_sources:
            _add_unique(resolved_compare, src)
            _add_unique(resolved, src)

    for src in selected_sources or []:
        if src in available_sources:
            _add_unique(resolved, src)

    q = query or ""
    # 1. Resolve all @mentions (supports multiple @doc1 @doc2)
    for token in q.split():
        if token.startswith("@") and len(token) > 1:
            ref = token[1:].strip(",.;:?()[]{}").lower()
            for src in available_sources:
                if ref in src.lower():
                    _add_unique(resolved, src)
                    break
            else:
                # Also match circular_ref or secondary header refs in registry
                for src, entry in registry.items():
                    all_refs = [entry.get("circular_ref") or ""] + list(entry.get("all_header_refs") or [])
                    if any(ref in r.lower() for r in all_refs if r):
                        _add_unique(resolved, src)
                        break

    # 2. Resolve explicit circular reference numbers in query (e.g., NPCI/2025-26/BBPS/010, RBI/DPSS/...)
    for ref_match in CIRCULAR_REF_REGEX.findall(q):
        norm = normalize_circular_ref(ref_match)
        for src, entry in registry.items():
            all_norms = [
                normalize_circular_ref(r)
                for r in [entry.get("circular_ref", "")] + list(entry.get("all_header_refs") or [])
                if r
            ]
            if any(norm == en or norm in en or en in norm for en in all_norms):
                _add_unique(resolved, src)

    # 3. Resolve direct filename mentions (without @)
    q_lower = q.lower()
    for src in available_sources:
        stem = os.path.splitext(src)[0].lower()
        if src.lower() in q_lower or (len(stem) >= 5 and stem in q_lower):
            _add_unique(resolved, src)

    # 4. Resolve version mentions (e.g., "V5" and "V6" or "version 5" / "version 6")
    ver_matches = re.findall(r"(?:^|[^a-zA-Z0-9])v(?:ersion)?\s*(\d+(?:\.\d+)?)(?=$|[^a-zA-Z0-9])", q_lower)
    if ver_matches:
        for vm in ver_matches:
            for src, entry in registry.items():
                vnum = entry.get("version_num")
                if vnum is not None and (str(vnum) == vm or (float(vnum).is_integer() and str(int(vnum)) == vm)):
                    _add_unique(resolved, src)
                elif re.search(rf"(?:^|[^a-zA-Z0-9])v(?:ersion)?\s*{re.escape(vm)}(?=$|[^a-zA-Z0-9])", src.lower()):
                    _add_unique(resolved, src)

    return resolved, resolved_compare


# --- LangGraph Multi-Agent Builder ---

def build_bbps_multi_agent_graph(
    llm_factory: Callable[[float], Any],
    document_store: Optional[Dict[str, Dict[str, Any]]] = None,
):
    """
    Constructs and compiles the LangGraph Context Engineering workflow for BBPS Circulars & Compliance:
      1. supervisor: Intent classification, multi-@mention/ref resolution, team detection, routing
      2. context_assembler: Lossless full-document packing, Tier-1 Circular Manifest, budget-aware Section-Zoom
      3. comparison_agent: Chronological side-by-side comparison, diff matrix, and cross-references
      4. applicability_agent: Internal team / BBPS entity / biller applicability evaluation
      5. synthesizer_verifier: Final compliance synthesis, supersession banners, and citation verification
    """

    def supervisor_node(state: BBPSAgentState) -> Dict[str, Any]:
        raw_query = state.get("raw_query", "")
        standalone_query = state.get("standalone_query") or raw_query
        registry = state.get("circular_registry") or {}
        available_sources = state.get("available_sources") or sorted(registry.keys())
        selected_sources = state.get("selected_sources") or []
        compare_sources = state.get("compare_sources") or []
        target_team = state.get("target_team") or ""

        resolved_sources, resolved_compare = _resolve_sources_from_query(
            query=f"{raw_query} {standalone_query}",
            available_sources=available_sources,
            registry=registry,
            selected_sources=selected_sources,
            compare_sources=compare_sources,
        )

        q_lower = f"{raw_query} {standalone_query}".lower()
        compare_keywords = [
            "compare", "comparison", "difference", "differences", "diff",
            "changes between", "what changed", "changed between", "versus",
            " vs ", "contrast", "cross-reference", "cross reference",
            "modified from", "superseded by", "old and new", "older and newer",
        ]
        applicability_keywords = [
            "applicable", "apply to", "applies to", "relevant to", "relevant for",
            "impact on", "affect", "obligation", "does this apply", "is this rule",
            "for our team", "which team", "which biller", "which department",
            "who needs to", "who must", "exempt",
        ]
        timeline_keywords = [
            "superseded", "latest circular", "newest circular", "active circular",
            "in force", "still valid", "replaced by", "outdated", "amendment history",
        ]

        has_compare_kw = any(kw in q_lower for kw in compare_keywords)
        has_app_kw = any(kw in q_lower for kw in applicability_keywords)
        has_timeline_kw = any(kw in q_lower for kw in timeline_keywords)

        detected_team = _detect_team_in_query(f"{raw_query} {standalone_query}", target_team)
        needs_applicability = has_app_kw or bool(
            target_team and target_team not in {"Auto-detect", "All / None"}
        )

        # If 2+ sources explicitly tagged/selected for comparison
        if len(resolved_compare) >= 2:
            needs_comparison = True
        elif has_compare_kw and len(resolved_sources) >= 2:
            resolved_compare = resolved_sources[:4]
            needs_comparison = True
        elif has_compare_kw and len(resolved_sources) == 1:
            # Try to find its related/superseded/superseding partner in the registry
            anchor = resolved_sources[0]
            entry = registry.get(anchor, {})
            partners = []
            if entry.get("superseded_by"):
                partners.append(entry["superseded_by"])
            partners.extend(entry.get("supersedes_sources", []))
            partners.extend(entry.get("related_circulars", []))
            partner = next((p for p in partners if p in available_sources and p != anchor), None)
            if partner:
                resolved_compare = [anchor, partner]
                resolved_sources = [anchor, partner]
            needs_comparison = True
        elif has_compare_kw and not resolved_sources and len(available_sources) >= 2:
            # Find best matching pair in registry (superseded <-> superseding, or 2 available circulars sorted chronologically)
            pair_found = []
            for src, entry in registry.items():
                if src in available_sources and entry.get("superseded_by") and entry["superseded_by"] in available_sources:
                    pair_found = [src, entry["superseded_by"]]
                    break
            if not pair_found and len(available_sources) == 2:
                pair_found = list(available_sources)
            elif not pair_found:
                dated_sources = sorted(
                    available_sources,
                    key=lambda s: (
                        0 if registry.get(s, {}).get("circular_date") else 1,
                        registry.get(s, {}).get("circular_date") or "9999-99-99",
                        s,
                    ),
                )
                if len(dated_sources) >= 2:
                    pair_found = [dated_sources[0], dated_sources[-1]]
            if pair_found:
                resolved_compare = pair_found
                resolved_sources = pair_found
            needs_comparison = True
        else:
            needs_comparison = False

        if needs_comparison:
            intent = "compare_circulars"
        elif needs_applicability:
            intent = "applicability_check"
        elif has_timeline_kw:
            intent = "timeline_supersession"
        else:
            intent = "compliance_qa"

        # Clean @tags from standalone_query for cleaner context scoring
        clean_search_q = re.sub(r"@\S+", "", standalone_query).strip() or standalone_query
        sub_queries = [clean_search_q]

        trace_entry = {
            "agent": "Supervisor & Router Agent",
            "intent": intent,
            "needs_comparison": needs_comparison,
            "needs_applicability": needs_applicability,
            "resolved_sources": resolved_sources,
            "compare_sources": resolved_compare,
            "detected_team": detected_team or "None",
        }
        trace = list(state.get("agent_trace") or [])
        trace.append(trace_entry)

        return {
            "intent": intent,
            "needs_comparison": needs_comparison,
            "needs_applicability": needs_applicability,
            "resolved_sources": resolved_sources,
            "compare_sources": resolved_compare,
            "detected_team": detected_team,
            "sub_queries": sub_queries,
            "agent_trace": trace,
        }

    def _manifest_router(query: str, manifest_xml: str, available: List[str]) -> List[str]:
        """Lightweight LLM Manifest Router used only when a large library exceeds the context budget."""
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a BBPS circular router. Given the <circular_manifest> and a user query, return ONLY a JSON array of the 1 to 5 most relevant filenames (exact `source` strings from the manifest). No explanation."),
            ("human", "{manifest}\n\nQuery: {query}"),
        ])
        raw = (prompt | llm_factory(0.0) | StrOutputParser()).invoke({"manifest": manifest_xml, "query": query})
        _, cleaned = strip_thinking_blocks(raw)
        text = cleaned or raw
        m = re.search(r"\[.*?\]", text, re.DOTALL)
        if m:
            import json as _json
            try:
                parsed = _json.loads(m.group(0))
                if isinstance(parsed, list):
                    matched_list = [s for s in parsed if isinstance(s, str) and s in available]
                    if matched_list:
                        return matched_list
            except Exception:
                pass
        return [s for s in available if s in text]

    def context_assembler_node(state: BBPSAgentState) -> Dict[str, Any]:
        registry = state.get("circular_registry") or {}
        active_store = state.get("document_store") or document_store or {}
        resolved_sources = list(state.get("resolved_sources") or [])
        compare_sources = list(state.get("compare_sources") or [])
        include_superseded = bool(state.get("include_superseded", True))
        needs_comparison = bool(state.get("needs_comparison", False))
        max_chars = int(state.get("max_context_chars") or DEFAULT_CONTEXT_CHAR_BUDGET)
        query = state.get("standalone_query") or state.get("raw_query", "")

        target_compare = compare_sources if (needs_comparison and len(compare_sources) >= 2) else []
        planned_sources, strategy, supersession_alerts = plan_context_selection(
            query=query,
            doc_store=active_store,
            registry=registry,
            resolved_sources=resolved_sources,
            compare_sources=target_compare,
            include_superseded=include_superseded,
            max_context_chars=max_chars,
            manifest_router_fn=_manifest_router,
        )

        assembled = assemble_engineered_context(
            query=query,
            selected_sources=planned_sources,
            doc_store=active_store,
            registry=registry,
            max_context_chars=max_chars,
        )

        telemetry = {
            "mode": "context_engineering",
            "selection_strategy": strategy,
            "modes_by_source": assembled["mode_by_source"],
            "chars_used": assembled["chars_used"],
            "budget_chars": assembled["budget_chars"],
            "estimated_tokens": assembled["estimated_tokens"],
        }

        trace = list(state.get("agent_trace") or [])
        trace.append({
            "agent": "Context Engineering Planner & Budgeter",
            "strategy": strategy,
            "documents_loaded": assembled["mode_by_source"],
            "context_size": f"{assembled['chars_used']:,} / {assembled['budget_chars']:,} chars (~{assembled['estimated_tokens']:,} tokens)",
            "supersession_alerts_found": len(supersession_alerts),
        })

        return {
            "retrieved_docs": assembled["all_docs"],
            "retrieved_by_source": assembled["docs_by_source"],
            "manifest_xml": assembled["manifest_xml"],
            "documents_context": assembled["documents_context"],
            "engineered_context": assembled["context_text"],
            "context_telemetry": telemetry,
            "supersession_alerts": supersession_alerts,
            "agent_trace": trace,
        }

    def comparison_agent_node(state: BBPSAgentState) -> Dict[str, Any]:
        registry = state.get("circular_registry") or {}
        retrieved_by_source = state.get("retrieved_by_source") or {}
        query = state.get("standalone_query") or state.get("raw_query", "")

        if len(retrieved_by_source) < 2:
            msg = (
                "Comparison requested, but fewer than 2 distinct circulars had retrieved content "
                f"(retrieved from: {list(retrieved_by_source.keys()) or 'none'})."
            )
            trace = list(state.get("agent_trace") or [])
            trace.append({"agent": "Comparison & Cross-Reference Agent", "status": "insufficient_sources"})
            return {"comparison_analysis": msg, "agent_trace": trace}

        # Sort circulars chronologically (older -> newer, unknowns last)
        def _sort_key(src_name: str) -> Tuple[int, str, str]:
            d = registry.get(src_name, {}).get("circular_date") or ""
            return (0 if d else 1, d or "9999-99-99", src_name)

        ordered_sources = sorted(retrieved_by_source.keys(), key=_sort_key)

        sections = []
        for idx, src in enumerate(ordered_sources, start=1):
            entry = registry.get(src, {})
            header = (
                f"=== CIRCULAR {idx}: {format_circular_badge(entry, src)} ===\n"
                f"Subject: {entry.get('subject', 'N/A')}\n"
                f"Addressed To: {entry.get('addressed_to', 'N/A')}\n"
                f"Referenced Circulars: {', '.join(entry.get('referenced_circulars', [])) or 'None detected'}\n"
                f"Supersession Signals: {entry.get('supersession_signals', [])}\n"
            )
            chunk_lines = []
            for doc in retrieved_by_source[src]:
                tag = format_doc_citation_tag(doc, registry)
                chunk_lines.append(f"{tag}\n{doc.page_content.strip()}")
            sections.append(header + "\n".join(chunk_lines))

        evidence_blob = "\n\n".join(sections)

        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are the BBPS Circular Comparison & Cross-Reference Agent.
Compare the provided official circulars/documents strictly using ONLY the evidence given below.

Your output MUST contain:
1. **Circular Chronology & Supersession Status**: Identify which circular is older vs newer, whether one explicitly supersedes, amends, or references the other, and which circular currently prevails.
2. **Cross-References & Links**: Any explicit circular numbers, guidelines, or clauses referenced between them.
3. **Structured Changes & Differences Table**: A markdown table with columns:
   | Clause / Topic | Older Circular | Newer Circular | Change Type (Added / Modified / Superseded / Unchanged) |
4. **Key Compliance Takeaways**: Concise summary of what actually changed vs remained unchanged.

CRITICAL RULE: Never invent circular numbers, dates, or obligations not present in the evidence. Keep prose clean without repeating `[Ref | Page X]` tags after every sentence."""),
            ("human", "User Request: {query}\n\nEvidence:\n{evidence}"),
        ])

        llm = llm_factory(0.1)
        raw_out = (prompt | llm | StrOutputParser()).invoke({
            "query": query,
            "evidence": evidence_blob,
        })
        _, clean_comparison = strip_thinking_blocks(raw_out)
        if not clean_comparison:
            clean_comparison = raw_out.strip()

        trace = list(state.get("agent_trace") or [])
        trace.append({
            "agent": "Comparison & Cross-Reference Agent",
            "compared_sources": ordered_sources,
            "status": "completed",
        })
        return {"comparison_analysis": clean_comparison, "agent_trace": trace}

    def applicability_agent_node(state: BBPSAgentState) -> Dict[str, Any]:
        registry = state.get("circular_registry") or {}
        retrieved_docs = state.get("retrieved_docs") or []
        detected_team = state.get("detected_team") or "Unspecified Team / Biller"
        query = state.get("standalone_query") or state.get("raw_query", "")

        if not retrieved_docs:
            trace = list(state.get("agent_trace") or [])
            trace.append({"agent": "Applicability & Team-Impact Agent", "status": "no_evidence"})
            return {
                "applicability_analysis": "No circular chunks were retrieved to evaluate team applicability.",
                "agent_trace": trace,
            }

        # Build registry applicability summary per retrieved source
        reg_lines = []
        seen_srcs = set()
        for d in retrieved_docs:
            src = os.path.basename((d.metadata or {}).get("source", "Unknown"))
            if src in seen_srcs:
                continue
            seen_srcs.add(src)
            entry = registry.get(src, {})
            reg_lines.append(
                f"- {format_circular_badge(entry, src)}\n"
                f"  Addressed To: {entry.get('addressed_to') or 'Not explicitly stated in header'}\n"
                f"  Primary Entities: {', '.join(entry.get('primary_entities', [])) or 'N/A'}\n"
                f"  Internal Teams Matched: {', '.join(entry.get('applicable_internal_teams', [])) or 'N/A'}\n"
                f"  Biller Categories Matched: {', '.join(entry.get('applicable_biller_categories', [])) or 'All / Unspecified'}"
            )

        # Token deduplication: if Comparison Agent already extracted structured findings,
        # pass those findings instead of re-stuffing raw pages.
        if state.get("comparison_analysis"):
            evidence_chunks = f"### Comparison Findings:\n{state['comparison_analysis']}"
        else:
            evidence_chunks = state.get("documents_context") or "\n\n".join(
                f"{format_doc_citation_tag(d, registry)}\n{d.page_content.strip()}"
                for d in retrieved_docs
            )

        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are the BBPS Compliance Applicability & Team-Impact Agent.
Your job is to determine whether the circular rules retrieved apply to the specified target team (which may be an internal NBBL/organization department like Compliance, Operations/Settlement, Tech/API, Risk/Fraud, Dispute/Grievance, Onboarding, Legal OR a BBPS ecosystem participant/biller like COU, BOU, Operating Unit, Agent Institution, Electricity/Telecom/FASTag Biller).

Provide a rigorous, evidence-backed assessment:
1. **Applicability Verdict**: State clearly one of:
   - **Directly Applicable (Mandatory)**
   - **Conditionally / Partially Applicable**
   - **Not Applicable / Out of Scope**
   - **Cannot Determine (Missing Scope Evidence)**
2. **Scope & Addressee Analysis**: Explain who the circular is addressed to (`To: ...`), which entity/team bears the obligation (e.g., COU vs BOU vs Biller vs Internal Tech/Ops/Compliance), and any exclusions or effective dates.
3. **Action Items & Obligations for `{target_team}`**: Bullet list of concrete requirements, validations, timelines, or "None — no direct obligation on this team" if not applicable.
4. **Supersession Caveat**: Note if the rule has been superseded or modified by a newer circular in the evidence.

Do NOT assume applicability if the circular mandates action only on a different participant (e.g. COUs vs BOUs), and avoid repeating inline `[Ref | Page X]` brackets after every sentence."""),
            ("human", "Target Team / Entity: {target_team}\nUser Question: {query}\n\nCircular Registry Metadata:\n{registry_summary}\n\nRetrieved Evidence:\n{evidence}"),
        ])

        llm = llm_factory(0.1)
        raw_out = (prompt | llm | StrOutputParser()).invoke({
            "target_team": detected_team,
            "query": query,
            "registry_summary": "\n".join(reg_lines),
            "evidence": evidence_chunks,
        })
        _, clean_app = strip_thinking_blocks(raw_out)
        if not clean_app:
            clean_app = raw_out.strip()

        trace = list(state.get("agent_trace") or [])
        trace.append({
            "agent": "Applicability & Team-Impact Agent",
            "target_team": detected_team,
            "status": "completed",
        })
        return {"applicability_analysis": clean_app, "agent_trace": trace}

    def synthesizer_verifier_node(state: BBPSAgentState) -> Dict[str, Any]:
        registry = state.get("circular_registry") or {}
        retrieved_docs = state.get("retrieved_docs") or []
        retrieved_by_source = state.get("retrieved_by_source") or {}
        supersession_alerts = state.get("supersession_alerts") or []
        comparison_analysis = state.get("comparison_analysis") or ""
        applicability_analysis = state.get("applicability_analysis") or ""
        query = state.get("standalone_query") or state.get("raw_query", "")
        response_style = state.get("response_style") or "Return a clear, well-structured compliance answer."
        search_kwargs = {"k": state.get("top_k", 5)}

        # Grounding check
        if not retrieved_docs:
            grounding_res = {
                "allow_answer": False,
                "reason": "no relevant circular chunks were retrieved from this knowledge base",
                "top_score": 0.0,
                "avg_score": 0.0,
                "scored_results": [],
                "score_mode": "langgraph_retrieval",
            }
            trace = list(state.get("agent_trace") or [])
            trace.append({"agent": "Synthesis & Citation Verifier Agent", "decision": "refuse_no_docs"})
            return {
                "grounding_result": grounding_res,
                "final_answer": "I could not find enough relevant information in the uploaded BBPS circulars/documents to answer that confidently.",
                "thought_trace": "",
                "citations": [],
                "agent_trace": trace,
            }

        grounding_res = {
            "allow_answer": True,
            "reason": "engineered context & circular manifest verified",
            "top_score": None,
            "avg_score": None,
            "scored_results": [],
            "score_mode": "context_engineering",
        }

        # Build verified citations structure
        citations: List[Dict[str, Any]] = []
        for src, docs in retrieved_by_source.items():
            entry = registry.get(src, {})
            pages_raw = [normalize_display_page(d) for d in docs]
            pages_unique = []
            for p in pages_raw:
                if p not in pages_unique:
                    pages_unique.append(p)
            citations.append({
                "source": src,
                "circular_ref": entry.get("circular_ref") or src,
                "circular_date": entry.get("circular_date") or entry.get("circular_date_raw") or "Date N/A",
                "subject": entry.get("subject") or "",
                "status": entry.get("status") or "Active",
                "superseded_by": entry.get("superseded_by") or "",
                "pages": pages_unique,
                "excerpts": [
                    {
                        "page": normalize_display_page(d),
                        "snippet": (d.page_content or "").strip()[:350],
                    }
                    for d in docs[:3]
                ],
            })

        # Compose evidence + specialist agent outputs with token deduplication & KV-cache prefixing
        manifest_xml = state.get("manifest_xml") or ""
        documents_context = state.get("documents_context") or ""
        has_specialist = bool(comparison_analysis or applicability_analysis)

        if has_specialist:
            # Specialists already processed the full documents; avoid duplicating raw pages!
            evidence_blocks = "Specialist agent findings above already cover the retrieved circular pages."
        elif documents_context:
            evidence_blocks = documents_context
        elif state.get("engineered_context"):
            evidence_blocks = state["engineered_context"]
        else:
            evidence_blocks = "\n\n".join(
                f"{format_doc_citation_tag(d, registry)}\n{d.page_content.strip()}"
                for d in retrieved_docs
            )

        specialist_notes = []
        if comparison_analysis:
            specialist_notes.append(f"### Comparison Agent Findings\n{comparison_analysis}")
        if applicability_analysis:
            specialist_notes.append(f"### Applicability Agent Findings\n{applicability_analysis}")
        if supersession_alerts:
            alert_lines = [
                f"- {a['type'].upper()}: `{a['older_ref']}` ({a['older_source']}, {a['older_date'] or 'date N/A'}) "
                f"is {a['type'].lower()} by `{a['newer_ref']}` ({a['newer_source']}, {a['newer_date'] or 'date N/A'})."
                for a in supersession_alerts
            ]
            specialist_notes.append("### Supersession & Amendment Alerts\n" + "\n".join(alert_lines))

        llm = llm_factory(0.2)
        model_name_str = str(getattr(llm, "model", "") or getattr(llm, "model_name", "")).lower()
        enable_thinking = os.environ.get("BBPS_ENABLE_THINKING", "0").strip().lower() in {"1", "true", "yes"}
        think_prefix = "<|think|>\n" if (enable_thinking and "gemma" in model_name_str) else ""

        synth_prompt = ChatPromptTemplate.from_messages([
            ("system", f"""{think_prefix}You are the BBPS Compliance Synthesis & Citation Verifier Agent.
Your role is to produce the final authoritative compliance response by synthesizing the retrieved circular evidence and specialist agent analyses.

STRICT VERIFICATION & ANTI-CONFUSION RULES:
1. NEVER mix up rules across different circulars. Always keep each circular distinct by its Circular Reference / Filename and Date.
2. When a newer circular supersedes or modifies an older one, clearly state the **currently prevailing rule** first and highlight what the older circular said as superseded/historical.
3. Write clean, readable prose WITHOUT repeating inline bracketed citations like `[NPCI/2025-26/BBPS/010 | Page 1]` or `[filename.pdf | Page 3]` after every sentence — the UI already renders the verified Sources list at the bottom of the response. Mention a circular reference or date in prose only when distinguishing between two different circulars.
4. Do NOT fabricate circular numbers, dates, deadlines, or obligations not present in the evidence.
5. If Specialist Agent Findings (Comparison / Applicability) are provided, preserve their exact tables, verdicts, and citations cleanly without dropping nuance.
6. Do NOT append "Time taken" or a raw "Sources:" footer — the UI renders verified citation cards automatically.
7. If recent conversation turns are present, use them to understand meta-follow-ups (e.g. "expand on point 2"), while still grounding every factual claim in the Circular Evidence below.
8. Strictly follow the Formatting requirement below: keep factual answers direct and fluff-free unless an elaborate explanation is requested.
9. At the very end of your response, on a new final line, output `USED_SOURCES: ["exact_filename.pdf"]` listing ONLY the exact `source` filename(s) from the evidence that you actually relied on to answer this question (or `USED_SOURCES: []` if none applied).

{{manifest_section}}

Formatting requirement:
{{response_style}}"""),
            MessagesPlaceholder("chat_history"),
            ("human", "Question: {query}\n\n{specialist_section}\n\nCircular Evidence:\n{evidence}"),
        ])

        recent_history = list(state.get("chat_history") or [])[-6:]
        raw_final = (synth_prompt | llm | StrOutputParser()).invoke({
            "query": query,
            "manifest_section": manifest_xml,
            "response_style": response_style,
            "chat_history": recent_history,
            "specialist_section": "\n\n".join(specialist_notes) if specialist_notes else "No specialist sub-reports needed; answer directly from evidence.",
            "evidence": evidence_blocks,
        })

        thought_trace, clean_answer = strip_thinking_blocks(raw_final)
        if not clean_answer:
            clean_answer = raw_final.strip()

        # Parse and strip optional USED_SOURCES trailer to keep the Sources list strictly relevant
        used_match = re.search(r"(?:\n|^)\s*USED_SOURCES\s*:\s*(\[[^\n]*\])\s*$", clean_answer, flags=re.IGNORECASE)
        if used_match:
            raw_used = used_match.group(1)
            clean_answer = clean_answer[: used_match.start()].rstrip()
            try:
                import json as _json
                parsed_used = _json.loads(raw_used)
                if isinstance(parsed_used, list):
                    valid_used = {
                        os.path.basename(str(item).strip())
                        for item in parsed_used
                        if item and os.path.basename(str(item).strip()) in retrieved_by_source
                    }
                    if valid_used:
                        citations = [c for c in citations if c["source"] in valid_used]
                    elif len(parsed_used) == 0 and "could not find" in clean_answer.lower():
                        citations = []
            except Exception:
                pass

        # Prepend explicit Supersession Warning Banner if any superseded/amended circular was involved
        if supersession_alerts:
            banner_lines = ["> ⚠️ **Supersession / Amendment Alert:**"]
            for a in supersession_alerts:
                banner_lines.append(
                    f"> - **{a['older_ref']}** (`{a['older_source']}`"
                    + (f", {a['older_date']}" if a["older_date"] else "")
                    + f") is **{a['type'].upper()}** by **{a['newer_ref']}** (`{a['newer_source']}`"
                    + (f", {a['newer_date']}" if a["newer_date"] else "")
                    + ")."
                )
            clean_answer = "\n".join(banner_lines) + "\n\n" + clean_answer

        trace = list(state.get("agent_trace") or [])
        trace.append({
            "agent": "Synthesis & Citation Verifier Agent",
            "decision": "allow",
            "verified_sources_count": len(citations),
            "supersession_alerts": len(supersession_alerts),
        })

        return {
            "grounding_result": grounding_res,
            "final_answer": clean_answer,
            "thought_trace": thought_trace,
            "citations": citations,
            "agent_trace": trace,
        }

    # --- Conditional Routing Functions ---

    def route_after_retrieval(state: BBPSAgentState) -> str:
        if state.get("needs_comparison"):
            return "comparison_agent"
        if state.get("needs_applicability"):
            return "applicability_agent"
        return "synthesizer_verifier"

    def route_after_comparison(state: BBPSAgentState) -> str:
        if state.get("needs_applicability"):
            return "applicability_agent"
        return "synthesizer_verifier"

    # --- Build & Compile Graph ---
    workflow = StateGraph(BBPSAgentState)
    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("context_assembler", context_assembler_node)
    workflow.add_node("comparison_agent", comparison_agent_node)
    workflow.add_node("applicability_agent", applicability_agent_node)
    workflow.add_node("synthesizer_verifier", synthesizer_verifier_node)

    workflow.set_entry_point("supervisor")
    workflow.add_edge("supervisor", "context_assembler")
    workflow.add_conditional_edges(
        "context_assembler",
        route_after_retrieval,
        {
            "comparison_agent": "comparison_agent",
            "applicability_agent": "applicability_agent",
            "synthesizer_verifier": "synthesizer_verifier",
        },
    )
    workflow.add_conditional_edges(
        "comparison_agent",
        route_after_comparison,
        {
            "applicability_agent": "applicability_agent",
            "synthesizer_verifier": "synthesizer_verifier",
        },
    )
    workflow.add_edge("applicability_agent", "synthesizer_verifier")
    workflow.add_edge("synthesizer_verifier", END)

    return workflow.compile()
