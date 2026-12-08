import os
import fitz
import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from circular_registry import (
    backfill_registry_from_vectorstore,
    enrich_documents_with_registry,
    extract_circular_metadata,
    resolve_supersessions,
    sanitize_chroma_metadata,
    save_circular_registry,
    update_registry_from_raw_documents,
)
from bbps_agents import (
    build_bbps_multi_agent_graph,
    format_doc_citation_tag,
    normalize_display_page,
    strip_thinking_blocks,
)
from context_engine import (
    assemble_engineered_context,
    build_circular_manifest,
    build_document_store_from_raw_docs,
    plan_context_selection,
)


class _FakeCollection:
    def __init__(self, docs):
        self._docs = docs

    def count(self):
        return len(self._docs)

    def get(self, where=None, include=None, limit=100, offset=0):
        filtered = self._docs
        if where and "source" in where:
            filtered = [d for d in self._docs if (d.metadata or {}).get("source") == where["source"]]
        sliced = filtered[offset : offset + limit]
        return {
            "documents": [d.page_content for d in sliced],
            "metadatas": [dict(d.metadata or {}) for d in sliced],
        }


class _FakeRetriever:
    def __init__(self, docs, search_kwargs):
        self._docs = docs
        self._kwargs = search_kwargs or {}

    def invoke(self, query):
        where = self._kwargs.get("filter") or {}
        k = int(self._kwargs.get("k", 5))
        pool = self._docs
        if "source" in where:
            pool = [d for d in pool if (d.metadata or {}).get("source") == where["source"]]
        q_words = set(query.lower().split())
        scored = sorted(
            pool,
            key=lambda d: sum(1 for w in q_words if w in d.page_content.lower()),
            reverse=True,
        )
        return scored[:k]


class _FakeVectorstore:
    def __init__(self, docs):
        self._docs = docs
        self._collection = _FakeCollection(docs)

    def as_retriever(self, search_type="mmr", search_kwargs=None):
        return _FakeRetriever(self._docs, search_kwargs)


def test_real_pdf_circular_metadata_extraction():
    pdf_path = os.path.join("Test Documents", "1 page circular.pdf")
    if not os.path.exists(pdf_path):
        pytest.skip("Sample circular PDF not found")

    pdf = fitz.open(pdf_path)
    docs = [
        Document(page_content=pdf[i].get_text("text"), metadata={"source": "1 page circular.pdf", "page": i})
        for i in range(len(pdf))
    ]
    entry = extract_circular_metadata("1 page circular.pdf", docs)

    assert entry["circular_ref"] == "NPCI/2025-26/BBPS/010"
    assert entry["circular_date"] == "2025-10-17"
    assert "Mobile Numbers" in entry["subject"]
    assert "All Operating Units" in entry["addressed_to"]
    assert "COU (Customer Operating Unit)" in entry["applicable_entities"]
    assert entry["doc_type"] == "Circular"


def test_real_procedural_guidelines_version_extraction():
    pdf_path = os.path.join("Test Documents", "21 page document.pdf")
    if not os.path.exists(pdf_path):
        pytest.skip("Sample 21 page document not found")

    pdf = fitz.open(pdf_path)
    docs = [
        Document(page_content=pdf[i].get_text("text"), metadata={"source": "Procedural_Guidelines_V6.pdf", "page": i})
        for i in range(min(2, len(pdf)))
    ]
    entry = extract_circular_metadata("Procedural_Guidelines_V6.pdf", docs)
    assert entry["circular_date"] == "2025-11-01"
    assert entry["doc_type"] == "Procedural Guidelines"
    assert entry["version_num"] == 6.0


def test_supersession_and_amendment_resolution():
    old_doc = Document(
        page_content=(
            "NPCI/2024-25/BBPS/004\n"
            "10th May 2024\n"
            "To All Operating Units\n"
            "Subject: Settlement Timelines and Customer Mobile Capture\n"
            "COUs may pass default mobile numbers for walk-in transactions."
        ),
        metadata={"source": "cir_old_2024.pdf", "page": 0},
    )
    new_doc = Document(
        page_content=(
            "NPCI/2025-26/BBPS/010\n"
            "17th October 2025\n"
            "To All Operating Units\n"
            "Subject: Providing Accurate Customer Mobile Numbers in BBPS Transactions\n"
            "In supersession of NPCI/2024-25/BBPS/004, COUs must mandatorily pass valid customer mobile numbers."
        ),
        metadata={"source": "cir_new_2025.pdf", "page": 0},
    )

    registry = update_registry_from_raw_documents([old_doc, new_doc])
    assert registry["cir_old_2024.pdf"]["status"] == "Superseded"
    assert registry["cir_old_2024.pdf"]["superseded_by"] == "cir_new_2025.pdf"
    assert registry["cir_new_2025.pdf"]["status"] == "Active"
    assert "cir_old_2024.pdf" in registry["cir_new_2025.pdf"]["supersedes_sources"]

    enriched = enrich_documents_with_registry([old_doc, new_doc], registry)
    assert enriched[0].metadata["circular_status"] == "Superseded"
    assert enriched[0].metadata["superseded_by"] == "cir_new_2025.pdf"
    assert enriched[1].metadata["circular_ref"] == "NPCI/2025-26/BBPS/010"


def test_manual_override_preserved_on_resolve():
    docs = [
        Document(
            page_content="NPCI/2024-25/BBPS/004\n10th May 2024\nSubject: Old Rule",
            metadata={"source": "old.pdf", "page": 0},
        ),
        Document(
            page_content="NPCI/2025-26/BBPS/010\n17th October 2025\nIn supersession of NPCI/2024-25/BBPS/004.",
            metadata={"source": "new.pdf", "page": 0},
        ),
    ]
    registry = update_registry_from_raw_documents(docs)
    registry["old.pdf"]["manual_override"] = True
    registry["old.pdf"]["status"] = "Amended"
    registry = resolve_supersessions(registry)
    assert registry["old.pdf"]["status"] == "Amended"


def test_langgraph_compare_two_circulars_balanced_and_cited():
    docs = [
        Document(
            page_content=(
                "NPCI/2024-25/BBPS/004\n10th May 2024\nTo All Operating Units\n"
                "Subject: Customer Mobile Number Capture\n"
                "COUs may pass fallback mobile number 9999999999 for assisted cash transactions."
            ),
            metadata={"source": "cir_old_2024.pdf", "page": 0},
        ),
        Document(
            page_content=(
                "NPCI/2025-26/BBPS/010\n17th October 2025\nTo All Operating Units\n"
                "Subject: Providing Accurate Customer Mobile Numbers in BBPS Transactions\n"
                "In supersession of NPCI/2024-25/BBPS/004, COUs must mandatorily pass valid customer mobile numbers in all API payloads."
            ),
            metadata={"source": "cir_new_2025.pdf", "page": 0},
        ),
        # Many unrelated chunks from a huge manual to test anti-confusion isolation
        *[
            Document(
                page_content=f"Procedural Guidelines general chapter section {i} unrelated topic.",
                metadata={"source": "huge_manual.pdf", "page": i},
            )
            for i in range(15)
        ],
    ]
    registry = update_registry_from_raw_documents(docs)
    doc_store = build_document_store_from_raw_docs(docs)

    fake_llm = FakeListChatModel(
        responses=[
            "| Clause | Older [NPCI/2024-25/BBPS/004 | Page 1] | Newer [NPCI/2025-26/BBPS/010 | Page 1] | Change |\n|---|---|---|---|\n| Mobile Capture | Fallback allowed | Mandatory valid mobile | Superseded |",
            "<think>Checking chronology and citations.</think>\nCircular `NPCI/2025-26/BBPS/010` supersedes `NPCI/2024-25/BBPS/004` [NPCI/2025-26/BBPS/010 | Page 1].",
        ]
    )

    graph = build_bbps_multi_agent_graph(
        llm_factory=lambda temp: fake_llm,
        document_store=doc_store,
    )
    res = graph.invoke({
        "raw_query": "Compare @cir_old_2024.pdf and @cir_new_2025.pdf",
        "standalone_query": "Compare @cir_old_2024.pdf and @cir_new_2025.pdf",
        "circular_registry": registry,
        "document_store": doc_store,
        "available_sources": sorted(registry.keys()),
        "agent_trace": [],
    })

    assert res["intent"] == "compare_circulars"
    assert set(res["retrieved_by_source"].keys()) == {"cir_old_2024.pdf", "cir_new_2025.pdf"}
    assert "huge_manual.pdf" not in res["retrieved_by_source"]
    assert len(res["supersession_alerts"]) == 1
    assert "Supersession / Amendment Alert" in res["final_answer"]
    assert len(res["citations"]) == 2
    agents_executed = [step["agent"] for step in res["agent_trace"]]
    assert agents_executed == [
        "Supervisor & Router Agent",
        "Context Engineering Planner & Budgeter",
        "Comparison & Cross-Reference Agent",
        "Synthesis & Citation Verifier Agent",
    ]


def test_langgraph_applicability_and_supersession_auto_expansion():
    docs = [
        Document(
            page_content=(
                "NPCI/2024-25/BBPS/004\n10th May 2024\nTo All Operating Units\n"
                "Subject: Customer Mobile Number Capture\n"
                "COUs may pass fallback mobile numbers for walk-in transactions."
            ),
            metadata={"source": "cir_old_2024.pdf", "page": 0},
        ),
        Document(
            page_content=(
                "NPCI/2025-26/BBPS/010\n17th October 2025\nTo All Operating Units\n"
                "Subject: Providing Accurate Customer Mobile Numbers in BBPS Transactions\n"
                "In supersession of NPCI/2024-25/BBPS/004, sharing valid customer mobile numbers is mandated for COUs; BOUs are not responsible for capturing customer mobile numbers."
            ),
            metadata={"source": "cir_new_2025.pdf", "page": 0},
        ),
    ]
    registry = update_registry_from_raw_documents(docs)
    doc_store = build_document_store_from_raw_docs(docs)

    fake_llm = FakeListChatModel(
        responses=[
            "**Applicability Verdict**: Not Applicable to BOUs; mandatory only for COUs [NPCI/2025-26/BBPS/010 | Page 1].",
            "For **BOUs**, this requirement is **Not Applicable** as the mandate is specifically on COUs [NPCI/2025-26/BBPS/010 | Page 1].",
        ]
    )

    graph = build_bbps_multi_agent_graph(
        llm_factory=lambda temp: fake_llm,
        document_store=doc_store,
    )
    res = graph.invoke({
        "raw_query": "Is the fallback mobile number rule applicable to BOU?",
        "standalone_query": "Is the fallback mobile number rule applicable to BOU?",
        "selected_sources": ["cir_old_2024.pdf"],
        "target_team": "BOU (Biller Operating Unit)",
        "circular_registry": registry,
        "document_store": doc_store,
        "available_sources": sorted(registry.keys()),
        "agent_trace": [],
    })

    assert res["intent"] == "applicability_check"
    # Even though query scoped only to cir_old_2024.pdf, supersession auto-expansion pulled cir_new_2025.pdf!
    assert "cir_new_2025.pdf" in res["retrieved_by_source"]
    assert "Supersession / Amendment Alert" in res["final_answer"]
    agents_executed = [step["agent"] for step in res["agent_trace"]]
    assert "Applicability & Team-Impact Agent" in agents_executed


def test_backfill_registry_from_vectorstore():
    docs = [
        Document(
            page_content="NPCI/2025-26/BBPS/010\n17th October 2025\nTo All Operating Units\nSubject: Mobile Numbers",
            metadata={"source": "cir_new_2025.pdf", "page": 0},
        )
    ]
    vs = _FakeVectorstore(docs)
    reg = backfill_registry_from_vectorstore(vs)
    assert "cir_new_2025.pdf" in reg
    assert reg["cir_new_2025.pdf"]["circular_ref"] == "NPCI/2025-26/BBPS/010"


def test_strip_thinking_blocks():
    thought, ans = strip_thinking_blocks("<think>step 1</think>\nFinal compliant answer.")
    assert thought == "step 1"
    assert ans == "Final compliant answer."


def test_rbi_bbps_master_direction_and_stamped_superseded_circular():
    bbps_master_pages = [
        Document(
            page_content=(
                "RESERVE BANK OF INDIA\n"
                "RBI/DPSS/2023-24/111\n"
                "CO.DPSS.POLC.No.S1114/02-27-020/2023-2024\n"
                "February 29, 2024\n"
                "The Chairman / Managing Director / Chief Executive\n"
                "NPCI Bharat BillPay Limited / Non-bank Payment System Participants\n"
                "Dear Sir / Madam,\n"
                "Master Direction - Reserve Bank of India (Bharat Bill Payment System) Directions, 2024\n"
                "The current regulations covering Bharat Bill Payment System (BBPS) "
                "(RBI Circular DPSS.CO.PD.No.940/02.27.020/2014-15 dated November 28, 2014) "
                "provide for a tiered structure with NBBL as BBPCU and BBPOUs.\n"
                "4. These Directions shall be applicable from April 01, 2024 and shall supersede the regulations cited in para 1."
            ),
            metadata={"source": "rbi_bbps_master_2024.jpeg", "page": 0},
        ),
        Document(
            page_content=(
                "2. Applicability\n"
                "The provisions of these Directions shall apply to:\n"
                "a. NPCI Bharat Bill Pay Limited (NBBL); and\n"
                "b. All Bharat Bill Payment Operating Units (BBPOUs).\n"
                "4. Definitions: BOU, COU, Biller Aggregator, Sponsor bank, Technology Service Providers (TSP)."
            ),
            metadata={"source": "rbi_bbps_master_2024.jpeg", "page": 1},
        ),
    ]
    pa_pg_stamped_page = Document(
        page_content=(
            "RESERVE BANK OF INDIA\n"
            "RBI/DPSS/2019-20/174\n"
            "DPSS.CO.PD.No.1810/02.14.008/2019-20\n"
            "March 17, 2020\n"
            "(Updated as on November 17, 2020)\n"
            "All Payment System Providers and System Participants\n"
            "Madam / Sir,\n"
            "Guidelines on Regulation of Payment Aggregators and Payment Gateways\n"
            "This has reference to Reserve Bank of India (RBI) circular DPSS.CO.PD.No.1102/02.14.08/2009-10 dated November 24, 2009.\n"
            "Superseded by CO.DPSS.POLC.No.S-633/02-14-008/2025-26 dated September 15, 2025\n"
            "2. Applicability: The guidelines shall be applicable to PAs. Not applicable to Cash on Delivery (CoD) e-commerce model."
        ),
        metadata={"source": "pa_pg_guidelines_2020.jpeg", "page": 0},
    )

    registry = update_registry_from_raw_documents(bbps_master_pages + [pa_pg_stamped_page])

    master_entry = registry["rbi_bbps_master_2024.jpeg"]
    assert master_entry["circular_ref"] == "RBI/DPSS/2023-24/111"
    assert "CO.DPSS.POLC.No.S1114/02-27-020/2023-2024" in master_entry["all_header_refs"]
    assert master_entry["circular_date"] == "2024-02-29"
    assert master_entry["effective_date"] == "2024-04-01"
    assert "Bharat Bill Payment System" in master_entry["subject"]
    assert master_entry["status"] == "Active"
    assert "Sponsor Banks" in master_entry["applicable_entities"]
    assert "Technology Service Providers (TSPs)" in master_entry["applicable_entities"]

    pa_entry = registry["pa_pg_guidelines_2020.jpeg"]
    assert pa_entry["circular_ref"] == "RBI/DPSS/2019-20/174"
    assert pa_entry["circular_date"] == "2020-03-17"
    assert pa_entry["status"] == "Superseded"
    assert "CO.DPSS.POLC.No.S-633/02-14-008/2025-26" in pa_entry["superseded_by"]


def test_chroma_metadata_sanitization_and_bare_filename_save(tmp_path, monkeypatch):
    dirty_meta = {
        "source": "cir.pdf",
        "page": 0,
        "none_val": None,
        "list_val": ["COU", None, "BOU"],
        "dict_val": {"nested": 1},
        "flag": True,
    }
    clean = sanitize_chroma_metadata(dirty_meta)
    assert "none_val" not in clean
    assert clean["list_val"] == "COU|BOU"
    assert isinstance(clean["dict_val"], str)
    assert clean["flag"] is True

    # Ensure save_circular_registry works with a bare filename (no parent dir)
    monkeypatch.chdir(tmp_path)
    save_circular_registry({"cir.pdf": {"status": "Active"}}, "bare_registry.json")
    assert os.path.exists(tmp_path / "bare_registry.json")


def test_page_normalization_for_ocr_pdf_csv_and_excel():
    ocr_doc = Document(page_content="Scanned text", metadata={"source": "scan.png", "page": 1, "type": "ocr_page"})
    pdf_doc = Document(page_content="Native text", metadata={"source": "native.pdf", "page": 0, "type": "pdf_text"})
    csv_doc = Document(page_content="Col: Val", metadata={"source": "data.csv", "row": 0})
    xls_doc = Document(page_content="[Row 1] Col: Val", metadata={"source": "data.xlsx", "row_start": 1, "row_end": 10, "type": "excel_row_group"})

    assert normalize_display_page(ocr_doc) == "1"
    assert normalize_display_page(pdf_doc) == "1"
    assert normalize_display_page(csv_doc) == "Row 1"
    assert normalize_display_page(xls_doc) == "Rows 1-10"

    assert "Page Row" not in format_doc_citation_tag(csv_doc, {})
    assert "Row 1]" in format_doc_citation_tag(csv_doc, {})
    assert "Rows 1-10]" in format_doc_citation_tag(xls_doc, {})

    # 1-page OCR image should report max_page_seen == 1, not 2
    ocr_entry = extract_circular_metadata("scan.png", [ocr_doc])
    assert ocr_entry["max_page_seen"] == 1


def test_gemma4_and_deepseek_thinking_variants():
    t1, a1 = strip_thinking_blocks("<|channel>thought\nChecking RBI clauses\n<|channel>model\nFinal RBI answer.")
    assert t1 == "Checking RBI clauses"
    assert a1 == "Final RBI answer."

    t2, a2 = strip_thinking_blocks("<|channel>thought\nReasoning step<|channel>answerClean output")
    assert t2 == "Reasoning step"
    assert a2 == "Clean output"

    t3, a3 = strip_thinking_blocks("<|think|>Internal check</|think|>Visible text")
    assert t3 == "Internal check"
    assert a3 == "Visible text"


def test_generic_compare_auto_pairs_dated_circulars():
    docs = [
        Document(
            page_content="NPCI/2024-25/BBPS/001\n12th April 2024\nSubject: Dispute TAT Rules\nTAT is T+5 days.",
            metadata={"source": "dispute_2024.pdf", "page": 0},
        ),
        Document(
            page_content="NPCI/2025-26/BBPS/009\n19th August 2025\nSubject: Revised Dispute TAT\nTAT is T+3 days.",
            metadata={"source": "dispute_2025.pdf", "page": 0},
        ),
    ]
    registry = update_registry_from_raw_documents(docs)
    doc_store = build_document_store_from_raw_docs(docs)
    fake_llm = FakeListChatModel(responses=["Comparison table", "Synthesized comparison"])
    graph = build_bbps_multi_agent_graph(llm_factory=lambda temp: fake_llm, document_store=doc_store)

    res = graph.invoke({
        "raw_query": "Compare the latest circular against the older circular and list all changes.",
        "standalone_query": "Compare the latest circular against the older circular and list all changes.",
        "circular_registry": registry,
        "document_store": doc_store,
        "available_sources": sorted(registry.keys()),
        "agent_trace": [],
    })
    assert res["intent"] == "compare_circulars"
    assert set(res["compare_sources"]) == {"dispute_2024.pdf", "dispute_2025.pdf"}
    assert set(res["retrieved_by_source"].keys()) == {"dispute_2024.pdf", "dispute_2025.pdf"}


def test_context_engineering_lossless_manifest_budgeter_and_graph():
    raw_docs = [
        Document(
            page_content=(
                "NPCI/2024-25/BBPS/004\n10th May 2024\nTo All Operating Units\n"
                "Subject: Customer Mobile Number Capture\n"
                "COUs may pass fallback mobile number 9999999999."
            ),
            metadata={"source": "cir_old_2024.pdf", "page": 0, "type": "pdf_text"},
        ),
        Document(
            page_content=(
                "NPCI/2025-26/BBPS/010\n17th October 2025\nTo All Operating Units\n"
                "Subject: Accurate Customer Mobile Numbers\n"
                "In supersession of NPCI/2024-25/BBPS/004, COUs must pass valid customer mobile numbers."
            ),
            metadata={"source": "cir_new_2025.pdf", "page": 0, "type": "pdf_text"},
        ),
    ]
    registry = update_registry_from_raw_documents(raw_docs)
    doc_store = build_document_store_from_raw_docs(raw_docs)

    assert set(doc_store.keys()) == {"cir_old_2024.pdf", "cir_new_2025.pdf"}
    manifest = build_circular_manifest(doc_store, registry)
    assert "<circular_manifest total_documents=\"2\">" in manifest
    assert "SupersededBy: cir_new_2025.pdf" in manifest

    selected, strategy, alerts = plan_context_selection(
        query="What changed in mobile number capture?",
        doc_store=doc_store,
        registry=registry,
        resolved_sources=["cir_old_2024.pdf"],
        compare_sources=[],
    )
    assert strategy == "scoped_full_context"
    # Supersession auto-expansion pulled the superseding circular into context
    assert set(selected) == {"cir_old_2024.pdf", "cir_new_2025.pdf"}
    assert len(alerts) == 1

    assembled = assemble_engineered_context(
        query="What changed in mobile number capture?",
        selected_sources=selected,
        doc_store=doc_store,
        registry=registry,
    )
    assert assembled["mode_by_source"]["cir_old_2024.pdf"] == "full_document"
    assert assembled["mode_by_source"]["cir_new_2025.pdf"] == "full_document"
    assert "9999999999" in assembled["context_text"]

    # End-to-end LangGraph Context Engineering run (no vectorstore!)
    fake_llm = FakeListChatModel(
        responses=["NPCI/2025-26/BBPS/010 supersedes NPCI/2024-25/BBPS/004 [NPCI/2025-26/BBPS/010 | Page 1]."]
    )
    graph = build_bbps_multi_agent_graph(
        llm_factory=lambda temp: fake_llm,
        document_store=doc_store,
    )
    res = graph.invoke({
        "raw_query": "Is fallback mobile 9999999999 still allowed?",
        "standalone_query": "Is fallback mobile 9999999999 still allowed?",
        "circular_registry": registry,
        "document_store": doc_store,
        "available_sources": sorted(doc_store.keys()),
        "agent_trace": [],
    })
    assert "Context Engineering Planner & Budgeter" in [s["agent"] for s in res["agent_trace"]]
    assert "Supersession / Amendment Alert" in res["final_answer"]
    assert res["context_telemetry"]["mode"] == "context_engineering"


def test_context_engineering_section_zoom_respects_budget():
    # Create a large 12-page manual that exceeds a tight 2,500-char budget
    big_docs = [
        Document(
            page_content=f"Page {i+1} heading\n" + (f"Detailed BBPS settlement and reconciliation clause on page {i+1}. " * 12),
            metadata={"source": "manual.pdf", "page": i, "type": "pdf_text"},
        )
        for i in range(12)
    ]
    registry = update_registry_from_raw_documents(big_docs)
    doc_store = build_document_store_from_raw_docs(big_docs)
    assembled = assemble_engineered_context(
        query="settlement reconciliation clause",
        selected_sources=["manual.pdf"],
        doc_store=doc_store,
        registry=registry,
        max_context_chars=2500,
    )
    assert assembled["mode_by_source"]["manual.pdf"] == "section_zoom"
    assert "Omitted Pages Outline" in assembled["context_text"]
    assert len(assembled["docs_by_source"]["manual.pdf"]) < 12
    assert assembled["manifest_xml"]
    assert "<document source=\"manual.pdf\"" in assembled["documents_context"]


def test_section_zoom_neighbor_expansion_and_manifest_router():
    # Page 5 contains keyword 'reconciliation', Page 6 has continuation without keyword
    pages = [
        Document(
            page_content=f"Cover/General text page {i+1}. " * 15,
            metadata={"source": "big_manual.pdf", "page": i, "type": "pdf_text"},
        )
        for i in range(8)
    ]
    pages[4] = Document(
        page_content="Clause 5: BBPS reconciliation window details. " * 10,
        metadata={"source": "big_manual.pdf", "page": 4, "type": "pdf_text"},
    )
    pages[5] = Document(
        page_content="Continuation of Clause 5 table: T+1 payout schedule.",
        metadata={"source": "big_manual.pdf", "page": 5, "type": "pdf_text"},
    )
    registry = update_registry_from_raw_documents(pages)
    doc_store = build_document_store_from_raw_docs(pages)
    assembled = assemble_engineered_context(
        query="reconciliation",
        selected_sources=["big_manual.pdf"],
        doc_store=doc_store,
        registry=registry,
        max_context_chars=2400,
    )
    selected_pages = {d.metadata["page"] + 1 for d in assembled["docs_by_source"]["big_manual.pdf"]}
    # Page 5 matched, and Page 6 (continuation) was pulled in by +/-1 neighbor expansion!
    assert 5 in selected_pages
    assert 6 in selected_pages

    # Verify manifest_router_fn triggers when library exceeds tight budget
    multi_docs = [
        Document(page_content=f"Doc {i} content " * 40, metadata={"source": f"doc_{i}.pdf", "page": 0})
        for i in range(5)
    ]
    m_reg = update_registry_from_raw_documents(multi_docs)
    m_store = build_document_store_from_raw_docs(multi_docs)
    router_called = []

    def _fake_router(q, m_xml, avail):
        router_called.append(avail)
        return ["doc_3.pdf"]

    selected, strat, _ = plan_context_selection(
        query="synonym query",
        doc_store=m_store,
        registry=m_reg,
        resolved_sources=[],
        compare_sources=[],
        max_context_chars=800,
        manifest_router_fn=_fake_router,
    )
    assert router_called
    assert strat == "manifest_llm_routed_context"
    assert "doc_3.pdf" in selected


def test_fastapi_auth_and_library_endpoints():
    from fastapi.testclient import TestClient
    import api_server

    client = TestClient(api_server.app)
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["engine"] == "context_engineering"

    # Unauthenticated library access must fail with 401
    r_unauth = client.get("/api/libraries")
    assert r_unauth.status_code == 401

    # Valid bearer token lists only that user's libraries
    token = api_server._create_token("admin1")
    r_libs = client.get("/api/libraries", headers={"Authorization": f"Bearer {token}"})
    assert r_libs.status_code == 200
    assert "vision_kb" in r_libs.json()["libraries"]


def test_synthesizer_receives_recent_chat_history():
    from langchain_core.messages import AIMessage, HumanMessage

    captured = {}

    class _CaptureLLM(FakeListChatModel):
        def invoke(self, input_val, config=None, **kwargs):
            captured["messages"] = input_val.to_messages() if hasattr(input_val, "to_messages") else []
            return super().invoke(input_val, config=config, **kwargs)

    docs = [
        Document(
            page_content="Circular NPCI/2025-26/BBPS/010 dated 10 May 2025: Minimum net worth is Rs 15 crore.",
            metadata={"source": "NPCI_2025_010.pdf", "page": 0},
        )
    ]
    reg = update_registry_from_raw_documents(docs)
    doc_store = build_document_store_from_raw_docs(docs)
    graph = build_bbps_multi_agent_graph(
        llm_factory=lambda t: _CaptureLLM(responses=[
            "Point 2 requires Rs 25 crore by the end of the third financial year [NPCI/2025-26/BBPS/010 | Page 1]."
        ]),
        document_store=doc_store,
    )
    history = [
        HumanMessage(content=f"Q{i}") if i % 2 == 0 else AIMessage(content=f"A{i}")
        for i in range(10)
    ]
    res = graph.invoke({
        "raw_query": "Expand on point 2",
        "standalone_query": "Expand on point 2 regarding net worth",
        "chat_history": history,
        "circular_registry": reg,
        "document_store": doc_store,
        "available_sources": ["NPCI_2025_010.pdf"],
    })
    assert "Rs 25 crore" in res["final_answer"]
    msg_contents = [getattr(m, "content", "") for m in captured.get("messages", [])]
    # Only last 6 history messages (indices 4..9) should be passed, not Q0..A3
    assert "Q0" not in msg_contents
    assert "A9" in msg_contents


def test_response_style_concise_vs_elaborate():
    from ingestion_service import get_response_style_instruction

    concise = get_response_style_instruction("What is the minimum net worth for a non-bank PA?")
    assert "direct and concise" in concise.lower()

    elaborate = get_response_style_instruction("Explain how net worth is calculated for a non-bank PA.")
    assert "thorough" in elaborate.lower()

    yes_no = get_response_style_instruction("Is a bank required to apply for PA authorization?")
    assert "yes" in yes_no.lower() and "no" in yes_no.lower()


def test_per_kb_recent_chats_persistence_and_endpoints(tmp_path):
    from fastapi.testclient import TestClient
    import api_server

    client = TestClient(api_server.app)
    token = api_server._create_token("chat_test_user")
    headers = {"Authorization": f"Bearer {token}"}

    paths_a = api_server._user_paths("chat_test_user", "kb_alpha")
    paths_b = api_server._user_paths("chat_test_user", "kb_beta")
    try:
        cid, title = api_server._upsert_chat_turn(
            paths_a["chats"],
            "kb_alpha",
            None,
            "What is the minimum net worth for a PA?",
            {"answer": "Rs 15 crore at application.", "citations": [], "execution_time_seconds": 1.2},
        )
        assert title.startswith("What is the minimum net worth")

        # Follow-up turn appends to the same chat_id
        cid2, _ = api_server._upsert_chat_turn(
            paths_a["chats"],
            "kb_alpha",
            cid,
            "And by the third year?",
            {"answer": "Rs 25 crore.", "citations": [], "execution_time_seconds": 0.9},
        )
        assert cid2 == cid

        # kb_alpha lists the chat; kb_beta is isolated
        r_a = client.get("/api/libraries/kb_alpha/chats", headers=headers)
        assert r_a.status_code == 200
        assert len(r_a.json()["chats"]) == 1
        assert r_a.json()["chats"][0]["message_count"] == 4

        # Search by word inside assistant reply ("crore") and out-of-order multi-word ("crore minimum")
        r_search = client.get("/api/libraries/kb_alpha/chats?q=crore", headers=headers)
        assert r_search.status_code == 200
        assert len(r_search.json()["chats"]) == 1
        assert "crore" in r_search.json()["chats"][0]["match_snippet"].lower()

        r_multi = client.get("/api/libraries/kb_alpha/chats?q=crore+minimum", headers=headers)
        assert r_multi.status_code == 200
        assert len(r_multi.json()["chats"]) == 1

        r_miss = client.get("/api/libraries/kb_alpha/chats?q=nonexistentword", headers=headers)
        assert r_miss.status_code == 200
        assert r_miss.json()["chats"] == []

        r_b = client.get("/api/libraries/kb_beta/chats", headers=headers)
        assert r_b.status_code == 200
        assert r_b.json()["chats"] == []

        r_get = client.get(f"/api/libraries/kb_alpha/chats/{cid}", headers=headers)
        assert r_get.status_code == 200
        assert len(r_get.json()["chat"]["messages"]) == 4

        r_del = client.delete(f"/api/libraries/kb_alpha/chats/{cid}", headers=headers)
        assert r_del.status_code == 200
        assert client.get("/api/libraries/kb_alpha/chats", headers=headers).json()["chats"] == []
    finally:
        for p in (paths_a["user_dir"], paths_b["user_dir"]):
            if os.path.exists(p):
                import shutil
                shutil.rmtree(p, ignore_errors=True)


def test_used_sources_trailer_filters_citations_and_document_detail_endpoint():
    from fastapi.testclient import TestClient
    import api_server
    from context_engine import save_document_store
    from circular_registry import save_circular_registry

    docs = [
        Document(
            page_content="Circular NPCI/2025-26/BBPS/010 dated 10 May 2025\n# Settlement Rules\nSettlement runs T+1.",
            metadata={"source": "settlement_010.pdf", "page": 0},
        ),
        Document(
            page_content="Circular RBI/2025-26/141 dated 15 Sep 2025\n# Net Worth\nMinimum PA net worth is Rs 15 crore.",
            metadata={"source": "pa_141.pdf", "page": 0},
        ),
    ]
    reg = update_registry_from_raw_documents(docs)
    doc_store = build_document_store_from_raw_docs(docs)

    fake_llm = FakeListChatModel(
        responses=[
            'Minimum PA net worth is Rs 15 crore at application.\nUSED_SOURCES: ["pa_141.pdf"]'
        ]
    )
    graph = build_bbps_multi_agent_graph(llm_factory=lambda t: fake_llm, document_store=doc_store)
    out = graph.invoke({
        "raw_query": "What is the minimum PA net worth?",
        "standalone_query": "What is the minimum PA net worth?",
        "circular_registry": reg,
        "document_store": doc_store,
        "available_sources": ["settlement_010.pdf", "pa_141.pdf"],
    })
    assert "USED_SOURCES" not in out["final_answer"]
    assert [c["source"] for c in out["citations"]] == ["pa_141.pdf"]

    # Also test document detail endpoint & empty message guard
    client = TestClient(api_server.app)
    token = api_server._create_token("doc_detail_user")
    headers = {"Authorization": f"Bearer {token}"}
    paths = api_server._user_paths("doc_detail_user", "test_kb")
    try:
        save_document_store(doc_store, paths["doc_store"])
        save_circular_registry(reg, paths["registry"])

        r_lib = client.get("/api/libraries/test_kb", headers=headers)
        assert r_lib.status_code == 200
        srcs = r_lib.json()["sources"]
        assert len(srcs) == 2
        assert "headings_preview" in srcs[0]
        assert "applicable_internal_teams" in srcs[0]

        r_doc = client.get("/api/libraries/test_kb/documents/pa_141.pdf", headers=headers)
        assert r_doc.status_code == 200
        assert r_doc.json()["total_pages"] == 1
        assert "Rs 15 crore" in r_doc.json()["pages"][0]["content"]

        r_empty = client.post(
            "/api/chat",
            headers=headers,
            json={"kb_name": "test_kb", "message": "   "},
        )
        assert r_empty.status_code == 400
    finally:
        if os.path.exists(paths["user_dir"]):
            import shutil
            shutil.rmtree(paths["user_dir"], ignore_errors=True)









