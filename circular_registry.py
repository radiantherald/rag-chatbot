import json
import os
import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple


# --- Canonical BBPS Entities & Internal Teams ---

BBPS_ENTITY_PATTERNS: Dict[str, List[str]] = {
    "COU (Customer Operating Unit)": [
        r"\bCOU\b",
        r"\bCOUs\b",
        r"customer operating unit",
        r"bbpou[\s-]*c\b",
    ],
    "BOU (Biller Operating Unit)": [
        r"\bBOU\b",
        r"\bBOUs\b",
        r"biller operating unit",
        r"bbpou[\s-]*b\b",
    ],
    "All Operating Units (OUs)": [
        r"all operating units",
        r"\boperating units\b",
        r"\bBBPOU\b",
        r"\bBBPOUs\b",
        r"\bOUs\b",
    ],
    "Billers": [
        r"\bbiller\b",
        r"\bbillers\b",
        r"biller category",
        r"biller onboarding",
    ],
    "Biller Aggregators": [
        r"biller aggregator",
        r"biller aggregators",
    ],
    "Agent Institutions (AIs)": [
        r"agent institution",
        r"\bAIs\b",
        r"bbps agent",
        r"physical agent",
    ],
    "Sponsor Banks": [
        r"sponsor bank",
        r"scheduled commercial bank",
    ],
    "Technology Service Providers (TSPs)": [
        r"technology service provider",
        r"\bTSPs?\b",
    ],
    "Payment Aggregators & Gateways (PAs/PGs)": [
        r"payment aggregator",
        r"payment gateway",
        r"\bPAs\b",
        r"\bPGs\b",
    ],
    "NPCI / NBBL Central Unit": [
        r"\bNBBL\b",
        r"\bNPCI\b",
        r"\bBBPCU\b",
        r"central unit",
    ],
}

BILLER_CATEGORY_PATTERNS: Dict[str, List[str]] = {
    "Electricity Billers": [r"\belectricity\b", r"\bdiscom\b"],
    "Telecom & Broadband Billers": [r"\btelecom\b", r"\bbroadband\b", r"\bmobile postpaid\b", r"\bmobile prepaid\b", r"\blandline\b"],
    "Gas & LPG Billers": [r"\bpiped gas\b", r"\blpg\b", r"\bgas\b"],
    "Water Billers": [r"\bwater\b"],
    "DTH & Cable Billers": [r"\bdth\b", r"\bcable tv\b", r"\bcable\b"],
    "FASTag & Transit Billers": [r"\bfastag\b", r"\bncmc\b", r"\bmetro\b", r"\btoll\b"],
    "Credit Card & Loan Repayment Billers": [r"\bcredit card\b", r"\bloan repayment\b", r"\bemi\b", r"\bmicrofinance\b", r"\bnbfc\b"],
    "Insurance Billers": [r"\binsurance\b", r"\bpremium\b"],
    "Education & Municipal Billers": [r"\beducation\b", r"\bmunicipal\b", r"\btax\b", r"\bhousing society\b"],
    "B2B / Recurring Billers": [r"\bb2b\b", r"\brecurring deposit\b", r"\bsubscription\b"],
}

INTERNAL_TEAM_PATTERNS: Dict[str, List[str]] = {
    "Compliance & Regulatory": [
        r"\bcompliance\b",
        r"\bmandatorily\b",
        r"\bmandated\b",
        r"\bregulatory\b",
        r"\baudit\b",
        r"\brbi\b",
        r"\bdirective\b",
        r"\badherence\b",
        r"\bcircular\b",
    ],
    "Technology & API Engineering": [
        r"\bapi\b",
        r"\bxsd\b",
        r"\bxml\b",
        r"\bjson\b",
        r"\bspecification\b",
        r"\bfield\b",
        r"\bpayload\b",
        r"\bschema\b",
        r"\bencryption\b",
        r"\btimeout\b",
        r"\bcertification\b",
        r"\bintegration\b",
        r"\bswitch\b",
        r"\bmobile number\b",
        r"\btag\b",
    ],
    "Operations & Settlement": [
        r"\bsettlement\b",
        r"\breconciliation\b",
        r"\brecon\b",
        r"\bclearing\b",
        r"\bpayout\b",
        r"\bfloat\b",
        r"\bt\+1\b",
        r"\bt\+2\b",
        r"\bcut[\s-]*off\b",
        r"\bbatch\b",
        r"\boperations\b",
        r"\brefund\b",
    ],
    "Risk, Fraud & InfoSec": [
        r"\bfraud\b",
        r"\brisk\b",
        r"\btraceability\b",
        r"\binfosec\b",
        r"\bcyber\b",
        r"\bsecurity\b",
        r"\bkyc\b",
        r"\baml\b",
        r"\bsuspicious\b",
        r"\bvalidation\b",
    ],
    "Dispute & Grievance Redressal": [
        r"\bdispute\b",
        r"\bgrievance\b",
        r"\bcomplaint\b",
        r"\bchargeback\b",
        r"\bodr\b",
        r"\btat\b",
        r"\bturnaround\b",
        r"\bcustomer service\b",
        r"\bescalation\b",
    ],
    "Product & Onboarding": [
        r"\bonboarding\b",
        r"\bcategory\b",
        r"\bcustomer journey\b",
        r"\buser experience\b",
        r"\bui\b",
        r"\blogo\b",
        r"\bbranding\b",
        r"\bproduct\b",
        r"\blaunch\b",
    ],
    "Legal & Commercial": [
        r"\bpenalty\b",
        r"\bpenalties\b",
        r"\bsla\b",
        r"\binterchange\b",
        r"\bfee\b",
        r"\bfees\b",
        r"\bpricing\b",
        r"\bagreement\b",
        r"\blegal\b",
    ],
}

ALL_KNOWN_TEAMS_AND_ENTITIES: List[str] = (
    list(BBPS_ENTITY_PATTERNS.keys())
    + list(INTERNAL_TEAM_PATTERNS.keys())
    + list(BILLER_CATEGORY_PATTERNS.keys())
)

MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

CIRCULAR_REF_REGEX = re.compile(
    r"\b("
    r"(?:NPCI|NBBL|RBI|BBPS)(?:/[A-Za-z0-9._-]+){2,6}"
    r"|(?:CO\.DPSS|DPSS\.CO|DBOD|DOR|FED|DNBS)(?:\.[A-Za-z0-9-]+){1,5}(?:/[A-Za-z0-9._-]+){2,5}"
    r")\b",
    re.IGNORECASE,
)

VERSION_REGEX = re.compile(
    r"(?:^|[^a-zA-Z0-9])(?:Version|Ver\.?|v)\s*(\d+(?:\.\d+)?)(?=$|[^a-zA-Z0-9])",
    re.IGNORECASE,
)


def normalize_circular_ref(ref: str) -> str:
    """Normalizes a circular reference code for reliable matching."""
    if not ref:
        return ""
    cleaned = re.sub(r"\s+", "", ref.strip())
    return cleaned.upper()


def parse_date_string(raw_text: str) -> Tuple[str, str]:
    """
    Parses common Indian/official circular date formats into (ISO YYYY-MM-DD, raw_match).
    Returns ("", "") if no valid date is found.
    """
    if not raw_text:
        return "", ""

    # 1. e.g., 17th October 2025 / 17 October, 2025
    m = re.search(
        r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]+),?\s+(20\d{2}|19\d{2})\b",
        raw_text,
        re.IGNORECASE,
    )
    if m:
        day = int(m.group(1))
        month_name = m.group(2).lower()
        year = int(m.group(3))
        if month_name in MONTH_MAP and 1 <= day <= 31:
            try:
                dt = datetime(year, MONTH_MAP[month_name], day)
                return dt.strftime("%Y-%m-%d"), m.group(0).strip()
            except ValueError:
                pass

    # 2. e.g., October 17, 2025
    m = re.search(
        r"\b([A-Za-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(20\d{2}|19\d{2})\b",
        raw_text,
        re.IGNORECASE,
    )
    if m:
        month_name = m.group(1).lower()
        day = int(m.group(2))
        year = int(m.group(3))
        if month_name in MONTH_MAP and 1 <= day <= 31:
            try:
                dt = datetime(year, MONTH_MAP[month_name], day)
                return dt.strftime("%Y-%m-%d"), m.group(0).strip()
            except ValueError:
                pass

    # 3. e.g., 17-10-2025 or 17/10/2025 or 17.10.2025
    m = re.search(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](20\d{2})\b", raw_text)
    if m:
        day, month, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= month <= 12 and 1 <= day <= 31:
            try:
                dt = datetime(year, month, day)
                return dt.strftime("%Y-%m-%d"), m.group(0).strip()
            except ValueError:
                pass

    # 4. ISO 2025-10-17
    m = re.search(r"\b(20\d{2})[-/](\d{1,2})[-/](\d{1,2})\b", raw_text)
    if m:
        year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= month <= 12 and 1 <= day <= 31:
            try:
                dt = datetime(year, month, day)
                return dt.strftime("%Y-%m-%d"), m.group(0).strip()
            except ValueError:
                pass

    # 5. Month Year e.g., November 2025
    m = re.search(r"\b([A-Za-z]+)\s+(20\d{2})\b", raw_text, re.IGNORECASE)
    if m:
        month_name = m.group(1).lower()
        year = int(m.group(2))
        if month_name in MONTH_MAP:
            dt = datetime(year, MONTH_MAP[month_name], 1)
            return dt.strftime("%Y-%m-%d"), m.group(0).strip()

    return "", ""


def _extract_subject(text: str, source_name: str) -> str:
    """Extracts the Subject/Title from circular header text."""
    if not text:
        return os.path.splitext(source_name)[0]

    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines()]
    for idx, line in enumerate(lines[:50]):
        m = re.match(r"^(?:Subject|Sub)\s*[:\-]\s*(.+)$", line, re.IGNORECASE)
        if m:
            subject_parts = [m.group(1).strip()]
            # Capture wrapped subject lines up to empty line or body start
            for nxt in lines[idx + 1 : idx + 4]:
                if not nxt:
                    break
                if re.match(r"^(?:Dear|Sir|Madam|1\.|It has been|With reference|Reference)", nxt, re.IGNORECASE):
                    break
                if len(nxt) > 120:
                    break
                subject_parts.append(nxt)
            return " ".join(subject_parts).strip()

    # Handle RBI / Master Direction / Guidelines format (heading immediately after Dear Sir / Madam / Sir)
    for idx, line in enumerate(lines[:40]):
        if re.match(r"^(?:Dear\s+Sir\s*/\s*Madam|Madam\s*/\s*Sir|Dear\s+Sir|Sir\s*/\s*Madam)[,.]?$", line, re.IGNORECASE):
            for nxt in lines[idx + 1 : idx + 5]:
                if nxt and len(nxt) > 8:
                    return nxt[:200]
        if re.match(r"^(?:Master\s+Direction|Guidelines\s+on)\b", line, re.IGNORECASE):
            title_parts = [line]
            if idx + 1 < len(lines) and lines[idx + 1] and ("Directions" in lines[idx + 1] or "Reserve Bank" in lines[idx + 1]):
                title_parts.append(lines[idx + 1])
            return " ".join(title_parts)[:200]

    # Fallback: look for guideline/specification title on cover page
    non_empty = [
        ln for ln in lines[:20]
        if ln
        and not re.match(r"^p\s*a\s*g\s*e\s*\d+", ln, re.IGNORECASE)
        and "©" not in ln
        and len(ln) > 6
    ]
    if non_empty:
        return " — ".join(non_empty[:2])[:180]
    return os.path.splitext(source_name)[0]


def _extract_addressed_to(text: str) -> str:
    """Extracts the 'To' recipient block from an official circular."""
    if not text:
        return ""
    m = re.search(
        r"(?:^|\n)\s*To\s*,?\s*\n(.*?)(?=\n\s*(?:Dear\s+Sir|Subject\s*:|Sub\s*:))",
        text[:2500],
        re.IGNORECASE | re.DOTALL,
    )
    if m:
        block = re.sub(r"\s+", " ", m.group(1)).strip()
        return block[:300]
    return ""


def _match_patterns(text: str, pattern_map: Dict[str, List[str]]) -> List[str]:
    matched = []
    for label, patterns in pattern_map.items():
        if any(re.search(pat, text, re.IGNORECASE) for pat in patterns):
            matched.append(label)
    return matched


def _extract_supersession_and_references(
    full_text: str,
    self_ref_norm: str,
) -> Tuple[List[str], List[Dict[str, str]]]:
    """
    Extracts referenced circular IDs and explicit supersession / amendment / continuation signals.
    """
    all_refs_raw = CIRCULAR_REF_REGEX.findall(full_text or "")
    referenced_circulars: List[str] = []
    seen_refs = set()
    for ref in all_refs_raw:
        norm = normalize_circular_ref(ref)
        if norm and norm != self_ref_norm and norm not in seen_refs:
            seen_refs.add(norm)
            referenced_circulars.append(ref.strip())

    signals: List[Dict[str, str]] = []
    action_patterns = [
        ("superseded_by", r"(?:superseded\s+by|has\s+been\s+superseded\s+by|stands\s+superseded\s+by)"),
        ("supersedes", r"(?:in\s+supersession\s+of|shall\s+supersede|supersedes?|replaces?\s+circular)"),
        ("amends", r"(?:in\s+partial\s+modification\s+of|partially\s+modif(?:y|ies)|amends?|amendment\s+to|modif(?:y|ies)\s+circular)"),
        ("in_continuation_of", r"(?:in\s+continuation\s+of|reference\s+is\s+invited\s+to|this\s+has\s+reference\s+to|read\s+with|refer\s+to\s+circular)"),
    ]

    # Split into sentences/lines around matches to extract nearby target refs
    sentences = re.split(r"(?<=[.!?])\s+|\n+", full_text or "")
    for sent in sentences:
        clean_sent = re.sub(r"\s+", " ", sent).strip()
        if len(clean_sent) < 12:
            continue
        for action, pat in action_patterns:
            if re.search(pat, clean_sent, re.IGNORECASE):
                targets = [
                    r for r in CIRCULAR_REF_REGEX.findall(clean_sent)
                    if normalize_circular_ref(r) != self_ref_norm
                ]
                # Also look for versioned document names or dated circular mentions
                date_iso, date_raw = parse_date_string(clean_sent)
                if not targets and date_raw:
                    targets = [f"dated {date_raw}"]
                elif targets and date_raw and action == "superseded_by":
                    targets = [f"{', '.join(targets)} dated {date_raw}"]
                signals.append({
                    "action": action,
                    "target_ref": ", ".join(targets) if targets else "",
                    "snippet": clean_sent[:320],
                })
                break

    return referenced_circulars, signals


def _infer_doc_type(source_name: str, header_text: str, circular_ref: str) -> str:
    combined = f"{source_name} {header_text[:1200]}".lower()
    ext = os.path.splitext(source_name)[1].lower()
    if ext in {".csv", ".xlsx", ".xls"}:
        return "Tabular / Tracker"
    if circular_ref:
        return "Circular"
    if "procedural guidelines" in combined:
        return "Procedural Guidelines"
    if "technical specification" in combined or "api specification" in combined:
        return "Technical Specification"
    if "circular" in combined:
        return "Circular"
    if "principles" in combined or "governance" in combined or "policy" in combined:
        return "Policy / Governance"
    return "Document"


def _infer_doc_family(source_name: str, subject: str) -> Tuple[str, Optional[float]]:
    """
    Detects versioned document families (e.g. 'BBPS Procedural Guidelines' v5.0 vs v6.0)
    so newer versions can be flagged as superseding older versions.
    """
    combined = f"{source_name} {subject}".lower()
    ver_match = VERSION_REGEX.search(combined)
    version_num = None
    if ver_match:
        try:
            version_num = float(ver_match.group(1))
        except ValueError:
            version_num = None

    if "procedural guidelines" in combined and "bbps" in combined:
        return "bbps_procedural_guidelines", version_num
    if "technical specification" in combined and "bbps" in combined:
        return "bbps_technical_specification", version_num
    return "", version_num


def _get_one_based_page(meta: Optional[Dict[str, Any]]) -> Optional[int]:
    """Normalizes 0-indexed native PDF pages and 1-indexed OCR/VLM/image pages to 1-based."""
    if not isinstance(meta, dict):
        return None
    raw_page = meta.get("page")
    if raw_page is None:
        return None
    try:
        p = int(raw_page)
    except (ValueError, TypeError):
        return None
    if meta.get("type") in {"ocr_page", "vlm_page", "vlm_image", "image"}:
        return max(1, p)
    return max(1, p + 1)


def extract_circular_metadata(
    source_name: str,
    page_docs: List[Any],
    existing_entry: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Extracts structured BBPS circular/compliance metadata from a document's pages/chunks.
    Preserves manual user overrides when `existing_entry` has `manual_override=True`.
    """
    sorted_docs = sorted(
        page_docs,
        key=lambda d: _get_one_based_page(getattr(d, "metadata", None)) or 0,
    )
    header_text = "\n".join(d.page_content for d in sorted_docs[:2] if getattr(d, "page_content", None))
    full_text = "\n".join(d.page_content for d in sorted_docs if getattr(d, "page_content", None))

    # Circular ref: extract from the top header block (before Dear Sir/Madam / Subject / body)
    top_header_match = re.split(
        r"\n\s*(?:Dear\s+Sir|Madam\s*/\s*Sir|Subject\s*:|Sub\s*:|1\.\s+Short)",
        header_text[:2500],
        maxsplit=1,
        flags=re.IGNORECASE,
    )
    top_header_block = top_header_match[0] if top_header_match else header_text[:500]
    if len(top_header_block) > 600:
        top_header_block = "\n".join(top_header_block.splitlines()[:12])
    ref_matches = CIRCULAR_REF_REGEX.findall(top_header_block)
    if not ref_matches:
        ref_matches = CIRCULAR_REF_REGEX.findall(header_text[:2500])[:1]
    all_header_refs: List[str] = []
    seen_header_norms = set()
    for r in ref_matches:
        rn = normalize_circular_ref(r)
        if rn and rn not in seen_header_norms:
            seen_header_norms.add(rn)
            all_header_refs.append(r.strip())
    circular_ref = all_header_refs[0] if all_header_refs else ""
    self_ref_norm = normalize_circular_ref(circular_ref)

    # Date: prefer header_text first, then filename
    circular_date, circular_date_raw = parse_date_string(header_text[:2500])
    if not circular_date:
        circular_date, circular_date_raw = parse_date_string(source_name)

    # Effective / compliance deadline extraction
    effective_date = ""
    eff_match = re.search(
        r"(?:effective\s+from|w\.e\.f\.?|applicable\s+from|come\s+into\s+effect\s+(?:from|on)|comply\s+(?:by|on\s+or\s+before)|timeline\s*[:\-])\s*([^\n.;]{4,80})",
        full_text,
        re.IGNORECASE,
    )
    if eff_match:
        eff_iso, eff_raw = parse_date_string(eff_match.group(1))
        effective_date = eff_iso or eff_match.group(1).strip()

    subject = _extract_subject(header_text, source_name)
    addressed_to = _extract_addressed_to(header_text)
    doc_type = _infer_doc_type(source_name, header_text, circular_ref)
    doc_family, version_num = _infer_doc_family(source_name, subject)

    applicable_entities = _match_patterns(f"{addressed_to}\n{full_text[:12000]}", BBPS_ENTITY_PATTERNS)
    applicable_biller_categories = _match_patterns(full_text[:12000], BILLER_CATEGORY_PATTERNS)
    applicable_internal_teams = _match_patterns(full_text[:12000], INTERNAL_TEAM_PATTERNS)

    # Distinguish primary addressed entities from incidental mentions
    primary_entities = _match_patterns(addressed_to or header_text[:1500], BBPS_ENTITY_PATTERNS)
    if not primary_entities:
        primary_entities = applicable_entities[:3]

    referenced_circulars, supersession_signals = _extract_supersession_and_references(
        full_text, self_ref_norm
    )

    page_numbers = []
    for d in sorted_docs:
        p1 = _get_one_based_page(getattr(d, "metadata", None))
        if p1 is not None:
            page_numbers.append(p1)

    entry: Dict[str, Any] = {
        "source": source_name,
        "circular_ref": circular_ref,
        "circular_ref_norm": self_ref_norm,
        "all_header_refs": all_header_refs,
        "circular_date": circular_date,
        "circular_date_raw": circular_date_raw,
        "effective_date": effective_date,
        "subject": subject,
        "addressed_to": addressed_to,
        "doc_type": doc_type,
        "doc_family": doc_family,
        "version_num": version_num,
        "primary_entities": primary_entities,
        "applicable_entities": applicable_entities,
        "applicable_biller_categories": applicable_biller_categories,
        "applicable_internal_teams": applicable_internal_teams,
        "referenced_circulars": referenced_circulars,
        "supersession_signals": supersession_signals,
        "chunk_or_page_count": len(sorted_docs),
        "max_page_seen": max(page_numbers) if page_numbers else len(sorted_docs),
        "status": "Active",
        "superseded_by": "",
        "amended_by": [],
        "supersedes_sources": [],
        "related_circulars": [],
        "manual_override": False,
        "notes": "",
        "updated_at": datetime.now().astimezone().isoformat(),
    }

    if existing_entry and existing_entry.get("manual_override"):
        for key in (
            "status",
            "superseded_by",
            "amended_by",
            "applicable_entities",
            "applicable_internal_teams",
            "circular_ref",
            "circular_date",
            "subject",
            "notes",
            "manual_override",
        ):
            if key in existing_entry:
                entry[key] = existing_entry[key]
        entry["circular_ref_norm"] = normalize_circular_ref(entry.get("circular_ref", ""))

    return entry


def _subject_tokens(text: str) -> set:
    stop = {
        "bbps", "npci", "nbbl", "circular", "regarding", "all", "operating",
        "units", "the", "for", "and", "of", "in", "to", "with", "on", "pdf",
        "docx", "document", "version", "guidelines", "transactions",
    }
    tokens = set(re.findall(r"[a-zA-Z]{3,}", (text or "").lower()))
    return tokens - stop


def resolve_supersessions(registry: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """
    Cross-references all circulars in the registry to detect:
    1. Explicit supersession ('supersedes' / 'in supersession of' target circular ref)
    2. Explicit partial modification / amendment
    3. Newer versions of the same document family (e.g., Procedural Guidelines V5 -> V6)
    4. Topic-similar circulars with different dates (flagged in `related_circulars` for agent verification)
    Respects entries with `manual_override=True`.
    """
    if not registry:
        return registry

    # Reset auto-computed links on non-overridden entries
    for src, entry in registry.items():
        entry["supersedes_sources"] = []
        entry["related_circulars"] = []
        if not entry.get("manual_override"):
            entry["status"] = "Active"
            entry["superseded_by"] = ""
            entry["amended_by"] = []

    ref_to_source: Dict[str, str] = {}
    for src, entry in registry.items():
        norm_ref = entry.get("circular_ref_norm") or normalize_circular_ref(entry.get("circular_ref", ""))
        if norm_ref:
            ref_to_source[norm_ref] = src
    for src, entry in registry.items():
        for raw_r in list(entry.get("all_header_refs") or []):
            norm_ref = normalize_circular_ref(raw_r)
            if norm_ref:
                ref_to_source.setdefault(norm_ref, src)

    # 1. Explicit supersession / amendment / self-stamped 'superseded by' signals
    for newer_src, newer_entry in registry.items():
        for sig in newer_entry.get("supersession_signals", []):
            action = sig.get("action")
            target_raw = sig.get("target_ref", "")
            snippet = sig.get("snippet", "")

            # Self-contained watermark/stamp: "Superseded by <ref> dated <date>"
            if action == "superseded_by":
                if not newer_entry.get("manual_override"):
                    newer_entry["status"] = "Superseded"
                    matched_sup_src = None
                    for candidate_ref in re.findall(r"[A-Za-z0-9._/-]+", target_raw):
                        cand_norm = normalize_circular_ref(candidate_ref)
                        if cand_norm in ref_to_source and ref_to_source[cand_norm] != newer_src:
                            matched_sup_src = ref_to_source[cand_norm]
                            break
                    if matched_sup_src:
                        newer_entry["superseded_by"] = matched_sup_src
                        if newer_src not in registry[matched_sup_src]["supersedes_sources"]:
                            registry[matched_sup_src]["supersedes_sources"].append(newer_src)
                        if matched_sup_src not in newer_entry["related_circulars"]:
                            newer_entry["related_circulars"].append(matched_sup_src)
                    else:
                        newer_entry["superseded_by"] = target_raw or snippet[:120]
                continue

            for candidate_ref in re.findall(r"[A-Za-z0-9._/-]+", target_raw):
                target_norm = normalize_circular_ref(candidate_ref)
                older_src = ref_to_source.get(target_norm)
                if older_src and older_src != newer_src:
                    older_entry = registry[older_src]
                    if newer_src not in older_entry["related_circulars"]:
                        older_entry["related_circulars"].append(newer_src)
                    if older_src not in newer_entry["related_circulars"]:
                        newer_entry["related_circulars"].append(older_src)

                    if action == "supersedes":
                        if older_src not in newer_entry["supersedes_sources"]:
                            newer_entry["supersedes_sources"].append(older_src)
                        if not older_entry.get("manual_override"):
                            older_entry["status"] = "Superseded"
                            older_entry["superseded_by"] = newer_src
                    elif action == "amends":
                        if not older_entry.get("manual_override"):
                            if older_entry["status"] != "Superseded":
                                older_entry["status"] = "Amended"
                            if newer_src not in older_entry["amended_by"]:
                                older_entry["amended_by"].append(newer_src)

        # Cross-references without explicit supersession
        for ref in newer_entry.get("referenced_circulars", []):
            ref_norm = normalize_circular_ref(ref)
            other_src = ref_to_source.get(ref_norm)
            if other_src and other_src != newer_src:
                if other_src not in newer_entry["related_circulars"]:
                    newer_entry["related_circulars"].append(other_src)
                if newer_src not in registry[other_src]["related_circulars"]:
                    registry[other_src]["related_circulars"].append(newer_src)

    # 2. Versioned document families (e.g., Procedural Guidelines V5 vs V6)
    families: Dict[str, List[Tuple[str, float, str]]] = {}
    for src, entry in registry.items():
        fam = entry.get("doc_family")
        ver = entry.get("version_num")
        if fam and ver is not None:
            families.setdefault(fam, []).append((src, float(ver), entry.get("circular_date", "")))

    for fam, items in families.items():
        if len(items) < 2:
            continue
        items.sort(key=lambda x: (x[1], x[2]))
        latest_src = items[-1][0]
        for older_src, _, _ in items[:-1]:
            older_entry = registry[older_src]
            newer_entry = registry[latest_src]
            if older_src not in newer_entry["supersedes_sources"]:
                newer_entry["supersedes_sources"].append(older_src)
            if older_src not in newer_entry["related_circulars"]:
                newer_entry["related_circulars"].append(older_src)
            if newer_src not in older_entry["related_circulars"]:
                older_entry["related_circulars"].append(newer_src)
            if not older_entry.get("manual_override"):
                older_entry["status"] = "Superseded"
                older_entry["superseded_by"] = latest_src

    # 3. Topic similarity across dated circulars (helps multi-agent detect newer updates)
    sources = list(registry.keys())
    for i in range(len(sources)):
        for j in range(i + 1, len(sources)):
            s1, s2 = sources[i], sources[j]
            e1, e2 = registry[s1], registry[s2]
            t1 = _subject_tokens(e1.get("subject", "") + " " + s1)
            t2 = _subject_tokens(e2.get("subject", "") + " " + s2)
            if not t1 or not t2:
                continue
            jaccard = len(t1 & t2) / max(len(t1 | t2), 1)
            if jaccard >= 0.35 or len(t1 & t2) >= 3:
                if s2 not in e1["related_circulars"]:
                    e1["related_circulars"].append(s2)
                if s1 not in e2["related_circulars"]:
                    e2["related_circulars"].append(s1)

    return registry


def sanitize_chroma_metadata(meta: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Ensures all metadata values are Chroma-compatible primitives (str, int, float, bool)."""
    clean: Dict[str, Any] = {}
    for k, v in (meta or {}).items():
        if v is None:
            continue
        if isinstance(v, (str, int, float, bool)):
            clean[str(k)] = v
        elif isinstance(v, (list, tuple, set)):
            clean[str(k)] = "|".join(str(item) for item in v if item is not None)
        else:
            clean[str(k)] = str(v)
    return clean


def enrich_documents_with_registry(
    documents: List[Any],
    registry: Dict[str, Dict[str, Any]],
) -> List[Any]:
    """
    Attaches primitive Chroma-safe circular metadata fields onto every Document before chunking/embedding.
    """
    for doc in documents:
        meta = dict(getattr(doc, "metadata", {}) or {})
        src = os.path.basename(str(meta.get("source") or "Unknown"))
        meta["source"] = src
        entry = registry.get(src)
        if entry:
            entities = (
                entry.get("applicable_entities", [])
                + entry.get("applicable_internal_teams", [])
                + entry.get("applicable_biller_categories", [])
            )
            meta["circular_ref"] = str(entry.get("circular_ref") or "")
            meta["circular_date"] = str(entry.get("circular_date") or "")
            meta["circular_status"] = str(entry.get("status") or "Active")
            meta["superseded_by"] = str(entry.get("superseded_by") or "")
            meta["doc_type"] = str(entry.get("doc_type") or "Document")
            meta["subject"] = str(entry.get("subject") or "")[:240]
            meta["addressed_to"] = str(entry.get("addressed_to") or "")[:200]
            meta["applicable_entities_str"] = "|" + "|".join(entities) + "|" if entities else ""
        doc.metadata = sanitize_chroma_metadata(meta)
    return documents


def update_registry_from_raw_documents(
    raw_docs: List[Any],
    existing_registry: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Groups raw extracted Documents by `source`, extracts/updates metadata for each,
    and resolves cross-circular supersessions across the combined registry.
    """
    registry: Dict[str, Dict[str, Any]] = dict(existing_registry or {})
    by_source: Dict[str, List[Any]] = {}
    for doc in raw_docs:
        meta = getattr(doc, "metadata", {}) or {}
        src = os.path.basename(meta.get("source", "Unknown"))
        by_source.setdefault(src, []).append(doc)

    for src, docs in by_source.items():
        registry[src] = extract_circular_metadata(
            source_name=src,
            page_docs=docs,
            existing_entry=registry.get(src),
        )

    return resolve_supersessions(registry)


def backfill_registry_from_vectorstore(
    vectorstore: Any,
    existing_registry: Optional[Dict[str, Dict[str, Any]]] = None,
    batch_size: int = 500,
) -> Dict[str, Dict[str, Any]]:
    """
    Reconstructs or updates a CircularRegistry from chunks already stored in ChromaDB.
    """
    from langchain_core.documents import Document

    registry: Dict[str, Dict[str, Any]] = dict(existing_registry or {})
    if vectorstore is None:
        return registry

    collection = vectorstore._collection
    total = collection.count()
    by_source: Dict[str, List[Document]] = {}

    offset = 0
    while offset < total:
        data = collection.get(include=["documents", "metadatas"], limit=batch_size, offset=offset)
        contents = data.get("documents", []) if data else []
        metas = data.get("metadatas", []) if data else []
        for content, meta in zip(contents, metas):
            meta = dict(meta or {})
            src = os.path.basename(meta.get("source", "Unknown"))
            by_source.setdefault(src, []).append(Document(page_content=content or "", metadata=meta))
        if len(contents) < batch_size:
            break
        offset += batch_size

    for src, docs in by_source.items():
        registry[src] = extract_circular_metadata(
            source_name=src,
            page_docs=docs,
            existing_entry=registry.get(src),
        )

    return resolve_supersessions(registry)


def load_circular_registry(registry_path: str) -> Dict[str, Dict[str, Any]]:
    if not registry_path or not os.path.exists(registry_path):
        return {}
    try:
        with open(registry_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception as e:
        print(f"Failed to load circular registry: {e}")
        return {}


def save_circular_registry(registry: Dict[str, Dict[str, Any]], registry_path: str) -> None:
    if not registry_path:
        return
    try:
        parent_dir = os.path.dirname(registry_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        with open(registry_path, "w", encoding="utf-8") as f:
            json.dump(registry, f, indent=2, ensure_ascii=False, default=str)
    except Exception as e:
        print(f"Failed to save circular registry: {e}")


def format_circular_badge(entry: Optional[Dict[str, Any]], source_name: str) -> str:
    """Formats a compact citation header for a circular."""
    if not entry:
        return source_name
    ref = entry.get("circular_ref") or source_name
    date_str = entry.get("circular_date") or entry.get("circular_date_raw") or "Date N/A"
    status = entry.get("status") or "Active"
    sup_by = entry.get("superseded_by")
    if status == "Superseded" and sup_by:
        return f"{ref} ({source_name}) | {date_str} | Status: SUPERSEDED by {sup_by}"
    return f"{ref} ({source_name}) | {date_str} | Status: {status}"
