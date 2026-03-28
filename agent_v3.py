"""
Compliance Reference Extraction Agent - V2.6
(Candidate Detection + Anchor-Based Chunking + LLM Reference Validator)

Flow:
Reader -> CandidateDetector -> ChunkBuilder -> Extractor -> LLMReferenceValidator -> END

What this version does:
- Reads PDF page by page
- Detects likely candidate pages using heuristics
- Builds anchor-based chunks on candidate pages
- Uses LLM to extract references from page chunks
- Uses one LLM validation call for the full extracted reference list
- Returns final validated references
"""

import time
import os
import re
import json
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from dataclasses import dataclass

import fitz  # PyMuPDF
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# LangSmith tracing
if os.getenv("LANGCHAIN_TRACING") == "true":
    os.environ["LANGCHAIN_PROJECT"] = "compliance-extraction-v3-candidates-chunks-llm-validator"


# ============================================================================
# CONFIG
# ============================================================================

EXTRACTION_MODEL_ID = "gemma-3-27b-it"
VALIDATION_MODEL_ID = "gemma-3-27b-it"

SECONDS_BETWEEN_EXTRACTION_CALLS = 4

# Anchor-based chunking config
WINDOW_WORDS_BEFORE = 10
WINDOW_WORDS_AFTER = 10
MERGE_GAP_WORDS = 5
MAX_CHUNKS_PER_PAGE = 5


# ============================================================================
# DATA MODELS
# ============================================================================

class PageContent(BaseModel):
    """Represents extracted text from a single PDF page."""
    page_number: int
    text: str


@dataclass
class PageChunk:
    """A focused text chunk from a page that likely contains references."""
    page_number: int
    chunk_text: str
    chunk_index: int


class DocumentReference(BaseModel):
    """Represents a structured reference to a regulatory document."""
    title: str
    document_type: Optional[str] = None
    identifier: Optional[str] = None
    date: Optional[str] = None
    source_page: int
    evidence_text: str


class AgentState(BaseModel):
    """State for the LangGraph agent."""
    pdf_path: str
    pages: List[PageContent] = []
    candidate_pages: List[int] = []
    page_chunks: Dict[int, List[PageChunk]] = {}
    extracted_references: List[DocumentReference] = []
    validated_references: List[DocumentReference] = []
    validation_stats: Dict[str, int] = {}

    class Config:
        arbitrary_types_allowed = True


class ExtractionResult(BaseModel):
    """Final result of the extraction process."""
    pdf_path: str
    total_pages: int
    pages_analyzed: int
    chunks_created: int
    references: List[DocumentReference]
    validation_stats: Dict[str, int] = {}


# ============================================================================
# PDF READER
# ============================================================================

class PDFReader:
    """Reads and extracts text from PDF files."""

    @staticmethod
    def read_pdf(pdf_path: str) -> List[PageContent]:
        pages = []

        try:
            doc = fitz.open(pdf_path)

            for page_num in range(len(doc)):
                page = doc[page_num]
                text = page.get_text()

                pages.append(PageContent(
                    page_number=page_num + 1,
                    text=text
                ))

            doc.close()

        except Exception as e:
            raise RuntimeError(f"Failed to read PDF: {e}")

        return pages


# ============================================================================
# CANDIDATE DETECTOR
# ============================================================================

class CandidateDetector:
    """Identify pages likely containing references using heuristics."""

    REFERENCE_KEYWORDS = [
        r'\bcircular\b',
        r'\bregulation\b',
        r'\bact\b',
        r'\bnotification\b',
        r'\bguideline\b',
        r'\bguidelines\b',
        r'\bdated\b',
        r'\bsebi\b',
        r'\brbi\b',
        r'\bmaster circular\b',
        r'\bamendment\b',
        r'\bsection\s+\d+',
        r'\brule\s+\d+',
        r'\bvide\b',
        r'\bw\.e\.f\b',
        r'\bwith effect from\b',
        r'\breferred to in\b',
        r'\bin terms of\b',
        r'\bas per\b',
        r'\bin accordance with\b',
        r'\bin pursuance of\b',
    ]

    @staticmethod
    def detect_candidates(pages: List[PageContent]) -> List[int]:
        """Identify page numbers that likely contain references."""
        candidate_pages = []
        pattern = '|'.join(CandidateDetector.REFERENCE_KEYWORDS)
        regex = re.compile(pattern, re.IGNORECASE)

        for page in pages:
            matches = regex.findall(page.text)

            # Heuristic: keep page if it has at least 2 keyword hits
            if len(matches) >= 2:
                candidate_pages.append(page.page_number)

        return candidate_pages


# ============================================================================
# ANCHOR-BASED CHUNK BUILDER
# ============================================================================

class ChunkBuilder:
    """
    Build focused chunks using anchor-based approach.

    Finds regex anchors (document types, dates) and builds word-window chunks
    around each anchor. Merges overlapping chunks.
    """

    DOCUMENT_ANCHOR_PATTERNS = [
        r'\bAct\b',
        r'\bActs\b',
        r'\bRegulation\b',
        r'\bRegulations\b',
        r'\bCircular\b',
        r'\bCirculars\b',
        r'\bMaster\s+Circular\b',
        r'\bNotification\b',
        r'\bNotifications\b',
        r'\bGuideline\b',
        r'\bGuidelines\b',
        r'\bDirection\b',
        r'\bDirections\b',
        r'\bFramework\b',
        r'\bScheme\b',
        r'\bRules\b',
        r'\bOrder\b',
        r'\bOrders\b',
        r'\bGazette\b',
        r'\bAmendment\b',
        r'\bAmendments\b',
        r'\bSection\s+\d+',
        r'\bChapter\s+[IVX]+',
        r'\bClause\s+\d+',
        r'\bParagraph\s+\d+',
        r'\bRegulation\s+\d+',
        r'\bRule\s+\d+',
    ]

    DATE_ANCHOR_PATTERNS = [
        r'\bdated\s+\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b',
        r'\bdated\s+\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b',
        r'\bdated\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b',
        r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b',
        r'\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b',
        r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b',
    ]

    @staticmethod
    def find_anchors(text: str) -> List[Tuple[int, int]]:
        anchors = []

        for pattern in ChunkBuilder.DOCUMENT_ANCHOR_PATTERNS:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                anchors.append((match.start(), match.end()))

        for pattern in ChunkBuilder.DATE_ANCHOR_PATTERNS:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                anchors.append((match.start(), match.end()))

        return sorted(set(anchors))

    @staticmethod
    def get_word_boundaries(text: str) -> List[Tuple[int, int]]:
        words = []
        for match in re.finditer(r'\S+', text):
            words.append((match.start(), match.end()))
        return words

    @staticmethod
    def build_word_window_chunk(
        text: str,
        anchor_span: Tuple[int, int],
        words_before: int = WINDOW_WORDS_BEFORE,
        words_after: int = WINDOW_WORDS_AFTER
    ) -> Tuple[int, int]:
        word_boundaries = ChunkBuilder.get_word_boundaries(text)

        if not word_boundaries:
            return anchor_span

        anchor_start, anchor_end = anchor_span
        anchor_word_idx = None

        for idx, (word_start, word_end) in enumerate(word_boundaries):
            if word_start <= anchor_start < word_end:
                anchor_word_idx = idx
                break
            elif word_start >= anchor_start:
                anchor_word_idx = idx
                break

        if anchor_word_idx is None:
            anchor_word_idx = len(word_boundaries) - 1

        start_word_idx = max(0, anchor_word_idx - words_before)
        end_word_idx = min(len(word_boundaries) - 1, anchor_word_idx + words_after)

        chunk_start = word_boundaries[start_word_idx][0]
        chunk_end = word_boundaries[end_word_idx][1]

        return (chunk_start, chunk_end)

    @staticmethod
    def merge_overlapping_chunks(
        chunks: List[Tuple[int, int]],
        merge_gap: int = MERGE_GAP_WORDS,
        text: str = ""
    ) -> List[Tuple[int, int]]:
        if not chunks:
            return []

        sorted_chunks = sorted(chunks)

        merged = []
        current_start, current_end = sorted_chunks[0]

        for start, end in sorted_chunks[1:]:
            if text:
                gap_text = text[current_end:start]
                gap_words = len(re.findall(r'\S+', gap_text))
                should_merge = gap_words <= merge_gap
            else:
                should_merge = start <= current_end + 1

            if should_merge:
                current_end = max(current_end, end)
            else:
                merged.append((current_start, current_end))
                current_start, current_end = start, end

        merged.append((current_start, current_end))
        return merged

    @staticmethod
    def build_chunks(
        page: PageContent,
        max_chunks: int = MAX_CHUNKS_PER_PAGE
    ) -> List[PageChunk]:
        text = page.text
        anchor_spans = ChunkBuilder.find_anchors(text)

        print(f"     Page {page.page_number}: Found {len(anchor_spans)} anchors")

        if not anchor_spans:
            print(f"      Page {page.page_number}: No anchors found, using full page text")
            return [PageChunk(
                page_number=page.page_number,
                chunk_text=text,
                chunk_index=0
            )]

        chunk_spans = []
        for anchor_span in anchor_spans:
            chunk_span = ChunkBuilder.build_word_window_chunk(text, anchor_span)
            chunk_spans.append(chunk_span)

        print(f"     Page {page.page_number}: {len(chunk_spans)} chunks before merge")

        merged_spans = ChunkBuilder.merge_overlapping_chunks(chunk_spans, text=text)

        print(f"     Page {page.page_number}: {len(merged_spans)} chunks after merge")

        if len(merged_spans) > max_chunks:
            merged_spans = sorted(
                merged_spans,
                key=lambda span: span[1] - span[0],
                reverse=True
            )[:max_chunks]
            merged_spans = sorted(merged_spans)
            print(f"      Page {page.page_number}: Limited to {max_chunks} chunks")

        chunks = []
        for chunk_idx, (start, end) in enumerate(merged_spans):
            chunk_text = text[start:end]
            chunks.append(PageChunk(
                page_number=page.page_number,
                chunk_text=chunk_text,
                chunk_index=chunk_idx
            ))

        return chunks


# ============================================================================
# REFERENCE EXTRACTOR
# ============================================================================

class ReferenceExtractor:
    """Extracts structured references using Gemini API from chunks."""

    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in environment")

        self.client = genai.Client(api_key=api_key)
        self.model_id = EXTRACTION_MODEL_ID

    def _build_chunk_extraction_prompt(self, page_number: int, chunks: List[PageChunk]) -> str:
        chunks_text = ""
        for chunk in chunks:
            chunks_text += f"\n--- CHUNK {chunk.chunk_index + 1} ---\n{chunk.chunk_text}\n"

        return f"""TASK:
Extract all references to regulatory or legal documents mentioned in these chunks from page {page_number}.

A reference can include:
- Regulations
- Acts
- Circulars
- Notifications
- Guidelines
- Specific provisions such as sections, regulations, rules, clauses, chapters, or paragraphs

For each reference, return a JSON object with the following fields:
- title: name of the referenced document
- document_type: circular, regulation, act, notification, guideline, or null
- identifier: the provision/circular/notification identifier if explicitly present, otherwise null
- date_or_year: any explicit date or year if present, otherwise null
- evidence_text: exact text snippet from the chunks where the reference appears

RULES:
- Extract only references explicitly mentioned in the chunks text
- Do not infer missing information beyond what is clearly supported by the text
- Keep evidence_text exact and do not paraphrase
- Do not treat the current document’s own title or heading as a reference. Exclude self-references to this document, and extract only externally referenced documents or provisions explicitly mentioned in the text.

FIELD FORMATTING RULES (VERY IMPORTANT):
- The title must contain ONLY the document name
- Do NOT include identifier text in the title
- Do NOT include date or year in the title

IDENTIFIER RULES (VERY IMPORTANT):
- The identifier must be self-explanatory whenever possible
- Do NOT return a bare number like "19" or "13" if the text makes clear that it is a regulation, section, rule, clause, chapter, paragraph, circular number, etc.
- Prefer identifiers such as:
  - "Regulation 19"
  - "Section 11(1)"
  - "Rule 8"
  - "Clause 5.2"
  - "Chapter III"
  - "Paragraph 4"
  - "Circular No. CIR/MIRSD/5/2013"
- If the type label is explicitly present in the text, include it in the identifier
- If no identifier is explicitly present, return null

DATE / YEAR RULES (VERY IMPORTANT):
- Any explicit year by itself, such as "1996" or "2014", must go in date_or_year, NOT in identifier
- Any explicit full date, such as "August 27, 2013" or "15 Dec 2011", must go in date_or_year, NOT in identifier
- Do NOT place a year or date inside identifier
- If a reference has a date/year but no provision/circular number, identifier should be null and date_or_year should contain the date/year
- If a reference has both an identifier and a date/year, split them properly:
  - identifier = provision/circular/regulation label
  - date_or_year = date or year

GENERAL EXTRACTION RULES:
- Put section numbers, regulation numbers, rule numbers, clause numbers, circular numbers, chapter numbers, paragraph numbers, etc. ONLY in the identifier field
- Put any explicit date or year ONLY in the date_or_year field
- Do not treat a year as an identifier
- Do not output vague generic references unless they clearly function as a meaningful standalone referenced document in context

FEW-SHOT EXAMPLES:

Example 1:
Text: "Section 11(1) of the Securities and Exchange Board of India Act, 1992"
Output:
[
  {{
    "title": "Securities and Exchange Board of India Act",
    "document_type": "act",
    "identifier": "Section 11(1)",
    "date_or_year": "1992",
    "evidence_text": "Section 11(1) of the Securities and Exchange Board of India Act, 1992"
  }}
]

Example 2:
Text: "Regulation 19 of the Listing Obligations and Disclosure Requirements Regulations, 2015"
Output:
[
  {{
    "title": "Listing Obligations and Disclosure Requirements Regulations",
    "document_type": "regulation",
    "identifier": "Regulation 19",
    "date_or_year": "2015",
    "evidence_text": "Regulation 19 of the Listing Obligations and Disclosure Requirements Regulations, 2015"
  }}
]

Example 3:
Text: "Rule 8 of the Investor Protection Rules, 2014"
Output:
[
  {{
    "title": "Investor Protection Rules",
    "document_type": "guideline",
    "identifier": "Rule 8",
    "date_or_year": "2014",
    "evidence_text": "Rule 8 of the Investor Protection Rules, 2014"
  }}
]

Example 4:
Text: "Circular No. CIR/HO/MIRSD/25/2021 dated June 15, 2021"
Output:
[
  {{
    "title": "Circular",
    "document_type": "circular",
    "identifier": "Circular No. CIR/HO/MIRSD/25/2021",
    "date_or_year": "June 15, 2021",
    "evidence_text": "Circular No. CIR/HO/MIRSD/25/2021 dated June 15, 2021"
  }}
]

Example 5:
Text: "Notification dated September 18, 2025"
Output:
[
  {{
    "title": "Notification",
    "document_type": "notification",
    "identifier": null,
    "date_or_year": "September 18, 2025",
    "evidence_text": "Notification dated September 18, 2025"
  }}
]

Example 6:
Text: "Chapter III of the Master Circular dated May 10, 2024 for Depositories"
Output:
[
  {{
    "title": "Master Circular for Depositories",
    "document_type": "circular",
    "identifier": "Chapter III",
    "date_or_year": "May 10, 2024",
    "evidence_text": "Chapter III of the Master Circular dated May 10, 2024 for Depositories"
  }}
]

Example 7:
Text: "The Depositories Act, 1996"
Output:
[
  {{
    "title": "Depositories Act",
    "document_type": "act",
    "identifier": null,
    "date_or_year": "1996",
    "evidence_text": "The Depositories Act, 1996"
  }}
]

BAD OUTPUT EXAMPLES:
- BAD: identifier = "1996"
  GOOD: identifier = null, date_or_year = "1996"

- BAD: identifier = "19"
  GOOD: identifier = "Regulation 19"   (if the text says Regulation 19)

- BAD: title = "Regulation 19 of XYZ Regulations"
  GOOD: title = "XYZ Regulations", identifier = "Regulation 19"

IMPORTANT SPLITTING RULES:
- Create a separate JSON object for each distinct reference
- If the same document is cited with multiple different identifiers, create separate JSON objects for each identifier
- If multiple sections, regulations, rules, clauses, chapters, or circular numbers are mentioned, split them into separate JSON objects whenever they refer to distinct provisions
- If multiple different documents are mentioned in the same sentence, create separate JSON objects for each document
- Do not combine multiple identifiers into one JSON object unless the page text clearly refers to them as a single combined provision

CHUNKS FROM PAGE {page_number}:
{chunks_text}

Return ONLY a JSON array.
"""

    def _parse_json_array(self, response_text: str) -> Optional[List[dict]]:
        json_text = response_text.strip()

        json_match = re.search(r"```(?:json)?\s*(.*?)\s*```", json_text, re.DOTALL)
        if json_match:
            json_text = json_match.group(1).strip()

        first_bracket = json_text.find("[")
        last_bracket = json_text.rfind("]")
        if first_bracket != -1 and last_bracket != -1 and first_bracket < last_bracket:
            json_text = json_text[first_bracket:last_bracket + 1]

        parse_variants = [
            json_text,
            re.sub(r",\s*([}\]])", r"\1", json_text),
        ]

        for variant in parse_variants:
            try:
                data = json.loads(variant)
                if isinstance(data, list):
                    return data
            except json.JSONDecodeError:
                continue

        return None

    def _parse_extraction_response(
        self,
        response_text: str,
        page_number: int
    ) -> List[DocumentReference]:
        data = self._parse_json_array(response_text)
        if data is None:
            return []

        references = []
        for item in data:
            if not isinstance(item, dict):
                continue

            date_val = item.get("date_or_year") or item.get("date")

            if not item.get("title") or not item.get("evidence_text"):
                continue

            try:
                ref = DocumentReference(
                    title=item["title"],
                    document_type=item.get("document_type"),
                    identifier=item.get("identifier"),
                    date=date_val,
                    source_page=page_number,
                    evidence_text=item["evidence_text"]
                )
                references.append(ref)
            except Exception:
                continue

        return references

    def extract_from_chunks(self, page_number: int, chunks: List[PageChunk]) -> List[DocumentReference]:
        if not chunks:
            return []

        prompt = self._build_chunk_extraction_prompt(page_number, chunks)

        try:
            response = self.client.models.generate_content(
                model=self.model_id,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_modalities=["TEXT"]
                )
            )
            return self._parse_extraction_response(response.text, page_number)

        except Exception as e:
            print(f"    Error extracting from page {page_number}: {e}")
            return []


# ============================================================================
# LLM REFERENCE VALIDATOR
# ============================================================================

class LLMReferenceValidator:
    """LLM-assisted reference validator to remove false positives in one call."""

    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in environment")

        self.client = genai.Client(api_key=api_key)
        self.model_id = VALIDATION_MODEL_ID

    def _build_validation_prompt(
        self,
        references: List[DocumentReference],
        pages: List[PageContent],
    ) -> str:
        refs_payload = []
        for idx, ref in enumerate(references):
            refs_payload.append({
                "ref_index": idx,
                "title": ref.title,
                "document_type": ref.document_type,
                "identifier": ref.identifier,
                "date": ref.date,
                "source_page": ref.source_page,
                "evidence_text": ref.evidence_text,
            })

        return f"""You are validating extracted legal/regulatory references from a SEBI document.

TASK:
For each extracted reference, decide whether it should be kept or removed.

You do NOT have access to the original page text. Judge only from the extracted fields.

PRIMARY GOAL:
Remove false positives while preserving correctly extracted references.
Be conservative in rejecting references. If a reference appears plausibly valid and specific, keep it.

IMPORTANT EVALUATION INSTRUCTION:
Assess each reference using the COMBINATION of:
- title
- identifier
- date
- evidence_text
and NOT based on the title alone.

GENERICITY RULE (VERY IMPORTANT):
- Do NOT reject a reference as generic based only on a generic-looking title if the identifier makes it specific.
- Evaluate title + identifier together before deciding that something is generic.
- For example, these should usually be KEPT because the identifier makes them specific:
  - title = "Circular", identifier = "Circular No. CIR/MIRSD/5/2013"
  - title = "Notification", identifier = null, date = "September 18, 2025"
  - title = "Custodian Regulations", identifier = "Regulation 13"
  - title = "Act", identifier = "Section 11(1)"
- A generic title should be rejected only when the full extracted reference remains vague even after considering identifier, date, and evidence_text.

Keep a reference only if it appears to be a specific, meaningful legal/regulatory reference.
Remove a reference if it looks like:
- too generic even after considering title + identifier + date together
- a self-reference (for example: "this circular", "said circular", "present circular")
- too vague or not specific enough to be useful
- clearly malformed or low-quality

DECISION GUIDELINES:
- Prefer KEEPING borderline references rather than incorrectly deleting a correct extraction.
- Only reject when there is a clear reason.
- Do not rewrite, normalize, or modify extracted references. Only decide keep/remove.

INPUT REFERENCES:
{json.dumps(refs_payload, ensure_ascii=False, indent=2)}

Return ONLY a JSON array.
Each item must follow this exact schema:
[
  {{
    "ref_index": 0,
    "keep": true,
    "reason": "valid"
  }},
  {{
    "ref_index": 1,
    "keep": false,
    "reason": "generic"
  }}
]

Allowed reason values:
- valid
- generic
- self_reference
- insufficient_specificity

Rules:
- Return exactly one output object for every input reference
- Preserve ref_index exactly
- Do not include explanations
- Do not omit any references
"""

    def _parse_validation_response(self, response_text: str) -> Optional[List[dict]]:
        text = response_text.strip()

        json_match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
        if json_match:
            text = json_match.group(1).strip()

        first_bracket = text.find("[")
        last_bracket = text.rfind("]")
        if first_bracket != -1 and last_bracket != -1 and first_bracket < last_bracket:
            text = text[first_bracket:last_bracket + 1]

        parse_variants = [
            text,
            re.sub(r",\s*([}\]])", r"\1", text),
        ]

        for variant in parse_variants:
            try:
                data = json.loads(variant)
                if isinstance(data, list):
                    return data
            except json.JSONDecodeError:
                continue

        return None

    def validate_references(
        self,
        references: List[DocumentReference],
        pages: List[PageContent],
    ) -> tuple[List[DocumentReference], Dict[str, int]]:
        stats = {
            "llm_total_input": len(references),
            "llm_valid": 0,
            "llm_generic": 0,
            "llm_self_reference": 0,
            "llm_insufficient_specificity": 0,
            "llm_parse_error": 0,
            "llm_validation_error": 0,
        }

        if not references:
            return [], stats

        prompt = self._build_validation_prompt(references, pages)

        try:
            response = self.client.models.generate_content(
                model=self.model_id,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_modalities=["TEXT"]
                )
            )

            parsed = self._parse_validation_response(response.text)
            if parsed is None:
                stats["llm_parse_error"] = len(references)
                return [], stats

            decisions_by_index = {}
            allowed = {
                "valid",
                "generic",
                "self_reference",
                "insufficient_specificity",
            }

            for item in parsed:
                if not isinstance(item, dict):
                    continue

                ref_index = item.get("ref_index")
                keep = bool(item.get("keep", False))
                reason = item.get("reason", "llm_validation_error")

                if not isinstance(ref_index, int):
                    continue

                if reason not in allowed:
                    reason = "llm_validation_error"

                decisions_by_index[ref_index] = {
                    "keep": keep,
                    "reason": reason
                }

            valid_refs = []

            for idx, ref in enumerate(references):
                decision = decisions_by_index.get(idx)
                if decision is None:
                    stats["llm_validation_error"] += 1
                    continue

                if decision["keep"]:
                    valid_refs.append(ref)
                    stats["llm_valid"] += 1
                else:
                    key = f"llm_{decision['reason']}"
                    if key not in stats:
                        stats[key] = 0
                    stats[key] += 1

            return valid_refs, stats

        except Exception as e:
            print(f"    LLM validation error: {e}")
            stats["llm_validation_error"] = len(references)
            return [], stats


# ============================================================================
# LANGGRAPH WORKFLOW
# ============================================================================

def reader_node(state: AgentState) -> AgentState:
    print(f"\n Reading PDF: {state.pdf_path}")

    reader = PDFReader()
    pages = reader.read_pdf(state.pdf_path)

    print(f" Extracted {len(pages)} pages")
    state.pages = pages
    return state


def candidate_detector_node(state: AgentState) -> AgentState:
    print(f"\n Detecting candidate pages...")

    detector = CandidateDetector()
    candidate_pages = detector.detect_candidates(state.pages)

    print(f" Found {len(candidate_pages)} candidate pages (out of {len(state.pages)})")

    state.candidate_pages = candidate_pages
    return state


def chunk_builder_node(state: AgentState) -> AgentState:
    print(f"\n Building anchor-based chunks from {len(state.candidate_pages)} candidate pages...")

    candidate_page_objs = [p for p in state.pages if p.page_number in state.candidate_pages]

    page_chunks = {}
    total_chunks = 0

    for page in candidate_page_objs:
        chunks = ChunkBuilder.build_chunks(page)
        if chunks:
            page_chunks[page.page_number] = chunks
            total_chunks += len(chunks)

    print(f" Created {total_chunks} total chunks")

    state.page_chunks = page_chunks
    return state


def extractor_node(state: AgentState) -> AgentState:
    print(f"\n Extracting references from chunked candidate pages using Gemini...")

    extractor = ReferenceExtractor()
    all_references = []

    page_numbers = list(state.page_chunks.keys())

    for i, page_number in enumerate(page_numbers):
        chunks = state.page_chunks[page_number]

        print(f"  - Extracting from page {page_number} ({len(chunks)} chunks)...", end=" ")

        refs = extractor.extract_from_chunks(page_number, chunks)
        all_references.extend(refs)

        print(f"Found {len(refs)} references")

        if i < len(page_numbers) - 1:
            time.sleep(SECONDS_BETWEEN_EXTRACTION_CALLS)

    print(f" Extracted {len(all_references)} total references (before validation)")
    state.extracted_references = all_references
    return state


def llm_validator_node(state: AgentState) -> AgentState:
    print(f"\n LLM-validating {len(state.extracted_references)} references...")

    validator = LLMReferenceValidator()
    valid_refs, llm_stats = validator.validate_references(
        state.extracted_references,
        state.pages
    )

    print(" LLM reference validation complete:")
    print(f"  - Kept: {llm_stats['llm_valid']}")
    print(f"  - Rejected (generic): {llm_stats['llm_generic']}")
    print(f"  - Rejected (self-reference): {llm_stats['llm_self_reference']}")
    print(f"  - Rejected (insufficient specificity): {llm_stats['llm_insufficient_specificity']}")
    print(f"  - Parse errors: {llm_stats['llm_parse_error']}")
    print(f"  - Validation errors: {llm_stats['llm_validation_error']}")

    llm_stats["total_extracted"] = len(state.extracted_references)
    llm_stats["final_valid"] = len(valid_refs)
    llm_stats["candidate_pages_analyzed"] = len(state.candidate_pages)
    llm_stats["chunks_created"] = sum(len(chunks) for chunks in state.page_chunks.values())

    state.validated_references = valid_refs
    state.validation_stats = llm_stats
    return state


def build_agent_graph() -> StateGraph:
    workflow = StateGraph(AgentState)

    workflow.add_node("reader", reader_node)
    workflow.add_node("candidate_detector", candidate_detector_node)
    workflow.add_node("chunk_builder", chunk_builder_node)
    workflow.add_node("extractor", extractor_node)
    workflow.add_node("llm_validator", llm_validator_node)

    workflow.set_entry_point("reader")
    workflow.add_edge("reader", "candidate_detector")
    workflow.add_edge("candidate_detector", "chunk_builder")
    workflow.add_edge("chunk_builder", "extractor")
    workflow.add_edge("extractor", "llm_validator")
    workflow.add_edge("llm_validator", END)

    return workflow.compile()


# ============================================================================
# MAIN EXTRACTION FUNCTION
# ============================================================================

def extract_references(pdf_path: str) -> ExtractionResult:
    if not Path(pdf_path).exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    initial_state = AgentState(pdf_path=pdf_path)

    agent = build_agent_graph()
    final_state = agent.invoke(initial_state)

    total_chunks = sum(len(chunks) for chunks in final_state["page_chunks"].values())

    result = ExtractionResult(
        pdf_path=pdf_path,
        total_pages=len(final_state["pages"]),
        pages_analyzed=len(final_state["candidate_pages"]),
        chunks_created=total_chunks,
        references=final_state["validated_references"],
        validation_stats=final_state.get("validation_stats", {})
    )

    return result


# ============================================================================
# PRINTING UTILITIES
# ============================================================================

def print_results(result: ExtractionResult):
    print("\n" + "=" * 80)
    print(" V2.6 CANDIDATES + ANCHOR CHUNKS + LLM REFERENCE VALIDATOR RESULTS")
    print("=" * 80)
    print(f"PDF: {result.pdf_path}")
    print(f"Total pages: {result.total_pages}")
    print(f"Candidate pages analyzed: {result.pages_analyzed}")
    print(f"Chunks created: {result.chunks_created}")
    print(f"References found (after final validation): {len(result.references)}")

    if result.validation_stats:
        print("\nValidation Statistics:")
        for key, value in result.validation_stats.items():
            print(f"  {key}: {value}")

    print("=" * 80)

    if result.references:
        print("\nFinal Validated References:\n")
        for i, ref in enumerate(result.references, 1):
            print(f"{i}. [{ref.source_page}] {ref.title}")
            if ref.document_type:
                print(f"   Type: {ref.document_type}")
            if ref.identifier:
                print(f"   ID: {ref.identifier}")
            if ref.date:
                print(f"   Date: {ref.date}")
            print(f"   Evidence: {ref.evidence_text[:150]}...")
            print()
    else:
        print("\nNo valid references found.")

    print("=" * 80)


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python agent_v2_6_candidates_chunks_llm_validator.py <path_to_pdf>")
        sys.exit(1)

    pdf_path = sys.argv[1]

    print("\nStarting V2.6 Candidate+Chunk+LLM-Validator Compliance Reference Extraction Agent")
    print(f"Target: {pdf_path}\n")

    try:
        result = extract_references(pdf_path)
        print_results(result)
    except Exception as e:
        print(f"\n Error during extraction: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
