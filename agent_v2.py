"""
Compliance Reference Extraction Agent - V2 (LLM Reference Validator)

Flow:
Reader -> Extractor -> ReferenceValidator -> END

What this version does:
- Reads PDF page by page
- Uses LLM to extract references from each full page
- Uses another LLM validation call for the full extracted reference list
- Returns final validated references with json parsing
"""

import time
import os
import re
import json
from typing import List, Dict, Any, Optional
from pathlib import Path

import fitz  # PyMuPDF
from google import genai
from google.genai import types
from pydantic import BaseModel
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# LangSmith tracing
if os.getenv("LANGCHAIN_TRACING") == "true":
    os.environ["LANGCHAIN_PROJECT"] = "compliance-extraction-v2-llm-reference-validator"


# ============================================================================
# CONFIG
# ============================================================================

EXTRACTION_MODEL_ID = "gemma-3-27b-it"
VALIDATION_MODEL_ID = "gemma-3-27b-it"

SECONDS_BETWEEN_EXTRACTION_CALLS = 4


# ============================================================================
# DATA MODELS
# ============================================================================

class PageContent(BaseModel):
    """Represents extracted text from a single PDF page."""
    page_number: int
    text: str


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
    extracted_references: List[DocumentReference] = []
    validated_references: List[DocumentReference] = []
    validation_stats: Dict[str, int] = {}


class ExtractionResult(BaseModel):
    """Final result of the extraction process."""
    pdf_path: str
    total_pages: int
    pages_analyzed: int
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
# REFERENCE EXTRACTOR
# ============================================================================

class ReferenceExtractor:
    """Extracts structured references using Gemini API."""

    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in environment")

        self.client = genai.Client(api_key=api_key)
        self.model_id = EXTRACTION_MODEL_ID

    def _build_extraction_prompt(self, page_text: str, page_number: int) -> str:
        return f"""TASK:
Extract all references to regulatory or legal documents mentioned in this page.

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
- evidence_text: exact text snippet from the page where the reference appears

RULES:
- Extract only references explicitly mentioned in the page text
- Do not infer missing information beyond what is clearly supported by the text
- Keep evidence_text exact and do not paraphrase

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

PAGE TEXT:
{page_text}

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

    def extract_from_page(self, page: PageContent) -> List[DocumentReference]:
        if not page.text.strip():
            return []

        prompt = self._build_extraction_prompt(page.text, page.page_number)

        try:
            response = self.client.models.generate_content(
                model=self.model_id,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_modalities=["TEXT"]
                )
            )
            return self._parse_extraction_response(response.text, page.page_number)

        except Exception as e:
            print(f"    Error extracting from page {page.page_number}: {e}")
            return []


# ============================================================================
# LLM REFERENCE VALIDATOR
# ============================================================================

class ReferenceValidator:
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
        pages: List[PageContent],  # kept for signature compatibility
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
            print(f"    Reference LLM validation error: {e}")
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


def extractor_node(state: AgentState) -> AgentState:
    print(f"\n Extracting references from all {len(state.pages)} pages using Gemini...")

    extractor = ReferenceExtractor()
    all_references = []

    for i, page in enumerate(state.pages):
        print(f"  - Extracting from page {page.page_number}...", end=" ")

        refs = extractor.extract_from_page(page)
        all_references.extend(refs)

        print(f"Found {len(refs)} references")

        if i < len(state.pages) - 1:
            time.sleep(SECONDS_BETWEEN_EXTRACTION_CALLS)

    print(f" Extracted {len(all_references)} total references (before validation)")
    state.extracted_references = all_references
    return state


def reference_validator_node(state: AgentState) -> AgentState:
    print(f"\n Reference LLM-validating {len(state.extracted_references)} references...")

    validator = ReferenceValidator()
    valid_refs, llm_stats = validator.validate_references(
        state.extracted_references,
        state.pages
    )

    print(" LLM Reference validation complete:")
    print(f"  - Kept: {llm_stats['llm_valid']}")
    print(f"  - Rejected (generic): {llm_stats['llm_generic']}")
    print(f"  - Rejected (self-reference): {llm_stats['llm_self_reference']}")
    print(f"  - Rejected (insufficient specificity): {llm_stats['llm_insufficient_specificity']}")
    print(f"  - Parse errors: {llm_stats['llm_parse_error']}")
    print(f"  - Validation errors: {llm_stats['llm_validation_error']}")

    llm_stats["total_extracted"] = len(state.extracted_references)
    llm_stats["final_valid"] = len(valid_refs)

    state.validated_references = valid_refs
    state.validation_stats = llm_stats
    return state

def build_agent_graph() -> StateGraph:
    workflow = StateGraph(AgentState)

    workflow.add_node("reader", reader_node)
    workflow.add_node("extractor", extractor_node)
    workflow.add_node("reference_validator", reference_validator_node)

    workflow.set_entry_point("reader")
    workflow.add_edge("reader", "extractor")
    workflow.add_edge("extractor", "reference_validator")
    workflow.add_edge("reference_validator", END)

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

    result = ExtractionResult(
        pdf_path=pdf_path,
        total_pages=len(final_state["pages"]),
        pages_analyzed=len(final_state["pages"]),
        references=final_state["validated_references"],
        validation_stats=final_state.get("validation_stats", {})
    )

    return result


# ============================================================================
# PRINTING UTILITIES
# ============================================================================

def print_results(result: ExtractionResult):
    print("\n" + "=" * 80)
    print(" V2 LLM-REFERENCE VALIDATOR EXTRACTION RESULTS")
    print("=" * 80)
    print(f"PDF: {result.pdf_path}")
    print(f"Total pages: {result.total_pages}")
    print(f"Pages analyzed: {result.pages_analyzed}")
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
        print("Usage: python agent_v2_5_llm_reference_validator.py <path_to_pdf>")
        sys.exit(1)

    pdf_path = sys.argv[1]

    print("\n Starting V2 LLM-Reference Validator Compliance Reference Extraction Agent")
    print(f"Target: {pdf_path}\n")

    try:
        result = extract_references(pdf_path)
        print_results(result)
    except Exception as e:
        print(f"\n Error during extraction: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)