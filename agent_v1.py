"""
Compliance Reference Extraction Agent - V1 (Baseline)

Simple first iteration:
- Reads PDF page by page
- Uses LLM to extract references from each full page
- Basic JSON parsing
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

# Set V1-specific project name for LangSmith
if os.getenv("LANGCHAIN_TRACING") == "true":
    os.environ["LANGCHAIN_PROJECT"] = "compliance-extraction-v1-baseline"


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


class ExtractionResult(BaseModel):
    """Final result of the extraction process."""
    pdf_path: str
    total_pages: int
    pages_analyzed: int
    references: List[DocumentReference]


# ============================================================================
# PDF READER
# ============================================================================

class PDFReader:
    """Reads and extracts text from PDF files."""

    @staticmethod
    def read_pdf(pdf_path: str) -> List[PageContent]:
        """
        Extract text from all pages of a PDF.

        Args:
            pdf_path: Path to PDF file

        Returns:
            List of PageContent objects
        """
        pages = []

        try:
            doc = fitz.open(pdf_path)

            for page_num in range(len(doc)):
                page = doc[page_num]
                text = page.get_text()

                pages.append(PageContent(
                    page_number=page_num + 1,  # 1-indexed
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
        """Initialize Gemini client."""
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in environment")

        self.client = genai.Client(api_key=api_key)
        self.model_id = "gemma-3-27b-it"

    def _build_extraction_prompt(self, page_text: str, page_number: int) -> str:
        """
        Build simple extraction prompt for V1.

        Args:
            page_text: Full text of the page
            page_number: Page number

        Returns:
            Prompt string
        """
        return f"""You are given text from page {page_number} of a SEBI document.

TASK:
Extract all references to regulatory or legal documents mentioned in this page.

A reference can include:
- Regulations
- Acts
- Circulars
- Notifications
- Guidelines
- Specific provisions such as sections or regulations

For each reference, return a JSON object with the following fields:
- title: name of the referenced document only
- document_type: circular, regulation, act, notification, guideline, or null
- identifier: any section/regulation/circular number if present, otherwise null
- date_or_year: any date or year if present, otherwise null
- evidence_text: exact text snippet from the page where the reference appears

RULES:
- Extract only references explicitly mentioned in the page text
- Do not infer missing information
- Keep evidence_text exact and do not paraphrase
- Put only the document name in the title field
- Do NOT include identifier text in the title
- Do NOT include date or year in the title
- Put section numbers, regulation numbers, clause numbers, circular numbers, chapter numbers, paragraph numbers, etc. in the identifier field
- Put any explicit date or year only in the date_or_year field

EXAMPLES:
- If the text says:
  "Section 12A of the Securities Contracts Act, 1956"
  then return:
  - title = "Securities Contracts Act"
  - identifier = "Section 12A"
  - date_or_year = "1956"

- If the text says:
  "Circular no. ABC/HO/2021 dated June 15, 2021"
  then return:
  - title = "Circular"
  - identifier = "Circular no. ABC/HO/2021"
  - date_or_year = "June 15, 2021"

- If the text says:
  "Chapter IV of the Master Circular dated January 5, 2020 for Depositories"
  then return:
  - title = "Master Circular for Depositories"
  - identifier = "Chapter IV"
  - date_or_year = "January 5, 2020"

- If the text says:
  "Rule 8 of the Investor Protection Rules, 2014"
  then return:
  - title = "Investor Protection Rules"
  - identifier = "Rule 8"
  - date_or_year = "2014"

PAGE TEXT:
{page_text}

Return ONLY a JSON array.
"""

    def _parse_gemini_response(
        self,
        response_text: str,
        page_number: int
    ) -> List[DocumentReference]:
        """
        Parse Gemini's JSON response into DocumentReference objects.

        Args:
            response_text: Raw response from Gemini
            page_number: Source page number

        Returns:
            List of DocumentReference objects
        """
        json_text = response_text.strip()

        # Handle markdown code blocks
        json_match = re.search(r"```(?:json)?\s*(.*?)\s*```", json_text, re.DOTALL)
        if json_match:
            json_text = json_match.group(1).strip()

        # Extract outer JSON array
        first_bracket = json_text.find("[")
        last_bracket = json_text.rfind("]")
        if first_bracket != -1 and last_bracket != -1 and first_bracket < last_bracket:
            json_text = json_text[first_bracket:last_bracket + 1]

        data = None
        parse_variants = [
            json_text,
            re.sub(r",\s*([}\]])", r"\1", json_text),  # Remove trailing commas
        ]

        for variant in parse_variants:
            try:
                data = json.loads(variant)
                break
            except json.JSONDecodeError:
                continue

        if data is None:
            # Failed to parse - return empty list for V1 simplicity
            return []

        # Convert to DocumentReference objects
        references = []
        if isinstance(data, list):
            for item in data:
                if not isinstance(item, dict):
                    continue

                # Map date_or_year to date
                date_val = item.get("date_or_year") or item.get("date")

                # Validate required fields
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
                    # Skip invalid items in V1
                    continue

        return references

    def extract_from_page(self, page: PageContent) -> List[DocumentReference]:
        """
        Extract references from a single page.

        Args:
            page: PageContent object

        Returns:
            List of DocumentReference objects
        """
        if not page.text.strip():
            return []

        # Build prompt
        prompt = self._build_extraction_prompt(page.text, page.page_number)

        # Call Gemini
        try:
            response = self.client.models.generate_content(
                model=self.model_id,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_modalities=["TEXT"]
                )
            )

            response_text = response.text

            # Parse response
            references = self._parse_gemini_response(response_text, page.page_number)

            return references

        except Exception as e:
            # In V1, just skip page on error
            print(f"    Error extracting from page {page.page_number}: {e}")
            return []


# ============================================================================
# LANGGRAPH WORKFLOW
# ============================================================================

def reader_node(state: AgentState) -> AgentState:
    """
    Node 1: Read PDF and extract page-wise text.

    Args:
        state: Current agent state

    Returns:
        Updated state with pages
    """
    print(f"\n Reading PDF: {state.pdf_path}")

    reader = PDFReader()
    pages = reader.read_pdf(state.pdf_path)

    print(f" Extracted {len(pages)} pages")

    state.pages = pages
    return state


def extractor_node(state: AgentState) -> AgentState:
    """
    Node 2: Extract references from all pages using Gemini.

    Args:
        state: Current agent state

    Returns:
        Updated state with extracted references
    """
    print(f"\n Extracting references from all {len(state.pages)} pages using Gemini...")

    extractor = ReferenceExtractor()
    all_references = []

    for i, page in enumerate(state.pages):
        print(f"  - Extracting from page {page.page_number}...", end=" ")

        refs = extractor.extract_from_page(page)
        all_references.extend(refs)

        print(f"Found {len(refs)} references")

        # Rate limiting (free tier: 15 req/min = 4s per request)
        if i < len(state.pages) - 1:
            time.sleep(4)

    print(f" Extracted {len(all_references)} total references")

    state.extracted_references = all_references
    return state


def build_agent_graph() -> StateGraph:
    """
    Build the V1 agent graph.

    Simple workflow:
    Reader -> Extractor -> END

    Returns:
        Compiled StateGraph
    """
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("reader", reader_node)
    workflow.add_node("extractor", extractor_node)

    # Define edges
    workflow.set_entry_point("reader")
    workflow.add_edge("reader", "extractor")
    workflow.add_edge("extractor", END)

    return workflow.compile()


# ============================================================================
# MAIN EXTRACTION FUNCTION
# ============================================================================

def extract_references(pdf_path: str) -> ExtractionResult:
    """
    Extract compliance references from a PDF (V1 baseline).

    Args:
        pdf_path: Path to PDF file

    Returns:
        ExtractionResult with extracted references
    """
    # Validate input
    if not Path(pdf_path).exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    # Initialize state
    initial_state = AgentState(pdf_path=pdf_path)

    # Build and run agent
    agent = build_agent_graph()
    final_state = agent.invoke(initial_state)

    # Build result
    result = ExtractionResult(
        pdf_path=pdf_path,
        total_pages=len(final_state["pages"]),
        pages_analyzed=len(final_state["pages"]),
        references=final_state["extracted_references"]
    )

    return result


# ============================================================================
# PRINTING UTILITIES
# ============================================================================

def print_results(result: ExtractionResult):
    """
    Pretty-print extraction results.

    Args:
        result: ExtractionResult object
    """
    print("\n" + "=" * 80)
    print(" V1 BASELINE EXTRACTION RESULTS")
    print("=" * 80)
    print(f"PDF: {result.pdf_path}")
    print(f"Total pages: {result.total_pages}")
    print(f"Pages analyzed: {result.pages_analyzed}")
    print(f"References found: {len(result.references)}")
    print("=" * 80)

    if result.references:
        print("\nExtracted References:\n")
        for i, ref in enumerate(result.references, 1):
            print(f"{i}. [{ref.source_page}] {ref.title}")
            if ref.document_type:
                print(f"   Type: {ref.document_type}")
            if ref.identifier:
                print(f"   ID: {ref.identifier}")
            if ref.date:
                print(f"   Date: {ref.date}")
            print(f"   Evidence: {ref.evidence_text[:100]}...")
            print()
    else:
        print("\nNo references found.")

    print("=" * 80)


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python agent_v1.py <path_to_pdf>")
        sys.exit(1)

    pdf_path = sys.argv[1]

    print("\n Starting V1 Baseline Compliance Reference Extraction Agent")
    print(f"Target: {pdf_path}\n")

    try:
        result = extract_references(pdf_path)
        print_results(result)
    except Exception as e:
        print(f"\n Error during extraction: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
