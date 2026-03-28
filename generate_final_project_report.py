from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Sequence

import fitz
import json


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "output" / "pdf"
PDF_PATH = OUTPUT_DIR / "final_project_report.pdf"
FINAL_EXPERIMENTS_DIR = ROOT / "final_experiments"


PROJECT_TITLE = "Compliance Reference Extraction Agent"
PROJECT_SUBTITLE = "Final Project Report"
PROJECT_LINK = "https://drive.google.com/file/d/1oSDCNMGlu4KqBFO8HUjP4pi67DujJ2uI/view?usp=share_link"


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


@dataclass
class VersionSummary:
    name: str
    agent_file: str
    pipeline: str
    pages_analyzed: int
    predictions: int
    precision: float
    recall: float
    f1: float
    validation_summary: dict | None = None
    candidate_pages: int | None = None
    chunks_created: int | None = None


def load_report_data() -> dict:
    v1_run = load_json(FINAL_EXPERIMENTS_DIR / "run_20260325_181034_v1_sample_circular.json")
    v2_run = load_json(FINAL_EXPERIMENTS_DIR / "run_20260327_130930_v2_sample_circular.json")
    v3_run = load_json(FINAL_EXPERIMENTS_DIR / "run_20260327_160650_v3_sample_circular.json")

    v1_eval = load_json(FINAL_EXPERIMENTS_DIR / "v1_eval.json")
    v2_eval = load_json(FINAL_EXPERIMENTS_DIR / "v2_eval.json")
    v3_eval = load_json(FINAL_EXPERIMENTS_DIR / "v3_eval.json")

    versions = [
        VersionSummary(
            name="V1 Baseline",
            agent_file="agent_v1.py",
            pipeline="Reader -> Full-page Extractor",
            pages_analyzed=v1_run["predictions"]["pages_analyzed"],
            predictions=len(v1_run["predictions"]["references"]),
            precision=v1_eval["extraction_metrics"]["precision"],
            recall=v1_eval["extraction_metrics"]["recall"],
            f1=v1_eval["extraction_metrics"]["f1"],
        ),
        VersionSummary(
            name="V2 Reference Validator",
            agent_file="agent_v2.py",
            pipeline="Reader -> Full-page Extractor -> Reference Validator",
            pages_analyzed=v2_run["predictions"]["pages_analyzed"],
            predictions=len(v2_run["predictions"]["references"]),
            precision=v2_eval["extraction_metrics"]["precision"],
            recall=v2_eval["extraction_metrics"]["recall"],
            f1=v2_eval["extraction_metrics"]["f1"],
            validation_summary=v2_run["predictions"]["validation_stats"],
        ),
        VersionSummary(
            name="V3 Candidate + Chunk + Reference Validator",
            agent_file="agent_v3.py",
            pipeline="Reader -> Candidate Detector -> Chunk Builder -> Chunk Extractor -> Reference Validator",
            pages_analyzed=v3_run["predictions"]["pages_analyzed"],
            predictions=len(v3_run["predictions"]["references"]),
            precision=v3_eval["extraction_metrics"]["precision"],
            recall=v3_eval["extraction_metrics"]["recall"],
            f1=v3_eval["extraction_metrics"]["f1"],
            validation_summary=v3_run["predictions"]["validation_stats"],
            candidate_pages=v3_eval["candidate_detector_metrics"]["candidate_pages_count"],
            chunks_created=v3_run["predictions"]["chunks_created"],
        ),
    ]

    return {
        "target_document": v1_run["predictions"]["pdf_path"],
        "gold_reference_count": v1_eval["extraction_metrics"]["total_gold"],
        "versions": versions,
        "v2_validation": v2_run["predictions"]["validation_stats"],
        "v3_validation": v3_run["predictions"]["validation_stats"],
        "v3_detector": v3_eval["candidate_detector_metrics"],
    }


KEY_FINDINGS = [
    "V1 proves the basic task is feasible, but because every page is processed and there is no post-extraction filtering, it produces the most false positives.",
    "V2 keeps the same full-page extraction strategy as V1, but adds a second Gemini validation call that validates the entire extracted references list and helps remove poor",
    "V3 improves the pipeline before extraction by first selecting candidate pages and then building anchor-based chunks around document and date anchors.",
    "The strongest final result comes from combining focused extraction with post-extraction validation rather than relying on either strategy alone.",
]

LIMITATIONS = [
    "The title and identifier formatting returned by the model can still differ from the gold annotation style, which hurts evaluation even when the reference is semantically close.",
    "The current implementation assumes text based PDFs and does not handle tables, which may lead to missed or improperly extracted references; this can be addressed by incorporating table parsing (e.g., PyMuPDF table extraction)",
    "The system treats abbreviated and full-form references (e.g., Custodian Regulations vs. SEBI (Custodian) Regulations, 1996) as separate documents, creating duplicate entries for the same regulation; this can be addressed using embedding-based similarity.",
    "The chunking logic in V3 relies on predefined regex patterns, so it may miss references that do not match those patterns. To mitigate this, we can run two pipelines in parallel, one using chunking for noise reduction and one using full-page extraction for coverage and then combine their outputs using an LLM. This ensures we dont miss anything while still benefiting from reduced prompt noise."
]



KNOWLEDGE_GRAPH_NOTES = [
    "The final extracted references can be represented as a graph with one node per referenced document and child nodes for identifiers such as regulations, sections, chapters, and circular numbers.",
    "This representation is especially useful in this project because the same title often appears with several different identifiers across pages, and the graph keeps those related citations grouped together.",
    "A stronger future version should add canonical title normalization so generic titles such as Circular or Notification can be linked more accurately to their real document identity.",
]


class ReportBuilder:
    def __init__(self) -> None:
        self.doc = fitz.open()
        self.page = None
        self.width = 595
        self.height = 842
        self.margin_left = 46
        self.margin_right = 46
        self.margin_top = 54
        self.margin_bottom = 52
        self.y = self.margin_top

        self.colors = {
            "ink": (0.12, 0.15, 0.18),
            "muted": (0.37, 0.43, 0.48),
            "accent": (0.05, 0.42, 0.56),
            "accent_2": (0.89, 0.47, 0.18),
            "accent_3": (0.11, 0.58, 0.42),
            "bg": (0.97, 0.98, 0.99),
            "panel": (0.93, 0.96, 0.98),
            "line": (0.82, 0.86, 0.89),
            "danger": (0.73, 0.18, 0.20),
            "purple": (0.46, 0.31, 0.65),
        }

    def new_page(self) -> None:
        self.page = self.doc.new_page(width=self.width, height=self.height)
        self.y = self.margin_top
        self.page.draw_rect(
            fitz.Rect(0, 0, self.width, self.height),
            color=self.colors["bg"],
            fill=self.colors["bg"],
            width=0,
        )

    def save(self, path: Path) -> None:
        for index, page in enumerate(self.doc, start=1):
            if index == 1:
                continue
            footer_y = self.height - 26
            page.draw_line(
                fitz.Point(self.margin_left, footer_y - 10),
                fitz.Point(self.width - self.margin_right, footer_y - 10),
                color=self.colors["line"],
                width=0.7,
            )
            # page.insert_text(
            #     fitz.Point(self.margin_left, footer_y),
            #     "Final Project Report - Compliance Reference Extraction Agent",
            #     fontsize=8,
            #     fontname="helv",
            #     color=self.colors["muted"],
            # )
            page.insert_text(
                fitz.Point(self.width - self.margin_right - 10, footer_y),
                str(index),
                fontsize=8,
                fontname="hebo",
                color=self.colors["muted"],
            )
        if path.exists():
            path.unlink()
        self.doc.save(path)

    def ensure_space(self, needed: float) -> None:
        if self.page is None:
            self.new_page()
        if self.y + needed > self.height - self.margin_bottom:
            self.new_page()

    def wrap_text(self, text: str, width: float, fontname: str, fontsize: float) -> List[str]:
        lines: List[str] = []
        paragraphs = text.split("\n")
        for para in paragraphs:
            stripped = para.strip()
            if not stripped:
                lines.append("")
                continue
            current = ""
            for word in stripped.split():
                trial = word if not current else f"{current} {word}"
                trial_width = fitz.get_text_length(trial, fontname=fontname, fontsize=fontsize)
                if trial_width <= width:
                    current = trial
                else:
                    if current:
                        lines.append(current)
                    current = word
            if current:
                lines.append(current)
        return lines

    def text_block(
        self,
        text: str,
        *,
        fontsize: float = 11,
        fontname: str = "helv",
        color: tuple | None = None,
        width: float | None = None,
        x: float | None = None,
        leading: float | None = None,
    ) -> float:
        color = color or self.colors["ink"]
        x = x if x is not None else self.margin_left
        width = width if width is not None else self.width - self.margin_left - self.margin_right
        leading = leading or fontsize * 1.45
        lines = self.wrap_text(text, width, fontname, fontsize)
        needed = max(len(lines), 1) * leading + 2
        self.ensure_space(needed)
        y = self.y
        for line in lines:
            if line == "":
                y += leading * 0.7
                continue
            self.page.insert_text(
                fitz.Point(x, y),
                line,
                fontsize=fontsize,
                fontname=fontname,
                color=color,
            )
            y += leading
        self.y = y
        return needed

    def spacer(self, height: float) -> None:
        self.ensure_space(height)
        self.y += height

    def section_title(self, kicker: str, title: str) -> None:
        self.ensure_space(54)
        self.page.insert_text(
            fitz.Point(self.margin_left, self.y),
            kicker.upper(),
            fontsize=9,
            fontname="hebo",
            color=self.colors["accent"],
        )
        self.y += 18
        self.page.insert_text(
            fitz.Point(self.margin_left, self.y),
            title,
            fontsize=20,
            fontname="hebo",
            color=self.colors["ink"],
        )
        self.y += 12
        self.page.draw_line(
            fitz.Point(self.margin_left, self.y),
            fitz.Point(self.width - self.margin_right, self.y),
            color=self.colors["line"],
            width=1,
        )
        self.y += 18

    def bullets(self, items: Sequence[str], fontsize: float = 11, indent: float = 14) -> None:
        width = self.width - self.margin_left - self.margin_right - indent - 10
        for item in items:
            lines = self.wrap_text(item, width, "helv", fontsize)
            needed = max(len(lines), 1) * fontsize * 1.45 + 4
            self.ensure_space(needed)
            start_y = self.y
            self.page.draw_circle(
                fitz.Point(self.margin_left + 4, start_y - 3),
                1.9,
                color=self.colors["accent_2"],
                fill=self.colors["accent_2"],
                width=0.5,
            )
            for idx, line in enumerate(lines):
                self.page.insert_text(
                    fitz.Point(self.margin_left + indent, start_y + idx * fontsize * 1.45),
                    line,
                    fontsize=fontsize,
                    fontname="helv",
                    color=self.colors["ink"],
                )
            self.y = start_y + max(len(lines), 1) * fontsize * 1.45 + 2

    def card(self, rect: fitz.Rect, title: str, body_lines: Iterable[str], accent: tuple) -> None:
        self.page.draw_rect(rect, color=self.colors["line"], fill=(1, 1, 1), width=0.8)
        self.page.draw_rect(
            fitz.Rect(rect.x0, rect.y0, rect.x1, rect.y0 + 7),
            color=accent,
            fill=accent,
            width=0,
        )

        self.page.insert_text(
            fitz.Point(rect.x0 + 12, rect.y0 + 24),
            title,
            fontsize=12,
            fontname="hebo",
            color=self.colors["ink"],
        )

        # Available area for body text
        body_top = rect.y0 + 44
        body_bottom = rect.y1 - 10
        body_width = rect.width - 24
        available_height = body_bottom - body_top

        # Start with preferred settings
        font_size = 9.0
        line_height = 11.5

        # Try a few smaller settings until text fits
        for try_font, try_line in [(9.0, 11.5), (8.7, 10.8), (8.4, 10.2), (8.1, 9.8)]:
            wrapped_blocks = []
            total_height = 0

            for line in body_lines:
                wrapped = self.wrap_text(line, body_width, "helv", try_font)
                wrapped_blocks.append(wrapped)
                total_height += len(wrapped) * try_line + 2

            if total_height <= available_height:
                font_size = try_font
                line_height = try_line
                break

        # Build wrapped text again using chosen settings
        wrapped_blocks = []
        for line in body_lines:
            wrapped_blocks.append(self.wrap_text(line, body_width, "helv", font_size))

        cursor_y = body_top
        for block_idx, wrapped in enumerate(wrapped_blocks):
            for wrapped_line in wrapped:
                # Stop if next line would overflow
                if cursor_y + line_height > body_bottom:
                    # Add ellipsis to last visible line if possible
                    last_line = wrapped_line
                    while fitz.get_text_length(last_line + "...", fontname="helv", fontsize=font_size) > body_width and len(last_line) > 1:
                        last_line = last_line[:-1]
                    self.page.insert_text(
                        fitz.Point(rect.x0 + 12, cursor_y),
                        last_line.rstrip() + "...",
                        fontsize=font_size,
                        fontname="helv",
                        color=self.colors["ink"],
                    )
                    return

                self.page.insert_text(
                    fitz.Point(rect.x0 + 12, cursor_y),
                    wrapped_line,
                    fontsize=font_size,
                    fontname="helv",
                    color=self.colors["ink"],
                )
                cursor_y += line_height

            if block_idx < len(wrapped_blocks) - 1:
                cursor_y += 2
                if cursor_y > body_bottom:
                    return
            
    def table(self, x: float, y: float, col_widths: Sequence[float], rows: Sequence[Sequence[str]], header_fill: tuple) -> float:
        row_heights: List[float] = []
        for row in rows:
            max_lines = 1
            for cell, width in zip(row, col_widths):
                lines = self.wrap_text(str(cell), width - 10, "helv", 9.3)
                max_lines = max(max_lines, len(lines))
            row_heights.append(max(24, max_lines * 12 + 8))

        table_height = sum(row_heights)
        self.ensure_space(table_height + 10)
        cursor_y = y
        for row_idx, (row, row_height) in enumerate(zip(rows, row_heights)):
            cursor_x = x
            fill = header_fill if row_idx == 0 else (1, 1, 1)
            for cell, width in zip(row, col_widths):
                rect = fitz.Rect(cursor_x, cursor_y, cursor_x + width, cursor_y + row_height)
                self.page.draw_rect(rect, color=self.colors["line"], fill=fill, width=0.7)
                fontname = "hebo" if row_idx == 0 else "helv"
                lines = self.wrap_text(str(cell), width - 10, fontname, 9.3)
                text_y = cursor_y + 14
                for line in lines:
                    self.page.insert_text(
                        fitz.Point(cursor_x + 5, text_y),
                        line,
                        fontsize=9.3,
                        fontname=fontname,
                        color=self.colors["ink"],
                    )
                    text_y += 11
                cursor_x += width
            cursor_y += row_height
        self.y = cursor_y
        return table_height

    def bar_chart(self, x: float, y: float, width: float, items: Sequence[tuple[str, float, tuple]]) -> float:
        row_height = 26
        self.ensure_space(row_height * len(items) + 16)
        for index, (label, value, color) in enumerate(items):
            row_y = y + index * row_height
            self.page.insert_text(
                fitz.Point(x, row_y + 10),
                label,
                fontsize=10.2,
                fontname="hebo",
                color=self.colors["ink"],
            )
            bar_x = x + 76
            bar_width = width - 126
            self.page.draw_rect(
                fitz.Rect(bar_x, row_y, bar_x + bar_width, row_y + 12),
                color=self.colors["line"],
                fill=(1, 1, 1),
                width=0.6,
            )
            self.page.draw_rect(
                fitz.Rect(bar_x, row_y, bar_x + bar_width * value, row_y + 12),
                color=color,
                fill=color,
                width=0.6,
            )
            self.page.insert_text(
                fitz.Point(bar_x + bar_width + 10, row_y + 10),
                f"{value:.4f}",
                fontsize=10.2,
                fontname="helv",
                color=self.colors["ink"],
            )
        self.y = y + row_height * len(items)
        return row_height * len(items)


def build_report() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report_data = load_report_data()
    target_document = report_data["target_document"]
    gold_reference_count = report_data["gold_reference_count"]
    versions = report_data["versions"]
    v1, v2, v3 = versions
    v2_validation = report_data["v2_validation"]
    v3_validation = report_data["v3_validation"]
    v3_detector = report_data["v3_detector"]

    builder = ReportBuilder()

    builder.new_page()
    page = builder.page
    page.draw_rect(
        fitz.Rect(0, 0, builder.width, 205),
        color=builder.colors["accent"],
        fill=builder.colors["accent"],
        width=0,
    )
    page.draw_rect(
        fitz.Rect(28, 28, builder.width - 28, 180),
        color=(1, 1, 1),
        fill=None,
        width=1.2,
    )
    page.insert_text(
        fitz.Point(54, 78),
        PROJECT_SUBTITLE.upper(),
        fontsize=14,
        fontname="hebo",
        color=(1, 1, 1),
    )
    page.insert_text(
        fitz.Point(54, 118),
        PROJECT_TITLE,
        fontsize=28,
        fontname="hebo",
        color=(1, 1, 1),
    )
    page.insert_text(
        fitz.Point(54, 150),
        PROJECT_LINK,
        fontsize=9.5,
        fontname="helv",
        color=(1, 1, 1),
    )
    builder.y = 235
    builder.section_title("System Overview", "High-level pipeline of the agent")

    flow_y = builder.y + 12
    flow_x = 40
    box_w = 96
    box_h = 92
    gap = 12

    steps = [
        ("1. Reader", "Read the PDF page by page using PyMuPDF."),
        ("2. Candidate Detector", "Identify and select pages likely to contain references using regex "),
        ("3. Chunk Builder", "Build small focused chunks around reference anchors to reduce prompt noise."),
        ("4. Extractor", "Sends all chunks to LLM, extracts structured references as JSON."),
        ("5. LLM Validator", "Send full extracted list to LLM to filter false positives in one call."),
    ]

    colors = [
        builder.colors["accent"],
        builder.colors["accent_2"],
        builder.colors["accent_3"],
        builder.colors["purple"],
        builder.colors["danger"],
    ]

    for idx, ((title, body), fill) in enumerate(zip(steps, colors)):
        x0 = flow_x + idx * (box_w + gap)
        rect = fitz.Rect(x0, flow_y, x0 + box_w, flow_y + box_h)

        # Outer card
        builder.page.draw_rect(rect, color=fill, fill=(1, 1, 1), width=1.2)

        # Top strip
        strip_h = 9
        builder.page.draw_rect(
            fitz.Rect(rect.x0, rect.y0, rect.x1, rect.y0 + strip_h),
            color=fill,
            fill=fill,
            width=0,
        )

        # Title
        title_y = rect.y0 + 22
        builder.page.insert_text(
            fitz.Point(rect.x0 + 8, title_y),
            title,
            fontsize=8,
            fontname="hebo",
            color=builder.colors["ink"],
        )

        # Body text
        body_font = 8.6
        line_gap = 10
        available_w = box_w - 16
        available_h = box_h - 40
        max_lines = int(available_h // line_gap)

        wrapped = builder.wrap_text(body, available_w, "helv", body_font)

        # Hard-trim if wrapping still produces too many lines
        if len(wrapped) > max_lines:
            trimmed = wrapped[:max_lines]
            if trimmed:
                last = trimmed[-1]
                if len(last) > 3:
                    trimmed[-1] = last[:-3].rstrip() + "..."
            wrapped = trimmed

        yy = rect.y0 + 40
        for line in wrapped:
            builder.page.insert_text(
                fitz.Point(rect.x0 + 8, yy),
                line,
                fontsize=body_font,
                fontname="helv",
                color=builder.colors["ink"],
            )
            yy += line_gap

        # Arrow
        if idx < len(steps) - 1:
            mid_y = rect.y0 + box_h / 2
            x_start = rect.x1 + 3
            x_end = rect.x1 + gap - 3

            builder.page.draw_line(
                fitz.Point(x_start, mid_y),
                fitz.Point(x_end, mid_y),
                color=builder.colors["muted"],
                width=1.2,
            )
            builder.page.draw_line(
                fitz.Point(x_end - 4, mid_y - 4),
                fitz.Point(x_end, mid_y),
                color=builder.colors["muted"],
                width=1.2,
            )
            builder.page.draw_line(
                fitz.Point(x_end - 4, mid_y + 4),
                fitz.Point(x_end, mid_y),
                color=builder.colors["muted"],
                width=1.2,
            )

    builder.y = flow_y + box_h + 18
    
    builder.text_block(
        "The agent processes a SEBI circular through a multi stage pipeline designed to capture all references made to other documentation "
        "It starts by reading the PDF page by page with PyMuPDF. Rather than sending every page to the model, the system first selects only candidate pages that are likely to contain references using simple signals such as regulatory keywords and citation patterns. This reduces unnecessary API calls and helps in reducing false positives by not sending pages that don't contain any references",
        fontsize=11.2,
    )

    builder.spacer(10)

    builder.text_block(
        "For each candidate page, the system constructs focused text chunks using an anchor-based chunking strategy. These anchors are derived from patterns such as "
        "document types (e.g., Act, Regulation, Circular) and dates. Word-window chunks are built around these anchors and merged to capture complete reference contexts, "
        "significantly reducing prompt noise while preserving relevant information.",
        fontsize=11.2,
    )

    builder.spacer(10)

    builder.text_block(
        "The extracted chunks are then passed to a LLM in one api call, which identifies and structures references into a predefined JSON schema. "
        "To further improve precision, a second LLM-based validation step is applied over the entire set of extracted references. This validator removes generic, low-quality, or self-referential outputs.",
        fontsize=11.2,
    )

    builder.spacer(10)
    builder.text_block("Core schema of the output Json file:", fontsize=11.5, fontname="hebo")
    schema_rows = [
        ["Field", "Description"],
        ["title", "Name of the referenced document only. Do not include identifiers or dates here."],
        ["document_type", "Type of referenced document, such as act, regulation, circular, notification, guideline, or null if unclear."],
        ["identifier", "Specific locator for the reference, such as a section, regulation, rule, clause, chapter, paragraph, or circular number."],
        ["date", "Explicit full date or year associated with the reference, if present."],
        ["source_page", "Page number in the input PDF where the reference appears."],
        ["evidence_text", "Exact text span from the PDF that supports the extracted reference."],
    ]
    builder.table(46, builder.y, [120, 383], schema_rows, header_fill=builder.colors["panel"])
    # builder.spacer(14)
    # builder.text_block(
    #     "This schema was kept identical across all three versions so that evaluation could compare outputs directly. "
    #     "What changed between versions was how the pipeline prepares input for the model and how it filters the output — "
    #     "not what the model is asked to return.",
    #     fontsize=11.2,
    #     color=builder.colors["muted"],
    # )
    # builder.new_page()
    # builder.section_title("System Overview", "Files and actual responsibilities")
    # builder.text_block(
    #     "The core implementation is concentrated in three versioned agent files. The final comparison in this report is intentionally limited to those files because they capture the actual behavior changes between the baseline extractor, the validator-based pipeline, and the candidate-plus-chunk pipeline.",
    #     fontsize=11.2,
    # )
    # builder.spacer(12)
    # file_rows = [
    #     ["File", "Actual role in the final comparison"],
    #     ["agent_v1.py", "Reads the PDF page by page and runs Gemini extraction on full page text, then parses the returned JSON."],
    #     ["agent_v2.py", "Keeps the V1 extraction setup but adds an LLM reference validator over the full extracted reference list."],
    #     ["agent_v3.py", "Adds heuristic candidate page detection and anchor-based chunking before extraction, then applies LLM reference validation."],
    #     ["final_experiments/*.json", "Stores the final V1, V2, and V3 run outputs used for the numbers in this report."],
    # ]
    # builder.table(46, builder.y, [148, 355], file_rows, header_fill=builder.colors["panel"])
    # builder.spacer(16)
    # builder.text_block(
    #     "Important implementation detail: the V2 and V3 validators in these final agent files are not simple rule-only filters. Both versions use another Gemini model call to validate the full extracted list in batch.",
    #     fontsize=10.8,
    #     color=builder.colors["muted"],
    # )

    # builder.new_page()
    # builder.section_title("Final Pipeline", "Detailed workflow used in the final V3 agent")
    # flow_y = builder.y + 10
    # box_w = 92
    # flow_x = 46
    # steps = [
    #     ("1. Reader", "Read the PDF page by page with PyMuPDF."),
    #     ("2. Detector", "Keep only likely reference-heavy pages using regex heuristics."),
    #     ("3. Chunker", "Build anchor-based word-window chunks and merge overlaps."),
    #     ("4. Extractor", "Sends all chunks to LLM, extracts structured references as JSON."),
    #     ("5. Validator", "Validate the full extracted JSON with one LLM call."),
    # ]
    # colors = [
    #     builder.colors["accent"],
    #     builder.colors["accent_2"],
    #     builder.colors["accent_3"],
    #     builder.colors["purple"],
    #     builder.colors["danger"],
    # ]
    # for idx, ((title, body), fill) in enumerate(zip(steps, colors)):
    #     x0 = flow_x + idx * 100
    #     rect = fitz.Rect(x0, flow_y, x0 + box_w, flow_y + 76)
    #     builder.page.draw_rect(rect, color=fill, fill=(1, 1, 1), width=1.4)
    #     builder.page.draw_rect(fitz.Rect(rect.x0, rect.y0, rect.x1, rect.y0 + 8), color=fill, fill=fill, width=0)
    #     builder.page.insert_text(fitz.Point(rect.x0 + 8, rect.y0 + 24), title, fontsize=11, fontname="hebo", color=builder.colors["ink"])
    #     wrapped = builder.wrap_text(body, box_w - 16, "helv", 9.2)
    #     yy = rect.y0 + 42
    #     for line in wrapped:
    #         builder.page.insert_text(fitz.Point(rect.x0 + 8, yy), line, fontsize=9.2, fontname="helv", color=builder.colors["ink"])
    #         yy += 11
    #     if idx < len(steps) - 1:
    #         builder.page.draw_line(
    #             fitz.Point(rect.x1 + 4, rect.y0 + 38),
    #             fitz.Point(rect.x1 + 12, rect.y0 + 38),
    #             color=builder.colors["muted"],
    #             width=1.2,
    #         )
    #         builder.page.draw_line(
    #             fitz.Point(rect.x1 + 8, rect.y0 + 34),
    #             fitz.Point(rect.x1 + 12, rect.y0 + 38),
    #             color=builder.colors["muted"],
    #             width=1.2,
    #         )
    #         builder.page.draw_line(
    #             fitz.Point(rect.x1 + 8, rect.y0 + 42),
    #             fitz.Point(rect.x1 + 12, rect.y0 + 38),
    #             color=builder.colors["muted"],
    #             width=1.2,
    #         )

    # builder.y = flow_y + 104
    # builder.text_block("What the actual V3 code adds over V2:", fontsize=11.5, fontname="hebo")
    # builder.bullets(
    #     [
    #         "CandidateDetector keeps only pages with at least two keyword matches such as circular, regulation, act, notification, guideline, section, rule, vide, or dated.",
    #         "ChunkBuilder uses regex document anchors and date anchors, then builds word windows around those anchors and merges nearby spans.",
    #         "The V3 chunker uses explicit window sizes, merge-gap logic, and a maximum chunk limit per page instead of sentence-context chunking.",
    #         "Extraction still returns the same structured reference schema, but the prompt input is much narrower and more focused than V1 or V2.",
    #         "Validation still happens as a separate model stage over the complete extracted list rather than through only deterministic post-processing.",
    #     ]
    # )

    builder.new_page()
    builder.section_title("Evaluation Metrics", "How we measure extraction quality")

    builder.text_block(
        "All versions are evaluated against a set of gold-annotated references using the same deterministic evaluation script. "
        "The three headline metrics are precision, recall, and F1. These are the primary indicators of whether the system is working well.",
        fontsize=11.2,
    )
    builder.spacer(14)

    # Three metric cards side by side
    card_top = builder.y
    card_w = 155
    card_h = 118
    gap = 10
    x_start = builder.margin_left

    metric_cards = [
        (
            "Precision",
            builder.colors["accent"],
            "Of all references the model extracted, what fraction were genuine references that matched a gold annotation.",""
        ),
        (
            "Recall",
            builder.colors["accent_2"],
            "Of all references a human expert identified, what fraction did the model successfully find.",""
        ),
        (
            "F1 Score",
            builder.colors["accent_3"],
            "The harmonic mean of precision and recall. Balances both so that a system cannot score well by optimising only one.",""
        ),
    ]

    builder.ensure_space(card_h + 20)
    for idx, (title, accent, body, tagline) in enumerate(metric_cards):
        x0 = x_start + idx * (card_w + gap)
        rect = fitz.Rect(x0, card_top, x0 + card_w, card_top + card_h)
        builder.page.draw_rect(rect, color=builder.colors["line"], fill=(1, 1, 1), width=0.8)
        builder.page.draw_rect(
            fitz.Rect(rect.x0, rect.y0, rect.x1, rect.y0 + 7),
            color=accent, fill=accent, width=0,
        )
        builder.page.insert_text(
            fitz.Point(rect.x0 + 10, rect.y0 + 24),
            title, fontsize=13, fontname="hebo", color=builder.colors["ink"],
        )
        wrapped_body = builder.wrap_text(body, card_w - 20, "helv", 9.2)
        yy = rect.y0 + 44
        for line in wrapped_body:
            builder.page.insert_text(
                fitz.Point(rect.x0 + 10, yy), line,
                fontsize=9.2, fontname="helv", color=builder.colors["ink"],
            )
            yy += 11
        builder.page.insert_text(
            fitz.Point(rect.x0 + 10, rect.y0 + card_h - 10),
            tagline, fontsize=8.5, fontname="hebo", color=accent,
        )

    builder.y = card_top + card_h + 20

    builder.text_block(
        "Matching strategy: a predicted reference is counted as a true positive only if it matches a gold reference on the same page, "
        "with a fuzzy title similarity of at least 85 and an identifier similarity of at least 92. "
        "This ensures the model is not rewarded for finding the right document on the wrong page, or for a title that is only vaguely similar.",
        fontsize=10.8,
        color=builder.colors["muted"],
    )

    builder.spacer(18)
    builder.text_block("Additional metrics in the evaluation report:", fontsize=11.5, fontname="hebo")
    builder.bullets(
        [
            "Field accuracy: for matched pairs, how often each individual field (title, identifier, date, document type) was extracted correctly. Useful for diagnosing where the model is imprecise even when it finds the right reference.",
            "Candidate detector metrics (V3 only): precision, recall, and page reduction for the heuristic page filter. Tells us how well the detector narrows the search space without discarding pages that contain real references.",
        ],
        fontsize=10.8,
    )

    builder.spacer(10)
    builder.text_block(
        "Note: the three headline metrics — precision, recall, and F1 — are the right numbers to watch when comparing versions. "
        "The additional metrics above are diagnostic tools that help explain why a version performs the way it does, "
        "but they do not replace the headline numbers as the primary measure of system quality.",
        fontsize=10.8,
        color=builder.colors["muted"],
    )

    builder.new_page()
    builder.section_title("Iterative Development Process", "How each version was improved")
    builder.text_block(
        "The system was iteratively improved across three versions, with each version addressing the key weaknesses observed in the previous one. After running each version on the same sample circular and evaluating it against gold annotations, the main failure patterns were identified and used to guide the next improvement."
        # "V2 was introduced because V1 produced too many false positives lik, so a validation step was added to filter the extracted list. "
        # "V3 was introduced to improve recall by reducing prompt noise. Full-page extraction was passing too much irrelevant text to the model, making it harder to focus on actual reference spans. To address this, I first use a candidate detector to process only pages that are likely to contain references, reducing unnecessary API calls. Within those pages, I identify anchor points—keywords like ‘Act’, ‘Regulation’, ‘Circular’, or dates—that typically signal a reference. I then extract small word-window chunks around these anchors and merge overlapping chunks so that closely located references are grouped together without duplicating surrounding text. This avoids sending excessive repeated context on reference-heavy pages while still preserving complete references. The result is a cleaner, more focused input that helps the model concentrate on relevant content."
        "Each change was measured through precision, recall, and F1 so its impact could be assessed in isolation.",
        fontsize=11.2,
    )
    builder.spacer(14)
    builder.section_title("Version Evolution", "What changed between V1, V2, and V3")
    builder.spacer(14)

    top = builder.y

    cards = [
        (
            fitz.Rect(builder.margin_left, top, builder.width - builder.margin_right, top + 130),
            "V1 Baseline",
            [
                "Reads the PDF page by page using PyMuPDF and sends each full page to the LLM for extraction. The model returns a structured JSON array of references which is parsed and saved.",
                "The extraction prompt is simple: a basic schema description with four informal few-shot examples covering acts, circulars, master circulars, and rules. The model is asked to extract only explicitly mentioned references and return only a JSON array.",
                f"This baseline approach produces {v1.predictions} predictions with precision {v1.precision:.4f}, recall {v1.recall:.4f}, and F1 {v1.f1:.4f}.",
            ],
            builder.colors["accent"],
        ),
        (
            fitz.Rect(builder.margin_left, top + 144, builder.width - builder.margin_right, top + 284),
            "V2 LLM Reference Validator",
            [
                "V2 was introduced because V1 produced too many false positives, especially self-references, redundant outputs, and overly generic references. To address this, a second LLM validation call was added over the complete extracted list to filter poor outputs after extraction.",
                "The extraction prompt was also improved alongside this,  examples were rewritten as full JSON objects, bad output examples were added to show the model what not to do, and clearer rules were introduced for identifier formatting, date and year separation, and splitting multi-identifier citations. The validator prompt was written to assess title and identifier together rather than rejecting on title alone.",
                f"This reduces {v2_validation['total_extracted']} raw extractions to {v2_validation['final_valid']} valid references, resulting in precision {v2.precision:.4f}, recall {v2.recall:.4f}, and F1 {v2.f1:.4f}.",
            ],
            builder.colors["accent_2"],
        ),
        (
            fitz.Rect(builder.margin_left, top + 298, builder.width - builder.margin_right, top + 488),
            "V3 Added Candidate Detector + Anchor-Based Chunking + LLM Validator",
            [
                "V3 was introduced to try and increase recall by reducing prompt noise. Even after validation, full-page extraction was still sending too much irrelevant text to the model, making it harder to focus on actual reference spans.",
                "To address this, the input is narrowed before extraction. A candidate detector first filters to only pages likely to contain references. Within those pages, anchor points like Act, Regulation, Circular, or explicit dates are identified and small word-window chunks are built around them. Overlapping chunks are merged so nearby references stay together without duplicating surrounding context.",
                "The LLM validator from V2 is kept, and the self-reference exclusion rule is moved earlier into the extraction prompt itself so that class of error is caught before validation rather than after.",
                f"In this version, {v3.candidate_pages} pages are analyzed through {v3.chunks_created} chunks, producing {v3.predictions} final references with precision {v3.precision:.4f}, recall {v3.recall:.4f}, and F1 {v3.f1:.4f}.",
            ],
            builder.colors["accent_3"],
        ),
    ]

    for rect, title, lines, accent in cards:
        builder.card(rect, title, lines, accent)

    builder.y = max(rect.y1 for rect, _, _, _ in cards) + 12
    for rect, title, lines, accent in cards:
        builder.card(rect, title, lines, accent)

    builder.y = max(rect.y1 for rect, _, _, _ in cards) + 12
    builder.new_page()
    builder.section_title("Evaluation", "Metrics")
    builder.spacer(12)
    eval_rows = [
        ["Metric", "V1", "V2", "V3"],
        ["Pages analyzed", str(v1.pages_analyzed), str(v2.pages_analyzed), str(v3.pages_analyzed)],
        ["Final predictions", str(v1.predictions), str(v2.predictions), str(v3.predictions)],
        ["Precision", f"{v1.precision:.4f}", f"{v2.precision:.4f}", f"{v3.precision:.4f}"],
        ["Recall", f"{v1.recall:.4f}", f"{v2.recall:.4f}", f"{v3.recall:.4f}"],
        ["F1", f"{v1.f1:.4f}", f"{v2.f1:.4f}", f"{v3.f1:.4f}"],
    ]
    builder.table(46, builder.y, [160, 115, 115, 109], eval_rows, header_fill=builder.colors["panel"])
    builder.spacer(22)
    builder.text_block("F1 comparison across versions:", fontsize=11.5, fontname="hebo")
    builder.bar_chart(
        46,
        builder.y + 6,
        470,
        [
            ("V1", v1.f1, builder.colors["accent"]),
            ("V2", v2.f1, builder.colors["accent_2"]),
            ("V3", v3.f1, builder.colors["accent_3"]),
        ],
    )
    # builder.spacer(20)
    # builder.text_block("Key interpretation:", fontsize=11.5, fontname="hebo")
    # builder.bullets(KEY_FINDINGS)
    # builder.spacer(10)
    # detector_rows = [
    #     ["Detector / Validation Metric", "Value"],
    #     ["V2 raw extracted", str(v2_validation["total_extracted"])],
    #     ["V2 final valid", str(v2_validation["final_valid"])],
    #     ["V2 generic rejected", str(v2_validation["llm_generic"])],
    #     ["V2 self-reference rejected", str(v2_validation["llm_self_reference"])],
    #     ["V3 raw extracted", str(v3_validation["total_extracted"])],
    #     ["V3 final valid", str(v3_validation["final_valid"])],
    #     ["V3 generic rejected", str(v3_validation["llm_generic"])],
    #     ["V3 self-reference rejected", str(v3_validation["llm_self_reference"])],
    #     ["V3 candidate detector precision", f"{v3_detector['precision']:.4f}"],
    #     ["V3 candidate detector recall", f"{v3_detector['recall']:.4f}"],
    #     ["V3 candidate detector F1", f"{v3_detector['f1']:.4f}"],
    #     ["V3 page reduction", pct(v3_detector["page_reduction"])],
    # ]
    # builder.table(46, builder.y, [240, 120], detector_rows, header_fill=builder.colors["panel"])

    # builder.new_page()
    # builder.section_title("Validation and Knowledge Graph", "Post-extraction interpretation")
    # builder.text_block(
    #     "The final pipeline is useful not only because it extracts references, but because the output can be validated and reorganized into a richer structure. In this project, the next logical layer after extraction is a knowledge graph that groups repeated titles and attaches different identifiers under the same document node.",
    #     fontsize=11.2,
    # )
    # builder.spacer(10)
    # funnel_rows = [
    #     ["Version", "Raw extracted", "Generic rejected", "Self-reference rejected", "Final valid"],
    #     [v2.name, str(v2_validation["total_extracted"]), str(v2_validation["llm_generic"]), str(v2_validation["llm_self_reference"]), str(v2_validation["final_valid"])],
    #     [v3.name, str(v3_validation["total_extracted"]), str(v3_validation["llm_generic"]), str(v3_validation["llm_self_reference"]), str(v3_validation["final_valid"])],
    # ]
    # builder.table(46, builder.y, [118, 92, 110, 130, 97], funnel_rows, header_fill=builder.colors["panel"])
    # builder.spacer(16)
    # builder.text_block("Knowledge graph extension:", fontsize=11.5, fontname="hebo")
    # builder.bullets(KNOWLEDGE_GRAPH_NOTES)

    builder.new_page()
    builder.section_title("Tools and Technologies", "Models, APIs, and libraries used")
    builder.spacer(12)

    tools_rows = [
        ["Component", "Tool / Model", "Role"],
        ["LLM — Extraction", "Gemma 3 27B (gemma-3-27b-it) via Google GenAI", "Extracts structured references from page text or chunks and returns a JSON array."],
        ["LLM — Validation", "Gemma 3 27B (gemma-3-27b-it) via Google GenAI", "Validates the full extracted reference list in a single batch call and filters false positives."],
        ["PDF Parsing", "PyMuPDF (fitz)", "Reads the input PDF page by page and extracts raw text from each page."],
        ["Pipeline Orchestration", "LangGraph (StateGraph)", "Manages the multi-node agent workflow and passes state between pipeline stages."],
        ["Experiment Tracing", "LangSmith", "Traces agent runs per version for debugging and comparison across experiments."],
        ["Data Validation", "Pydantic", "Enforces schema on all structured outputs including PageContent, DocumentReference, and ExtractionResult."],
    ]
    builder.table(46, builder.y, [110, 155, 238], tools_rows, header_fill=builder.colors["panel"])
    builder.spacer(14)
    builder.text_block(
        "Note: the same Gemma3 27B model is used for both extraction and validation across all versions. "
        "Temperature is set to 0.0 in all calls to minimise variability and ensure reproducible outputs across runs.",
        fontsize=10.8,
        color=builder.colors["muted"],
    )
    builder.spacer(8)
    builder.text_block(
        "A stronger model would likely improve extraction precision, recall, and validation quality further, especially on dense pages with nested or ambiguous citations.",
        fontsize=10.8,
        color=builder.colors["muted"],
    )

    builder.new_page()
    builder.section_title("Discussion", "Limitations and Next Steps")
    builder.bullets(LIMITATIONS)
    builder.spacer(10)
    # closing_rect = fitz.Rect(46, builder.y, builder.width - 46, builder.y + 122)
    # builder.page.draw_rect(closing_rect, color=builder.colors["line"], fill=(1, 1, 1), width=0.8)
    # builder.page.draw_rect(
    #     fitz.Rect(closing_rect.x0, closing_rect.y0, closing_rect.x1, closing_rect.y0 + 9),
    #     color=builder.colors["accent_3"],
    #     fill=builder.colors["accent_3"],
    #     width=0,
    # )
    # builder.page.insert_text(
    #     fitz.Point(closing_rect.x0 + 16, closing_rect.y0 + 28),
    #     "Conclusion",
    #     fontsize=14,
    #     fontname="hebo",
    #     color=builder.colors["ink"],
    # )
    # builder.y = closing_rect.y0 + 54
    # builder.text_block(
    #     "Based on the actual code paths in agent_v1.py, agent_v2.py, and agent_v3.py, the strongest final system is V3. It keeps the same structured extraction objective as the earlier versions, but improves the input selection stage through candidate detection, improves prompt focus through anchor-based chunking, and still uses a dedicated LLM validation stage for the final extracted list. The final_experiments metrics show that this combination produces the best overall precision, recall, F1, and hallucination profile among the three versions.",
    #     fontsize=11.2,
    #     width=closing_rect.width - 32,
    #     x=closing_rect.x0 + 16,
    # )

    builder.save(PDF_PATH)
    return PDF_PATH


if __name__ == "__main__":
    output = build_report()
    print(f"Saved report to {output}")
