"""
Evaluate extracted references against gold annotations.

Features:
- Works on plain prediction JSON files or experiment run JSON files
- Creates `evaluations/` automatically
- If given an experiment run JSON, writes a matching evaluation file:
  evaluations/<run_id>_evaluation.json
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from rapidfuzz import fuzz
from pydantic import BaseModel

from experiment_tracker import update_run_with_evaluation


class Reference(BaseModel):
    title: str
    document_type: Optional[str] = None
    identifier: Optional[str] = None
    date: Optional[str] = None
    source_page: int
    evidence_text: str


@dataclass
class MatchMetrics:
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int


def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_references_from_json(path: Path) -> List[Reference]:
    data = load_json(path)

    refs: Sequence[dict] = []
    if "references" in data and isinstance(data["references"], list):
        refs = data["references"]
    elif "predictions" in data and isinstance(data["predictions"], dict):
        refs = data["predictions"].get("references", [])

    results = []
    for item in refs:
        if not isinstance(item, dict):
            continue
        try:
            results.append(Reference(**item))
        except Exception:
            continue
    return results


def reference_based_match(
    pred: Reference,
    gold: Reference,
    title_threshold: float = 85.0,
    identifier_threshold: float = 92.0,
) -> bool:
    if pred.source_page != gold.source_page:
        return False

    pred_title = normalize_text(pred.title)
    gold_title = normalize_text(gold.title)
    if fuzz.token_set_ratio(pred_title, gold_title) < title_threshold:
        return False

    pred_id = normalize_text(pred.identifier) if pred.identifier else ""
    gold_id = normalize_text(gold.identifier) if gold.identifier else ""

    if not pred_id and not gold_id:
        return True
    if not pred_id or not gold_id:
        return False

    return fuzz.ratio(pred_id, gold_id) >= identifier_threshold


def greedy_one_to_one_matching(
    predictions: List[Reference],
    gold_refs: List[Reference],
    title_threshold: float = 85.0,
    identifier_threshold: float = 92.0,
) -> Tuple[List[Tuple[int, int]], Set[int], Set[int]]:
    scores = []
    for pred_idx, pred in enumerate(predictions):
        for gold_idx, gold in enumerate(gold_refs):
            if not reference_based_match(pred, gold, title_threshold, identifier_threshold):
                continue
            title_score = fuzz.token_set_ratio(normalize_text(pred.title), normalize_text(gold.title))
            pred_id = normalize_text(pred.identifier) if pred.identifier else ""
            gold_id = normalize_text(gold.identifier) if gold.identifier else ""
            if pred_id and gold_id:
                identifier_score = fuzz.ratio(pred_id, gold_id)
            elif not pred_id and not gold_id:
                identifier_score = 100.0
            else:
                identifier_score = 0.0
            combined_score = (0.6 * title_score) + (0.4 * identifier_score)
            scores.append((combined_score, pred_idx, gold_idx))

    scores.sort(reverse=True, key=lambda item: item[0])

    matched_pairs: List[Tuple[int, int]] = []
    matched_preds: Set[int] = set()
    matched_golds: Set[int] = set()

    for _, pred_idx, gold_idx in scores:
        if pred_idx in matched_preds or gold_idx in matched_golds:
            continue
        matched_pairs.append((pred_idx, gold_idx))
        matched_preds.add(pred_idx)
        matched_golds.add(gold_idx)

    unmatched_preds = set(range(len(predictions))) - matched_preds
    unmatched_golds = set(range(len(gold_refs))) - matched_golds
    return matched_pairs, unmatched_preds, unmatched_golds


def compute_prf(tp: int, fp: int, fn: int) -> MatchMetrics:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) else 0.0
    return MatchMetrics(precision=precision, recall=recall, f1=f1, tp=tp, fp=fp, fn=fn)


def compute_field_accuracy(
    predictions: List[Reference],
    gold_refs: List[Reference],
    matched_pairs: List[Tuple[int, int]],
    field_name: str,
) -> Dict[str, Any]:
    correct = 0
    total = len(matched_pairs)
    for pred_idx, gold_idx in matched_pairs:
        pred_val = getattr(predictions[pred_idx], field_name)
        gold_val = getattr(gold_refs[gold_idx], field_name)
        if field_name == "source_page":
            if pred_val == gold_val:
                correct += 1
        else:
            if normalize_text(str(pred_val) if pred_val else "") == normalize_text(str(gold_val) if gold_val else ""):
                correct += 1
    return {
        "accuracy": round(correct / total, 4) if total else 0.0,
        "correct": correct,
        "total_matched": total,
    }

def evaluate_candidate_detector(candidate_pages: List[int], gold_refs: List[Reference], total_pages: int) -> Dict[str, Any]:
    gold_pages = set(ref.source_page for ref in gold_refs)
    candidate_set = set(candidate_pages)
    tp = len(candidate_set & gold_pages)
    fp = len(candidate_set - gold_pages)
    fn = len(gold_pages - candidate_set)
    metrics = compute_prf(tp, fp, fn)
    return {
        "precision": round(metrics.precision, 4),
        "recall": round(metrics.recall, 4),
        "f1": round(metrics.f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "candidate_pages_count": len(candidate_pages),
        "gold_pages_count": len(gold_pages),
        "total_pages": total_pages,
        "page_reduction": round((total_pages - len(candidate_pages)) / total_pages, 4) if total_pages else 0.0,
        "missed_reference_pages": sorted(gold_pages - candidate_set),
    }


def perform_error_analysis(
    predictions: List[Reference],
    gold_refs: List[Reference],
    matched_pairs: List[Tuple[int, int]],
    unmatched_preds: Set[int],
    unmatched_golds: Set[int],
) -> Dict[str, Any]:
    false_positives = [
        {
            "title": predictions[idx].title,
            "identifier": predictions[idx].identifier,
            "page": predictions[idx].source_page,
            "evidence": predictions[idx].evidence_text[:100] + "..." if len(predictions[idx].evidence_text) > 100 else predictions[idx].evidence_text,
        }
        for idx in unmatched_preds
    ]
    false_negatives = [
        {
            "title": gold_refs[idx].title,
            "identifier": gold_refs[idx].identifier,
            "page": gold_refs[idx].source_page,
            "evidence": gold_refs[idx].evidence_text[:100] + "..." if len(gold_refs[idx].evidence_text) > 100 else gold_refs[idx].evidence_text,
        }
        for idx in unmatched_golds
    ]
    field_mismatches: Dict[str, List[Dict[str, Any]]] = {}
    for pred_idx, gold_idx in matched_pairs:
        pred = predictions[pred_idx]
        gold = gold_refs[gold_idx]
        for field in ["title", "document_type", "identifier", "date"]:
            pred_norm = normalize_text(str(getattr(pred, field)) if getattr(pred, field) else "")
            gold_norm = normalize_text(str(getattr(gold, field)) if getattr(gold, field) else "")
            if pred_norm != gold_norm:
                field_mismatches.setdefault(field, []).append(
                    {
                        "predicted": getattr(pred, field),
                        "gold": getattr(gold, field),
                        "page": pred.source_page,
                    }
                )
    return {
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "false_positives_count": len(false_positives),
        "false_negatives_count": len(false_negatives),
        "field_mismatches": field_mismatches,
        "field_mismatch_counts": {key: len(value) for key, value in field_mismatches.items()},
    }


def infer_default_output(pred_path: Path) -> Path:
    eval_dir = Path("evaluations")
    eval_dir.mkdir(exist_ok=True)
    stem = pred_path.stem
    return eval_dir / f"{stem}_evaluation.json"


def maybe_load_candidate_pages(path: Optional[Path]) -> Optional[List[int]]:
    if not path:
        return None
    data = load_json(path)
    if isinstance(data, dict) and isinstance(data.get("candidate_pages"), list):
        return [int(x) for x in data["candidate_pages"]]
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate compliance reference extraction runs")
    parser.add_argument("--gold", required=True, help="Gold annotations JSON file")
    parser.add_argument("--pred", required=True, help="Predictions JSON file or experiment run JSON file")
    parser.add_argument("--candidate-pages", help="Optional candidate pages JSON")
    parser.add_argument("--total-pages", type=int, help="Optional total pages for detector eval")
    parser.add_argument("--output", help="Optional output JSON path")
    parser.add_argument("--title-threshold", type=float, default=85.0)
    parser.add_argument("--identifier-threshold", type=float, default=92.0)
    args = parser.parse_args()

    gold_path = Path(args.gold)
    pred_path = Path(args.pred)
    output_path = Path(args.output) if args.output else infer_default_output(pred_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    gold_refs = load_references_from_json(gold_path)
    predictions = load_references_from_json(pred_path)

    candidate_pages = maybe_load_candidate_pages(Path(args.candidate_pages)) if args.candidate_pages else None

    matched_pairs, unmatched_preds, unmatched_golds = greedy_one_to_one_matching(
        predictions,
        gold_refs,
        title_threshold=args.title_threshold,
        identifier_threshold=args.identifier_threshold,
    )

    prf = compute_prf(len(matched_pairs), len(unmatched_preds), len(unmatched_golds))
    extraction_metrics = {
        "precision": round(prf.precision, 4),
        "recall": round(prf.recall, 4),
        "f1": round(prf.f1, 4),
        "tp": prf.tp,
        "fp": prf.fp,
        "fn": prf.fn,
        "total_predictions": len(predictions),
        "total_gold": len(gold_refs),
        "matching_strategy": "reference_based (page + fuzzy title + fuzzy identifier)",
        "title_threshold": args.title_threshold,
        "identifier_threshold": args.identifier_threshold,
    }

    field_metrics = {
        "field_accuracies": {
            field: compute_field_accuracy(predictions, gold_refs, matched_pairs, field)
            for field in ["title", "document_type", "identifier", "date", "source_page"]
        },
        "note": "Computed on matched reference pairs only",
    }

    candidate_detector_metrics = None
    if candidate_pages is not None and args.total_pages is not None:
        candidate_detector_metrics = evaluate_candidate_detector(candidate_pages, gold_refs, args.total_pages)

    report = {
        "extraction_metrics": extraction_metrics,
        "field_metrics": field_metrics,
        "candidate_detector_metrics": candidate_detector_metrics,
        "error_analysis": perform_error_analysis(predictions, gold_refs, matched_pairs, unmatched_preds, unmatched_golds),
    }

    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    pred_data = load_json(pred_path)
    if isinstance(pred_data, dict) and "run_id" in pred_data and "predictions" in pred_data:
        update_run_with_evaluation(str(pred_path), report)

    print(f"Saved evaluation to: {output_path}")


if __name__ == "__main__":
    main()
