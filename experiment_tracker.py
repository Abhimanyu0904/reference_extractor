"""
Experiment Tracking System

Track extraction experiments with:
- Version metadata
- Predictions
- Evaluation results (added later)
"""

import json
from typing import Dict, Any, Optional, List
from datetime import datetime
from pathlib import Path
from pydantic import BaseModel


class ExperimentRun(BaseModel):
    """Complete experiment run metadata and results."""
    run_id: str
    timestamp: str
    version: str
    agent_file: str
    predictions: Dict[str, Any]
    evaluation: Optional[Dict[str, Any]] = None
    notes: str = ""


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def generate_run_id(version: str, pdf_name: str) -> str:
    """
    Generate a unique run ID.

    Args:
        version: Version identifier (e.g., "v1", "v2")
        pdf_name: Name of PDF being processed

    Returns:
        Run ID string
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    pdf_stem = Path(pdf_name).stem
    return f"run_{timestamp}_{version}_{pdf_stem}"


def create_run_metadata(
    version: str,
    agent_file: str,
    predictions: Dict[str, Any],
    pdf_path: str,
    notes: str = ""
) -> ExperimentRun:
    """
    Create experiment run metadata.

    Args:
        version: Version identifier
        agent_file: Path to agent file
        predictions: Predictions dict (from ExtractionResult)
        pdf_path: Path to PDF
        notes: Optional notes

    Returns:
        ExperimentRun object
    """
    run_id = generate_run_id(version, pdf_path)
    timestamp = datetime.now().isoformat()

    return ExperimentRun(
        run_id=run_id,
        timestamp=timestamp,
        version=version,
        agent_file=agent_file,
        predictions=predictions,
        evaluation=None,
        notes=notes
    )


def save_run(run: ExperimentRun, output_dir: str = "experiments") -> str:
    """
    Save experiment run to JSON file.

    Args:
        run: ExperimentRun object
        output_dir: Directory to save experiment runs

    Returns:
        Path to saved file
    """
    # Create output directory
    Path(output_dir).mkdir(exist_ok=True)

    # Save to file
    output_path = Path(output_dir) / f"{run.run_id}.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(run.model_dump(), f, indent=2, ensure_ascii=False)

    print(f" Experiment run saved to: {output_path}")
    return str(output_path)


def load_run(run_path: str) -> ExperimentRun:
    """
    Load experiment run from JSON file.

    Args:
        run_path: Path to run JSON file

    Returns:
        ExperimentRun object
    """
    with open(run_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    return ExperimentRun(**data)


def update_run_with_evaluation(
    run_path: str,
    evaluation: Dict[str, Any]
) -> str:
    """
    Update an existing run with evaluation results.

    Args:
        run_path: Path to run JSON file
        evaluation: Evaluation results dict

    Returns:
        Path to updated file
    """
    # Load existing run
    run = load_run(run_path)

    # Update evaluation
    run.evaluation = evaluation

    # Save updated run
    with open(run_path, 'w', encoding='utf-8') as f:
        json.dump(run.model_dump(), f, indent=2, ensure_ascii=False)

    print(f" Updated experiment run with evaluation: {run_path}")
    return run_path


def list_runs(output_dir: str = "experiments", version: Optional[str] = None) -> List[str]:
    """
    List all experiment runs.

    Args:
        output_dir: Directory containing experiment runs
        version: Optional version filter (e.g., "v1")

    Returns:
        List of run file paths
    """
    experiment_dir = Path(output_dir)
    if not experiment_dir.exists():
        return []

    # Get all JSON files
    run_files = list(experiment_dir.glob("run_*.json"))

    # Filter by version if specified
    if version:
        filtered_files = []
        for run_file in run_files:
            run = load_run(str(run_file))
            if run.version == version:
                filtered_files.append(str(run_file))
        return filtered_files

    return [str(f) for f in run_files]


def print_run_summary(run: ExperimentRun):
    """
    Pretty-print experiment run summary.

    Args:
        run: ExperimentRun object
    """
    print("\n" + "=" * 80)
    print(" EXPERIMENT RUN SUMMARY")
    print("=" * 80)
    print(f"Run ID:      {run.run_id}")
    print(f"Timestamp:   {run.timestamp}")
    print(f"Version:     {run.version}")
    print(f"Agent File:  {run.agent_file}")
    print(f"Notes:       {run.notes}")

    print("\n" + "-" * 80)
    print("Predictions:")
    print("-" * 80)
    print(f"  PDF: {run.predictions.get('pdf_path', 'N/A')}")
    print(f"  Total Pages: {run.predictions.get('total_pages', 'N/A')}")
    print(f"  Pages Analyzed: {run.predictions.get('pages_analyzed', 'N/A')}")
    print(f"  References Found: {len(run.predictions.get('references', []))}")

    if run.evaluation:
        print("\n" + "-" * 80)
        print("Evaluation:")
        print("-" * 80)
        em = run.evaluation.get("extraction_metrics", {})
        print(f"  Precision: {em.get('precision', 'N/A')}")
        print(f"  Recall:    {em.get('recall', 'N/A')}")
        print(f"  F1:        {em.get('f1', 'N/A')}")

    print("\n" + "=" * 80)


# ============================================================================
# VERSION-SPECIFIC HELPERS
# ============================================================================

def create_v1_run(
    predictions: Dict[str, Any],
    pdf_path: str,
    notes: str = "Simple baseline version using full-page extraction."
) -> ExperimentRun:
    """
    Create experiment run for V1 baseline.

    Args:
        predictions: Predictions dict
        pdf_path: Path to PDF
        notes: Optional notes

    Returns:
        ExperimentRun object
    """
    return create_run_metadata(
        version="v1",
        agent_file="agent_v1.py",
        predictions=predictions,
        pdf_path=pdf_path,
        notes=notes
    )


def create_v2_run(
    predictions: Dict[str, Any],
    pdf_path: str,
    notes: str = "V2 iteration with rule-based validator to filter hallucinated and low-quality references."
) -> ExperimentRun:
    """
    Create experiment run for V2 (with validator).

    Args:
        predictions: Predictions dict
        pdf_path: Path to PDF
        notes: Optional notes

    Returns:
        ExperimentRun object
    """
    return create_run_metadata(
        version="v2",
        agent_file="agent_v2_validator.py",
        predictions=predictions,
        pdf_path=pdf_path,
        notes=notes
    )


def create_v3_run(
    predictions: Dict[str, Any],
    pdf_path: str,
    notes: str = "V3 iteration with candidate detection, chunking, and V2 validator filtering."
) -> ExperimentRun:
    """
    Create experiment run for V3 (with chunking and validator).

    Args:
        predictions: Predictions dict
        pdf_path: Path to PDF
        notes: Optional notes

    Returns:
        ExperimentRun object
    """
    return create_run_metadata(
        version="v3",
        agent_file="agent_v3.py",
        predictions=predictions,
        pdf_path=pdf_path,
        notes=notes
    )


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    # Example: Create a dummy V1 run
    dummy_predictions = {
        "pdf_path": "sample_circular.pdf",
        "total_pages": 10,
        "pages_analyzed": 10,
        "references": [
            {
                "title": "SEBI (Custodian) Regulations, 1996",
                "document_type": "regulation",
                "identifier": "Regulation 19B",
                "date": None,
                "source_page": 4,
                "evidence_text": "Regulation 19B in the Custodian Regulations"
            }
        ]
    }

    # Create run
    run = create_v1_run(
        predictions=dummy_predictions,
        pdf_path="sample_circular.pdf"
    )

    # Print summary
    print_run_summary(run)

    # Save run
    save_run(run)

    # List all runs
    print("\n All experiment runs:")
    for run_file in list_runs():
        print(f"  - {run_file}")
