"""
CLI entry point for V2 validator compliance reference extraction agent.

Usage:
    python main_v2.py <path_to_pdf> [--save-experiment]
"""

import sys
import json
from pathlib import Path

from agent_v2 import extract_references, print_results
from experiment_tracker import create_v2_run, save_run, print_run_summary


def main():
    """Main function to run the V2 validator agent."""

    # Check command line arguments
    if len(sys.argv) < 2:
        print("Usage: python main_v2.py <path_to_pdf> [--save-experiment]")
        print("\nOptions:")
        print("  --save-experiment    Save experiment run to experiments/ directory")
        print("\nExample:")
        print("  python main_v2.py sample_circular.pdf --save-experiment")
        sys.exit(1)

    pdf_path = sys.argv[1]
    save_experiment = "--save-experiment" in sys.argv

    # Check if file exists
    if not Path(pdf_path).exists():
        print(f"Error: PDF file not found: {pdf_path}")
        sys.exit(1)

    print("\n Starting V2 Validator Compliance Reference Extraction Agent")
    print(f"Target: {pdf_path}")
    print(f"Save experiment: {'Yes' if save_experiment else 'No'}\n")

    try:
        # Run extraction
        result = extract_references(pdf_path)

        # Print results to console
        print_results(result)

        # Save predictions JSON
        base_path = Path(pdf_path).stem + "_v2_predictions"
        predictions_path = base_path + ".json"

        predictions_dict = result.model_dump()
        with open(predictions_path, 'w', encoding='utf-8') as f:
            json.dump(predictions_dict, f, indent=2, ensure_ascii=False)

        print(f"\n Predictions saved to: {predictions_path}")

        # Optionally save experiment run
        if save_experiment:
            print("\n Saving experiment run...")

            run = create_v2_run(
                predictions=predictions_dict,
                pdf_path=pdf_path,
                notes="V2 validator run with rule-based filtering of hallucinated and low-quality references."
            )

            run_path = save_run(run)
            print_run_summary(run)

            print(f"\n Experiment run saved to: {run_path}")
            print("\n To add evaluation results later, run:")
            print(f"   python evaluation.py --gold <gold_file> --pred {predictions_path}")
            print("   Then use experiment_tracker.update_run_with_evaluation()")

    except Exception as e:
        print(f"\n Error during extraction: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
