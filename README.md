# Run And Evaluate

## Setup
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Configure your `.env` file:
```env
# Required
GEMINI_API_KEY=your_key_here

# Optional — enables LangSmith tracing
LANGCHAIN_TRACING=true
LANGCHAIN_API_KEY=your_langsmith_key_here
LANGCHAIN_PROJECT=compliance-reference-extraction
```

Get your Gemini key at https://aistudio.google.com/apikey and your LangSmith key at https://smith.langchain.com. LangSmith is optional — the agents run fine without it.

## Running the Agents

To run the latest agent (V3):
```bash
python3 main_v3.py sample_circular.pdf
```

Add `--save-experiment` to save the run output to the `experiments/` folder:
```bash
python3 main_v3.py sample_circular.pdf --save-experiment
```

To run earlier versions, replace `main_v3.py` with `main_v2.py` or `main_v1.py`.

## Evaluating
```bash
python3 evaluation.py \
  --gold ./sample_circular_annotated.json \
  --pred <path_of_prediction_file inside experiments folder>
```

The evaluation script creates the `evaluations/` folder automatically and writes a matching evaluation file based on the prediction filename.

For V3, pass `--candidate-pages` to also get detector metrics (precision, recall, page reduction):
```bash
python3 evaluation.py \
  --gold ./sample_circular_annotated.json \
  --pred <path_of_prediction_file> \
  --candidate-pages outputs/sample_circular_candidate_pages.json \
  --total-pages 10
```

## Notes

- `--candidate-pages` is optional and only affects whether detector metrics appear in the output. The rest of the evaluation runs fine without it.
