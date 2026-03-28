# Repo File Guide

## Agent Files

The three core files implement the versioned extraction pipelines:

- `agent_v1.py` — baseline extractor, full-page extraction with no filtering or validation
- `agent_v2.py` — adds an LLM validation step after extraction to filter false positives
- `agent_v3.py` — adds candidate page detection and anchor-based chunking before extraction, then validates

## Entry Points

- `main_v1.py` — CLI runner for V1, saves predictions and optionally an experiment record
- `main_v2.py` — CLI runner for V2, same interface as V1
- `main_v3.py` — CLI runner for V3. Note: currently imports `agent_v3_final` — verify this matches your working file before running

## Support Files

- `experiment_tracker.py` — called internally by the main runners to save and manage experiment records
- `requirements.txt` — Python dependencies
- `.env` — local environment variables, primarily `GEMINI_API_KEY`
- `README.md` — project overview and setup notes