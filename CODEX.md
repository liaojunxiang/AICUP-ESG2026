# ESG Sustainability Commitment Verification Competition (AICUP 2026)

## Project Overview
This workspace contains the dataset, source documents, RAG index, and evaluation scripts for the ESG Sustainability Commitment Verification Competition (AICUP 2026).

The task is to identify and verify sustainability commitments in corporate ESG reports. Each sample asks the model to predict four labels:

- `promise_status`: Whether the text contains a sustainability commitment.
- `evidence_status`: Whether supporting evidence exists.
- `evidence_quality`: Whether the evidence is clear, unclear, misleading, or not applicable.
- `verification_timeline`: When the commitment can be verified.

## Important Files
- `scripts/rag_evaluator.py`: Main RAG prediction and evaluation script.
- `scripts/build_rag_db.py`: Builds the analytical summary cache and ChromaDB RAG index.
- `scripts/sync_chromadb.py`: Syncs cached summaries into ChromaDB.
- `data/vpesg_train_900.csv`: Training split used for RAG examples.
- `data/vpesg_val_100.csv`: Validation set with labels.
- `data/vpesg_4k_train_1000.csv/json/xlsx`: Full labeled dataset variants.
- `rag_summaries_cache.jsonl`: Cached train-set analytical summaries.
- `records/`: Prediction outputs, metrics, and error logs.
- `scripts/viewer.html`: Local browser viewer for JSONL analysis outputs.
- `images_db/`: Page images used for multimodal inference.
- `chroma_db/`: Persistent ChromaDB index.
- `PDF/`: Original ESG report PDFs.
- `PDF_cut/`: Cropped or page-level PDF files.

## Dataset Schema
Each dataset row includes:

- `id`: Unique sample identifier.
- `data`: Raw text segment extracted from an ESG report.
- `esg_type`: ESG category, such as `E`, `S`, `G`, or combined labels.
- `promise_status`: `Yes` or `No`.
- `promise_string`: Text span representing the promise.
- `verification_timeline`: `already`, `within_2_years`, `between_2_and_5_years`, `more_than_5_years`, or blank/N/A.
- `evidence_status`: `Yes`, `No`, or blank/N/A.
- `evidence_string`: Text span representing evidence.
- `evidence_quality`: `Clear`, `Not Clear`, `Misleading`, or blank/N/A.
- `company`, `ticker`: Company metadata.
- `page_number`: Source PDF page number.
- `pdf_url`: Original sustainability report URL.

## Common Commands
Run commands from the project root. Scripts under `scripts/` also switch their working directory to the project root on startup, so project-relative paths such as `data/`, `records/`, and `images_db/` remain stable.

Run prediction and evaluate after completion:

```bash
python3 scripts/rag_evaluator.py --evaluate
```

Resume an existing prediction file:

```bash
python3 scripts/rag_evaluator.py --output records/new_predictions.jsonl --resume --evaluate
```

Overwrite and rerun a prediction file:

```bash
python3 scripts/rag_evaluator.py --output records/new_predictions.jsonl --overwrite --evaluate
```

Evaluate an existing prediction file without calling the model:

```bash
python3 scripts/rag_evaluator.py --evaluate-only --output records/val_rag_predictions_20260503_1530.jsonl
```

Run a small smoke test:

```bash
python3 scripts/rag_evaluator.py --output records/smoke_predictions.jsonl --overwrite --max-rows 5 --evaluate
```

Check Python syntax:

```bash
python3 -m py_compile scripts/rag_evaluator.py scripts/build_rag_db.py scripts/sync_chromadb.py
```

## Labeling Notes
- If `promise_status` is `No`, the other three labels should be `N/A`.
- Existing achievements, awards, governance structures, risk identification, materiality analysis, and disclosure processes are not necessarily commitments unless they express a concrete or ongoing obligation.
- `evidence_quality` is only meaningful when `evidence_status` is `Yes`.
- Use `within_2_years` only when the text clearly indicates a one-to-two-year verification window.
- Long-term targets such as 2030, 2050, net zero, or multi-year transformation goals usually map to `more_than_5_years`.

## Cleanup Guidance
Safe cleanup candidates:

- `.DS_Store`
- `__pycache__/`
- Empty `*.jsonl` prediction files
- Old error logs after their corresponding run is no longer needed

Do not delete without explicit confirmation:

- `PDF/`
- `PDF_cut/`
- `images_db/`
- `chroma_db/`
- `rag_summaries_cache.jsonl`
- Labeled dataset files
