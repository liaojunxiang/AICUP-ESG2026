# ESG Sustainability Commitment Verification Competition (AICUP 2026) Dataset

## Project Overview
This project contains the dataset and source documents for the **ESG Sustainability Commitment Verification Competition (AICUP 2026)**. The goal of the competition is to develop AI models capable of identifying and verifying sustainability commitments made by companies in their annual ESG (Environmental, Social, and Governance) reports.

The dataset focuses on extracting "promises" (commitments) and "evidence" (verification of those commitments) from raw text segments of corporate sustainability reports.

## Directory Structure
- `data/vpesg_4k_train_1000.csv/json/xlsx`: The primary training dataset containing 1,000 labeled examples.
- `PDF/`: Source PDF reports for the companies included in the dataset.
- `PDF_cut/`: Cropped or segmented PDF files corresponding to the specific pages mentioned in the dataset.
- `scripts/viewer.html`: Local browser viewer for JSONL analysis outputs.
- `scripts/*.py`: Project scripts. They automatically run relative to the project root.
- `error/`: Contains error logs and previous versions of the dataset.
    - `failed_downloads.csv`: List of source URLs that failed to download.
    - `vpesg4k_train_1000 V1.csv/json`: Version 1 of the training data.

## Dataset Schema
Each entry in the dataset includes:
- `id`: Unique identifier for the entry.
- `data`: Raw text segment extracted from the ESG report.
- `esg_type`: Classification of the commitment (E: Environmental, S: Social, G: Governance).
- `promise_status`: Whether the text contains a sustainability promise (Yes/No).
- `promise_string`: The specific text representing the promise.
- `verification_timeline`: The expected timeline for verification (e.g., "already", "between_2_and_5_years").
- `evidence_status`: Whether evidence exists to support the promise (Yes/No).
- `evidence_string`: The specific text representing the evidence.
- `evidence_quality`: The clarity of the evidence (e.g., "Clear", "Not Clear").
- `company` & `ticker`: Identifying information for the corporation.
- `page_number`: The page in the source PDF where the text was found.
- `pdf_url`: Original URL of the sustainability report.

## Usage
This directory is intended for researchers and participants of the AICUP 2026 competition. The data can be used to:
1. Train Natural Language Processing (NLP) models for text classification and information extraction.
2. Develop verification systems to cross-reference corporate promises with provided evidence.
3. Analyze trends in corporate sustainability reporting across different industries.
