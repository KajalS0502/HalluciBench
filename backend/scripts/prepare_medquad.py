import os
import json
import random
import zipfile
import urllib.request
import xml.etree.ElementTree as ET
from typing import List, Dict, Any
from collections import Counter
from app.data.medquad_loader import MedQuADLoader, MedQuADRecord
from app.core.logger import logger

MEDQUAD_ZIP_URL = "https://github.com/abachaa/MedQuAD/archive/refs/heads/master.zip"

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEDQUAD_DIR = os.path.join(BASE_DIR, "data", "medquad")
RAW_DIR = os.path.join(MEDQUAD_DIR, "raw")
PROCESSED_DIR = os.path.join(MEDQUAD_DIR, "processed")
BENCHMARK_DIR = os.path.join(MEDQUAD_DIR, "benchmark")

TARGET_QTYPES = ["information", "causes", "symptoms", "treatment", "diagnosis", "prevention"]
PILOT_SIZE = 800
SEED = 42

def ensure_directories():
    """Creates required data directories if they do not exist."""
    for d in [RAW_DIR, PROCESSED_DIR, BENCHMARK_DIR]:
        os.makedirs(d, exist_ok=True)

def download_and_extract_medquad():
    """
    Downloads and extracts the official MedQuAD repository if raw XML files are missing.
    """
    ensure_directories()
    
    # Check if raw files exist
    existing_xmls = []
    for root, _, files in os.walk(RAW_DIR):
        for file in files:
            if file.endswith(".xml"):
                existing_xmls.append(os.path.join(root, file))

    if existing_xmls:
        print(f"[MedQuAD Ingestion] Found {len(existing_xmls)} existing raw XML files in '{RAW_DIR}'. Skipping download.")
        return len(existing_xmls)

    print(f"[MedQuAD Ingestion] Downloading official MedQuAD archive from '{MEDQUAD_ZIP_URL}'...")
    zip_path = os.path.join(MEDQUAD_DIR, "medquad_master.zip")
    
    try:
        urllib.request.urlretrieve(MEDQUAD_ZIP_URL, zip_path)
        print(f"[MedQuAD Ingestion] Download complete ({os.path.getsize(zip_path)} bytes). Extracting...")
        
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(RAW_DIR)

        # Remove temporary zip file
        if os.path.exists(zip_path):
            os.remove(zip_path)

        xml_count = 0
        for root, _, files in os.walk(RAW_DIR):
            for file in files:
                if file.endswith(".xml"):
                    xml_count += 1

        print(f"[MedQuAD Ingestion] Extraction successful. Found {xml_count} XML files.")
        return xml_count

    except Exception as e:
        print(f"[MedQuAD Ingestion] Error downloading MedQuAD archive: {e}")
        return 0

def create_stratified_pilot_subset(records: List[MedQuADRecord], target_size: int = 800, seed: int = 42) -> List[MedQuADRecord]:
    """
    Creates a deterministic, stratified pilot subset of target_size records
    covering all available NIH source collections and key question types.
    """
    random.seed(seed)

    # Filter to records with valid answers
    answered_records = [r for r in records if r.has_answer and r.answer.strip()]

    if len(answered_records) <= target_size:
        return sorted(answered_records, key=lambda x: x.record_id)

    # Group records by (source, qtype)
    groups: Dict[tuple, List[MedQuADRecord]] = {}
    for r in answered_records:
        key = (r.source, r.qtype)
        if key not in groups:
            groups[key] = []
        groups[key].append(r)

    # Shuffle each group deterministically
    for key in groups:
        random.shuffle(groups[key])

    pilot_subset: List[MedQuADRecord] = []
    keys = list(groups.keys())

    # Round-robin sampling across groups to balance sources and question types
    while len(pilot_subset) < target_size and any(groups[k] for k in keys):
        for k in keys:
            if groups[k]:
                pilot_subset.append(groups[k].pop(0))
                if len(pilot_subset) >= target_size:
                    break

    # Sort pilot records deterministically by record_id
    pilot_subset.sort(key=lambda x: x.record_id)
    return pilot_subset

def run_preparation():
    ensure_directories()
    
    xml_count = download_and_extract_medquad()
    
    print("\n[1/5] Ingesting and parsing MedQuAD XML files...")
    loader = MedQuADLoader()
    raw_records = loader.load_raw_dataset(RAW_DIR)
    
    total_records = len(raw_records)
    answered_records = [r for r in raw_records if r.has_answer and r.answer.strip()]
    unanswered_records = [r for r in raw_records if not r.has_answer or not r.answer.strip()]
    
    print(f"  - Total Discovered Records: {total_records}")
    print(f"  - Answered Records:         {len(answered_records)}")
    print(f"  - Unanswered/Empty Records: {len(unanswered_records)}")

    print("\n[2/5] Deduplicating records...")
    unique_records, duplicate_count = loader.deduplicate_records(raw_records)
    print(f"  - Unique Records:           {len(unique_records)}")
    print(f"  - Duplicate Records Found:  {duplicate_count}")

    source_counts = Counter(r.source for r in unique_records)
    qtype_counts = Counter(r.qtype for r in unique_records)
    focus_counts = Counter(r.focus for r in unique_records)

    # Export processed full dataset JSON
    print("\n[3/5] Exporting full processed dataset...")
    processed_filepath = os.path.join(PROCESSED_DIR, "medquad_all_processed.json")
    with open(processed_filepath, "w", encoding="utf-8") as f:
        json.dump([r.model_dump() for r in unique_records], f, indent=2)
    print(f"  - Exported {len(unique_records)} processed records to '{processed_filepath}'")

    # Create Pilot Subset
    print(f"\n[4/5] Creating stratified pilot subset ({PILOT_SIZE} records)...")
    pilot_records = create_stratified_pilot_subset(unique_records, target_size=PILOT_SIZE, seed=SEED)
    pilot_source_counts = Counter(r.source for r in pilot_records)
    pilot_qtype_counts = Counter(r.qtype for r in pilot_records)

    benchmark_subset_items = [loader.to_benchmark_item(r) for r in pilot_records]
    subset_filepath = os.path.join(BENCHMARK_DIR, "medquad_pilot_subset.json")
    with open(subset_filepath, "w", encoding="utf-8") as f:
        json.dump(benchmark_subset_items, f, indent=2)
    print(f"  - Exported {len(benchmark_subset_items)} benchmark question items to '{subset_filepath}'")

    # Create Retrieval Evidence Corpus
    retrieval_corpus_chunks = [loader.to_retrieval_chunk(r) for r in pilot_records]
    corpus_filepath = os.path.join(BENCHMARK_DIR, "medquad_pilot_corpus.json")
    with open(corpus_filepath, "w", encoding="utf-8") as f:
        json.dump(retrieval_corpus_chunks, f, indent=2)
    print(f"  - Exported {len(retrieval_corpus_chunks)} retrieval evidence chunks to '{corpus_filepath}'")

    # Export Statistical Reports
    print("\n[5/5] Generating dataset statistics reports...")
    stats_data = {
        "dataset_summary": {
            "total_xml_files": xml_count,
            "total_qa_records": total_records,
            "answered_records": len(answered_records),
            "unanswered_records": len(unanswered_records),
            "duplicate_records": duplicate_count,
            "unique_records": len(unique_records),
            "pilot_subset_size": len(pilot_records),
            "retrieval_chunks_converted": len(retrieval_corpus_chunks)
        },
        "full_dataset_distribution": {
            "by_nih_source": dict(source_counts),
            "by_question_type": dict(qtype_counts),
            "top_20_focus_categories": dict(focus_counts.most_common(20))
        },
        "pilot_subset_distribution": {
            "by_nih_source": dict(pilot_source_counts),
            "by_question_type": dict(pilot_qtype_counts)
        }
    }

    stats_json_path = os.path.join(BENCHMARK_DIR, "medquad_stats_report.json")
    with open(stats_json_path, "w", encoding="utf-8") as f:
        json.dump(stats_data, f, indent=2)

    # Markdown Statistical Report
    md_content = f"""# MedQuAD Dataset Ingestion & Pilot Corpus Statistical Report

## Executive Summary
- **Total Discovered XML Documents**: `{xml_count}`
- **Total Discovered QA Records**: `{total_records}`
- **Valid Answered Records**: `{len(answered_records)}`
- **Unanswered / Empty Records**: `{len(unanswered_records)}`
- **Exact Duplicate Records**: `{duplicate_count}`
- **Unique Records**: `{len(unique_records)}`
- **Pilot Benchmark Subset Size**: `{len(pilot_records)}`
- **Retrieval Corpus Chunks Created**: `{len(retrieval_corpus_chunks)}`

---

## Full Dataset Distribution by NIH Source Collection
| NIH Source Collection | Record Count | Percentage |
| :--- | :---: | :---: |
"""
    for src, cnt in source_counts.most_common():
        pct = (cnt / len(unique_records)) * 100
        md_content += f"| `{src}` | {cnt} | {pct:.2f}% |\n"

    md_content += """
---

## Full Dataset Distribution by Question Type (`qtype`)
| Question Type (`qtype`) | Record Count | Percentage |
| :--- | :---: | :---: |
"""
    for qt, cnt in qtype_counts.most_common():
        pct = (cnt / len(unique_records)) * 100
        md_content += f"| `{qt}` | {cnt} | {pct:.2f}% |\n"

    md_content += f"""
---

## Pilot Subset Stratified Distribution ({len(pilot_records)} Records)

### Pilot Records by NIH Source Collection
| NIH Source Collection | Pilot Record Count |
| :--- | :---: |
"""
    for src, cnt in pilot_source_counts.most_common():
        md_content += f"| `{src}` | {cnt} |\n"

    md_content += """
### Pilot Records by Question Type (`qtype`)
| Question Type (`qtype`) | Pilot Record Count |
| :--- | :---: |
"""
    for qt, cnt in pilot_qtype_counts.most_common():
        md_content += f"| `{qt}` | {cnt} |\n"

    stats_md_path = os.path.join(BENCHMARK_DIR, "medquad_stats_report.md")
    with open(stats_md_path, "w", encoding="utf-8") as f:
        f.write(md_content)

    print(f"  - Exported JSON stats report to '{stats_json_path}'")
    print(f"  - Exported Markdown stats report to '{stats_md_path}'")

    print("\n" + "=" * 80)
    print("MEDQUAD INGESTION & PILOT PREPARATION COMPLETED SUCCESSFULLY")
    print("=" * 80)

if __name__ == "__main__":
    run_preparation()
