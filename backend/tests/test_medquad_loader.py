import os
import tempfile
import json
import pytest
from app.data.medquad_loader import MedQuADLoader, MedQuADRecord
from scripts.prepare_medquad import create_stratified_pilot_subset

SAMPLE_XML_CONTENT = """<?xml version="1.0" encoding="UTF-8"?>
<Document id="0000001" source="GARD" url="https://gard.nih.gov/0000001">
    <Focus>Abdominal aortic aneurysm</Focus>
    <FocusAnnotations>
        <UMLS>
            <CUIs>
                <CUI>C0000768</CUI>
            </CUIs>
            <SemanticTypes>
                <SemanticType>T047</SemanticType>
            </SemanticTypes>
        </UMLS>
    </FocusAnnotations>
    <QAPairs>
        <QAPair pid="1">
            <Question qid="0000001-1" qtype="information">What is (are) Abdominal aortic aneurysm ?</Question>
            <Answer>An abdominal aortic aneurysm (AAA) is an enlarged area in the lower part of the aorta.</Answer>
        </QAPair>
        <QAPair pid="2">
            <Question qid="0000001-2" qtype="symptoms">What are the symptoms of Abdominal aortic aneurysm ?</Question>
            <Answer>Most abdominal aortic aneurysms have no symptoms.</Answer>
        </QAPair>
        <QAPair pid="3">
            <Question qid="0000001-3" qtype="treatment">How to treat Abdominal aortic aneurysm ?</Question>
            <Answer></Answer>
        </QAPair>
    </QAPairs>
</Document>
"""

@pytest.fixture
def sample_xml_file():
    with tempfile.NamedTemporaryFile(suffix=".xml", mode="w", delete=False, encoding="utf-8") as f:
        f.write(SAMPLE_XML_CONTENT)
        temp_path = f.name
    yield temp_path
    if os.path.exists(temp_path):
        os.remove(temp_path)

def test_xml_parsing_and_metadata(sample_xml_file):
    records = MedQuADLoader.parse_xml_file(sample_xml_file, default_source="GARD")
    assert len(records) == 3

    # Record 1: Information
    r1 = records[0]
    assert r1.doc_id == "0000001"
    assert r1.qid == "0000001-1"
    assert r1.source == "GARD"
    assert r1.qtype == "information"
    assert r1.focus == "Abdominal aortic aneurysm"
    assert r1.question == "What is (are) Abdominal aortic aneurysm ?"
    assert "enlarged area" in r1.answer
    assert r1.has_answer is True
    assert r1.umls_cuis == ["C0000768"]
    assert r1.semantic_types == ["T047"]
    assert r1.url == "https://gard.nih.gov/0000001"
    assert r1.record_id == "medquad_gard_0000001_0000001-1"

    # Record 3: Empty answer
    r3 = records[2]
    assert r3.has_answer is False
    assert r3.answer == ""

def test_deduplication():
    r1 = MedQuADRecord(
        record_id="rec-1", doc_id="d1", qid="q1", source="GARD",
        question="What is diabetes?", answer="A metabolic disorder.",
        qtype="information", focus="Diabetes", has_answer=True
    )
    r2 = MedQuADRecord(
        record_id="rec-2", doc_id="d2", qid="q2", source="GARD",
        question="What is diabetes?", answer="A metabolic disorder.",
        qtype="information", focus="Diabetes", has_answer=True
    )
    r3 = MedQuADRecord(
        record_id="rec-3", doc_id="d3", qid="q3", source="NIDDK",
        question="What are symptoms?", answer="High blood sugar.",
        qtype="symptoms", focus="Diabetes", has_answer=True
    )

    unique, dup_count = MedQuADLoader.deduplicate_records([r1, r2, r3])
    assert len(unique) == 2
    assert dup_count == 1
    assert unique[0].record_id == "rec-1"
    assert unique[1].record_id == "rec-3"

def test_retrieval_chunk_conversion(sample_xml_file):
    records = MedQuADLoader.parse_xml_file(sample_xml_file)
    r1 = records[0]
    chunk = MedQuADLoader.to_retrieval_chunk(r1)

    assert chunk["id"] == f"ev-{r1.record_id}"
    assert "GARD" in chunk["source"]
    assert "Abdominal aortic aneurysm" in chunk["source"]
    assert chunk["text"] == r1.answer
    assert chunk["metadata"]["qtype"] == "information"
    assert chunk["metadata"]["record_id"] == r1.record_id

def test_benchmark_item_conversion(sample_xml_file):
    records = MedQuADLoader.parse_xml_file(sample_xml_file)
    r1 = records[0]
    item = MedQuADLoader.to_benchmark_item(r1)

    assert item["record_id"] == r1.record_id
    assert item["question"] == r1.question
    assert item["reference_answer"] == r1.answer
    assert item["qtype"] == "information"

def test_stratified_pilot_subset():
    records = []
    sources = ["CancerGov", "GARD", "NIDDK"]
    qtypes = ["information", "symptoms", "treatment"]

    count = 1
    for src in sources:
        for qt in qtypes:
            for i in range(10):
                records.append(
                    MedQuADRecord(
                        record_id=f"rec-{count}",
                        doc_id=f"doc-{count}",
                        qid=f"q-{count}",
                        source=src,
                        question=f"Question {count} about {qt}",
                        answer=f"Answer {count} for {qt}",
                        qtype=qt,
                        focus=f"Focus {count}",
                        has_answer=True
                    )
                )
                count += 1

    subset = create_stratified_pilot_subset(records, target_size=15, seed=42)
    assert len(subset) == 15
    # Deterministic repeat check
    subset_repeat = create_stratified_pilot_subset(records, target_size=15, seed=42)
    assert [r.record_id for r in subset] == [r.record_id for r in subset_repeat]
