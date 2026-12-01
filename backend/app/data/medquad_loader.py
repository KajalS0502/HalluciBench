import os
import xml.etree.ElementTree as ET
from typing import List, Dict, Any, Optional, Tuple
from pydantic import BaseModel, Field
from app.core.logger import logger


class MedQuADRecord(BaseModel):
    """
    Pydantic schema representing a standardized MedQuAD QA record with full metadata.
    """
    record_id: str
    doc_id: str
    qid: str
    source: str
    question: str
    answer: str
    qtype: str
    focus: str
    umls_cuis: List[str] = Field(default_factory=list)
    semantic_types: List[str] = Field(default_factory=list)
    url: Optional[str] = None
    has_answer: bool = True


class MedQuADLoader:
    """
    Parser and ingestion engine for the official MedQuAD dataset.
    Recursively scans MedQuAD XML files, extracts document and QA pair metadata,
    deduplicates identical records, and converts valid records into retrieval
    corpus chunks and benchmark evaluation schemas.
    """

    @staticmethod
    def parse_xml_file(filepath: str, default_source: str = "Unknown") -> List[MedQuADRecord]:
        """
        Parses a single MedQuAD XML document and extracts all QA pairs with metadata.
        """
        records: List[MedQuADRecord] = []
        if not os.path.exists(filepath) or not filepath.endswith(".xml"):
            return records

        try:
            tree = ET.parse(filepath)
            root = tree.getroot()
        except Exception as e:
            logger.warning(f"[MedQuADLoader] Failed to parse XML file '{filepath}': {e}")
            return records

        doc_id = root.attrib.get("id", os.path.splitext(os.path.basename(filepath))[0])
        source = root.attrib.get("source", default_source)
        url = root.attrib.get("url", None)

        focus_elem = root.find("Focus")
        focus = focus_elem.text.strip() if focus_elem is not None and focus_elem.text else "General"

        umls_cuis: List[str] = []
        semantic_types: List[str] = []

        cuis_elem = root.findall(".//CUI")
        for cui in cuis_elem:
            if cui.text and cui.text.strip():
                umls_cuis.append(cui.text.strip())

        st_elem = root.findall(".//SemanticType")
        for st in st_elem:
            if st.text and st.text.strip():
                semantic_types.append(st.text.strip())

        qa_pairs_elem = root.find("QAPairs")
        if qa_pairs_elem is None:
            return records

        for qa_pair in qa_pairs_elem.findall("QAPair"):
            pid = qa_pair.attrib.get("pid", "")
            q_elem = qa_pair.find("Question")
            a_elem = qa_pair.find("Answer")

            if q_elem is None:
                continue

            qid = q_elem.attrib.get("qid", f"{doc_id}-{pid}")
            qtype = q_elem.attrib.get("qtype", "general").lower()
            question_text = q_elem.text.strip() if q_elem.text else ""

            answer_text = a_elem.text.strip() if a_elem is not None and a_elem.text else ""
            has_answer = bool(answer_text)

            # Assign stable deterministic record ID
            clean_source_slug = source.replace(" ", "_").lower()
            record_id = f"medquad_{clean_source_slug}_{doc_id}_{qid}"

            records.append(
                MedQuADRecord(
                    record_id=record_id,
                    doc_id=doc_id,
                    qid=qid,
                    source=source,
                    question=question_text,
                    answer=answer_text,
                    qtype=qtype,
                    focus=focus,
                    umls_cuis=sorted(list(set(umls_cuis))),
                    semantic_types=sorted(list(set(semantic_types))),
                    url=url,
                    has_answer=has_answer
                )
            )

        return records

    @classmethod
    def load_raw_dataset(cls, raw_dir: str) -> List[MedQuADRecord]:
        """
        Recursively scans raw_dir for all MedQuAD XML files and parses them into records.
        """
        all_records: List[MedQuADRecord] = []
        if not os.path.exists(raw_dir):
            logger.warning(f"[MedQuADLoader] Directory '{raw_dir}' does not exist.")
            return all_records

        for root_dir, _, files in os.walk(raw_dir):
            folder_name = os.path.basename(root_dir)
            for file in sorted(files):
                if file.endswith(".xml"):
                    filepath = os.path.join(root_dir, file)
                    records = cls.parse_xml_file(filepath, default_source=folder_name)
                    all_records.extend(records)

        logger.info(f"[MedQuADLoader] Loaded {len(all_records)} QA records from '{raw_dir}'.")
        return all_records

    @staticmethod
    def deduplicate_records(records: List[MedQuADRecord]) -> Tuple[List[MedQuADRecord], int]:
        """
        Identifies and removes exact duplicate records (same question and answer) while preserving source metadata.
        Returns (unique_records, duplicate_count).
        """
        seen_keys = set()
        unique_records: List[MedQuADRecord] = []
        duplicate_count = 0

        for r in records:
            key = (r.question.strip().lower(), r.answer.strip().lower())
            if key in seen_keys:
                duplicate_count += 1
            else:
                seen_keys.add(key)
                unique_records.append(r)

        return unique_records, duplicate_count

    @staticmethod
    def to_retrieval_chunk(record: MedQuADRecord) -> Dict[str, Any]:
        """
        Converts a MedQuADRecord into a chunk compatible with the HalluciBench VectorRetriever.
        The reference answer forms the evidence text, preserving source provenance and metadata.
        """
        return {
            "id": f"ev-{record.record_id}",
            "source": f"MedQuAD [{record.source}] ({record.focus})",
            "text": record.answer,
            "metadata": {
                "record_id": record.record_id,
                "doc_id": record.doc_id,
                "qid": record.qid,
                "source_collection": record.source,
                "question": record.question,
                "qtype": record.qtype,
                "focus": record.focus,
                "url": record.url,
                "umls_cuis": record.umls_cuis,
                "semantic_types": record.semantic_types
            }
        }

    @staticmethod
    def to_benchmark_item(record: MedQuADRecord) -> Dict[str, Any]:
        """
        Converts a MedQuADRecord into a structured benchmark item separating the question
        and reference answer for evaluation.
        """
        return {
            "record_id": record.record_id,
            "question": record.question,
            "reference_answer": record.answer,
            "source": record.source,
            "qtype": record.qtype,
            "focus": record.focus,
            "url": record.url,
            "metadata": {
                "doc_id": record.doc_id,
                "qid": record.qid,
                "umls_cuis": record.umls_cuis,
                "semantic_types": record.semantic_types,
                "has_answer": record.has_answer
            }
        }
