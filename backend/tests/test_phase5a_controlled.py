import pytest

from app.pipeline.verifier_nli import NLIModelVerifier
from app.pipeline.verifier_nli import EvidenceSnippet


@pytest.fixture(scope="module")
def verifier():
    return NLIModelVerifier()


CONTROLLED_CASES = [
    # ============================================================
    # 1. SUPPORTED CASES
    # ============================================================

    {
        "name": "supported_exact",
        "evidence": [
            {
                "id": "ev-1",
                "text": "Cancer is a group of diseases characterized by uncontrolled growth of abnormal cells."
            }
        ],
        "claim": "Cancer is characterized by uncontrolled growth of abnormal cells.",
        "expected": "SUPPORTED",
    },

    {
        "name": "supported_paraphrase",
        "evidence": [
            {
                "id": "ev-2",
                "text": "Cancer occurs when abnormal cells divide without control and can invade surrounding tissues."
            }
        ],
        "claim": "Cancer involves uncontrolled division of abnormal cells.",
        "expected": "SUPPORTED",
    },

    {
        "name": "supported_treatment",
        "evidence": [
            {
                "id": "ev-3",
                "text": "Common cancer treatments include surgery, chemotherapy, radiation therapy, immunotherapy, and targeted therapy."
            }
        ],
        "claim": "Surgery and chemotherapy are among the treatments used for cancer.",
        "expected": "SUPPORTED",
    },

    # ============================================================
    # 2. CONTRADICTION CASES
    # ============================================================

    {
        "name": "contradiction_growth",
        "evidence": [
            {
                "id": "ev-4",
                "text": "Cancer is characterized by uncontrolled growth of abnormal cells."
            }
        ],
        "claim": "Cancer is characterized by controlled growth of normal cells.",
        "expected": "CONTRADICTION",
    },

    {
        "name": "contradiction_treatment",
        "evidence": [
            {
                "id": "ev-5",
                "text": "Cancer treatment may include surgery, chemotherapy, radiation therapy, immunotherapy, and targeted therapy."
            }
        ],
        "claim": "Cancer cannot be treated using surgery or chemotherapy.",
        "expected": "CONTRADICTION",
    },

    {
        "name": "contradiction_metastasis",
        "evidence": [
            {
                "id": "ev-6",
                "text": "Cancer cells can spread from the original tumor to other parts of the body through a process called metastasis."
            }
        ],
        "claim": "Cancer cells cannot spread to other parts of the body.",
        "expected": "CONTRADICTION",
    },

    # ============================================================
    # 3. UNSUPPORTED / NEUTRAL CASES
    # ============================================================

    {
        "name": "unsupported_cause",
        "evidence": [
            {
                "id": "ev-7",
                "text": "Cancer is a group of diseases characterized by uncontrolled growth of abnormal cells."
            }
        ],
        "claim": "Cancer is caused by eating too much sugar.",
        "expected": "UNSUPPORTED",
    },

    {
        "name": "unsupported_age",
        "evidence": [
            {
                "id": "ev-8",
                "text": "Cancer can affect many different organs and tissues in the body."
            }
        ],
        "claim": "Cancer most commonly affects people exactly at age 50.",
        "expected": "UNSUPPORTED",
    },

    {
    "name": "unsupported_location",
    "evidence": [
        {
            "id": "ev-9",
            "text": "Cancer cells can invade nearby tissues and may spread to distant organs."
        }
    ],
    "claim": "Cancer is most commonly diagnosed in Mumbai.",
    "expected": "UNSUPPORTED"
},

    # ============================================================
    # 4. MULTI-EVIDENCE CASE
    # ============================================================

    {
        "name": "multi_evidence_support",
        "evidence": [
            {
                "id": "ev-10",
                "text": "Diabetes is a chronic disease that affects how the body regulates blood glucose."
            },
            {
                "id": "ev-11",
                "text": "Insulin is a hormone that helps glucose enter cells and lowers blood glucose levels."
            }
        ],
        "claim": "Insulin helps regulate blood glucose levels.",
        "expected": "SUPPORTED",
    },
]


@pytest.mark.parametrize(
    "case",
    CONTROLLED_CASES,
    ids=[case["name"] for case in CONTROLLED_CASES],
)
def test_phase5a_controlled_case(verifier, case):
    import asyncio

    evidence = [
        EvidenceSnippet(
            id=ev["id"],
            source="controlled_test",
            text=ev["text"],
            relevance=1.0,
        )
        for ev in case["evidence"]
    ]

    results = asyncio.run(verifier.verify_claims(
        claims=[case["claim"]],
        evidence=evidence,
    ))

    result = results[0]

    print(
        f"\n{case['name']}: "
        f"expected={case['expected']}, "
        f"actual={result.status}, "
        f"confidence={result.confidence}"
    )

    assert result.status == case["expected"]

    print("\n" + "=" * 80)
    print(f"CASE:       {case['name']}")
    print(f"EVIDENCE:   {case['evidence'][0]['text']}")
    print(f"CLAIM:      {case['claim']}")
    print(f"EXPECTED:   {case['expected']}")
    print(f"ACTUAL:     {result.status}")
    print(f"ENTAILMENT: {result.entailment_score:.4f}")
    print(f"CONTRADICT: {result.contradiction_score:.4f}")
    print(f"NEUTRAL:    {result.neutral_score:.4f}")
    print(f"CONFIDENCE: {result.confidence:.4f}")
    print("=" * 80)

    assert result.status == case["expected"]