from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert "HalluciBench" in data["service"]

def test_models_catalog_endpoint():
    response = client.get("/api/v1/models")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) > 0
    assert "phi-3-mini" in [m["id"] for m in data]

def test_run_benchmark_endpoint():
    payload = {
        "domainId": "healthcare",
        "modelIds": ["phi-3-mini", "qwen-2.5-3b"],
        "ragEnabled": True,
        "promptStrategy": "zero-shot",
        "question": "What are the contraindications of Metformin?",
        "providerOverride": "mock"
    }
    response = client.post("/api/v1/benchmark/run", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "id" in data
    assert len(data["results"]) == 2
    assert len(data["evidence"]) > 0

def test_experiments_list_endpoint():
    response = client.get("/api/v1/experiments")
    assert response.status_code == 200
    assert isinstance(response.json(), list)
