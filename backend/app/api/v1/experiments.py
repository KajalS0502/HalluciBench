import json
import asyncio
from fastapi import APIRouter, HTTPException
from sse_starlette.sse import EventSourceResponse
from typing import List
from app.schemas.experiment import (
    ExperimentConfig, 
    ExperimentRecord, 
    ComparativeBenchmarkRequest, 
    Phase5BComparisonResult
)
from app.pipeline.manager import PipelineManager
from app.storage.repository import repository

router = APIRouter()

@router.post("/benchmark/run", response_model=ExperimentRecord)
async def run_benchmark(config: ExperimentConfig):
    """
    Execute benchmark synchronously across configured SLMs and return saved ExperimentRecord.
    """
    manager = PipelineManager(config)
    record = await manager.run()
    repository.save_experiment(record)
    return record

@router.post("/benchmark/compare", response_model=Phase5BComparisonResult)
async def compare_benchmark(request: ComparativeBenchmarkRequest):
    """
    Phase 5B Multi-SLM Comparative Hallucination Benchmarking endpoint.
    Evaluates configured SLMs under identical evidence conditions using Phase 5A NLI verification.
    """
    from app.pipeline.medquad_comparative import MedQuADComparativeEngine
    engine = MedQuADComparativeEngine()
    result = await engine.run_comparison(request)
    return result

@router.get("/benchmark/stream")
async def stream_benchmark(
    domainId: str,
    question: str,
    modelIds: str,  # Comma separated
    ragEnabled: bool = True,
    promptStrategy: str = "zero-shot",
    providerOverride: str = None
):
    """
    Server-Sent Events (SSE) endpoint streaming real-time stage progress updates.
    """
    models_list = [m.strip() for m in modelIds.split(",") if m.strip()]
    config = ExperimentConfig(
        domainId=domainId,
        modelIds=models_list,
        ragEnabled=ragEnabled,
        promptStrategy=promptStrategy,
        question=question,
        providerOverride=providerOverride
    )
    
    manager = PipelineManager(config)

    async def event_generator():
        # Step 1: Notify initial stage setup
        yield {
            "event": "stage_update",
            "data": json.dumps([s.model_dump(by_alias=True) for s in manager.stages])
        }
        await asyncio.sleep(0.3)
        
        # Step 2: Execute pipeline
        record = await manager.run()
        repository.save_experiment(record)

        yield {
            "event": "stage_update",
            "data": json.dumps([s.model_dump(by_alias=True) for s in manager.stages])
        }

        # Step 3: Yield complete record final event
        yield {
            "event": "complete",
            "data": json.dumps(record.model_dump(by_alias=True))
        }

    return EventSourceResponse(event_generator())

@router.get("/experiments", response_model=List[ExperimentRecord])
async def list_experiments():
    """
    Retrieve all historical experiment runs for research analysis and leaderboard updates.
    """
    return repository.get_all_experiments()

@router.get("/experiments/{experiment_id}", response_model=ExperimentRecord)
async def get_experiment(experiment_id: str):
    record = repository.get_experiment_by_id(experiment_id)
    if not record:
        raise HTTPException(status_code=404, detail="Experiment record not found.")
    return record
