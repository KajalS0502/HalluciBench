import os
import json
import asyncio
from typing import List, Optional
from app.core.config import settings
from app.schemas.experiment import ExperimentRecord

class ExperimentRepository:
    """
    Persistence store for benchmarking experiment runs.
    Saves and reads records to/from JSON storage for reproducible research.
    """

    def __init__(self, filepath: str = settings.EXPERIMENTS_FILE):
        if not os.path.isabs(filepath):
            backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            self.filepath = os.path.join(backend_dir, filepath)
        else:
            self.filepath = filepath
        self._ensure_storage()

    def _ensure_storage(self):
        os.makedirs(os.path.dirname(self.filepath), exist_ok=True)
        if not os.path.exists(self.filepath):
            with open(self.filepath, "w", encoding="utf-8") as f:
                json.dump([], f)

    def save_experiment(self, experiment: ExperimentRecord) -> ExperimentRecord:
        experiments = self.get_all_experiments()
        # Remove existing if overwriting
        experiments = [exp for exp in experiments if exp.id != experiment.id]
        experiments.insert(0, experiment)
        
        # Serialize
        data = [exp.model_dump(by_alias=True) for exp in experiments]
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        return experiment

    def get_all_experiments(self) -> List[ExperimentRecord]:
        try:
            with open(self.filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
                return [ExperimentRecord(**item) for item in data]
        except Exception:
            return []

    def get_experiment_by_id(self, experiment_id: str) -> Optional[ExperimentRecord]:
        experiments = self.get_all_experiments()
        for exp in experiments:
            if exp.id == experiment_id:
                return exp
        return None

repository = ExperimentRepository()
