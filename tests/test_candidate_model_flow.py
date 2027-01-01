"""The benchmark must receive the quantized form of the distilled, pruned student."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
import torch
from torch import nn

from backend.core import architecture_search, benchmark, distillation, pruning, quantization
from backend.core.benchmark import BenchmarkResult
from backend.core.distillation import DistillationResult
from backend.core.optimizer import OptimizationOrchestrator
from backend.core.pruning import PruningResult
from backend.core.quantization import QuantizationResult
from backend.models.schemas import CandidateInfo


def _model_with_weight(value: float) -> nn.Module:
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(value)
    return model


def _weight(model: nn.Module) -> float:
    return float(model.weight.item())


@pytest.fixture
def pipeline(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    record: dict[str, Any] = {
        "build_calls": 0,
        "build_calls_after_distill": None,
        "distilled": [],
        "benchmarked": [],
    }
    student_weights = iter([2.0, 5.0])

    def fake_build(config: dict[str, Any]) -> nn.Module:
        record["build_calls"] += 1
        return _model_with_weight(0.0)

    class FakeDistiller:
        def __init__(self, config: Any) -> None:
            pass

        def distill(self, teacher: nn.Module, student: nn.Module, **kwargs: Any) -> DistillationResult:
            trained = _model_with_weight(next(student_weights))
            record["distilled"].append(trained)
            record["build_calls_after_distill"] = record["build_calls"]
            return DistillationResult(trained, 0.0, 0.9, 1, 0.0)

    def fake_prune(model: nn.Module, ratio: float) -> PruningResult:
        with torch.no_grad():
            model.weight.mul_(3)
        return PruningResult(model, 0.0, 1, 1)

    class FakeQuantizer:
        def __init__(self, config: Any) -> None:
            pass

        def quantize(self, model: nn.Module) -> QuantizationResult:
            return QuantizationResult(_model_with_weight(_weight(model) + 1), "int8", 4, 4, 1.0, 0.0)

    class FakeBenchmark:
        def __init__(self, config: Any) -> None:
            pass

        def run(self, model: nn.Module) -> BenchmarkResult:
            record["benchmarked"].append(model)
            # Report the weight as latency so each candidate's result shows which model it got.
            return BenchmarkResult(_weight(model), 0.0, 1.0, 0.0, 0.0, 0.0)

    monkeypatch.setattr(architecture_search, "build_model_from_config", fake_build)
    monkeypatch.setattr(distillation, "KnowledgeDistiller", FakeDistiller)
    monkeypatch.setattr(pruning, "structured_pruning", fake_prune)
    monkeypatch.setattr(quantization, "ModelQuantizer", FakeQuantizer)
    monkeypatch.setattr(benchmark, "GPUBenchmark", FakeBenchmark)
    return record


def _orchestrator(monkeypatch: pytest.MonkeyPatch) -> OptimizationOrchestrator:
    orchestrator = OptimizationOrchestrator("opt-test", {})
    candidates = [
        CandidateInfo(id=candidate_id, optimization_id="opt-test", architecture="tiny", params_m=1.0)
        for candidate_id in ("cand-a", "cand-b")
    ]

    async def fake_search() -> list[CandidateInfo]:
        orchestrator.state.candidates = candidates
        return candidates

    async def fake_final_phase(candidates: list[CandidateInfo]) -> dict[str, Any]:
        return {}

    monkeypatch.setattr(orchestrator, "_phase_search", fake_search)
    monkeypatch.setattr(orchestrator, "_phase_pareto", fake_final_phase)
    monkeypatch.setattr(orchestrator, "_phase_hyperparam_tune", fake_final_phase)
    return orchestrator


def test_benchmark_receives_quantized_student_of_each_candidate(
    pipeline: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    orchestrator = _orchestrator(monkeypatch)

    result = asyncio.run(orchestrator.run())

    latency_by_id = {c["id"]: c["metrics"]["latency_ms"] for c in result["candidates"]}
    assert latency_by_id == {"cand-a": 7.0, "cand-b": 16.0}

    model_a, model_b = pipeline["benchmarked"]
    assert model_a is not model_b
    assert all(model is not distilled for model in pipeline["benchmarked"] for distilled in pipeline["distilled"])

    assert pipeline["build_calls"] == pipeline["build_calls_after_distill"]
    assert orchestrator._models == {}


def test_stored_models_are_released_when_run_fails(
    pipeline: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    orchestrator = _orchestrator(monkeypatch)

    async def failing_pareto(candidates: list[CandidateInfo]) -> dict[str, Any]:
        assert len(orchestrator._models) == 2
        raise RuntimeError("pareto failed")

    monkeypatch.setattr(orchestrator, "_phase_pareto", failing_pareto)

    with pytest.raises(RuntimeError, match="pareto failed"):
        asyncio.run(orchestrator.run())

    assert orchestrator._models == {}
