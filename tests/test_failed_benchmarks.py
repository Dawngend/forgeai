"""Regression tests for excluding failed benchmarks from optimization results."""

import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import aiosqlite
import pytest
from torch import nn

from backend.api.optimizations import _run_optimization_background
from backend.core import architecture_search, optimizer
from backend.core.benchmark import BenchmarkResult, GPUBenchmark
from backend.core.optimizer import OptimizationOrchestrator
from backend.models import database
from backend.models.schemas import CandidateInfo

JOB_ID = "benchmark-job"


@pytest.fixture
def candidates(monkeypatch: pytest.MonkeyPatch) -> list[CandidateInfo]:
    candidates = [
        CandidateInfo(
            id=candidate_id,
            optimization_id=JOB_ID,
            architecture="resnet18",
            params_m=1.0,
        )
        for candidate_id in ("valid", "failed", "invalid")
    ]

    async def search(orchestrator: OptimizationOrchestrator) -> list[CandidateInfo]:
        orchestrator.state.candidates = candidates
        return candidates

    async def keep_candidates(
        _orchestrator: OptimizationOrchestrator, candidates: list[CandidateInfo]
    ) -> list[CandidateInfo]:
        return candidates

    monkeypatch.setattr(optimizer, "_active_optimizations", {})
    monkeypatch.setattr(OptimizationOrchestrator, "_phase_search", search)
    monkeypatch.setattr(OptimizationOrchestrator, "_phase_distill", keep_candidates)
    monkeypatch.setattr(OptimizationOrchestrator, "_phase_prune", keep_candidates)
    monkeypatch.setattr(OptimizationOrchestrator, "_phase_quantize", keep_candidates)
    monkeypatch.setattr(
        architecture_search, "build_model_from_config", Mock(return_value=nn.Identity())
    )
    return candidates


@pytest.fixture
def tune(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    tune = AsyncMock(return_value={})
    monkeypatch.setattr(OptimizationOrchestrator, "_phase_hyperparam_tune", tune)
    return tune


@pytest.mark.parametrize(
    "invalid_latency", [0.0, -1.0, float("nan"), float("inf"), float("-inf")]
)
def test_only_valid_benchmarks_reach_results(
    monkeypatch: pytest.MonkeyPatch,
    candidates: list[CandidateInfo],
    tune: AsyncMock,
    invalid_latency: float,
) -> None:
    valid = BenchmarkResult(
        latency_ms=10.0,
        latency_std_ms=0.0,
        throughput_img_s=100.0,
        vram_peak_gb=0.0,
        vram_avg_gb=0.0,
        flops_g=1.0,
    )
    monkeypatch.setattr(
        GPUBenchmark,
        "run",
        Mock(
            side_effect=[
                valid,
                RuntimeError("benchmark crashed"),
                replace(valid, latency_ms=invalid_latency),
            ]
        ),
    )
    orchestrator = OptimizationOrchestrator(JOB_ID, {"hardware_target": "cpu"})

    result = asyncio.run(orchestrator.run())

    assert [candidate.id for candidate in orchestrator.state.candidates] == ["valid"]
    tune.assert_awaited_once_with([candidates[0]])
    frontier = result["pareto_frontier"]
    assert [point["candidate_id"] for point in frontier["frontier"]] == ["valid"]
    assert frontier["dominated"] == []
    assert [candidate["id"] for candidate in result["candidates"]] == ["valid"]
    (candidate,) = result["candidates"]
    assert candidate["is_pareto_optimal"]
    assert candidate["metrics"]["latency_ms"] == 10.0
    assert candidate["metrics"]["throughput_img_s"] == 100.0
    assert candidate["metrics"]["vram_gb"] == 0.0


def test_all_failed_benchmarks_fail_job(
    monkeypatch: pytest.MonkeyPatch,
    candidates: list[CandidateInfo],
    tune: AsyncMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(
        GPUBenchmark, "run", Mock(side_effect=RuntimeError("benchmark crashed"))
    )

    async def run_job() -> None:
        async with aiosqlite.connect(":memory:") as db:
            await db.executescript(database.SCHEMA)
            await db.execute(
                "INSERT INTO optimizations (id, model_id, hardware_target, status, created_at) "
                "VALUES (?, 'model', 'cpu', 'running', CURRENT_TIMESTAMP)",
                (JOB_ID,),
            )
            await db.commit()
            monkeypatch.setattr(database, "_db", db)

            await _run_optimization_background(JOB_ID, {"hardware_target": "cpu"})

            async with db.execute(
                "SELECT status FROM optimizations WHERE id = ?", (JOB_ID,)
            ) as cursor:
                assert await cursor.fetchone() == ("failed",)
            async with db.execute(
                "SELECT id FROM candidates WHERE optimization_id = ?", (JOB_ID,)
            ) as cursor:
                assert await cursor.fetchall() == []

    asyncio.run(run_job())

    assert "No valid benchmarks" in caplog.text
    assert not any(candidate.is_pareto_optimal for candidate in candidates)
    tune.assert_not_awaited()
