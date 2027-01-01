"""Tests for core optimization engine."""

import torch

from backend.core.architecture_search import generate_candidates
from backend.core.pareto import compute_pareto_frontier
from backend.core.pruning import structured_pruning
from backend.models.schemas import CandidateInfo, CandidateMetrics, SearchSpace


def _candidate(candidate_id, accuracy, latency_ms, throughput, vram_gb):
    return CandidateInfo(
        id=candidate_id,
        optimization_id="job",
        architecture="resnet18",
        params_m=1.0,
        metrics=CandidateMetrics(
            accuracy_top1=accuracy,
            latency_ms=latency_ms,
            throughput_img_s=throughput,
            vram_gb=vram_gb,
            flops_g=1.0,
        ),
    )


def test_architecture_search():
    """Test architecture search returns the requested number, smallest first."""
    candidates = generate_candidates(SearchSpace(), num_candidates=5)
    assert len(candidates) == 5
    assert len({c.name for c in candidates}) == 5
    sizes = [c.params_m for c in candidates]
    assert sizes == sorted(sizes)


def test_pareto_frontier():
    """Test Pareto frontier drops a candidate that another beats everywhere."""
    candidates = [
        _candidate("fast", 0.90, 10.0, 100.0, 1.0),
        _candidate("small", 0.85, 20.0, 50.0, 0.5),
        _candidate("worse", 0.80, 30.0, 40.0, 2.0),
    ]

    result = compute_pareto_frontier(candidates)

    assert {p.candidate_id for p in result.frontier} == {"fast", "small"}
    assert [p.candidate_id for p in result.dominated] == ["worse"]


def test_structured_pruning():
    """Test pruning zeroes half of the weights of a linear layer."""
    model = torch.nn.Linear(100, 10)

    result = structured_pruning(model, ratio=0.5)

    assert result.num_params_pruned < result.num_params_original
    assert result.sparsity > 0.45
    assert (model.weight == 0).sum().item() == 500
