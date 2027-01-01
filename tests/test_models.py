"""Tests for Pydantic schemas."""

from backend.models.schemas import (
    ConstraintSet,
    HardwareInfo,
    HardwareTarget,
    OptimizationCreate,
    OptimizationStatus,
)


def test_optimization_create_defaults():
    """Test OptimizationCreate fills in hardware, constraints and objectives."""
    opt = OptimizationCreate(model_id="test-id")
    assert opt.model_id == "test-id"
    assert opt.hardware_target == HardwareTarget.MI300X
    assert opt.constraints == ConstraintSet()
    assert opt.objectives == ["accuracy", "latency", "throughput", "vram"]


def test_optimization_create_parses_constraints():
    """Test OptimizationCreate accepts constraints and a hardware name from JSON."""
    opt = OptimizationCreate(
        model_id="test-id",
        hardware_target="cpu",
        constraints={"max_latency_ms": 50},
    )
    assert opt.hardware_target == HardwareTarget.CPU
    assert opt.constraints.max_latency_ms == 50


def test_hardware_info():
    """Test HardwareInfo schema."""
    spec = HardwareInfo(
        id="mi300x",
        name="MI300X",
        vendor="AMD",
        vram_gb=192,
        bandwidth_gbps=5300,
        compute_units=304,
        tdp_watts=750,
    )
    assert spec.name == "MI300X"
    assert spec.vram_gb == 192


def test_optimization_status():
    """Test OptimizationStatus enum."""
    assert OptimizationStatus.QUEUED == "queued"
    assert OptimizationStatus.RUNNING == "running"
    assert OptimizationStatus.COMPLETED == "completed"
    assert OptimizationStatus.FAILED == "failed"
    assert OptimizationStatus.CANCELLED == "cancelled"
