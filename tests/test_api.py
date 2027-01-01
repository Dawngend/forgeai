"""Tests for API endpoints."""

import pytest
from fastapi.testclient import TestClient

from backend.config import settings
from backend.main import app
from backend.models import database


@pytest.fixture
def client(tmp_path, monkeypatch):
    """Create test client backed by a throwaway database."""
    monkeypatch.setattr(settings, "db_path", tmp_path / "forgeai.db")
    monkeypatch.setattr(database, "_db", None)
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client):
    """Test health check endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"


def test_list_models(client):
    """Test list models endpoint."""
    response = client.get("/api/v1/models")
    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_list_hardware(client):
    """Test list hardware endpoint."""
    response = client.get("/api/v1/hardware")
    assert response.status_code == 200
    assert {h["id"] for h in response.json()} == {"mi300x", "mi250x", "cpu"}


def test_list_candidates_unknown_optimization(client):
    """Candidates are listed per optimization; an unknown one is a 404."""
    response = client.get("/api/v1/optimizations/missing/candidates")
    assert response.status_code == 404
