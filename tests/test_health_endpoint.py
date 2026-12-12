import json
import main


def _get_health():
    response = main.health_check()
    return response.status_code, json.loads(response.body.decode("utf-8"))


def test_health_route_registered():
    """Verify GET /api/v1/health is registered on the FastAPI app."""
    routes = {
        route.path: getattr(route, "methods", set())
        for route in main.app.routes
    }
    assert "/api/v1/health" in routes
    assert "GET" in routes["/api/v1/health"]


def test_health_endpoint_healthy():
    """Verify /api/v1/health returns 200 and full diagnostics when components are available."""
    status_code, body = _get_health()
    assert status_code == 200

    assert body["status"] == "healthy"
    assert body["api_version"] == main.API_VERSION
    assert body["server"]["status"] == "up"
    assert body["ml_models"]["status"] == "available"
    assert body["ml_models"]["registries"]["delay_predictor"]["model_count"] > 0
    assert body["ml_models"]["registries"]["congestion_predictor"]["model_count"] > 0
    assert body["quantum_solver"]["status"] == "initialized"
    assert body["quantum_solver"]["components"]["qaoa_optimizer"]["status"] == "initialized"


def test_health_endpoint_degraded_missing_registry(tmp_path, monkeypatch):
    """Verify /api/v1/health returns degraded when an ML registry file is missing."""
    existing_registry = tmp_path / "delay_registry.json"
    existing_registry.write_text(json.dumps({"v1": {"version": "v1"}}), encoding="utf-8")

    monkeypatch.setitem(main.DEFAULT_MODEL_REGISTRIES, "delay_predictor", str(existing_registry))
    monkeypatch.setitem(main.DEFAULT_MODEL_REGISTRIES, "congestion_predictor", str(tmp_path / "missing.json"))

    status_code, body = _get_health()
    assert status_code == 200

    assert body["status"] == "degraded"
    assert body["ml_models"]["status"] == "degraded"
    assert body["ml_models"]["registries"]["congestion_predictor"]["status"] == "unavailable"


def test_health_endpoint_corrupted_registry(tmp_path):
    """Verify corrupted registry JSON is handled gracefully."""
    bad_file = tmp_path / "bad_registry.json"
    bad_file.write_text("{not valid json", encoding="utf-8")

    result = main._inspect_model_registry(str(bad_file))
    assert result["status"] == "unavailable"
    assert result["model_count"] == 0
    assert "reason" in result


def test_health_endpoint_unhealthy_503(monkeypatch):
    """Verify /api/v1/health returns 503 when both ML and quantum components are unavailable."""
    monkeypatch.setattr(main, "_check_ml_models", lambda: {"status": "unavailable", "registries": {}})
    monkeypatch.setattr(main, "_check_quantum_solver", lambda: {"status": "unavailable", "components": {}})

    status_code, body = _get_health()
    assert status_code == 503
    assert body["status"] == "unhealthy"
