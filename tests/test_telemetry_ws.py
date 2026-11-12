import json
import main
from services.telemetry_ws import (
    TelemetryConnectionManager,
    build_telemetry_payload,
    load_latest_telemetry,
)


def test_websocket_route_registered():
    """Verify /ws/telemetry WebSocket route is registered alongside REST routes."""
    ws_paths = [getattr(r, "path", None) for r in main.app.routes]
    assert "/ws/telemetry" in ws_paths
    assert "/api/v1/health" in ws_paths


def test_build_telemetry_payload_fields():
    """Verify telemetry payload includes train positions, delays, congestion, and signals."""
    sample_state = {
        "tick": 15,
        "sim_time_str": "08:15",
        "state": "OPTIMIZING",
        "weather": "Rain",
        "network_delay": 18.4,
        "congestion": 42.5,
        "active_disruptions": 1,
        "events": [{"name": "Signal Failure at Katpadi"}],
        "trains": [
            {
                "train_no": 12625,
                "name": "Kerala Express",
                "status": "MOVING",
                "speed": 65.0,
                "progress": 45.2,
                "current_track_id": 1,
                "current_station_id": 2,
                "delay": 7.5,
                "loc_desc": "Moving MAS -> AJJ (45.2%)",
            }
        ],
        "stations": [
            {
                "id": 1,
                "name": "Chennai Central",
                "code": "MAS",
                "congestion": 25.0,
                "platforms_occupied": 3,
                "platforms": 12,
                "status": "Busy",
            }
        ],
        "tracks": [
            {
                "id": 1,
                "name": "MAS-AJJ Trunk",
                "current_trains": 5,
                "capacity": 5,
                "occupancy_percent": 100.0,
                "status": "CONGESTED",
            }
        ],
    }

    payload = build_telemetry_payload(sample_state)
    assert payload["type"] == "telemetry_update"
    assert payload["tick"] == 15
    assert payload["network_delay"] == 18.4
    assert payload["congestion"] == 42.5
    assert payload["signals"]["overall_status"] == "DEGRADED"
    assert payload["signals"]["active_signal_alerts"] == ["Signal Failure at Katpadi"]
    assert payload["signals"]["congested_tracks"] == [1]
    assert payload["trains"][0]["progress"] == 45.2
    assert payload["trains"][0]["delay"] == 7.5


def test_load_latest_telemetry_handles_missing_and_corrupt(tmp_path):
    """Verify missing or malformed live_state.json is handled gracefully."""
    assert load_latest_telemetry(str(tmp_path / "missing.json")) is None

    bad_file = tmp_path / "corrupt.json"
    bad_file.write_text("{bad json", encoding="utf-8")
    assert load_latest_telemetry(str(bad_file)) is None

    valid_file = tmp_path / "live_state.json"
    valid_file.write_text(json.dumps({"tick": 3, "trains": [], "stations": [], "tracks": []}), encoding="utf-8")
    loaded = load_latest_telemetry(str(valid_file))
    assert loaded is not None
    assert loaded["tick"] == 3
    assert loaded["signals"]["overall_status"] == "NOMINAL"


def test_connection_manager_disconnect_idempotent():
    """Verify disconnect() safely removes or ignores unknown WebSocket clients."""
    mgr = TelemetryConnectionManager()
    dummy = object()
    mgr.active_connections.add(dummy)
    mgr.disconnect(dummy)
    mgr.disconnect(dummy)
    assert len(mgr.active_connections) == 0
