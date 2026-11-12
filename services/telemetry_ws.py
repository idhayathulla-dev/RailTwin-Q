import asyncio
import json
import logging
import os
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger("RailTwinQ.TelemetryWS")


def build_telemetry_payload(live_state: Dict[str, Any]) -> Dict[str, Any]:
    """Extract normalized real-time railway telemetry from a live simulation state."""
    trains = [
        {
            "train_no": t.get("train_no"),
            "name": t.get("name"),
            "status": t.get("status"),
            "speed": t.get("speed", 0.0),
            "progress": t.get("progress", 0.0),
            "current_track_id": t.get("current_track_id"),
            "current_station_id": t.get("current_station_id"),
            "delay": t.get("delay", 0.0),
            "loc_desc": t.get("loc_desc", ""),
        }
        for t in live_state.get("trains", [])
    ]

    stations = [
        {
            "id": s.get("id"),
            "name": s.get("name"),
            "code": s.get("code"),
            "congestion": s.get("congestion", 0.0),
            "platforms_occupied": s.get("platforms_occupied", 0),
            "platforms": s.get("platforms", 0),
            "status": s.get("status", "Unknown"),
        }
        for s in live_state.get("stations", [])
    ]

    tracks = [
        {
            "id": tr.get("id"),
            "name": tr.get("name"),
            "current_trains": tr.get("current_trains", 0),
            "capacity": tr.get("capacity", 0),
            "occupancy_percent": tr.get("occupancy_percent", 0.0),
            "status": tr.get("status", "NORMAL"),
        }
        for tr in live_state.get("tracks", [])
    ]

    events = live_state.get("events", [])
    signal_failures = [
        ev.get("name", "Signal Failure")
        for ev in events
        if "signal" in str(ev.get("name", "")).lower()
    ]
    signals = {
        "overall_status": "DEGRADED" if signal_failures else "NOMINAL",
        "active_signal_alerts": signal_failures,
        "congested_tracks": [tr["id"] for tr in tracks if tr["status"] == "CONGESTED"],
    }

    return {
        "type": "telemetry_update",
        "tick": live_state.get("tick", 0),
        "sim_time_str": live_state.get("sim_time_str", ""),
        "state": live_state.get("state", "UNKNOWN"),
        "weather": live_state.get("weather", "Clear"),
        "network_delay": live_state.get("network_delay", 0.0),
        "congestion": live_state.get("congestion", 0.0),
        "active_disruptions": live_state.get("active_disruptions", 0),
        "signals": signals,
        "trains": trains,
        "stations": stations,
        "tracks": tracks,
    }


def load_latest_telemetry(live_state_path: str = os.path.join("datasets", "live_state.json")) -> Optional[Dict[str, Any]]:
    """Safely load and normalize the latest simulation snapshot from disk."""
    if not os.path.exists(live_state_path):
        return None
    try:
        with open(live_state_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            return None
        return build_telemetry_payload(raw)
    except Exception as ex:
        logger.warning("Failed to load live telemetry snapshot from %s: %s", live_state_path, ex)
        return None


class TelemetryConnectionManager:
    """Manages active WebSocket clients and non-blocking telemetry broadcasts."""

    def __init__(self) -> None:
        self.active_connections: Set[Any] = set()
        self.latest_state: Optional[Dict[str, Any]] = None

    async def connect(self, websocket: Any) -> None:
        """Accept and register a new WebSocket client."""
        await websocket.accept()
        self.active_connections.add(websocket)

    def disconnect(self, websocket: Any) -> None:
        """Remove a WebSocket client without raising if already absent."""
        self.active_connections.discard(websocket)

    async def broadcast(self, payload: Dict[str, Any]) -> int:
        """
        Broadcast telemetry JSON concurrently to all connected clients.
        Drops clients whose connections fail or disconnect during send.
        """
        self.latest_state = payload
        if not self.active_connections:
            return 0

        clients: List[Any] = list(self.active_connections)
        results = await asyncio.gather(
            *(client.send_json(payload) for client in clients),
            return_exceptions=True,
        )

        delivered = 0
        for client, result in zip(clients, results):
            if isinstance(result, Exception):
                logger.debug("Removing disconnected telemetry client: %s", result)
                self.disconnect(client)
            else:
                delivered += 1
        return delivered
