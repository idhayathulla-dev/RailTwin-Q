from types import SimpleNamespace
from services.state_engine import (
    AdaptiveSpeedHarmonizationController,
    SpeedHarmonizationConfig,
    StateEngine,
)


class _DummyNetwork:
    def __init__(self, stations, tracks, trains):
        self.stations = stations
        self.tracks = tracks
        self.trains = trains

    def get_station_by_id(self, sid):
        return next((s for s in self.stations if s.station_id == sid), None)

    def get_track_by_id(self, tid):
        return next((t for t in self.tracks if t.track_id == tid), None)


def _make_network(occupancy=0.0, congestion=0.0, blocked=False, train_speed=90.0):
    st = SimpleNamespace(station_id=1, station_congestion_score=congestion)
    tr = SimpleNamespace(track_id=10, max_speed=110.0, occupancy_percent=occupancy, blocked=blocked)
    train = SimpleNamespace(
        train_no=12625,
        status="MOVING",
        speed=train_speed,
        base_speed=95.0,
        max_speed=120.0,
        delay=0.0,
        current_track_id=10,
        current_station_id=1,
    )
    return _DummyNetwork([st], [tr], [train])


def test_speed_adapts_to_congestion_and_respects_bounds():
    cfg = SpeedHarmonizationConfig(min_safe_speed_kmh=30.0, max_step_delta_kmh=50.0)
    ctrl = AdaptiveSpeedHarmonizationController(cfg)

    low_net = _make_network(occupancy=10.0, congestion=5.0, train_speed=95.0)
    low_rec = ctrl.compute_recommendations(low_net)[12625]["recommended_speed"]

    high_ctrl = AdaptiveSpeedHarmonizationController(cfg)
    high_net = _make_network(occupancy=95.0, congestion=90.0, train_speed=95.0)
    high_rec = high_ctrl.compute_recommendations(high_net)[12625]["recommended_speed"]

    assert high_rec < low_rec
    assert 30.0 <= high_rec <= 110.0
    assert 30.0 <= low_rec <= 110.0


def test_blocked_track_commands_emergency_halt():
    net = _make_network(occupancy=50.0, congestion=20.0, blocked=True, train_speed=80.0)
    recs = StateEngine.harmonize_speeds(net, apply_to_trains=True)
    assert recs[12625]["recommended_speed"] == 0.0
    assert net.trains[0].speed == 0.0


def test_closed_loop_feedback_and_ramp_rate_clamping():
    cfg = SpeedHarmonizationConfig(
        min_safe_speed_kmh=25.0,
        feedback_smoothing=0.5,
        max_step_delta_kmh=10.0,
    )
    ctrl = AdaptiveSpeedHarmonizationController(cfg)
    net = _make_network(occupancy=95.0, congestion=95.0, train_speed=100.0)

    step1 = ctrl.compute_recommendations(net, predicted_delays={12625: 5.0}, apply_to_trains=True)
    speed1 = step1[12625]["recommended_speed"]
    assert 90.0 <= speed1 < 100.0  # Clamped by max_step_delta_kmh=10

    step2 = ctrl.compute_recommendations(net, predicted_delays={12625: 5.0}, apply_to_trains=True)
    speed2 = step2[12625]["recommended_speed"]
    assert speed2 < speed1  # Subsequent step continues converging downward
    assert len(ctrl.feedback_history) == 2
