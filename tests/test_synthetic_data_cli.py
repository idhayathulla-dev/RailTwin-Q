import json
import pytest
import generate_synthetic_data as cli


def test_default_config_without_args():
    """Default execution preserves legacy default simulation parameters."""
    cfg = cli.resolve_config([])
    assert cfg["num_scenarios"] == 100
    assert cfg["ticks_per_scenario"] == 180
    assert cfg["output_dir"] == "datasets"
    assert cfg["data_dir"] == "data"
    assert cfg["seed"] is None
    assert cfg["day_types"] == ["WEEKDAY", "WEEKEND", "FESTIVAL"]


def test_legacy_positional_arguments():
    """Legacy positional arguments [num_scenarios] [ticks_per_scenario] remain supported."""
    cfg = cli.resolve_config(["15", "90"])
    assert cfg["num_scenarios"] == 15
    assert cfg["ticks_per_scenario"] == 90


def test_config_file_loading_and_cli_override(tmp_path):
    """JSON config values are loaded and can be overridden by explicit CLI flags."""
    cfg_file = tmp_path / "sim_config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "num_scenarios": 12,
                "ticks_per_scenario": 45,
                "output_dir": "custom_out",
                "seed": 42,
                "day_types": ["WEEKDAY", "FESTIVAL"],
            }
        ),
        encoding="utf-8",
    )

    cfg = cli.resolve_config(["--config", str(cfg_file), "--ticks-per-scenario", "60"])
    assert cfg["num_scenarios"] == 12
    assert cfg["ticks_per_scenario"] == 60
    assert cfg["output_dir"] == "custom_out"
    assert cfg["seed"] == 42
    assert cfg["day_types"] == ["WEEKDAY", "FESTIVAL"]


def test_missing_config_file_raises(tmp_path):
    """Missing configuration file raises ConfigValidationError."""
    with pytest.raises(cli.ConfigValidationError, match="not found"):
        cli.resolve_config(["--config", str(tmp_path / "nonexistent.json")])


def test_invalid_json_raises(tmp_path):
    """Malformed JSON file raises ConfigValidationError."""
    bad_file = tmp_path / "bad.json"
    bad_file.write_text("{bad json", encoding="utf-8")
    with pytest.raises(cli.ConfigValidationError, match="Invalid JSON"):
        cli.resolve_config(["--config", str(bad_file)])


@pytest.mark.parametrize(
    "payload,match",
    [
        ([1, 2, 3], "JSON object"),
        ({"unknown_key": 1}, "Unknown configuration key"),
        ({"num_scenarios": 0}, "positive integer"),
        ({"num_scenarios": True}, "positive integer"),
        ({"ticks_per_scenario": -5}, "positive integer"),
        ({"output_dir": "   "}, "non-empty string"),
        ({"seed": False}, "integer or null"),
        ({"day_types": []}, "non-empty list"),
        ({"day_types": ["HOLIDAY"]}, "Invalid day_types"),
    ],
)
def test_invalid_config_values(payload, match):
    """Invalid configuration schemas and values are rejected with clear errors."""
    with pytest.raises(cli.ConfigValidationError, match=match):
        cli.validate_config(payload)


def test_main_invokes_pipeline_with_resolved_config(tmp_path, monkeypatch):
    """main() forwards validated config parameters to DatasetExporter.run_pipeline."""
    captured = {}

    def fake_run_pipeline(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(cli.DatasetExporter, "run_pipeline", staticmethod(fake_run_pipeline))

    cfg_file = tmp_path / "run.json"
    cfg_file.write_text(json.dumps({"num_scenarios": 3, "seed": 7}), encoding="utf-8")

    cli.main(["--config", str(cfg_file)])
    assert captured["num_scenarios"] == 3
    assert captured["ticks_per_scenario"] == 180
    assert captured["seed"] == 7
    assert captured["output_dir"] == "datasets"
    assert captured["data_dir"] == "data"
