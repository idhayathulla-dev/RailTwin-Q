import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

from services.synthetic_data.dataset_exporter import DatasetExporter

DEFAULT_CONFIG: Dict[str, Any] = {
    "num_scenarios": 100,
    "ticks_per_scenario": 180,
    "output_dir": "datasets",
    "data_dir": "data",
    "seed": None,
    "day_types": ["WEEKDAY", "WEEKEND", "FESTIVAL"],
}

ALLOWED_DAY_TYPES = {"WEEKDAY", "WEEKEND", "FESTIVAL"}


class ConfigValidationError(ValueError):
    """Raised when a synthetic data generation configuration is invalid."""


def _validate_positive_int(value: Any, field_name: str) -> int:
    """Validate that a value is a positive integer (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigValidationError(f"'{field_name}' must be a positive integer (>= 1), got {value!r}.")
    return value


def _validate_non_empty_str(value: Any, field_name: str) -> str:
    """Validate that a value is a non-empty string."""
    if not isinstance(value, str) or not value.strip():
        raise ConfigValidationError(f"'{field_name}' must be a non-empty string, got {value!r}.")
    return value.strip()


def validate_config(raw_config: Any) -> Dict[str, Any]:
    """Validate and merge raw JSON config values with DEFAULT_CONFIG."""
    if not isinstance(raw_config, dict):
        raise ConfigValidationError("Configuration root must be a JSON object.")

    unknown_keys = set(raw_config.keys()) - set(DEFAULT_CONFIG.keys())
    if unknown_keys:
        allowed = ", ".join(sorted(DEFAULT_CONFIG.keys()))
        unknown = ", ".join(sorted(unknown_keys))
        raise ConfigValidationError(f"Unknown configuration key(s): {unknown}. Allowed keys: {allowed}.")

    merged = dict(DEFAULT_CONFIG)
    merged.update(raw_config)

    merged["num_scenarios"] = _validate_positive_int(merged["num_scenarios"], "num_scenarios")
    merged["ticks_per_scenario"] = _validate_positive_int(merged["ticks_per_scenario"], "ticks_per_scenario")
    merged["output_dir"] = _validate_non_empty_str(merged["output_dir"], "output_dir")
    merged["data_dir"] = _validate_non_empty_str(merged["data_dir"], "data_dir")

    seed = merged["seed"]
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ConfigValidationError(f"'seed' must be an integer or null, got {seed!r}.")

    day_types = merged["day_types"]
    if not isinstance(day_types, list) or not day_types:
        raise ConfigValidationError("'day_types' must be a non-empty list of scenario day types.")
    invalid_days = [d for d in day_types if not isinstance(d, str) or d not in ALLOWED_DAY_TYPES]
    if invalid_days:
        raise ConfigValidationError(
            f"Invalid day_types {invalid_days!r}. Allowed values: {sorted(ALLOWED_DAY_TYPES)}."
        )

    return merged


def load_config_file(config_path: str) -> Dict[str, Any]:
    """Load and validate a JSON configuration file from disk."""
    if not os.path.exists(config_path):
        raise ConfigValidationError(f"Configuration file not found: '{config_path}'.")
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except json.JSONDecodeError as ex:
        raise ConfigValidationError(f"Invalid JSON in '{config_path}': {ex}.") from ex
    return validate_config(raw)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for synthetic data generation."""
    parser = argparse.ArgumentParser(
        description="Generate synthetic railway simulation datasets for RailTwin-Q.",
    )
    parser.add_argument(
        "pos_num_scenarios",
        nargs="?",
        type=int,
        help="Optional positional override for number of scenarios (legacy usage).",
    )
    parser.add_argument(
        "pos_ticks_per_scenario",
        nargs="?",
        type=int,
        help="Optional positional override for ticks per scenario (legacy usage).",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        default=None,
        help="Path to a JSON configuration file.",
    )
    parser.add_argument(
        "--num-scenarios",
        type=int,
        default=None,
        help="Number of simulation scenarios to generate.",
    )
    parser.add_argument(
        "--ticks-per-scenario",
        type=int,
        default=None,
        help="Number of simulation ticks per scenario.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory where generated CSV datasets will be written.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducible dataset generation.",
    )
    return parser


def resolve_config(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    """Parse CLI arguments, load optional JSON config, and validate final settings."""
    parser = build_parser()
    args = parser.parse_args(argv)

    config = load_config_file(args.config) if args.config else dict(DEFAULT_CONFIG)

    if args.pos_num_scenarios is not None:
        config["num_scenarios"] = args.pos_num_scenarios
    if args.pos_ticks_per_scenario is not None:
        config["ticks_per_scenario"] = args.pos_ticks_per_scenario
    if args.num_scenarios is not None:
        config["num_scenarios"] = args.num_scenarios
    if args.ticks_per_scenario is not None:
        config["ticks_per_scenario"] = args.ticks_per_scenario
    if args.output_dir is not None:
        config["output_dir"] = args.output_dir
    if args.seed is not None:
        config["seed"] = args.seed

    return validate_config(config)


def main(argv: Optional[List[str]] = None) -> None:
    """CLI entry point for synthetic dataset generation."""
    try:
        config = resolve_config(argv)
    except ConfigValidationError as ex:
        print(f"Configuration error: {ex}", file=sys.stderr)
        sys.exit(1)

    DatasetExporter.run_pipeline(
        num_scenarios=config["num_scenarios"],
        ticks_per_scenario=config["ticks_per_scenario"],
        output_dir=config["output_dir"],
        seed=config["seed"],
        data_dir=config["data_dir"],
        day_types=config["day_types"],
    )


if __name__ == "__main__":
    main()
