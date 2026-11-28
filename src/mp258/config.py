"""Configuration loader for MP258."""

from pathlib import Path
from typing import Any

import yaml

DEFAULT_PARAMS_PATH = Path("params.yaml")


def load_params(path: str | Path = DEFAULT_PARAMS_PATH) -> dict[str, Any]:
    """Load pipeline parameters from a YAML file using ``yaml.safe_load``."""
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)
