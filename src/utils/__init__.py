"""Core utility functions: project root, config loading, hashing, logging setup."""
import hashlib
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional


def project_root() -> Path:
    """Return the project root directory."""
    return Path(__file__).resolve().parents[2]


def stable_hash(text: str, length: int = 12) -> str:
    """Generate a stable SHA-1 hash prefix for tag IDs."""
    return hashlib.sha1(text.encode('utf-8')).hexdigest()[:length]


def ensure_dir(path: Path) -> Path:
    """Ensure a directory exists, creating it if necessary."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_config(
    config_path: Optional[Path] = None,
    mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Load YAML config with optional mode overlay.

    Args:
        config_path: Path to YAML config. Defaults to conf/tagging.yaml.
        mode: 'debug' or 'production'. If None, reads from MODE env var
              or falls back to config's own 'mode' field.
    """
    import yaml

    if config_path is None:
        config_path = project_root() / "conf" / "tagging.yaml"

    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    effective_mode = mode or os.environ.get('MODE') or config.get('mode', 'production')

    if effective_mode == 'debug':
        overrides = config.pop('debug_overrides', {})
        config.update(overrides)
    else:
        config.pop('debug_overrides', None)

    config['mode'] = effective_mode
    return config


def setup_logging(config: Dict[str, Any]) -> None:
    """Configure logging based on config settings."""
    level_name = config.get('log_level', 'INFO')
    level = getattr(logging, level_name.upper(), logging.INFO)
    fmt = '%(asctime)s %(name)s %(levelname)s %(message)s'
    logging.basicConfig(level=level, format=fmt, force=True)
