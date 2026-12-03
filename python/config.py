"""Small optional loader for developer-local environment configuration."""

from pathlib import Path


def load_local_env(project_root: Path) -> bool:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return False
    return load_dotenv(Path(project_root) / ".env")
