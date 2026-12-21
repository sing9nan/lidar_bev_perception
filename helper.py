from pathlib import Path
import json

def write_json(path, value):
    """Write a complete UTF-8 JSON artifact, creating its parent directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")