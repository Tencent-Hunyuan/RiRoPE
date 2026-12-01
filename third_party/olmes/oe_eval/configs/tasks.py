"""Frozen paper task configurations from the pinned OLMES version."""
import json
from pathlib import Path
TASK_CONFIGS = json.loads(Path(__file__).with_name("paper_tasks.json").read_text())
