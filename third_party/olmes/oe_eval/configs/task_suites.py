"""Frozen OLMES aggregation definitions for the paper benchmarks."""
import json
from pathlib import Path
TASK_SUITE_CONFIGS = json.loads(Path(__file__).with_name("paper_suites.json").read_text())
