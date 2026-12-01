"""OLMo3-tokenizer-native RULER task definitions for 256K and 512K."""

LENGTHS = (262144, 524288)

_BASE_TASKS = {
    "niah_s_1": ("niah_single_1", "niah", ["ruler_recall"]),
    "niah_s_2": ("niah_single_2", "niah", ["ruler_recall"]),
    "niah_s_3": ("niah_single_3", "niah", ["ruler_recall"]),
    "niah_mk_1": ("niah_multikey_1", "niah", ["ruler_recall"]),
    "niah_mk_2": ("niah_multikey_2", "niah", ["ruler_recall"]),
    "niah_mk_3": ("niah_multikey_3", "niah", ["ruler_recall"]),
    "niah_mv": ("niah_multivalue", "niah", ["ruler_recall"]),
    "niah_mq": ("niah_multiquery", "niah", ["ruler_recall"]),
    "vt": ("vt", "multi_hop_tracing", ["ruler_recall"]),
    "cwe": ("cwe", "aggregation", ["ruler_recall"]),
    "fwe": ("fwe", "aggregation", ["ruler_recall"]),
    "qa_1": (
        "qa_1",
        "qa",
        [
            "substring_exact_match",
            "exact_match",
            "f1",
            "rougeL_f1",
            "rougeL_recall",
            "rougeLsum_f1",
            "rougeLsum_recall",
        ],
    ),
    "qa_2": (
        "qa_2",
        "qa",
        [
            "substring_exact_match",
            "exact_match",
            "f1",
            "rougeL_f1",
            "rougeL_recall",
            "rougeLsum_f1",
            "rougeLsum_recall",
        ],
    ),
}

RULER_OLMO3_LONG_TASKS = {
    f"{name}__{length}": {
        "source_task": source_task,
        "tag": tag,
        "metrics": metrics,
        "length": length,
    }
    for length in LENGTHS
    for name, (source_task, tag, metrics) in _BASE_TASKS.items()
}
