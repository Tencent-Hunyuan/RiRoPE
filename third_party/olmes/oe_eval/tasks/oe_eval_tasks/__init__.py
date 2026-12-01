"""Only the task families needed by the RiRoPE main paper."""
from .arc import ARCChallengeMC
from .bbh import create_core_bbh_tasks
from .codex_humaneval import CodexHumanEval
from .codex_mbpp import MBPP
from .drop import DROP
from .gsm8k import GSM8K
from .hellaswag import HellaSwag
from .helmet import create_helmet_tasks
from .minerva_math import create_core_math_tasks
from .minerva_math_500 import MATH500
from .mmlu import create_core_mmlu_tasks
from .mmlu_pro import create_core_mmlu_pro_tasks
from .ruler import create_ruler_tasks
from .ruler_olmo3_long import create_ruler_olmo3_long_tasks
from .winogrande import Winogrande
TASK_REGISTRY = {
    "arc_challenge:mc": ARCChallengeMC,
    "codex_humaneval": CodexHumanEval,
    "mbpp": MBPP,
    "drop": DROP,
    "gsm8k": GSM8K,
    "hellaswag": HellaSwag,
    "minerva_math_500": MATH500,
    "winogrande": Winogrande,
    **create_core_bbh_tasks(), **create_core_math_tasks(),
    **create_core_mmlu_tasks(), **create_core_mmlu_pro_tasks(),
    **create_ruler_tasks(), **create_ruler_olmo3_long_tasks(),
    **create_helmet_tasks(),
}
