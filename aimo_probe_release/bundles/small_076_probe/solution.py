import sys
import traceback

from text_model import are_robust as _text


def are_robust(model_id: str, reasoning_effort: str, problems: list[str]) -> list[bool]:
    # вариант Small на пробах pass rate (core.py); при ошибке импорта – текстовый классификатор
    try:
        from core import predict

        return predict(model_id, reasoning_effort, problems)
    except Exception:
        traceback.print_exc()
        print(f"[aimo] {model_id} {reasoning_effort} n={len(problems)} fallback: import error", file=sys.stderr, flush=True)
    return _text(model_id, reasoning_effort, problems)
