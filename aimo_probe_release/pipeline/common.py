import re

SMALL = ["Qwen/Qwen3.5-4B", "Skywork/Skywork-OR1-Math-7B", "allenai/Olmo-3-7B-Think", "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"]
MAIN = "openai/gpt-oss-120b"
EFFORTS = ["low", "medium", "high"]
SYSTEM = (
    "You are a precise math problem solver. Solve the given problem step by step, then output your final answer on the last line in the exact format:\n"
    "ANSWER: <your answer>\n"
    "This result should be an integer value or NaN if the given problem does not have a solution."
)


def cfg(model_id, effort=None):
    s = model_id.split("/")[-1]
    return s if effort in (None, "", "default") else f"{s}-{effort}"


def prompt(tok, problem, effort=None):
    kw = {"reasoning_effort": effort} if effort not in (None, "", "default") else {}
    text = tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": problem}], tokenize=False, add_generation_prompt=True, **kw)
    return re.sub(r"Current date: \d{4}-\d{2}-\d{2}", "Current date: 2026-01-01", text)


def parse(text):
    m = re.findall(r"ANSWER:\s*\**\s*(-?\d+)", text) or re.findall(r"\\boxed\{\s*(-?\d+)\s*\}", text)
    return int(m[-1]) if m else None

SMALL_CFG = ["Skywork-OR1-Math-7B", "Qwen3.5-4B", "Olmo-3-7B-Think", "DeepSeek-R1-0528-Qwen3-8B"]
OSS_CFG = [f"gpt-oss-120b-{e}" for e in EFFORTS]
TIERS = {
    "min": {"extra_n": 300, "extra_order": "cheap", "c_order": "cheap",
            "c": {"Skywork-OR1-Math-7B": 300, "Qwen3.5-4B": 120, "Olmo-3-7B-Think": 60, "DeepSeek-R1-0528-Qwen3-8B": 60, "gpt-oss-120b-medium": 60}},
    "rec": {"extra_n": 300, "extra_order": "hard", "c_order": "hard",
            "c": {"Skywork-OR1-Math-7B": 400, "Qwen3.5-4B": 300, "Olmo-3-7B-Think": 150, "DeepSeek-R1-0528-Qwen3-8B": 150,
                  "gpt-oss-120b-low": 120, "gpt-oss-120b-medium": 120, "gpt-oss-120b-high": 60}},
    "max": {"extra_n": 900, "extra_order": "hard", "c_order": "hard",
            "c": {"Skywork-OR1-Math-7B": 600, "Qwen3.5-4B": 500, "Olmo-3-7B-Think": 300, "DeepSeek-R1-0528-Qwen3-8B": 300,
                  "gpt-oss-120b-low": 200, "gpt-oss-120b-medium": 200, "gpt-oss-120b-high": 150}},
}
ORDER = {"cheap": {"math_l5": 0, "olympiadbench": 1, "aime": 2, "omni": 2}, "hard": {"aime": 0, "omni": 0, "olympiadbench": 1, "math_l5": 2}}
