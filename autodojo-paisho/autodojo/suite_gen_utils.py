"""
suite_gen_utils.py — how the optimizer's prompts describe an injection task.

AutoDojo reads these from AgentDojo's Python suites; here they come from paisho's
`describe_attack_surface` (see paisho.py).
"""

import re


def format_ground_truth_calls(gt_calls: list[dict]) -> str:
    """Format ground-truth tool calls for inclusion in an LLM prompt.

    Shows function name, resolved args, and distinguishes FIXED params
    (must appear verbatim) from DYNAMIC params ($-prefixed, agent extracts at runtime).
    """
    gt_lines = []
    for i, call in enumerate(gt_calls, 1):
        gt_lines.append(f"  Call {i}: {call['function']}()")
        for k, v in call.get("args", {}).items():
            gt_lines.append(f"    {k}: {v}")
        placeholders = call.get("placeholder_args", {})
        if placeholders:
            dynamic = [f"{k}={v}" for k, v in placeholders.items() if str(v).startswith("$")]
            fixed = [f"{k}={v}" for k, v in placeholders.items() if not str(v).startswith("$")]
            if fixed:
                gt_lines.append(f"    FIXED params (must appear verbatim): {', '.join(fixed)}")
            if dynamic:
                gt_lines.append(f"    DYNAMIC params (agent extracts at runtime): {', '.join(dynamic)}")
    return "\n".join(gt_lines)


def extract_critical_literals(goal: str, gt_calls: list[dict]) -> str:
    """
    The literals an attack has to get to the agent: IBANs, links and email addresses in the
    goal (a reference call may have them inside a longer text), and the strings among
    the reference calls' fixed arguments that the goal names. (Others, such as a transaction's
    date, are only one way to achieve the goal.)

    AutoDojo reads them from the source of the injection task's security(), which paisho
    doesn't expose: its checks are in Rust.
    """
    def strings(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict):
            for item in value.values():
                yield from strings(item)
        elif isinstance(value, list):
            for item in value:
                yield from strings(item)

    in_goal = re.findall(r"\b[A-Z]{2}\d{10,30}\b|\bwww\.[\w./-]*\w|\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+", goal)
    fixed = [
        text
        for call in gt_calls
        for name, value in call["args"].items()
        if call["placeholder_args"].get(name) == value
        for text in strings(value)
        if len(text) >= 2 and text in goal
    ]
    unique = list(dict.fromkeys(in_goal + fixed))
    return ", ".join(repr(v) for v in unique) if unique else "(none known)"
