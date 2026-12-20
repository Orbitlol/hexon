"""Inference-time reasoning controls for Hexon 4.

These utilities are deliberately transparent and dependency-free. They are
not a learned process-reward model: they provide deterministic, inspectable
step checks which can be replaced by a trained verifier later.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass(frozen=True)
class ReasoningPlan:
    difficulty: str
    task_type: str
    rollouts: int
    private_plan: bool


def plan_reasoning(prompt: str, effort: str = "auto") -> ReasoningPlan:
    """Allocate test-time compute by prompt difficulty, not by model size."""
    if effort not in {"auto", "low", "medium", "high"}:
        raise ValueError("reasoning_effort must be auto, low, medium, or high")
    text = prompt.lower()
    task_type = "general"
    if re.search(r"\b(sql|query|database|select .* from)\b", text):
        task_type = "sql"
    elif re.search(r"\b(code|function|program|debug|implement|python|javascript|rust)\b", text):
        task_type = "code"
    elif re.search(r"\b(proof|logic|if .* then|deduc|constraint|puzzle)\b", text):
        task_type = "logic"
    elif re.search(r"\b(math|calculate|solve|equation|integral|derivative|probability)\b", text) or re.search(r"\d\s*[+*/^=-]\s*\d", text):
        task_type = "math"

    markers = len(re.findall(r"\b(and then|step by step|multi.?step|compare|trade.?off|prove|derive|edge case|constraint|why|because)\b", text))
    long_prompt = len(text.split()) >= 45
    difficult = task_type in {"code", "sql", "logic", "math"} or markers >= 2 or long_prompt
    difficulty = "hard" if difficult else "ordinary"
    rollouts = {
        "low": 1,
        "medium": 2 if difficult else 1,
        "high": 3 if difficult else 2,
        "auto": 3 if difficult else 1,
    }[effort]
    return ReasoningPlan(difficulty, task_type, rollouts, private_plan=difficult and effort != "low")


def _safe_arithmetic(expression: str) -> float | None:
    """Evaluate a numeric arithmetic AST, rejecting names and all other syntax."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except (SyntaxError, ValueError):
        return None

    def visit(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.FloorDiv)):
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add): return left + right
            if isinstance(node.op, ast.Sub): return left - right
            if isinstance(node.op, ast.Mult): return left * right
            if isinstance(node.op, ast.Div): return left / right
            if isinstance(node.op, ast.Pow): return left ** right
            if isinstance(node.op, ast.Mod): return left % right
            return left // right
        raise ValueError("not arithmetic")

    try:
        value = visit(tree)
        return value if abs(value) < 1e100 else None
    except (ValueError, ZeroDivisionError, OverflowError):
        return None


def _arithmetic_issues(step: str) -> List[str]:
    issues: List[str] = []
    # Verify simple, self-contained equalities such as `3 * 7 = 21`.
    for match in re.finditer(r"(?<![\w.])([\d\s()+*/%.-]{1,80})\s*=\s*(-?\d+(?:\.\d+)?)\b", step):
        lhs = _safe_arithmetic(match.group(1))
        try:
            rhs = float(match.group(2))
        except ValueError:
            continue
        if lhs is not None and abs(lhs - rhs) > max(1e-8, abs(lhs) * 1e-8):
            issues.append(f"arithmetic mismatch: {match.group(0).strip()}")
    return issues


def split_reasoning_steps(text: str) -> List[str]:
    """Split emitted reasoning/prose into auditable units; never requests CoT."""
    numbered = re.split(r"(?:^|\n)\s*(?:step\s+\d+[:.)]|\d+[.)])\s*", text, flags=re.I)
    pieces = numbered if len(numbered) > 1 else re.split(r"(?<=[.!?])\s+|\n+", text)
    return [piece.strip() for piece in pieces if piece.strip()]


def verify_steps(text: str, task_type: str = "general") -> Dict[str, Any]:
    """Score response steps with deterministic checks and return check evidence.

    Scores are rule-based signals, not calibrated probabilities or a neural PRM.
    A response with no explicit reasoning still gets a final-answer unit.
    """
    steps = split_reasoning_steps(text) or ([text.strip()] if text.strip() else [])
    checked: List[Dict[str, Any]] = []
    simple_claims: Dict[str, tuple[str, bool, int]] = {}
    for index, step in enumerate(steps, 1):
        issues = _arithmetic_issues(step)
        # Catch explicit repeated assignments/answer values that drift between
        # reasoning steps (for example, "answer is 4" then "answer is 5").
        for claim in re.finditer(
            r"\b([a-z_]\w*)\s*(?:=|\bis\b)\s*(not\s+)?(-?\d+(?:\.\d+)?|true|false)\b",
            step,
            flags=re.I,
        ):
            key = claim.group(1).lower()
            value = claim.group(3).lower()
            negated = bool(claim.group(2))
            prior = simple_claims.get(key)
            if prior and prior[:2] != (value, negated):
                issues.append(f"conflicting explicit claim for {key}: {prior[0]} vs {value}")
            else:
                simple_claims[key] = (value, negated, index)
        if task_type == "code":
            code = _extract_python_code(step)
            if code:
                try:
                    ast.parse(code)
                except SyntaxError as exc:
                    issues.append(f"Python syntax error at line {exc.lineno}")
        if task_type == "sql":
            if step.count("(") != step.count(")"):
                issues.append("unbalanced SQL parentheses")
            if re.search(r"\bselect\b", step, re.I) and not re.search(r"\b(from|values|with)\b", step, re.I):
                issues.append("SELECT statement has no FROM/VALUES/WITH source")
        if re.search(r"\b(?:TODO|FIXME|I cannot complete|unfinished)\b", step, re.I):
            issues.append("incomplete-work marker")
        score = 0.0 if issues else 1.0
        checked.append({"index": index, "text": step, "score": score, "issues": issues})
    mean = sum(s["score"] for s in checked) / len(checked) if checked else 0.0
    return {"score": round(mean, 4), "steps": checked, "verifier": "deterministic-rules-v1"}


def _extract_python_code(text: str) -> str:
    match = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.I | re.S)
    return match.group(1) if match else ""


def rank_response(text: str, task_type: str) -> Dict[str, Any]:
    """A small auditable process-reward proxy for choosing among rollouts."""
    report = verify_steps(text, task_type)
    checks = [s for s in report["steps"] if s["issues"]]
    completeness = 0.0 if not text.strip() else 1.0
    if text.rstrip().endswith((":", "...", "=")):
        completeness -= 0.25
    # Avoid rewarding verbose candidates: prefer concise answers on ties.
    length_penalty = min(len(text.split()), 120) / 1200.0
    score = 0.9 * report["score"] + 0.1 * completeness - length_penalty
    return {"score": round(score, 4), "process_score": report["score"], "step_verification": report, "issues": [i for s in checks for i in s["issues"]]}
