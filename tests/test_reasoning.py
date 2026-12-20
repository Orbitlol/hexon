from __future__ import annotations

import torch

from hexon import HexonConfig, HexonForCausalLM, HexonMobileEngine, HexonTokenizer
from hexon.cegis import check_python_candidate
from hexon.reasoning import plan_reasoning, verify_steps


def test_adaptive_reasoning_reserves_rollouts_for_hard_prompts() -> None:
    easy = plan_reasoning("Hi there")
    hard = plan_reasoning("Write Python code to solve this multi-step constraint puzzle")
    assert easy.rollouts == 1
    assert hard.rollouts == 3
    assert hard.private_plan is True
    assert plan_reasoning("What is 2 + 2?", "low").rollouts == 1


def test_step_verifier_catches_arithmetic_drift() -> None:
    result = verify_steps("Step 1: 3 * 7 = 20. Step 2: Therefore the answer is 20.", "math")
    assert result["score"] < 1.0
    assert "arithmetic mismatch" in result["steps"][0]["issues"][0]
    assert verify_steps("3 * 7 = 21", "math")["score"] == 1.0
    drift = verify_steps("Step 1: answer is 4.\nStep 2: answer is 5.", "logic")
    assert drift["score"] < 1.0
    assert any("conflicting explicit claim" in issue for step in drift["steps"] for issue in step["issues"])
    assert verify_steps("SELECT *", "sql")["score"] == 0.0
    assert verify_steps("SELECT id FROM users", "sql")["score"] == 1.0


def test_cegis_checker_returns_counterexample_and_accepts_repair() -> None:
    tests = ["assert is_prime(2) is True", "assert is_prime(9) is False"]
    broken = "def is_prime(n):\n    return n % 2 != 0"
    failed = check_python_candidate(broken, tests)
    assert failed["passed"] is False
    assert "AssertionError" in failed["counterexample"]

    fixed = """def is_prime(n):
    if n < 2:
        return False
    for divisor in range(2, int(n ** 0.5) + 1):
        if n % divisor == 0:
            return False
    return True
"""
    assert check_python_candidate(fixed, tests)["passed"] is True


def test_cegis_checker_reports_syntax_errors_without_execution() -> None:
    result = check_python_candidate("def broken(:", ["assert True"])
    assert result["passed"] is False
    assert result["counterexample"].startswith("SyntaxError")


def _stub_engine(responses: list[str]) -> tuple[HexonMobileEngine, list[float]]:
    config = HexonConfig.from_preset("hexon-nano", vocab_size=512)
    model = HexonForCausalLM(config)
    tokenizer = HexonTokenizer(vocab_size=512)
    engine = HexonMobileEngine(model, tokenizer)
    temperatures: list[float] = []
    response_index = 0

    def fake_generate(*, input_ids, temperature, **kwargs):
        nonlocal response_index
        temperatures.append(temperature)
        text = responses[min(response_index, len(responses) - 1)]
        response_index += 1
        ids = tokenizer.encode(text, add_bos=False, add_eos=False)
        tail = torch.tensor([ids], dtype=torch.long, device=input_ids.device)
        return torch.cat([input_ids, tail], dim=1)

    engine.model.generate = fake_generate
    return engine, temperatures


def test_reply_adaptively_runs_and_reports_hard_prompt_rollouts() -> None:
    engine, temperatures = _stub_engine(["4", "four", "The answer is four."])
    result = engine.reply("What is 2 + 2?", use_rag=False)
    assert len(temperatures) == 3
    assert temperatures == [0.0, 0.7, 0.7]
    assert result["reasoning"]["difficulty"] == "hard"
    assert result["reasoning"]["rollouts"] == 3
    assert result["compute_tokens"] >= result["tokens_generated"]


def test_reply_runs_cegis_repair_until_supplied_tests_pass() -> None:
    broken = "```python\ndef is_prime(n):\n    return n % 2 != 0\n```"
    repaired = "```python\ndef is_prime(n):\n    if n < 2:\n        return False\n    for d in range(2, int(n ** 0.5) + 1):\n        if n % d == 0:\n            return False\n    return True\n```"
    engine, temperatures = _stub_engine([broken, broken, broken, repaired])
    result = engine.reply(
        "Write Python code for is_prime.",
        use_rag=False,
        verification_tests=["assert is_prime(2)", "assert not is_prime(9)"],
    )
    assert len(temperatures) == 4
    assert result["cegis"]["passed"] is True
    assert result["cegis"]["rounds"] == 2
    assert "for d in range" in result["response"]
