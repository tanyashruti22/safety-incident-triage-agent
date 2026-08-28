from safety_agent.llm.pricing import calculate_cost
from safety_agent.models import TokenUsage


def test_mock_model_is_free():
    cost = calculate_cost("mock", TokenUsage(input_tokens=10_000, output_tokens=5_000))
    assert cost.total_cost_usd == 0.0


def test_known_model_computes_nonzero_cost():
    cost = calculate_cost(
        "gemini-3.6-flash", TokenUsage(input_tokens=1_000_000, output_tokens=1_000_000)
    )
    assert cost.input_cost_usd == 0.10
    assert cost.output_cost_usd == 0.40
    assert cost.total_cost_usd == 0.50


def test_unknown_model_falls_back_to_mock_pricing():
    cost = calculate_cost(
        "some-unlisted-model", TokenUsage(input_tokens=1_000_000, output_tokens=1_000_000)
    )
    assert cost.total_cost_usd == 0.0


def test_cost_metrics_are_additive():
    a = calculate_cost("gemini-3.6-flash", TokenUsage(input_tokens=500_000))
    b = calculate_cost("gemini-3.6-flash", TokenUsage(input_tokens=500_000))
    combined = a + b
    assert combined.model_calls == 2
    assert round(combined.input_cost_usd, 4) == 0.10
