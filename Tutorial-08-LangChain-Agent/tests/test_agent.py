"""
Automated Pytest Suite for Tutorial 08: LangChain Tool-Calling Agent
-------------------------------------------------------------------
Covers:
1. Safe AST arithmetic calculations and invalid expression handling.
2. City-name parsing without substring corruption (e.g. Berlin, Singapore).
3. Academic knowledge lookup tool and unknown topic handling.
4. Deterministic fallback dispatch when GEMINI_API_KEY is absent.
5. Bounded multi-step live LLM tool-calling loop and structured content blocks (mocked).
"""

import os
import sys
from unittest.mock import MagicMock
from langchain_core.messages import AIMessage

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from tools import calculate, academic_search, get_weather
from agent import AutonomousAgent, _extract_text_content


def test_calculate_valid_arithmetic():
    res = calculate.invoke({"expression": "144 / 12 + 25 * 4"})
    assert "112.0" in res

    res_sqrt = calculate.invoke({"expression": "sqrt(256) * 5"})
    assert "80.0" in res_sqrt


def test_calculate_invalid_expressions():
    res_syntax = calculate.invoke({"expression": "__import__('os').system('echo hi')"})
    assert "Calculation Error" in res_syntax

    res_div0 = calculate.invoke({"expression": "10 / 0"})
    assert "Calculation Error" in res_div0


def test_city_name_handling_no_substring_corruption():
    # Supported city with preposition
    res_blr = get_weather.invoke({"city": "weather in Bangalore?"})
    assert "24°C" in res_blr
    assert "SAMPLE DATA" in res_blr

    # Unsupported cities containing 'in' or 'for' must NOT have their names corrupted
    res_berlin = get_weather.invoke({"city": "Berlin"})
    assert "not available for 'Berlin'" in res_berlin
    assert "for 'berlin'" in res_berlin.lower()

    res_sg = get_weather.invoke({"city": "weather in Singapore"})
    assert "singapore" in res_sg.lower()
    assert "sngapore" not in res_sg.lower()


def test_academic_search_known_and_unknown():
    known = academic_search.invoke({"query": "self-attention"})
    assert "Attention(Q, K, V)" in known

    unknown = academic_search.invoke({"query": "quantum teleportation"})
    assert "not present in the local demonstration knowledge base" in unknown


def test_agent_offline_fallback_dispatch(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    agent = AutonomousAgent()
    assert agent.llm_with_tools is None

    res_math = agent.plan_and_execute("What is 144 / 12 + 25 * 4?")
    assert res_math["mode"] == "deterministic_heuristic_fallback"
    assert res_math["tool_used"] == "calculate"
    assert "112.0" in res_math["final_answer"]

    res_weather = agent.plan_and_execute("What is the weather in Berlin?")
    assert res_weather["tool_used"] == "get_weather"
    assert res_weather["tool_arguments"]["city"].lower() == "berlin"
    assert "not available" in res_weather["final_answer"]


def test_agent_multi_step_live_loop_and_list_content(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    agent = AutonomousAgent()

    # Mock a 2-step tool call sequence followed by a list-structured final AIMessage
    step1 = AIMessage(
        content="",
        tool_calls=[{"name": "calculate", "args": {"expression": "15 * 4"}, "id": "c1"}],
    )
    step2 = AIMessage(
        content="",
        tool_calls=[{"name": "get_weather", "args": {"city": "Tokyo"}, "id": "c2"}],
    )
    step3 = AIMessage(
        content=[{"type": "text", "text": "Result is 60 and Tokyo sample weather is 21°C."}]
    )

    mock_llm_with_tools = MagicMock()
    mock_llm_with_tools.invoke.side_effect = [step1, step2, step3]
    agent.llm_with_tools = mock_llm_with_tools
    agent.llm = MagicMock()

    res = agent.plan_and_execute("Compute 15 * 4 and check sample weather for Tokyo")
    assert res["mode"] == "autonomous_llm_tool_calling"
    assert res["tool_used"] == ["calculate", "get_weather"]
    assert "60" in res["final_answer"]
    assert "21°C" in res["final_answer"]


def test_extract_text_content_variants():
    assert _extract_text_content("  hello  ") == "hello"
    assert _extract_text_content([{"type": "text", "text": "part1"}, "part2"]) == "part1\npart2"
    assert _extract_text_content(None) == ""
