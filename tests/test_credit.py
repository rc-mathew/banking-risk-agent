"""Credit tool tests. Offline: the real model, its MCP server connected in-process."""

import pytest

from risk_agent.credit.scoring import RiskScorer, band_for, prior_corrected
from risk_agent.credit.server import server
from risk_agent.tools import call_tool


@pytest.fixture(scope="module")
def scorer():
    return RiskScorer()


def test_prior_correction_undoes_class_weighting():
    assert prior_corrected(0.5, 9.0) == pytest.approx(0.1)
    assert prior_corrected(0.6, 22.8) > prior_corrected(0.4, 22.8)


def test_bands():
    assert [band_for(p) for p in (0.01, 0.05, 0.10, 0.20)] == ["Low", "Medium", "High", "Very High"]


def test_score_over_mcp_matches_the_scorer(scorer):
    profile = scorer.typical_profile()
    result = call_tool(server, "score_customer", {"features": profile})
    assert result["probability"] == pytest.approx(scorer.score(profile).probability, abs=1e-6)
    assert 0.01 < result["probability"] < 0.06  # near the 4.2% portfolio bad rate
    assert len(result["drivers"]) == 5 and result["features_filled"] == 0


def test_bad_input_is_returned_as_an_error_not_a_score():
    result = call_tool(server, "score_customer", {"features": {"income": 1}})
    assert result == {"error": "unknown features: income"}


def test_risk_bands_come_back_whole():
    bands = call_tool(server, "risk_bands", {})
    assert [b["band"] for b in bands] == ["Very High", "High", "Medium", "Low"]
