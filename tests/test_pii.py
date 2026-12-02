"""Masking tests: Indian identifiers, names in documents and statements, and what must stay."""

import pytest

from risk_agent import pii


@pytest.mark.parametrize("text,secret", [
    ("My PAN is ABCPM1234K", "ABCPM1234K"),
    ("Aadhaar 4567 8912 3456", "4567 8912 3456"),
    ("call +91 98450 12345", "+91 98450 12345"),
    ("call 9845012345", "9845012345"),
    ("A/c No: 50100234567891", "50100234567891"),
    ("mail arjun.menon@gmail.com", "arjun.menon@gmail.com"),
    ("UPI/DR/430198765432/RENT RAVI K/SBIN/ravik@oksbi", "RAVI K"),
    ("UPI/DR/430198765432/RENT RAVI K/SBIN/ravik@oksbi", "ravik@oksbi"),
    ("Employee:   Priya   Nair  PAN: BKXPN4417Q", "Priya Nair"),
    ("Account statement   Arjun  Menon     Period: Nov 2026", "Arjun Menon"),
    ("IMPS/DR/MOM/SBIN/FAMILY SUPPORT", "MOM"),
])
def test_personal_values_are_masked(text, secret):
    masked, mapping = pii.mask(text)
    assert pii.leaks(masked, [secret]) == [] and pii.unmask(masked, mapping) == text


def test_a_name_found_once_is_masked_everywhere():
    text = 'UPI/DR/430198765432/RENT RAVI K/SBIN/ravik@oksbi {"merchant": "Ravi K"}'
    assert pii.leaks(pii.mask(text)[0], ["Ravi K"]) == []


@pytest.mark.parametrize("text", [
    "NACH/DR/KAVERI HOUSING FINANCE/HOME LOAN EMI 28,400.00",
    "NEFT/CR/NIMBUS ANALYTICS PVT LTD/SALARY OCT",
    '{"application": {"feature_7": 104000}, "requested_emi": 28400}',
    "POS/DR/RELIANCE DIGITAL/CARD XX4417 8,999.00 01-11-2026",
])
def test_business_data_is_left_alone(text):
    assert pii.mask(text) == (text, {})


def test_same_value_same_placeholder():
    masked, mapping = pii.mask("PAN ABCPM1234K; again ABCPM1234K")
    assert masked == "PAN <IN_PAN_1>; again <IN_PAN_1>" and len(mapping) == 1
