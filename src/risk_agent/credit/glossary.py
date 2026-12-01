"""Plain-English names for the features the data owner named.

About 80 of the 103 inputs are anonymised in the source data (`feature_1` ... `feature_79`,
plus two dates). Their meaning is unknown, so explanations name them as anonymised rather
than guess.
"""

from __future__ import annotations

NAMED = {
    "payment_history_length_mean": "average number of monthly payment records per account",
    "payment_history_length_max": "most monthly payment records on any account",
    "payment_history_mean_dpd_mean": "average days past due, averaged across accounts",
    "payment_history_mean_dpd_max": "highest average days past due on any account",
    "payment_history_max_dpd_mean": "worst days past due, averaged across accounts",
    "payment_history_max_dpd_max": "worst days past due on any account",
    "dpd_0_29_share_mean": "share of months paid on time or under 30 days late",
    "dpd_30_59_share_mean": "share of months 30-59 days late",
    "dpd_60_89_share_mean": "share of months 60-89 days late",
    "dpd_90_plus_share_mean": "share of months 90+ days late",
    "has_30_plus_dpd_sum": "number of accounts ever 30+ days late",
    "has_30_plus_dpd_mean": "share of accounts ever 30+ days late",
    "has_90_plus_dpd_sum": "number of accounts ever 90+ days late",
    "has_90_plus_dpd_mean": "share of accounts ever 90+ days late",
    "account_count": "number of credit accounts",
    "enquiry_count": "number of credit enquiries",
    "enquiry_amount_sum": "total amount applied for in enquiries",
    "enquiry_amount_mean": "average amount per enquiry",
    "enquiry_amount_max": "largest enquiry amount",
    "enquiry_amount_min": "smallest enquiry amount",
    "enquiry_purpose_nunique": "number of different enquiry purposes",
    "max_freq_enquiry": "enquiries made for the most common purpose",
    "dt_opened": "date the customer record was opened (anonymised date field)",
    "entry_time": "record entry date (anonymised date field)",
}


def describe(feature: str) -> str:
    if feature in NAMED:
        return NAMED[feature]
    if feature.startswith("feature_"):
        return f"anonymised attribute {feature} (meaning not published)"
    return feature


def is_anonymised(feature: str) -> bool:
    return feature not in NAMED or feature in ("dt_opened", "entry_time")
