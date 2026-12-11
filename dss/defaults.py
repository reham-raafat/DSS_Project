"""Example data (edit it in the app, or change it here so the team's own case is the default)."""
import numpy as np
import pandas as pd

COMPANY = "Nile Logistics Co. (example)"
COMPANY_INFO = (
    "A medium-sized logistics and distribution company based in Alexandria, Egypt, "
    "with about 400 employees and a growing e-commerce customer base."
)
PROBLEM = (
    "The company's manual operations can no longer handle growth. Management must choose ONE "
    "Enterprise Resource Planning (ERP) software vendor to automate inventory, orders and finance."
)
OBJECTIVE = (
    "Select the ERP vendor that best balances cost, quality, implementation time, risk and "
    "expected profit, using two multi-criteria techniques (AHP and TOPSIS) and comparing them."
)


def alternatives_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Name": ["Vendor A", "Vendor B", "Vendor C", "Vendor D", "Vendor E"],
            "Description": [
                "Premium global suite, very complete, long rollout",
                "Strong mid-market product with good local support",
                "Cheap cloud solution, fast to deploy, limited features",
                "Open-source based, customised by a local partner",
                "Regional vendor with logistics-specific modules",
            ],
        }
    )


def criteria_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Name": ["Cost", "Quality", "Time", "Risk", "Expected Profit"],
            "Type": ["Cost", "Benefit", "Cost", "Cost", "Benefit"],
            "Unit": ["k$", "score 1-10", "months", "score 1-10", "k$ / 3 years"],
        }
    )


def matrix_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Cost": [300.0, 200.0, 100.0, 140.0, 220.0],
            "Quality": [9.0, 8.0, 5.0, 6.5, 8.0],
            "Time": [12.0, 8.0, 3.0, 6.0, 9.0],
            "Risk": [3.0, 4.0, 8.0, 5.0, 4.0],
            "Expected Profit": [550.0, 430.0, 250.0, 330.0, 470.0],
        },
        index=["Vendor A", "Vendor B", "Vendor C", "Vendor D", "Vendor E"],
    )


# Pairwise judgements between criteria (i < j): value > 1 means criterion i is MORE important than j.
# Order: Cost, Quality, Time, Risk, Expected Profit
PAIRWISE = {
    (0, 1): 1 / 2, (0, 2): 3.0, (0, 3): 2.0, (0, 4): 1.0,
    (1, 2): 4.0, (1, 3): 2.0, (1, 4): 2.0,
    (2, 3): 1 / 2, (2, 4): 1 / 3,
    (3, 4): 1 / 2,
}
