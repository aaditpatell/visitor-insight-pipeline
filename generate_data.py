"""
Generate synthetic visitor data for analysis.
Simulates ticketing, survey responses, and engagement metrics
across a 12-month period for a large venue operation.
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)

# --- Ticketing Data ---
n_visitors = 8000
dates = pd.date_range("2025-01-01", "2025-12-31", freq="D")

ticket_records = []
for _ in range(n_visitors):
    visit_date = pd.Timestamp(np.random.choice(dates))
    day_of_week = visit_date.dayofweek
    month = visit_date.month

    # seasonal weighting: summer and december are busier
    if month in [6, 7, 8]:
        if np.random.random() < 0.3:
            continue  # thin out non-summer to make summer heavier
    elif month == 12:
        pass
    else:
        if np.random.random() < 0.15:
            continue

    ticket_type = np.random.choice(
        ["Adult", "Student", "Senior", "Child", "Member"],
        p=[0.40, 0.20, 0.15, 0.15, 0.10]
    )

    price_map = {"Adult": 23, "Student": 18, "Senior": 18, "Child": 14, "Member": 0}
    base_price = price_map[ticket_type]

    # special exhibition surcharge
    special_exhibit = np.random.choice([0, 1], p=[0.6, 0.4])
    if special_exhibit and ticket_type != "Member":
        base_price += 8

    source = np.random.choice(
        ["Online", "Walk-in", "Group Booking", "Third-Party"],
        p=[0.45, 0.30, 0.15, 0.10]
    )

    visit_duration_mins = max(30, int(np.random.normal(135, 45)))

    ticket_records.append({
        "visit_date": visit_date,
        "day_of_week": visit_date.day_name(),
        "month": visit_date.month_name(),
        "ticket_type": ticket_type,
        "price_paid": base_price,
        "special_exhibition": "Yes" if special_exhibit else "No",
        "purchase_source": source,
        "visit_duration_mins": visit_duration_mins,
    })

df_tickets = pd.DataFrame(ticket_records)

# introduce some messiness for cleaning practice
# duplicate rows
dupes = df_tickets.sample(n=40, random_state=7)
df_tickets = pd.concat([df_tickets, dupes], ignore_index=True)

# missing values
missing_idx = np.random.choice(df_tickets.index, size=60, replace=False)
df_tickets.loc[missing_idx[:30], "visit_duration_mins"] = np.nan
df_tickets.loc[missing_idx[30:], "purchase_source"] = np.nan

# outlier durations
outlier_idx = np.random.choice(df_tickets.index, size=10, replace=False)
df_tickets.loc[outlier_idx, "visit_duration_mins"] = np.random.choice([5, 600, 720, 800], size=10)

# --- Survey Data ---
n_surveys = 1200
survey_records = []
for _ in range(n_surveys):
    visit_date = pd.Timestamp(np.random.choice(dates))
    age_group = np.random.choice(
        ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"],
        p=[0.15, 0.25, 0.20, 0.18, 0.12, 0.10]
    )
    satisfaction = np.random.choice([1, 2, 3, 4, 5], p=[0.03, 0.07, 0.15, 0.35, 0.40])
    recommend = np.random.choice(
        ["Definitely", "Probably", "Not Sure", "Probably Not", "Definitely Not"],
        p=[0.45, 0.30, 0.12, 0.08, 0.05]
    )
    visit_reason = np.random.choice(
        ["Special Exhibition", "General Visit", "School/Group Trip", "Membership Event", "First Visit"],
        p=[0.30, 0.35, 0.15, 0.10, 0.10]
    )
    heard_from = np.random.choice(
        ["Social Media", "Word of Mouth", "Website", "Advertisement", "School", "Other"],
        p=[0.25, 0.20, 0.20, 0.15, 0.10, 0.10]
    )

    survey_records.append({
        "survey_date": visit_date,
        "age_group": age_group,
        "satisfaction_score": satisfaction,
        "would_recommend": recommend,
        "visit_reason": visit_reason,
        "heard_from": heard_from,
    })

df_surveys = pd.DataFrame(survey_records)

# missing survey values
missing_survey = np.random.choice(df_surveys.index, size=50, replace=False)
df_surveys.loc[missing_survey[:25], "satisfaction_score"] = np.nan
df_surveys.loc[missing_survey[25:], "age_group"] = np.nan

# --- Save ---
os.makedirs("data", exist_ok=True)
df_tickets.to_csv("data/ticketing_data.csv", index=False)
df_surveys.to_csv("data/survey_data.csv", index=False)

print(f"Generated {len(df_tickets)} ticketing records and {len(df_surveys)} survey records.")
print("Saved to data/ticketing_data.csv and data/survey_data.csv")
