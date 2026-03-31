"""
Dataset Generation Script for Blyss Customer Behavior Analysis

Generates synthetic customer interaction data
focused on wellness services and saves to outputs/data/customer_data.csv.

Services are grouped into tiers that correlate with customer spending
and booking behavior, creating realistic patterns a recommendation
model can learn from.

Data Structure Reference:
| Customer_ID | Booking_Frequency | Avg_Spending | Preferred_Service | Review_Text | Last_Activity |
"""

import random
import os

import numpy as np
import pandas as pd

np.random.seed(42)
random.seed(42)

# Services grouped by price tier and category
# Each service has: (name, tier, category)
# tier: "budget", "mid", "premium"
# category: "massage", "facial", "body", "alternative", "package"
SERVICE_CATALOG = [
    ("Swedish Massage",              "mid",     "massage"),
    ("Deep Tissue Massage",          "mid",     "massage"),
    ("Hot Stone Massage",            "premium", "massage"),
    ("Aromatherapy Massage",         "premium", "massage"),
    ("Sports Massage",               "mid",     "massage"),
    ("Prenatal Massage",             "mid",     "massage"),
    ("Couples Massage",              "premium", "massage"),
    ("Classic Facial",               "budget",  "facial"),
    ("Anti-Aging Facial",            "premium", "facial"),
    ("Hydrating Facial",             "mid",     "facial"),
    ("Acne Treatment Facial",        "budget",  "facial"),
    ("Reflexology",                  "budget",  "body"),
    ("Body Scrub & Wrap",            "mid",     "body"),
    ("Lymphatic Drainage",           "mid",     "body"),
    ("Wellness Package",             "premium", "package"),
    ("Corporate Wellness Session",   "premium", "package"),
    ("Meditation & Breathwork",      "budget",  "alternative"),
    ("Infrared Sauna Session",       "mid",     "alternative"),
    ("Cryotherapy",                  "premium", "alternative"),
    ("Cupping Therapy",              "budget",  "alternative"),
    ("Reiki Healing",                "mid",     "alternative"),
    ("Sound Bath Therapy",           "budget",  "alternative"),
    ("Ayurvedic Treatment",          "premium", "alternative"),
    ("Float Tank Session",           "mid",     "alternative"),
    ("Stretching & Mobility Session","budget",  "body"),
]

SERVICES_BY_TIER = {
    "budget":  [s for s, t, c in SERVICE_CATALOG if t == "budget"],
    "mid":     [s for s, t, c in SERVICE_CATALOG if t == "mid"],
    "premium": [s for s, t, c in SERVICE_CATALOG if t == "premium"],
}

SERVICE_TO_TIER = {s: t for s, t, c in SERVICE_CATALOG}
SERVICE_TO_CATEGORY = {s: c for s, t, c in SERVICE_CATALOG}
ALL_SERVICES = [s for s, t, c in SERVICE_CATALOG]

POSITIVE_REVIEWS = [
    "Loved it! Will definitely book again.",
    "My therapist was amazing, very professional.",
    "Best massage I've ever had. Worth every dollar.",
    "Felt so relaxed afterwards, slept like a baby.",
    "Incredible experience from booking to finish.",
    "The convenience of in-home service is unbeatable.",
    "Highly recommend to anyone needing stress relief.",
    "My skin has never looked better after the facial.",
    "Perfect way to unwind after a long work week.",
    "The therapist really listened to my needs.",
    "Such a calming and rejuvenating experience.",
    "Five stars, no complaints at all.",
    "Great value for a premium wellness service.",
    "I've tried several services and loved them all.",
    "Booking was seamless and the session was perfect.",
    "The aromatherapy oils they used were divine.",
    "Left feeling like a completely new person.",
    "My go-to for self-care. Consistently excellent.",
    "Wonderful therapist, very knowledgeable.",
    "A luxury experience without the spa markup.",
]

NEUTRAL_REVIEWS = [
    "It was okay, nothing special.",
    "Decent service but I've had better.",
    "Good but not sure I'd pay full price again.",
    "The session was fine, therapist was punctual.",
    "Average experience overall.",
    "Service was adequate but room was a bit cold.",
    "Not bad for a first try, might come back.",
    "Solid but didn't feel the wow factor.",
    "The booking process was smooth, session was standard.",
    "Met expectations but didn't exceed them.",
]

NEGATIVE_REVIEWS = [
    "Too expensive for what you get.",
    "Therapist was late and seemed rushed.",
    "Didn't feel much difference afterwards.",
    "Not worth the premium price point.",
    "Expected more based on the description.",
    "The pressure was too light even after I asked for more.",
    "Booking was confusing and support was slow to respond.",
    "Would not book again at this price.",
    "Disappointing compared to my usual spa.",
    "Felt a bit impersonal for an in-home service.",
]


def generate_review(booking_freq: int, avg_spending: float) -> str:
    """Pick a review weighted by loyalty signals (frequency & spending)."""
    if booking_freq >= 6 and avg_spending >= 200:
        weights = (0.80, 0.15, 0.05)
    elif booking_freq >= 3:
        weights = (0.55, 0.30, 0.15)
    else:
        weights = (0.30, 0.35, 0.35)

    bucket = random.choices(
        ["positive", "neutral", "negative"], weights=weights, k=1
    )[0]
    if bucket == "positive":
        return random.choice(POSITIVE_REVIEWS)
    elif bucket == "neutral":
        return random.choice(NEUTRAL_REVIEWS)
    return random.choice(NEGATIVE_REVIEWS)


def pick_service(booking_freq: int, avg_spending: float) -> str:
    """Pick a service based on spending tier and frequency patterns.

    Higher spenders are more likely to book premium services.
    Frequent bookers tend toward specific categories (massage, body).
    Some noise is added so the signal isn't perfect.
    """
    # Determine spending tier probabilities
    if avg_spending >= 250:
        tier_weights = {"budget": 0.05, "mid": 0.25, "premium": 0.70}
    elif avg_spending >= 150:
        tier_weights = {"budget": 0.15, "mid": 0.60, "premium": 0.25}
    else:
        tier_weights = {"budget": 0.60, "mid": 0.30, "premium": 0.10}

    tier = random.choices(
        list(tier_weights.keys()),
        weights=list(tier_weights.values()),
        k=1,
    )[0]
    tier_services = SERVICES_BY_TIER[tier]

    # Frequent bookers lean toward massage and body categories
    if booking_freq >= 6:
        preferred = [s for s in tier_services
                     if SERVICE_TO_CATEGORY[s] in ("massage", "body", "package")]
        if preferred:
            tier_services = preferred
    elif booking_freq <= 2:
        # Infrequent bookers lean toward alternative/exploratory services
        preferred = [s for s in tier_services
                     if SERVICE_TO_CATEGORY[s] in ("alternative", "facial")]
        if preferred:
            tier_services = preferred

    return random.choice(tier_services)


def generate_dataset(n_users: int = 100, max_interactions: int = 12) -> pd.DataFrame:
    rows = []

    freq_weights = [12, 15, 14, 12, 10, 8, 6, 5, 4, 3, 3, 2, 2, 2, 2]
    freq_probs = np.array(freq_weights) / sum(freq_weights)

    start = pd.Timestamp("2023-06-01")
    end = pd.Timestamp("2024-03-15")
    days_range = (end - start).days

    for user_id in range(1001, 1001 + n_users):

        # --- Base user profile ---
        booking_freq = int(np.random.choice(range(1, 16), p=freq_probs))
        base_spend = np.random.uniform(50, 120)
        freq_bonus = booking_freq * np.random.uniform(8, 25)
        avg_spending = float(np.round(base_spend + freq_bonus, 2))

        # --- Number of interactions ---
        n_interactions = np.random.randint(1, max_interactions + 1)

        # --- User preference anchor ---
        primary_service = pick_service(booking_freq, avg_spending)
        primary_category = SERVICE_TO_CATEGORY[primary_service]
        primary_tier = SERVICE_TO_TIER[primary_service]

        for _ in range(n_interactions):

            # --- Strong repeat behavior ---
            if random.random() < 0.5:
                service = primary_service
            else:
                # --- Category stickiness ---
                if random.random() < 0.85:
                    candidate_services = [
                        s for s in ALL_SERVICES
                        if SERVICE_TO_CATEGORY[s] == primary_category
                    ]
                else:
                    # Limited exploration only (~15%)
                    candidate_services = ALL_SERVICES

                # --- Tier consistency ---
                if random.random() < 0.6:
                    candidate_services = [
                        s for s in candidate_services
                        if SERVICE_TO_TIER[s] == primary_tier
                    ] or candidate_services

                service = random.choice(candidate_services)

            # --- Slight noise in behavior per interaction ---
            interaction_spending = np.round(
                avg_spending * np.random.uniform(0.8, 1.2), 2
            )
            interaction_freq = max(1, int(np.random.normal(booking_freq, 2)))

            review = generate_review(interaction_freq, interaction_spending)

            random_day = np.random.randint(0, days_range + 1)
            last_activity = start + pd.to_timedelta(random_day, unit="D")

            rows.append({
                "Customer_ID": user_id,
                "Booking_Frequency": interaction_freq,
                "Avg_Spending": interaction_spending,
                "Preferred_Service": service,
                "Review_Text": review,
                "Last_Activity": last_activity.strftime("%Y-%m-%d"),
            })

    df = pd.DataFrame(rows)
    return df

def inject_missing_values(df: pd.DataFrame, missing_rate: float = 0.08) -> pd.DataFrame:
    """Randomly set values to NaN to simulate real-world missing data.

    Skips Customer_ID so every row remains identifiable.
    """
    nullable_cols = [
        "Booking_Frequency",
        "Avg_Spending",
        "Preferred_Service",
        "Review_Text",
        "Last_Activity",
    ]
    mask = np.random.random((len(df), len(nullable_cols))) < missing_rate
    for i, col in enumerate(nullable_cols):
        df.loc[mask[:, i], col] = np.nan

    return df


def main():
    output_dir = os.path.join(os.path.dirname(__file__), "..", "outputs", "data")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "customer_data.csv")

    df = generate_dataset(250, max_interactions=12)
    df = inject_missing_values(df)

    df.to_csv(output_path, index=False)
    counts = df.groupby("Customer_ID").size()
    print(
        f"Generated {len(df)} rows for {df['Customer_ID'].nunique()} users "
        f"(interactions/user min={counts.min()}, max={counts.max()}, avg={counts.mean():.2f}) "
        f"-> {os.path.abspath(output_path)}"
    )
    print(f"Missing values per column:\n{df.isna().sum().to_string()}")


if __name__ == "__main__":
    main()
