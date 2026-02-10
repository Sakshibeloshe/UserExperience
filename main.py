import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# For statistical test (proportion z-test)
from statsmodels.stats.proportion import proportions_ztest


# ==============================
# 1) LOAD DATA
# ==============================

df = pd.read_csv("ecommerce_clickstream_transactions.csv")

print("Dataset shape:", df.shape)
print(df.head())


# ==============================
# 2) BASIC CLEANING
# ==============================

# Keep only useful columns (you can add Amount later if needed)
use_cols = ["UserID", "SessionID", "Timestamp", "EventType", "Outcome"]
df = df[use_cols]

# Drop rows missing key fields
df = df.dropna(subset=["UserID", "SessionID", "Timestamp", "EventType"])

# Convert timestamp to datetime
df["Timestamp"] = pd.to_datetime(df["Timestamp"])

# Sort by time
df = df.sort_values("Timestamp")

print("\nAfter cleaning shape:", df.shape)


# ==============================
# 3) ASSIGN USERS TO A/B GROUPS
# ==============================

unique_users = df["UserID"].unique()

np.random.seed(42)  # for reproducibility
user_groups = np.random.choice(["A", "B"], size=len(unique_users))

user_group_df = pd.DataFrame({
    "UserID": unique_users,
    "Group": user_groups
})

# Merge back into main dataframe
df = df.merge(user_group_df, on="UserID", how="left")

print("\nUsers assigned to groups:")
print(user_group_df["Group"].value_counts())


# ==============================
# 4) USER-LEVEL PURCHASE SUMMARY (CORE TABLE)
# ==============================

# A user is considered "Purchased" if they have at least one purchase event
purchase_df = df[df["EventType"].str.lower() == "purchase"]

user_purchase = purchase_df.groupby("UserID").size().reset_index(name="num_purchases")
user_purchase["Purchased"] = 1

# Merge with user groups
user_summary = user_group_df.merge(
    user_purchase[["UserID", "Purchased"]],
    on="UserID",
    how="left"
)

# Users with no purchase become 0
user_summary["Purchased"] = user_summary["Purchased"].fillna(0).astype(int)

print("\nUser summary table:")
print(user_summary.head())


# ==============================
# 5) CONVERSION RATE BY GROUP
# ==============================

conversion = user_summary.groupby("Group")["Purchased"].mean()

print("\nConversion Rate by Group:")
print(conversion)

# Plot conversion rate
plt.figure(figsize=(6, 4))
conversion.plot(kind="bar")
plt.title("Conversion Rate by Group")
plt.ylabel("Purchase Rate")
plt.xlabel("Group")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()


# ==============================
# 6) STATISTICAL TEST (PROPORTION Z-TEST)
# ==============================

group_counts = user_summary.groupby("Group")["Purchased"].agg(["sum", "count"])

successes = group_counts["sum"].values      # purchases
samples = group_counts["count"].values      # total users

z_stat, p_value = proportions_ztest(successes, samples)

print("\nStatistical Test Results (Proportion Z-Test):")
print("Z-statistic:", z_stat)
print("P-value:", p_value)

if p_value < 0.05:
    print("✅ Statistically significant difference (p < 0.05).")
else:
    print("❌ Not statistically significant (p >= 0.05).")


# ==============================
# 7) FUNNEL ANALYSIS
# ==============================

# Define funnel steps (edit based on your dataset)
funnel_steps = ["page_view", "product_view", "add_to_cart", "purchase"]

# Make event type lowercase for consistency
df["EventType"] = df["EventType"].str.lower()

# Filter only funnel events
funnel_df = df[df["EventType"].isin(funnel_steps)]

# Count unique users at each step by group
funnel_counts = (
    funnel_df
    .groupby(["Group", "EventType"])["UserID"]
    .nunique()
    .reset_index(name="Users")
)

# Force correct ordering of steps
funnel_counts["EventType"] = pd.Categorical(
    funnel_counts["EventType"],
    categories=funnel_steps,
    ordered=True
)

funnel_counts = funnel_counts.sort_values(["Group", "EventType"])

# Compute conversion through funnel (relative to first step)
funnel_counts["Funnel_Conversion"] = (
    funnel_counts
    .groupby("Group")["Users"]
    .transform(lambda x: x / x.iloc[0])
)

print("\nFunnel Counts:")
print(funnel_counts)


# ==============================
# 8) FUNNEL VISUALIZATION
# ==============================

plt.figure(figsize=(8, 5))

for group in funnel_counts["Group"].unique():
    temp = funnel_counts[funnel_counts["Group"] == group]
    plt.plot(temp["EventType"], temp["Funnel_Conversion"], marker="o", label=f"Group {group}")

plt.title("Funnel Conversion by Group")
plt.ylabel("Percentage of Users Remaining")
plt.xlabel("Funnel Step")
plt.legend()
plt.tight_layout()
plt.show()


# ==============================
# 9) OPTIONAL: REVENUE ANALYSIS (ONLY IF AMOUNT EXISTS)
# ==============================

# If your dataset has "Amount" you can uncomment this section.
"""
if "Amount" in df.columns:
    revenue_df = df[df["EventType"] == "purchase"].copy()
    revenue_df["Amount"] = pd.to_numeric(revenue_df["Amount"], errors="coerce")

    revenue_by_group = revenue_df.groupby("Group")["Amount"].mean()
    print("\nAverage Purchase Amount by Group:")
    print(revenue_by_group)

    plt.figure(figsize=(6, 4))
    revenue_by_group.plot(kind="bar")
    plt.title("Average Purchase Amount by Group")
    plt.ylabel("Average Amount")
    plt.xlabel("Group")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()
"""


# ==============================
# 10) FINAL BUSINESS RECOMMENDATION (PRINTED)
# ==============================

a_rate = conversion["A"]
b_rate = conversion["B"]

lift = (b_rate - a_rate) * 100

print("\n==============================")
print("FINAL RECOMMENDATION")
print("==============================")
print(f"Control (A) Conversion Rate:  {a_rate:.4f}")
print(f"Treatment (B) Conversion Rate:{b_rate:.4f}")
print(f"Lift (B - A): {lift:.2f}%")

if (b_rate > a_rate) and (p_value < 0.05):
    print("\n✅ Recommendation: Roll out the new feature (Group B).")
    print("Reason: Higher conversion and statistically significant improvement.")
elif (b_rate > a_rate) and (p_value >= 0.05):
    print("\n⚠️ Recommendation: Results look promising but not statistically significant.")
    print("Next step: Run experiment longer / collect more data.")
else:
    print("\n❌ Recommendation: Do NOT roll out the new feature yet.")
    print("Reason: No improvement in conversion.")