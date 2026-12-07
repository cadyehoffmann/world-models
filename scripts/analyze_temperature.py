import pandas as pd

df = pd.read_csv(
    "results/dynamics/expanded/per_episode_metrics.csv"
)

stochastic = df[df["method"] == "stochastic"]

means = stochastic.groupby(
    ["episode", "policy", "horizon", "temperature"]
)["rmse"].mean().unstack("temperature")

means["sensitivity"] = (
    means.max(axis=1) - means.min(axis=1)
)

for horizon in [50, 250, 500]:
    results = means.xs(horizon, level="horizon")

    print(f"\n{'=' * 80}")
    print(f"HORIZON: {horizon} frames ({horizon / 50:.1f}s)")

    print("\nMOST TEMPERATURE-SENSITIVE")
    print(results.nlargest(5, "sensitivity").round(4))

    print("\nLEAST TEMPERATURE-SENSITIVE")
    print(results.nsmallest(5, "sensitivity").round(4))

    print("\nMOST SENSITIVE BY DRIVING POLICY")
    for policy in ["smooth", "noisy", "random"]:
        subset = results.xs(policy, level="policy")
        print(f"\n{policy.upper()}")
        print(subset.nlargest(3, "sensitivity").round(4))

excluded = [
    "11357", "11580", "10476", "10563", "11285"
]

ranking = means["sensitivity"].unstack("horizon")

ranking = ranking.loc[
    ~ranking.index.get_level_values("episode")
    .astype(str)
    .str.contains("|".join(excluded))
].copy()

ranking["mean_sensitivity"] = (
    ranking[[50, 100, 250, 500]].mean(axis=1)
)

ranking["late_sensitivity"] = (
    ranking[[250, 500]].mean(axis=1)
)

print("\nTOP CANDIDATES FOR PREDICTION DIVERGENCE FIGURE")

print(
    ranking.nlargest(10, "mean_sensitivity")
    .round(4)
    .to_string()
)