from statistics import mean, stdev


def summarize_episodes(episodes):
    count = len(episodes)
    steps = [row["steps"] for row in episodes if row["success"]]
    return {
        "success_rate": len(steps) / count,
        "avg_steps": sum(steps) / len(steps) if steps else None,
        "avg_steps_all": sum(row["total_steps"] for row in episodes) / count,
        "n_success": len(steps),
        "n_episodes": count,
    }


def summarize_seed_results(seed_results):
    rates = [seed["statistics"]["success_rate"] for seed in seed_results]
    # Pool episode counts and step lengths, but give every seed equal weight for success.
    totals = summarize_episodes([ep for seed in seed_results for ep in seed["episodes"]])
    del totals["success_rate"]
    return {
        "success_rate_mean": mean(rates),
        "success_rate_std": stdev(rates) if len(rates) > 1 else None,
        "n_seeds": len(rates),
        **totals,
    }
