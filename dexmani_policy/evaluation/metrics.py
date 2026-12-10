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
    stats = [seed_result["statistics"] for seed_result in seed_results]
    rates = [row["success_rate"] for row in stats]
    successes = sum(row["n_success"] for row in stats)
    episodes = sum(row["n_episodes"] for row in stats)
    success_steps = sum(row["avg_steps"] * row["n_success"] for row in stats if row["n_success"])
    return {
        "success_rate_mean": mean(rates),
        "success_rate_std": stdev(rates) if len(rates) > 1 else None,
        "n_seeds": len(rates),
        "n_success": successes,
        "n_episodes": episodes,
        "avg_steps": success_steps / successes if successes else None,
        "avg_steps_all": sum(row["avg_steps_all"] * row["n_episodes"] for row in stats) / episodes,
    }
