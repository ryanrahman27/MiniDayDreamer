"""Recompute the primary comparison from successes in each lighting group."""

import csv
from pathlib import Path

import numpy as np


SEEDS = (101, 211, 307, 401, 503)
GROUP_SIZE = 16


def load_counts():
    path = Path(__file__).with_name("primary-block-counts.csv")
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if [int(row["group"]) for row in rows] != list(range(1, 41)):
        raise ValueError("Expected 40 lighting groups in their original order")

    def matrix(columns):
        counts = np.array([[int(row[col]) for row in rows] for col in columns])
        if np.any((counts < 0) | (counts > GROUP_SIZE)):
            raise ValueError("A group count is outside the range 0 to 16")
        return counts

    return (
        matrix(["zero_first", "zero_second"]),
        matrix([f"previous_{seed}" for seed in SEEDS]),
        matrix([f"calibrated_{seed}" for seed in SEEDS]),
    )


def paired_comparison(selected, reference):
    """Rows are actor seeds, columns are lighting groups, entries are rates."""
    differences = selected - reference
    group_gain = differences.mean(axis=0)
    n_seeds, n_groups = differences.shape
    rng = np.random.default_rng(96911)
    exceedances = 0
    gains = []
    rates = []
    for _ in range(200):
        signs = rng.choice([-1, 1], size=(1000, n_groups))
        null_gains = (signs * group_gain).mean(axis=1)
        exceedances += np.count_nonzero(null_gains >= group_gain.mean() - 1e-12)

        # Cross both draws so every sampled seed sees the same sampled groups.
        seeds = rng.integers(n_seeds, size=(200, n_seeds, 1))
        groups = rng.integers(n_groups, size=(200, 1, n_groups))
        gains.extend(differences[seeds, groups].mean(axis=(1, 2)))
        rates.extend(selected[seeds, groups].mean(axis=(1, 2)))

    quantiles = (0.025, 0.975)
    return (differences.mean(), np.quantile(gains, quantiles),
            np.quantile(rates, quantiles), (1 + exceedances) / 200001)


def main():
    zero, previous, calibrated = load_counts()
    scene_count = calibrated.shape[1] * GROUP_SIZE
    for name, counts in (("Zero noise", zero), ("Previous", previous),
                         ("Calibrated", calibrated)):
        trials = counts.shape[0] * scene_count
        print(f"{name:12} {counts.sum():4}/{trials}  {counts.sum()/trials:.2%}")

    print("\nActor seed    Previous    Calibrated")
    for seed, old, new in zip(SEEDS, previous.sum(axis=1), calibrated.sum(axis=1)):
        print(f"{seed:10}    {old}/{scene_count}     {new}/{scene_count}")

    selected = calibrated / GROUP_SIZE
    controls = {"zero noise": zero.mean(axis=0), "previous actor": previous}
    for name, control in controls.items():
        gain, interval, rate_interval, p = paired_comparison(selected, control / GROUP_SIZE)
        low, high = 100 * interval
        print(f"Gain vs {name}: {100*gain:+.2f} pp "
              f"(95% CI {low:+.2f} to {high:+.2f}), one-sided p={p:.6f}")
    print(f"Calibrated success, 95% CI: {rate_interval[0]:.2%} to {rate_interval[1]:.2%}")


if __name__ == "__main__":
    main()
