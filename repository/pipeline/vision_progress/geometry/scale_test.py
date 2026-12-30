"""Simulated survey mistakes only, percentage relative error and abstentions."""

import numpy as np
from control import distances


def experiment():
    rng = np.random.default_rng(20261230)
    for n in (1, 2, 3):
        for fault in [False, True]:
            scores = []
            for _ in range(1000):
                d = np.array([1.2, 2.4, 3.0])[:n]
                m = d + rng.normal(0, 0.005, n)
                if fault:
                    m[rng.integers(n)] *= 1.20
                try:
                    s = (
                        distances(list(zip(d / 1.6, m)))["scale"]
                        if n > 1
                        else m[0] * 1.6 / d[0]
                    )
                except ValueError:
                    continue
                scores.append(abs(s / 1.6 - 1) * 100)
            print(
                n,
                int(fault),
                len(scores),
                round(float(np.mean(scores)), 4) if scores else "NA",
                sum(v > 3 for v in scores),
                sep=",",
            )


if __name__ == "__main__":
    print("pairs,fault,accepted,mean_abs_percent_error,above_3_percent")
    experiment()
