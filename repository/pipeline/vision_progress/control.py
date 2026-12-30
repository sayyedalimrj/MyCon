"""Independent check points in registered coordinates, without refitting."""

import numpy as np
import json


def control(path):
    if path is None:
        return dict(passed=False, reason="no_check_points")
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    limit = float(raw["tolerance_m"])
    a, b = (np.asarray(raw[k], float) for k in ("registered_m", "surveyed_m"))
    if (
        raw.get("independent") is not True
        or not 0 < limit < np.inf
        or a.shape != b.shape
        or a.ndim != 2
        or a.shape[1] != 3
        or len(a) < 3
        or not np.isfinite([a, b]).all()
        or any(np.linalg.matrix_rank(x - x.mean(0)) < 2 for x in (a, b))
    ):
        raise ValueError(
            "Need independent non-collinear check points and a positive tolerance in metres"
        )
    error = np.linalg.norm(a - b, axis=1)
    return dict(
        passed=bool(error.max() <= limit),
        count=len(a),
        rmse_m=float(np.sqrt(np.mean(error**2))),
        max_m=float(error.max()),
        tolerance_m=limit,
    )
