from __future__ import annotations
from pathlib import Path

RESULTS_DIR      = Path(__file__).resolve().parent / "results"
DENSITY_WINDOW   = 60
QEWS_NORM_WIN    = 252
EVENT_THRESHOLD  = 1
NORM_WINDOW      = 21
REFERENCE_TICKER = "QQQ"
EXPECTED_WARMUP  = DENSITY_WINDOW + QEWS_NORM_WIN   # 312 días sin QEWS válido
K_STEPS          = 3
S_STEP           = 1
ALPHAS           = [1e-4, 1e-2, 1.0, 10.0, 100.0, 1000.0, 1e4, 1e5]
