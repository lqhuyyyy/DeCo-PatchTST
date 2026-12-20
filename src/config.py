"""Central configuration for ICIIT2027 preprocessing and DFCL experiments."""

import os

# Project paths (auto-resolved relative to this file; overridable on Kaggle)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LONDON_RAW_DIR = os.path.join(PROJECT_ROOT, "London Data")
AUSGRID_RAW_DIR = os.path.join(
    PROJECT_ROOT, "ausgrid-solar-data-master", "ausgrid-solar-data-master"
)
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "processed_data")

# Time-series forecasting protocol (30-min resolution: 48 steps/day)
SEED = 42
STEPS_PER_DAY = 48
LOOKBACK_L = 336          # 1 week input  (7 * 48)
HORIZON_H = 336           # 1 week target (7 * 48)
TRAIN_STRIDE = 48         # 1 day stride for training windows
EVAL_STRIDE = 336         # 1 week non-overlapping stride for Val/Test
VAL_DAYS = 14             # 2 disjoint weeks -> 1 full (L=336 -> H=336) Val window
TEST_DAYS = 21            # 3 disjoint weeks -> 2 non-overlapping Test target weeks

# Cohort sizes
LONDON_N_PER_ACORN = 15   # 15 * 3 ACORN groups = 45 households
LONDON_STD_PER_ACORN = 10
LONDON_TOU_PER_ACORN = 5
LONDON_ACORN_GROUPS = ["Affluent", "Comfortable", "Adversity"]

AUSGRID_N_PER_REGION = 20 # 20 * 3 NSW regions = 60 households
AUSGRID_REGIONS = ["Sydney", "CentralCoast", "Newcastle_Hunter"]

# Physical caps (zero-leakage domain constraints, kWh per 30 minutes)
MAX_LOAD_KWH_30M = 10.0   # 20 kW single-phase residential ceiling
PV_CAPACITY_TOL = 1.15    # 15% over-rated tolerance above kWp * 0.5h

# London 8-season 2-year window (Calendar 2012-2013: Y1=Std baseline, Y2=dToU active)
LONDON_START = "2012-01-01"
LONDON_END = "2013-12-31"
LONDON_SEASONS = [
    ("Y1_S1_WinterQ1", "2012-01-01", "2012-03-31"),
    ("Y1_S2_SpringQ2", "2012-04-01", "2012-06-30"),
    ("Y1_S3_SummerQ3", "2012-07-01", "2012-09-30"),
    ("Y1_S4_AutumnQ4", "2012-10-01", "2012-12-31"),
    ("Y2_S5_WinterQ1", "2013-01-01", "2013-03-31"),
    ("Y2_S6_SpringQ2", "2013-04-01", "2013-06-30"),
    ("Y2_S7_SummerQ3", "2013-07-01", "2013-09-30"),
    ("Y2_S8_AutumnQ4", "2013-10-01", "2013-12-31"),
]

# Ausgrid 8-season 2-year window (Southern Hemisphere meteorological seasons: Jun 2011 - May 2013)
AUSGRID_START = "2011-06-01"
AUSGRID_END = "2013-05-31"
AUSGRID_SEASONS = [
    ("Y1_S1_Winter", "2011-06-01", "2011-08-31"),
    ("Y1_S2_Spring", "2011-09-01", "2011-11-30"),
    ("Y1_S3_Summer", "2011-12-01", "2012-02-29"),
    ("Y1_S4_Autumn", "2012-03-01", "2012-05-31"),
    ("Y2_S5_Winter", "2012-06-01", "2012-08-31"),
    ("Y2_S6_Spring", "2012-09-01", "2012-11-30"),
    ("Y2_S7_Summer", "2012-12-01", "2013-02-28"),
    ("Y2_S8_Autumn", "2013-03-01", "2013-05-31"),
]

# P2P Graph hyperparameters
P2P_K_NEIGHBORS = 6
