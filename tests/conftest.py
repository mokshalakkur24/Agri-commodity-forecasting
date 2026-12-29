import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from agriforecast.data import clean, load_raw, to_monthly  # noqa: E402


@pytest.fixture(scope="session")
def daily() -> pd.DataFrame:
    return clean(load_raw())


@pytest.fixture(scope="session")
def monthly(daily) -> pd.DataFrame:
    return to_monthly(daily)
