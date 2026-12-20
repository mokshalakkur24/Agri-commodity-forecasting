"""Project-wide settings: paths, district names and coordinates."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_RAW = ROOT / "data" / "raw" / "rice_prices.csv"
DATA_EXTERNAL = ROOT / "data" / "external"
DATA_PROCESSED = ROOT / "data" / "processed"
WEATHER_FILE = DATA_EXTERNAL / "weather_daily.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Agmarknet uses older or abbreviated district names. Map each one to the
# official current name so prices and weather can be joined without losing
# rows. (The old notebooks lost 73% of the data because of this mismatch.)
DISTRICT_NAME_MAP: dict[str, str] = {
    "Bagalkot": "Bagalkote",
    "Bangalore": "Bengaluru Urban",
    "Belgaum": "Belagavi",
    "Bellary": "Ballari",
    "Bidar": "Bidar",
    "Chamrajnagar": "Chamarajanagar",
    "Chikmagalur": "Chikkamagaluru",
    "Chitradurga": "Chitradurga",
    "Davangere": "Davanagere",
    "Dharwad": "Dharwad",
    "Hassan": "Hassan",
    "Haveri": "Haveri",
    "Kalburgi": "Kalaburagi",
    "Karwar(Uttar Kannad)": "Uttara Kannada",
    "Kolar": "Kolar",
    "Koppal": "Koppal",
    "Madikeri(Kodagu)": "Kodagu",
    "Mandya": "Mandya",
    "Mangalore(Dakshin Kannad)": "Dakshina Kannada",
    "Mysore": "Mysuru",
    "Raichur": "Raichur",
    "Shimoga": "Shivamogga",
    "Tumkur": "Tumakuru",
    "Udupi": "Udupi",
}

# Approximate coordinates of each district headquarters (lat, lon),
# used to download weather for that district.
DISTRICT_COORDS: dict[str, tuple[float, float]] = {
    "Bagalkote": (16.18, 75.70),
    "Bengaluru Urban": (12.97, 77.59),
    "Belagavi": (15.85, 74.50),
    "Ballari": (15.14, 76.92),
    "Bidar": (17.91, 77.52),
    "Chamarajanagar": (11.92, 76.94),
    "Chikkamagaluru": (13.32, 75.77),
    "Chitradurga": (14.23, 76.40),
    "Davanagere": (14.46, 75.92),
    "Dharwad": (15.46, 75.01),
    "Hassan": (13.01, 76.10),
    "Haveri": (14.79, 75.40),
    "Kalaburagi": (17.33, 76.83),
    "Uttara Kannada": (14.81, 74.13),
    "Kolar": (13.14, 78.13),
    "Koppal": (15.35, 76.15),
    "Kodagu": (12.42, 75.74),
    "Mandya": (12.52, 76.90),
    "Dakshina Kannada": (12.91, 74.86),
    "Mysuru": (12.30, 76.64),
    "Raichur": (16.21, 77.36),
    "Shivamogga": (13.93, 75.57),
    "Tumakuru": (13.34, 77.10),
    "Udupi": (13.34, 74.75),
}

# Column names in the raw Agmarknet export
RAW_COLUMNS = {
    "District": "district_raw",
    "Market Name": "market",
    "Commodity": "commodity",
    "Variety": "variety",
    "Grade": "grade",
    "Min Price (Rs./Quintal)": "min_price",
    "Max Price (Rs./Quintal)": "max_price",
    "Modal Price (Rs./Quintal)": "modal_price",
    "Price Date": "date",
    # Present only in exports that include arrivals; used if available
    "Arrivals (Tonnes)": "arrivals_tonnes",
}

# Evaluation periods (months are the month being forecast)
VALIDATION_START = "2024-01"
TEST_START = "2025-01"
