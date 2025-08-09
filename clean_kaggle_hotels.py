import pandas as pd
from pathlib import Path

project_root = Path(__file__).resolve().parent
raw_path = project_root / "data" / "raw" / "google_hotel_data_clean_v2.csv"
processed_path = project_root / "data" / "processed" / "clean_hotels.csv"

df = pd.read_csv(raw_path)

# Basic cleaning
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Drop duplicates
df.drop_duplicates(inplace=True)

# Fill NaN for important columns
if "price" in df.columns:
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
if "rating" in df.columns:
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")

df.fillna({"rating": 0, "price": 0}, inplace=True)

processed_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(processed_path, index=False)

print(f"✅ Cleaned data saved to {processed_path}")
