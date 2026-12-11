import pandas as pd

# --- 1. Paths and column names (adjust if your CSVs differ) ---
INV_PATH = "inventory.csv"
WO_PATH = "work_orders.csv"

INV_STATION = "Station #"
INV_ASSET   = "Asset #"
WO_STATION  = "Station #"
WO_ASSET    = "Asset #"
WO_ASSET_FULL = "Asset # (Full)"
WO_REQ_DATE = "Request Date"

inv = pd.read_csv(INV_PATH, low_memory=False)
wo  = pd.read_csv(WO_PATH, low_memory=False)

# Strip stray spaces or invisible BOM characters from column headers
inv.columns = inv.columns.str.strip().str.lstrip("\ufeff")
wo.columns  = wo.columns.str.strip().str.lstrip("\ufeff")

# --- 2. Peek at raw key formats (5 sample values each) ---
print("=== SAMPLE KEY FORMATS ===")
print("inv Station #:", inv[INV_STATION].dropna().head(5).tolist())
print("wo  Station #:", wo[WO_STATION].dropna().head(5).tolist())
print("inv Asset #:  ", inv[INV_ASSET].dropna().head(5).tolist())
print("wo  Asset #:  ", wo[WO_ASSET].dropna().head(5).tolist())
if WO_ASSET_FULL in wo.columns:
    print("wo  Asset Full:", wo[WO_ASSET_FULL].dropna().head(5).tolist())

# --- 3. Test a normalized (station, asset) join key ---
def clean_id(s):
    """Turn IDs into clean strings: strip spaces, trailing '.0', and leading zeros."""
    return (
        s.astype(str)
         .str.strip()
         .str.replace(r"\.0$", "", regex=True)
         .str.lstrip("0")
    )

inv_key = clean_id(inv[INV_STATION]) + "|" + clean_id(inv[INV_ASSET])
wo_key  = clean_id(wo[WO_STATION])   + "|" + clean_id(wo[WO_ASSET])

inv_key_set = set(inv_key)
matched = wo_key.isin(inv_key_set)
print(f"\nNormalized (station, asset) match rate: {matched.mean()*100:.1f}% ({matched.sum():,} of {len(wo):,})")

# Also check unique work orders per station (since WO numbers can repeat across stations)
if "Work Order #" in wo.columns:
    wo_id = clean_id(wo[WO_STATION]) + "|" + clean_id(wo["Work Order #"])
    print(f"Unique (station, Work Order #) pairs: {wo_id.nunique():,} across {len(wo):,} rows")

# --- 4. Inspect categorical fields & future-date outliers ---
for col in ["PM", "WORKTYPE", "Status"]:
    if col in wo.columns:
        print(f"\n=== wo[{col}] ===")
        print(wo[col].value_counts(dropna=False).head(15))

if "High Risk" in inv.columns:
    print("\n=== inv[High Risk] ===")
    print(inv["High Risk"].value_counts(dropna=False))

req = pd.to_datetime(wo[WO_REQ_DATE], errors="coerce")
print(f"\nWork orders dated after 2026-12-11: {(req > '2026-12-11').sum():,}")
