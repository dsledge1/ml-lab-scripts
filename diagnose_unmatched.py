import pandas as pd

INV_PATH = "inventory.csv"
WO_PATH = "work_orders.csv"

inv = pd.read_csv(INV_PATH, low_memory=False)
wo  = pd.read_csv(WO_PATH, low_memory=False)
inv.columns = inv.columns.str.strip().str.lstrip("\ufeff")
wo.columns  = wo.columns.str.strip().str.lstrip("\ufeff")

def clean_id(s):
    return (
        s.astype(str)
         .str.strip()
         .str.replace(r"\.0$", "", regex=True)
         .str.lstrip("0")
    )

inv["st_clean"] = clean_id(inv["Station #"])
inv["as_clean"] = clean_id(inv["Asset #"])
inv["key"]      = inv["st_clean"] + "|" + inv["as_clean"]

wo["st_clean"]  = clean_id(wo["Station #"])
wo["as_clean"]  = clean_id(wo["Asset #"])
wo["key"]       = wo["st_clean"] + "|" + wo["as_clean"]

inv_keys     = set(inv["key"])
inv_stations = set(inv["st_clean"])
inv_cats     = set(inv["Category"].dropna().str.strip())
inv_serials  = set(inv["Serial #"].dropna().astype(str).str.strip().str.upper())

wo["matched"] = wo["key"].isin(inv_keys)
unm = wo[~wo["matched"]]

print(f"Total WO: {len(wo):,}  |  Matched: {wo['matched'].sum():,} ({wo['matched'].mean()*100:.1f}%)  |  Unmatched: {len(unm):,}")

# 1. Category check: inv had 5 categories, wo had 11
wo_cat = wo["Category"].fillna("NaN").str.strip()
in_inv_cat = wo_cat.isin(inv_cats)
print(f"\n=== 1. CATEGORY CHECK ===")
print(f"WO in one of inv's {len(inv_cats)} categories: {in_inv_cat.mean()*100:.1f}% ({in_inv_cat.sum():,})")
print(f"Match rate WITHIN inv's categories: {wo.loc[in_inv_cat, 'matched'].mean()*100:.1f}%")
print("Unmatched WO by Category:")
print(unm["Category"].fillna("NaN").value_counts())

# 2. Station check: are any WO stations missing from inv?
st_in_inv = unm["st_clean"].isin(inv_stations)
print(f"\n=== 2. STATION CHECK (among unmatched) ===")
print(f"Unmatched WO whose Station # IS in inv: {st_in_inv.mean()*100:.1f}% ({st_in_inv.sum():,})")
missing_st = set(wo["st_clean"]) - inv_stations
print(f"Stations in WO but NOT in inv ({len(missing_st)}): {sorted(list(missing_st))[:20]}")

# 3. Serial # fallback check: do unmatched WOs match an inv device by Serial #?
unm_ser = unm["Serial #"].dropna().astype(str).str.strip().str.upper()
ser_match = unm_ser.isin(inv_serials)
print(f"\n=== 3. SERIAL # CHECK (among unmatched with a Serial #) ===")
print(f"Unmatched WO whose Serial # exists in inv: {ser_match.mean()*100:.1f}% ({ser_match.sum():,} of {len(unm_ser):,})")

# 4. Match rate by Request Year (checks if unmatched = pre-2013 devices)
wo["req_year"] = pd.to_datetime(wo["Request Date"], errors="coerce").dt.year
print("\n=== 4. MATCH RATE BY WORK ORDER REQUEST YEAR ===")
by_yr = wo.groupby("req_year").agg(
    total=("matched", "size"),
    match_pct=("matched", lambda s: round(s.mean() * 100, 1)),
)
print(by_yr.loc[by_yr.index.isin(range(2013, 2027))])

# 5. Match rate by Station (top 10 worst stations with >= 1000 WOs)
print("\n=== 5. LOWEST-MATCH STATIONS (>= 1000 WOs) ===")
by_st = wo.groupby("st_clean").agg(
    total=("matched", "size"),
    match_pct=("matched", lambda s: round(s.mean() * 100, 1)),
)
print(by_st[by_st["total"] >= 1000].sort_values("match_pct").head(10))

# 6. Bonus: PM vs WORKTYPE crosstab so we can finalize failure definition
print("\n=== 6. PM vs WORKTYPE CROSSTAB ===")
print(pd.crosstab(wo["PM"].fillna("NaN"), wo["WORKTYPE"].fillna("NaN"), margins=True))
