import numpy as np
import pandas as pd

# --- 1. Config ---
INV_PATH = "inventory.csv"
WO_PATH = "work_orders.csv"

# Max acquisition date in the pull was 2026-12-09, so we use that as our end date
# and 1 year earlier as the leak-free prediction cutoff for Idea 2.
PULL_DATE = pd.Timestamp("2026-12-09")
CUTOFF    = pd.Timestamp("2025-12-09")
BAD_STATUSES = {"CAN", "DISAPPROVED", "DUPLICATE ORDER"}

def clean_id(s):
    return (
        s.astype(str)
         .str.strip()
         .str.replace(r"\.0$", "", regex=True)
         .str.lstrip("0")
    )

print("Loading CSVs...")
inv = pd.read_csv(INV_PATH, low_memory=False)
wo  = pd.read_csv(WO_PATH, low_memory=False)
inv.columns = inv.columns.str.strip().str.lstrip("\ufeff")
wo.columns  = wo.columns.str.strip().str.lstrip("\ufeff")

# --- 2. Clean & deduplicate Inventory ---
inv = inv.dropna(subset=["Station #", "Asset #"]).copy()
inv["key"] = clean_id(inv["Station #"]) + "|" + clean_id(inv["Asset #"])
before = len(inv)
inv = inv.drop_duplicates(subset="key", keep="first").copy()
print(f"Inventory deduplicated: {before:,} -> {len(inv):,} unique devices")

inv["acq_dt"]  = pd.to_datetime(inv["Acquisition Date"], errors="coerce")
inv["disp_dt"] = pd.to_datetime(inv["Disposition Date"], errors="coerce")

# Service end date = Disposition Date if turned in, otherwise PULL_DATE
end_dt = inv["disp_dt"].fillna(PULL_DATE).clip(upper=PULL_DATE)
# .dt.days extracts integer days from a timedelta; divide by 365.25 for years
inv["years_in_service"] = ((end_dt - inv["acq_dt"]).dt.days / 365.25).clip(lower=0)
inv["high_risk_num"] = (inv["High Risk"].astype(str).str.strip().str.upper() == "Y").astype(int)

# --- 3. Clean & filter Work Orders ---
wo["st_clean"] = clean_id(wo["Station #"])
wo["key"]      = wo["st_clean"] + "|" + clean_id(wo["Asset #"])
wo["wo_key"]   = wo["st_clean"] + "|" + clean_id(wo["Work Order #"])

wo = wo.drop_duplicates(subset="wo_key", keep="first").copy()
wo["req_dt"] = pd.to_datetime(wo["Request Date"], errors="coerce")

status_clean = wo["Status"].fillna("").astype(str).str.strip().str.upper()
valid_wo = (
    wo["key"].isin(set(inv["key"]))
    & wo["req_dt"].notna()
    & (wo["req_dt"] >= "2013-01-01")
    & (wo["req_dt"] <= PULL_DATE)
    & (~status_clean.isin(BAD_STATUSES))
)
wo = wo.loc[valid_wo].copy()

pm_clean = wo["PM"].fillna("").astype(str).str.strip().str.upper()
wo["is_cm"] = pm_clean == "NON-PM"
wo["is_pm"] = pm_clean == "PM"
print(f"Valid matched work orders: {len(wo):,}  (CM: {wo['is_cm'].sum():,}, PM: {wo['is_pm'].sum():,})")

# =========================================================================
# IDEA 1: Corrective failure rate by Category & Standardized Model
# =========================================================================
# Count total corrective WOs per device, then map onto inv (fill missing with 0)
cm_per_device = wo.loc[wo["is_cm"]].groupby("key").size()
inv["total_cm"] = inv["key"].map(cm_per_device).fillna(0).astype(int)

# Compute fleet rate as sum(CM) / sum(device_years) rather than mean of per-device ratios,
# so a brand-new unit with 1 failure doesn't distort a model's average.
cat_summary = inv.groupby("Category").agg(
    devices=("key", "size"),
    device_years=("years_in_service", "sum"),
    total_cm=("total_cm", "sum"),
)
cat_summary["cm_per_device_yr"] = (cat_summary["total_cm"] / cat_summary["device_years"]).round(3)
print("\n=== IDEA 1: OVERALL FAILURE RATE BY CATEGORY ===")
print(cat_summary)

model_summary = (
    inv.groupby(["Category", "Model (Standardized)"])
    .agg(
        devices=("key", "size"),
        active=("disp_dt", lambda s: s.isna().sum()),
        device_years=("years_in_service", "sum"),
        total_cm=("total_cm", "sum"),
    )
    .reset_index()
)
model_summary["cm_per_device_yr"] = model_summary["total_cm"] / model_summary["device_years"]
model_summary["device_years"] = model_summary["device_years"].round(1)
model_summary["cm_per_device_yr"] = model_summary["cm_per_device_yr"].round(3)

# Keep models with >= 100 device-years for reliable rankings
reliable = model_summary[model_summary["device_years"] >= 100].sort_values(
    ["Category", "cm_per_device_yr"], ascending=[True, False]
)
reliable.to_csv("idea1_model_failure_rates.csv", index=False)
print(f"\nSaved idea1_model_failure_rates.csv ({len(reliable)} models with >= 100 device-years)")

for cat, grp in reliable.groupby("Category"):
    print(f"\n--- {cat}: Top 3 highest vs Bottom 3 lowest failure rate ---")
    print("  Highest:")
    for _, r in grp.head(3).iterrows():
        print(f"    {r['Model (Standardized)']:35s}  rate={r['cm_per_device_yr']:.3f}/yr  (n={int(r['devices']):,}, yrs={r['device_years']:,.0f})")
    print("  Lowest:")
    for _, r in grp.tail(3).iterrows():
        print(f"    {r['Model (Standardized)']:35s}  rate={r['cm_per_device_yr']:.3f}/yr  (n={int(r['devices']):,}, yrs={r['device_years']:,.0f})")

# =========================================================================
# IDEA 2: Leak-free ML dataset (predict repair in next 12 months)
# =========================================================================
# Keep only devices that were active on CUTOFF (acquired on/before CUTOFF, not yet disposed)
active_at_cutoff = inv[
    (inv["acq_dt"] <= CUTOFF) & (inv["disp_dt"].isna() | (inv["disp_dt"] > CUTOFF))
].copy()

active_at_cutoff["age_years"] = ((CUTOFF - active_at_cutoff["acq_dt"]).dt.days / 365.25).clip(lower=0)

# Split work orders strictly into PAST (<= CUTOFF) and FUTURE (> CUTOFF) to prevent data leakage
wo_past   = wo[wo["req_dt"] <= CUTOFF]
wo_future = wo[wo["req_dt"] > CUTOFF]
wo_past_12m = wo_past[wo_past["req_dt"] > (CUTOFF - pd.Timedelta(days=365))]

# Past features per device
prior_cm_total = wo_past[wo_past["is_cm"]].groupby("key").size()
prior_cm_12m   = wo_past_12m[wo_past_12m["is_cm"]].groupby("key").size()
prior_pm_total = wo_past[wo_past["is_pm"]].groupby("key").size()
prior_pm_12m   = wo_past_12m[wo_past_12m["is_pm"]].groupby("key").size()
last_cm_dt     = wo_past[wo_past["is_cm"]].groupby("key")["req_dt"].max()

# Target: did this device have at least 1 corrective WO in the 12 months AFTER CUTOFF?
future_cm_keys = set(wo_future.loc[wo_future["is_cm"], "key"])

df = pd.DataFrame({
    "category":       active_at_cutoff["Category"].values,
    "model_std":      active_at_cutoff["Model (Standardized)"].values,
    "manufacturer":   active_at_cutoff["Manufacturer"].values,
    "high_risk":      active_at_cutoff["high_risk_num"].values,
    "age_years":      active_at_cutoff["age_years"].round(3).values,
    "prior_cm_total": active_at_cutoff["key"].map(prior_cm_total).fillna(0).astype(int).values,
    "prior_cm_12m":   active_at_cutoff["key"].map(prior_cm_12m).fillna(0).astype(int).values,
    "prior_pm_total": active_at_cutoff["key"].map(prior_pm_total).fillna(0).astype(int).values,
    "prior_pm_12m":   active_at_cutoff["key"].map(prior_pm_12m).fillna(0).astype(int).values,
    "repaired_next_12m": active_at_cutoff["key"].isin(future_cm_keys).astype(int).values,
})

# Days since last corrective WO before cutoff (9999 if never repaired before cutoff)
last_dt_mapped = active_at_cutoff["key"].map(last_cm_dt)
df["has_prior_cm"] = last_dt_mapped.notna().astype(int).values
df["days_since_last_cm"] = (CUTOFF - last_dt_mapped).dt.days.fillna(9999).astype(int).values
# np.maximum(age, 0.25) avoids dividing by ~0 for brand-new devices
df["prior_cm_rate"] = (df["prior_cm_total"] / np.maximum(df["age_years"], 0.25)).round(4)

df.to_csv("ml_dataset.csv", index=False)

pos_rate = df["repaired_next_12m"].mean()
baseline = max(pos_rate, 1 - pos_rate)
print("\n=== IDEA 2: ML DATASET SUMMARY ===")
print(f"Saved ml_dataset.csv: {len(df):,} active devices on {CUTOFF.date()}")
print(f"Target repaired_next_12m == 1: {df['repaired_next_12m'].sum():,} ({pos_rate*100:.1f}%)")
print(f"Majority-class baseline accuracy: {baseline*100:.1f}%")
print("\nRepair rate (next 12m) by Category:")
print(df.groupby("category")["repaired_next_12m"].agg(devices="size", pct_repaired=lambda s: round(s.mean()*100, 1)))
