"""
Builds a train/val/test split from an existing _SITSrefdata project by routing the
per-pixel CSVs according to the 'aoi' column in meta.csv.

Each AOI (= one reference shapefile) goes entirely into one split, so train, val and
test never share a location. This is what split_method='user_defined' expects in
class_main_2_train.py.

Instructions:
1. Set meta_csv_path / source_folder / new_root_folder.
2. Set val_keywords and test_keywords. Everything not matched goes to train.
3. Check the AOI routing table the script prints BEFORE it copies anything.
4. Run. Original files are copied, not moved.

IMPORTANT for cities with several survey years:
   A keyword must match ALL years of that city. If 'duisburg_2018' ends up in train
   and 'duisburg_2022' in val, the model validates on pixels it was trained on, at
   identical coordinates. Use the city name without the year ('duisburg'), and read
   the routing table before confirming.

Dependencies: pandas, shutil, os, tqdm
"""

import os
import shutil

import pandas as pd
from tqdm import tqdm

# ----------------------------------------------------------------------------- paths
meta_csv_path = '/uge_mount/FORCE/new_struc/process/results/_SITSrefdata/class_seal_3years_notest/meta.csv'
source_folder = '/uge_mount/FORCE/new_struc/process/results/_SITSrefdata/class_seal_3years_notest/sepfiles'
new_root_folder = source_folder.replace("class_seal_3years_notest",
                                        "class_seal_3years_justfrankfurt_notest")

# ------------------------------------------------------------------------- split rule
# AOIs are matched case-insensitively as substrings of the 'aoi' column.
# Everything that matches neither list goes to train.
val_keywords = ['potsdam']              # -> sepfiles/val/csv
test_keywords = ['leipzig', 'berlin']   # -> sepfiles/test/csv   ([] = no test split)

DRY_RUN = False   # True: only print the routing table, copy nothing

# ---------------------------------------------------------------------------- folders
SPLITS = ("train", "val", "test")

source_dirs = {s: os.path.join(source_folder, s, "csv") for s in SPLITS}
target_dirs = {s: os.path.join(new_root_folder, s, "csv") for s in SPLITS}

for path in target_dirs.values():
    os.makedirs(path, exist_ok=True)


def count_files_in_directory(directory):
    """Number of files in a directory; 0 if it does not exist."""
    if not os.path.isdir(directory):
        return 0
    return len([n for n in os.listdir(directory)
                if os.path.isfile(os.path.join(directory, n))])


def route(aoi):
    """Which split does this AOI belong to?"""
    a = str(aoi).lower()
    if any(k.lower() in a for k in val_keywords):
        return "val"
    if any(k.lower() in a for k in test_keywords):
        return "test"
    return "train"


# ------------------------------------------------------------------------------- run
meta_df = pd.read_csv(meta_csv_path)
if "aoi" not in meta_df.columns or "global_idx" not in meta_df.columns:
    raise ValueError(f"{meta_csv_path} needs the columns 'global_idx' and 'aoi'")

meta_df["split"] = meta_df["aoi"].map(route)

print("\nSource:", ", ".join(
    f"{s}={count_files_in_directory(source_dirs[s])}" for s in SPLITS))

print("\nAOI routing - check this before trusting the split:")
table = (meta_df.groupby(["aoi", "split"]).size()
         .reset_index(name="n_samples").sort_values(["split", "aoi"]))
for split in SPLITS:
    rows = table[table["split"] == split]
    if rows.empty:
        print(f"  {split:<6} (empty)")
        continue
    print(f"  {split:<6} {len(rows)} AOIs, {int(rows.n_samples.sum())} samples")
    for _, r in rows.iterrows():
        print(f"           {r.aoi}  ({int(r.n_samples)})")

# leakage guard: same city name (everything before the year) in more than one split
meta_df["_city"] = meta_df["aoi"].str.lower().str.replace(r"[_\-]?\d{4}.*", "",
                                                          regex=True).str.strip("_- ")
spread = meta_df.groupby("_city")["split"].nunique()
spread = spread[spread > 1]
if len(spread):
    print("\nWARNING - these locations appear in more than one split:")
    for city in spread.index:
        splits = sorted(meta_df.loc[meta_df["_city"] == city, "split"].unique())
        aois = sorted(meta_df.loc[meta_df["_city"] == city, "aoi"].unique())
        print(f"  {city}: {', '.join(splits)}   ({', '.join(aois)})")
    print("  If these are the same coordinates in different years, the validation "
          "metrics will be optimistic. Adjust the keywords.")

if DRY_RUN:
    print("\nDRY_RUN=True - nothing copied.")
    raise SystemExit(0)

missing = 0
for _, row in tqdm(meta_df.iterrows(), total=meta_df.shape[0], desc="Copying"):
    filename = f"{row['global_idx']}.csv"

    src = None
    for split in SPLITS:
        candidate = os.path.join(source_dirs[split], filename)
        if os.path.exists(candidate):
            src = candidate
            break
    if src is None:
        missing += 1
        continue

    shutil.copy(src, os.path.join(target_dirs[row["split"]], filename))

print("\nNew:", ", ".join(
    f"{s}={count_files_in_directory(target_dirs[s])}" for s in SPLITS))
if missing:
    print(f"{missing} entries from meta.csv had no CSV in {source_folder}")
print(f"\nDone. Point data_root in class_main_2_train.py at {new_root_folder}")