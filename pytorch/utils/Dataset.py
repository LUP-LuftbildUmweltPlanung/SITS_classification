import torch
import torch.utils.data
import pandas as pd
import os
import numpy as np
import tqdm
import glob
import pickle
import json
import hashlib

def cumulative_thermal(thermal):
    """Remove yearly resets from a cGDD series.

    The origin stays 1 Jan of the first year - only the resets are removed, so the
    series becomes strictly monotonic across the whole window.
    Accepts (T,) or (N, T); returns the same shape.
    """
    jumps = np.diff(thermal, axis=-1)
    carry = np.cumsum(np.where(jumps < 0, thermal[..., :-1], 0.0), axis=-1)
    pad = np.zeros(thermal.shape[:-1] + (1,), dtype=thermal.dtype)
    return thermal + np.concatenate([pad, carry], axis=-1)


def add_cumulative_channel(thermal):
    """Stack [reset, cumulative] along a new last axis: (..., T) -> (..., T, 2)."""
    return np.stack([thermal, cumulative_thermal(thermal)], axis=-1)


class Dataset(torch.utils.data.Dataset):
    META_COLS = ["year", "doy", "label", "thermal", "std"]

    def __init__(self, root, classes, cache=True, seed=0, response=None,
                 norm=None, norm_response=None, thermal=None, std=None,
                 pe_mode="thermal_hybrid"):

        self.seed = seed
        self.pe_mode = pe_mode
        # ensure that different seeds are set per partition
        #seed += sum([ord(ch) for ch in partition])
        np.random.seed(seed)
        torch.random.manual_seed(seed)
        self.norm = norm
        self.norm_r = norm_response
        self.root = root
        self.response = response
        self.trainids = os.path.join(self.root, "csv")
        self.thermal = thermal
        self.use_thermal = thermal is not None
        self.use_std = bool(std)

        classes = np.array(classes)
        self.classes = np.unique(classes)
        self.nclasses = len(self.classes)

        self.data_folder = "{root}/csv".format(root=self.root)

        self.cache = os.path.join(self.root,"npy")
        self.cache = self.cache.replace("\\", "/")

        if cache and self.cache_exists():
            print("precached dataset files found at " + self.cache)
            self.load_cached_dataset()
        else:
            print("no cached dataset found. iterating through csv folders in " + str(self.data_folder))
            self.cache_dataset()

        self.hist, _ = np.histogram(self.y, bins=self.nclasses)

        print("Loaded {} Reference Samples".format(len(self.ids)))
        #print("class frequencies " + ", ".join(["{c}:{h}".format(h=h, c=c) for h, c in zip(self.hist, self.classes)]))

        #print(self)

    def __str__(self):
        return "Dataset {}. X:{}, y:{} with {} classes and example doy range: {} - {}".format(self.root,str(len(self.X)) +"x"+ str(self.X[0].shape), self.y.shape, self.nclasses, str(min(self.doy[0])), str(max(self.doy[0])))

    def cache_dataset(self):
        ids = glob.glob(f"{self.trainids}/*.csv")
        if len(ids) == 0:
            raise FileNotFoundError(f"No CSV files found in dataset folder: {self.trainids}")

        self.X, self.doy, self.nutzcodes, self.ids = [], [], [], []
        self.thermal_time = [] if self.use_thermal else None
        self.std = [] if self.use_std else None

        for id in tqdm.tqdm(ids):
            X, nutzcode, doy, thermal_time, std = self.load(id)

            if len(nutzcode) == 0:
                continue

            nutzcode = int(nutzcode[0]) if self.response == "classification" else float(nutzcode[0])
            self.X.append(X)
            self.doy.append(doy)
            self.nutzcodes.append(nutzcode)
            self.ids.append(id)
            if self.use_thermal:
                self.thermal_time.append(thermal_time)
            if self.use_std:
                self.std.append(std)

        self.y = np.array(self.nutzcodes)
        if self.use_std:
            self.std = np.array(self.std, dtype=float)
        self.sequencelengths = np.array([len(X) for X in self.X])
        self.sequencelength = max(self.sequencelengths)
        self.ndims = np.array(self.X[0]).shape[1]

        self.cache_variables()

    def _feature_signature(self):
        """Hash Feature-Column + Amoun."""
        csvs = sorted(glob.glob(f"{self.trainids}/*.csv"))
        if not csvs:
            return None
        cols = list(pd.read_csv(csvs[0], nrows=0).columns)
        feature_cols = [c for c in cols if c not in self.META_COLS]
        digest = hashlib.sha256("|".join(feature_cols).encode()).hexdigest()[:16]
        return {"feature_hash": digest, "n_features": len(feature_cols)}

    def _cache_signature(self):
        # pe_mode is NOT part of the signature: the cache holds the raw thermal band,
        # the cumulative channel is derived in __getitem__
        sig = {"use_thermal": self.use_thermal, "use_std": self.use_std,
               "response": self.response, "schema_version": 5,
               "thermal_source": os.path.basename(str(self.thermal)) if self.use_thermal else None}
        feat = self._feature_signature()
        if feat is not None:
            sig.update(feat)
        return sig

    def cache_variables(self):
        os.makedirs(self.cache, exist_ok=True)
        np.save(os.path.join(self.cache, "y.npy"), self.y)
        np.save(os.path.join(self.cache, "ndims.npy"), self.ndims)
        np.save(os.path.join(self.cache, "sequencelengths.npy"), self.sequencelengths)
        np.save(os.path.join(self.cache, "ids.npy"), self.ids)
        with open(os.path.join(self.cache, "doy.pkl"), "wb") as f:
            pickle.dump(self.doy, f)
        with open(os.path.join(self.cache, "X.pkl"), "wb") as f:
            pickle.dump(self.X, f)
        if self.use_thermal:
            with open(os.path.join(self.cache, "thermal_time.pkl"), "wb") as f:
                pickle.dump(self.thermal_time, f)
        if self.use_std:
            np.save(os.path.join(self.cache, "std.npy"), self.std)
        with open(os.path.join(self.cache, "cache_meta.json"), "w") as f:
            json.dump(self._cache_signature(), f, indent=2)

    def load_cached_dataset(self):
        self.y = np.load(os.path.join(self.cache, "y.npy"))
        self.ndims = int(np.load(os.path.join(self.cache, "ndims.npy")))
        self.sequencelengths = np.load(os.path.join(self.cache, "sequencelengths.npy"))
        self.sequencelength = self.sequencelengths.max()
        self.ids = np.load(os.path.join(self.cache, "ids.npy"))
        with open(os.path.join(self.cache, "doy.pkl"), 'rb') as f:
            self.doy = pickle.load(f)
        with open(os.path.join(self.cache, "X.pkl"), 'rb') as f:
            self.X = pickle.load(f)

        self.thermal_time = None
        self.std = None
        if self.use_thermal:
            with open(os.path.join(self.cache, "thermal_time.pkl"), "rb") as f:
                self.thermal_time = pickle.load(f)
        if self.use_std:
            self.std = np.load(os.path.join(self.cache, "std.npy"))


    def _required_cache_files(self):
        files = ["y.npy", "ndims.npy", "sequencelengths.npy", "ids.npy", "X.pkl", "doy.pkl"]
        if self.use_thermal:
            files.append("thermal_time.pkl")
        if self.use_std:
            files.append("std.npy")
        return files

    def _upgrade_cache_v4(self, stored):
        """In-place upgrade of a schema-4 cache (built with pe_mode='thermal', thermal_time
        stored as (T, 2) = [reset, cumulative]) to schema 5 (raw (T,) only). Channel 0 is
        the raw series, so no CSV re-read is needed. Returns the updated meta dict."""
        if stored.get("schema_version") != 4:
            return stored
        pkl = os.path.join(self.cache, "thermal_time.pkl")
        if os.path.exists(pkl):
            with open(pkl, "rb") as f:
                th = pickle.load(f)
            if len(th) and np.ndim(th[0]) == 2:
                print(f"Upgrading cache {self.cache}: thermal_time (T,2) -> (T,)")
                th = [np.ascontiguousarray(np.asarray(t)[:, 0]) for t in th]
                with open(pkl + ".tmp", "wb") as f:
                    pickle.dump(th, f)
                os.replace(pkl + ".tmp", pkl)
        stored.pop("pe_mode", None)
        stored["schema_version"] = 5
        # the cache predates thermal_source; assume it was built with the raster in use
        stored["thermal_source"] = os.path.basename(str(self.thermal)) if stored.get("use_thermal") else None
        with open(os.path.join(self.cache, "cache_meta.json"), "w") as f:
            json.dump(stored, f, indent=2)
        return stored

    def cache_exists(self):
        if not all(os.path.exists(os.path.join(self.cache, f))
                   for f in self._required_cache_files()):
            return False

        meta_path = os.path.join(self.cache, "cache_meta.json")
        if not os.path.exists(meta_path):
            # legacy cache without metadata: cannot be verified, rebuild
            print(f"Legacy cache without metadata in {self.cache} - rebuilding from CSV")
            return False

        try:
            with open(meta_path) as f:
                stored = json.load(f)
        except Exception:
            return False

        stored = self._upgrade_cache_v4(stored)
        current = self._cache_signature()

        if "feature_hash" not in current:
            # no CSVs left on disk: feature signature cannot be verified
            stored_reduced = {k: v for k, v in stored.items()
                              if k not in ("feature_hash", "n_features")}
            stored.pop("pe_mode", None)
            if stored_reduced != current:
                print(f"Cache signature mismatch in {self.cache} - rebuilding from CSV")
                return False
            print(f"WARNING: feature signature not verifiable (no CSVs in {self.trainids})")
            return True

        if stored != current:
            print(f"Cache signature mismatch in {self.cache} - rebuilding from CSV")
            return False
        return True

    def load(self, csv_file):
        df = pd.read_csv(csv_file)
        if df.isna().any().any():
            bad = df.columns[df.isna().any()].tolist()
            raise ValueError(f"NaN-Values in {csv_file}, Columns: {bad}")
        feature_cols = [c for c in df.columns if c not in self.META_COLS]

        X = df[feature_cols].to_numpy(dtype=float)
        nutzcodes = df["label"].to_numpy(dtype=float)
        doy = df["doy"].to_numpy(dtype=float)
        if len(doy) > 1 and not np.all(np.diff(doy) > 0):
            raise ValueError(
                f"doy not continously increasing within {csv_file} "
                f"(not sorted or double dates)")

        thermal_time = None
        if self.use_thermal:
            thermal_time = df["thermal"].to_numpy(dtype=float)   # raw yearly-reset GDD, T
        std = float(df["std"].iloc[0]) if self.use_std else None

        return X, nutzcodes, doy, thermal_time, std




    def __len__(self):
        return len(self.ids)


    def __getitem__(self, idx):
        # Retrieve the raw data
        X_raw = self.X[idx]
        nutzcodes_raw = self.y[idx]
        doy = self.doy[idx]


        # Apply normalization to X
        X = X_raw * self.norm if self.norm is not None else X_raw

        # Apply normalization to nutzcodes
        if self.response == "classification" or self.norm_r is None:
            nutzcodes = nutzcodes_raw
        elif self.norm_r == "log10":
            nutzcodes = np.log10(nutzcodes_raw + 1)
        else:
            nutzcodes = nutzcodes_raw * self.norm_r
        # Convert to PyTorch tensors
        X_tensor = torch.from_numpy(X).float()
        doy_tensor = torch.from_numpy(doy).float()  # Assuming doy is already a numpy array
        y_tensor = torch.tensor(nutzcodes, dtype=torch.long if self.response == "classification" else torch.float)

        # Check for NaN values in y_tensor
        if torch.isnan(X_tensor).any():
            print(f'NaN values detected in X_tensor at index {idx}')
        if torch.isnan(doy_tensor).any():
            print(f'NaN values detected in doy_tensor at index {idx}')
        if torch.isnan(y_tensor).any():
            print(f'NaN values detected in y_tensor at index {idx}')

        if self.use_thermal:
            th = self.thermal_time[idx]
            if self.pe_mode == "thermal":
                th = add_cumulative_channel(th)                    # T -> T x 2, derived per access
            thermal_tensor = torch.from_numpy(np.ascontiguousarray(th)).float()
        else:
            thermal_tensor = None

        if self.use_std:
            std_tensor = torch.tensor(float(self.std[idx]), dtype=torch.float)
        else:
            std_tensor = None

        return X_tensor, y_tensor, doy_tensor, thermal_tensor, std_tensor
