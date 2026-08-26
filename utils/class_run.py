# -*- coding: utf-8 -*-
"""
Created on Tue Aug 22 20:24:28 2023

@author: benjaminstoeckigt
"""

import random
import rasterio
import rasterio.mask
import glob
import numpy as np
import re
import os
import pandas as pd
from sklearn.model_selection import train_test_split
import shutil
from tqdm import tqdm
import datetime
from force.force_class_utils import force_class
import geopandas as gpd
from scipy.spatial import cKDTree

def force_sample(preprocess_params):

    if preprocess_params["years"] == None:
        preprocess_params["years"] = [int(re.search(r'(\d{4})', os.path.basename(f)).group(1)) for f in preprocess_params["aois"] if re.search(r'(\d{4})', os.path.basename(f))]
    time_range = preprocess_params["time_range"]
    preprocess_params["date_ranges"] = [f"{year - int(time_range[0])}-{time_range[1]} {year}-{time_range[1]}" for year in preprocess_params["years"]]

    force_class(preprocess_params)
    sample_to_ref_sepfiles(preprocess_params) # splits for single domain then goes to next


def load_thermal_data_to_memory(dataset):
    """
    Loads all bands from the raster dataset into memory as a NumPy array.
    """
    return dataset.read()  # This reads all bands into a NumPy array.

def build_thermal_index(dataset):
    """Map 'YYYYMMDD' -> 0-based band index, from the raster's own band descriptions.
    """
    index = {}
    for i, desc in enumerate(dataset.descriptions):
        if desc:
            index.setdefault(str(desc)[:8], i)
    if not index:
        raise ValueError(
            "thermal raster has no band descriptions - training and inference must "
            "use the same date lookup, so descriptions are required")
    return index


def calculate_band_index(time, thermal_index):
    """0-based band index for a 'YYYYMMDD' string."""
    key = str(time)[:8]
    if key not in thermal_index:
        raise ValueError(f"thermal raster has no band for date {key}")
    return thermal_index[key]

def extract_thermal_value_from_memory(thermal_data, dataset, coords, band_index):
    """
    Extracts the thermal value from the pre-loaded thermal data (NumPy array) based on coordinates and band index.
    """
    row, col = dataset.index(coords[0], coords[1])  # Get the row, col for the given coordinates
    if not (0 <= row < dataset.height and 0 <= col < dataset.width):
        return np.nan
    return thermal_data[band_index, row, col]  # Access the in-memory data for the specific band


def move_files(output_folder, file_list, dest_folder):
    for file in file_list:
        shutil.move(os.path.join(output_folder, file), os.path.join(dest_folder, file))

def sample_to_ref_sepfiles(preprocess_params, **kwargs):

    output_folder = f'{preprocess_params["process_folder"]}/results/_SITSrefdata/{preprocess_params["project_name"]}'
    temp_folder = preprocess_params['process_folder'] + "/temp"
    preprocess_params["project_name"] = preprocess_params["project_name"]

    bands = len(preprocess_params["feature_order"])
    thermal_time = preprocess_params['thermal_time']

    output_folder_sep = f'{output_folder}/sepfiles'
    print(f"Output folder does not exist ... creating {output_folder_sep}")
    os.makedirs(output_folder_sep, exist_ok=True)
    try:
        shutil.copy(f'{temp_folder}/{preprocess_params["project_name"]}/preprocess_settings.json', f'{output_folder}/preprocess_settings.json')
    except:
        print("Couldnt Copy preprocess_settings.json")

    # Load the thermal raster once if thermal_time is provided
    thermal_dataset = None
    thermal_nodata = None
    thermal_index = None
    if thermal_time is not None:
        thermal_dataset = rasterio.open(thermal_time)
        thermal_data = load_thermal_data_to_memory(thermal_dataset)
        thermal_nodata = thermal_dataset.nodata
        thermal_index = build_thermal_index(thermal_dataset)
    hlstd_col = preprocess_params.get("column_name_hlstd")
    HLSTD_OUT = "std"
    hlstd_lookup = {}
    if hlstd_col:
        for aoi_path in preprocess_params["aois"]:
            gdf = gpd.read_file(aoi_path)
            if hlstd_col not in gdf.columns:
                raise ValueError(f"Column '{hlstd_col}' not found in {aoi_path}")
            if gdf.crs.to_epsg() != 3035:
                gdf = gdf.to_crs(epsg=3035)
            xy = np.column_stack([gdf.geometry.x.values, gdf.geometry.y.values])
            hlstd_lookup[os.path.basename(aoi_path)] = (
                cKDTree(xy), gdf[hlstd_col].to_numpy(dtype=float))

    # Initialize an empty DataFrame for storing coordinates
    coordinates_list = []
    global_idx = 0
    nan_idx = 0
    singlets_idx = 0
    hlstd_nan_idx = 0
    thermal_nan_idx = 0
    partial_dropped_idx = 0
    kept_timesteps = 0
    cloud_dropped_idx = 0     # all bands NoData: QAI masking (cloud, shadow, snow)
    # Process each file pair individually

    # Get the list of all FORCE directories
    force_dirs = sorted(glob.glob(f'{temp_folder}/{preprocess_params["project_name"]}/FORCE/*'))

    # Extract just the filenames from preprocess_params["points"]
    point_filenames = [os.path.basename(point) for point in preprocess_params["aois"]]

    # Create a mapping from points to years
    points_years_mapping = dict(zip(point_filenames, preprocess_params["years"]))
    for force_dir in force_dirs:
        # Extract the folder name (basename)
        folder_name = os.path.basename(force_dir)
        if folder_name not in points_years_mapping:
            raise ValueError(f"Folder name '{folder_name}' does not have a corresponding year in preprocess_params.")

        # Get the corresponding year for the folder
        related_year = points_years_mapping[folder_name]
        # Construct the pattern to match the specific files within each FORCE directory
        response_lst = sorted(glob.glob(os.path.join(force_dir, 'tiles_tss/response*.txt')))
        features_lst = sorted(glob.glob(os.path.join(force_dir, 'tiles_tss/features*.txt')))
        coordinates_lst = sorted(glob.glob(os.path.join(force_dir, 'tiles_tss/coordinates*.txt')))


        f_len = len(features_lst)


        for idx, (feature_file, response_file, coordinates_file) in enumerate(zip(features_lst, response_lst, coordinates_lst)):
            print(f"Processing Samples {idx+1} of {f_len}")

            feature = pd.read_csv(feature_file, sep=' ', header=None)
            response = pd.read_csv(response_file, sep=' ', header=None)
            coordinates = pd.read_csv(coordinates_file, sep=' ', header=None, names=['x', 'y'])
            tile_folder = os.path.basename(response_file)[9:-4] # X*_Y* force tile folder
            raster_path = glob.glob(f"{os.path.dirname(response_file)}/{tile_folder}/*.tif")[0]

            hlstd_values = None
            if hlstd_col:
                tree, vals = hlstd_lookup[folder_name]
                dist, nn_idx = tree.query(coordinates[['x', 'y']].to_numpy(), k=1)
                bad = dist > 1.0
                if bad.any():
                    raise ValueError(
                        f"{int(bad.sum())} of {len(dist)} coordinates in "
                        f"{os.path.basename(coordinates_file)} are >1 m from any reference "
                        f"point (max {dist.max():.2f} m) — check that {folder_name} matches "
                        f"the AOI used for sampling")
                hlstd_values = vals[nn_idx]

            #print(raster_path)
            timesteps_per_band = int(feature.shape[1] / bands)


            with rasterio.open(raster_path) as src:
                timesteps = [src.descriptions[i][:8] for i in range(src.count)]


            feature = feature.replace(-9999, np.nan)

            # Calculate the total number of items for tqdm to track progress accurately
            total_items = len(feature)
            with tqdm(total=total_items, desc="Processing Rows") as pbar:
                for row_idx, (feat_row, resp_row, coord_row) in enumerate(zip(feature.iterrows(), response.iterrows(), coordinates.iterrows())):
                    pbar.update(1)  
                    feat_row = feat_row[1].values
                    resp_row = resp_row[1].values
                    coord_row_data = coord_row[1].values

                    if np.all(np.isnan(feat_row)) or np.all(np.isnan(resp_row)):
                        nan_idx += 1
                        continue  # Skip the current iteration and move to the next array
                    if hlstd_values is not None and np.isnan(hlstd_values[row_idx]):
                        hlstd_nan_idx += 1
                        continue

                    pixel_data = np.reshape(feat_row, (bands, timesteps_per_band)).T
                    pixel_df = pd.DataFrame(pixel_data, columns=preprocess_params["feature_order"], dtype=float)

                    # Step 1: Extract year, month, day from 'doa' and calculate 'doy'
                    doa_dates = [datetime.datetime.strptime(str(doa), '%Y%m%d') for doa in timesteps[:timesteps_per_band]]
                    ###earliest_year = min(doa_dates, key=lambda x: x.year).year  # Step 2: Find the earliest year


                    if preprocess_params["start_doy_month"] == None:
                        start_year = related_year - int(preprocess_params["time_range"][0])
                        start_date = datetime.datetime.strptime(f'{start_year}{preprocess_params["time_range"][1]}', '%Y%m-%d')
                    else:
                        start_date = datetime.datetime.strptime(f'{preprocess_params["start_doy_month"][0]}','%Y-%m-%d')

                    doy = [(doa_date - start_date).days + 1 for doa_date in doa_dates]  # Step 3: Calculate 'doy'

                    pixel_df.insert(0, 'year', timesteps[:timesteps_per_band])
                    pixel_df.insert(1, 'doy', doy)  # Step 4: Insert 'doy' into DataFrame
                    pixel_df.insert(2, 'label', resp_row[0])

                    # If thermal_time is provided, insert the thermal column
                    if thermal_time is not None:
                        thermal_values = []
                        for time in timesteps[:timesteps_per_band]:
                            # Use the optimized function to extract from the loaded dataset
                            band_index = calculate_band_index(time, thermal_index)
                            thermal_value = extract_thermal_value_from_memory(thermal_data, thermal_dataset, (coord_row_data[0], coord_row_data[1]), band_index)
                            thermal_values.append(thermal_value)
                        thermal_values = np.array(thermal_values, dtype=float)
                        if thermal_nodata is not None:
                            thermal_values[thermal_values == thermal_nodata] = np.nan
                        if np.isnan(thermal_values).any():
                            thermal_nan_idx += 1
                            continue
                        pixel_df.insert(3, 'thermal', thermal_values)

                    if hlstd_values is not None:
                        pixel_df.insert(3 + (thermal_time is not None), HLSTD_OUT, hlstd_values[row_idx])


                    # delete timesteps with only nan values
                    if preprocess_params["Interpolation"] == False:
                        # a timestep with any missing band is not a complete acquisition:
                        # the model masks per timestep, not per band.
                        # Split by cause: all bands missing = QAI masking, some bands
                        # missing = the per-band outlier detection in FORCE TSA.
                        na = pixel_df[preprocess_params["feature_order"]].isna()
                        cloud_dropped_idx += int(na.all(axis=1).sum())
                        partial_dropped_idx += int((na.any(axis=1) & ~na.all(axis=1)).sum())
                        pixel_df = pixel_df.dropna(axis=0, how='any',
                                                   subset=preprocess_params["feature_order"])

                        
                    else:
                        if pixel_df[preprocess_params["feature_order"]].isna().any().any():
                            pixel_df[preprocess_params["feature_order"]] = pixel_df[preprocess_params["feature_order"]].interpolate(method='linear', limit_direction='both',axis=0)

                    if len(pixel_df) < 2:
                        singlets_idx += 1
                        continue
                    kept_timesteps += len(pixel_df)
                    output_file_path = os.path.join(output_folder_sep, f"{global_idx}.csv")
                    pixel_df.to_csv(output_file_path, index=False)

                    temp_df = {'global_idx': global_idx, 'x': coord_row_data[0], 'y': coord_row_data[1], 'aoi': folder_name}
                    if hlstd_values is not None: temp_df[HLSTD_OUT] = hlstd_values[row_idx]
                    coordinates_list.append(temp_df)
                    global_idx += 1

            # Ensure that your train, valid, and test folders exist
            train_folder = os.path.join(output_folder_sep, "train/csv")
            test_folder = os.path.join(output_folder_sep, "test/csv")

            os.makedirs(train_folder, exist_ok=True)
            os.makedirs(test_folder, exist_ok=True)

            # Getting list of all .csv files in the output_folder
            csv_files = [f for f in os.listdir(output_folder_sep) if f.endswith(".csv")]

            if preprocess_params["split_method"] in ["random", "random_test"]:
                print("random split of reference data")
                # Shuffle the list to ensure random distribution of files
                random.seed(preprocess_params["seed"])  # Set the seed before shuffling
                random.shuffle(csv_files)
                # Calculating split indices
                num_files = len(csv_files)
                train_idx = int(num_files * preprocess_params["split_ratio"])
                # Splitting files
                train_files = csv_files[:train_idx]
                test_files = csv_files[train_idx:]
                # Moving files
                move_files(output_folder_sep, train_files, train_folder)
                # move_files(valid_files, valid_folder)
                move_files(output_folder_sep, test_files, test_folder)

            elif preprocess_params["split_method"] == "user_defined":
                print("user defined split of reference data")
                valid_folder = os.path.join(output_folder_sep, "val/csv")
                os.makedirs(valid_folder, exist_ok=True)
                if "test" in folder_name.lower():
                    move_files(output_folder_sep, csv_files, test_folder)
                elif "val" in folder_name.lower():
                    move_files(output_folder_sep, csv_files, valid_folder)
                else:
                    move_files(output_folder_sep, csv_files, train_folder)

    temp_df = pd.DataFrame(coordinates_list)
    temp_df.to_csv(os.path.join(output_folder, f"meta.csv"), index=False)
    print(f"Process finished - deleted {nan_idx} samples cause their were no values "
          f"& {singlets_idx} samples cause their was just 1 timestep "
          f"& {hlstd_nan_idx} samples with missing {HLSTD_OUT} "
          f"& {thermal_nan_idx} samples with missing thermal")
    total_ts = kept_timesteps + cloud_dropped_idx + partial_dropped_idx
    if total_ts:
        print(f"  timesteps: {kept_timesteps} kept, "
              f"{cloud_dropped_idx} dropped with ALL bands NoData "
              f"({100*cloud_dropped_idx/total_ts:.1f} %, QAI masking), "
              f"{partial_dropped_idx} dropped with SOME bands NoData "
              f"({100*partial_dropped_idx/total_ts:.1f} %, per-band outlier detection "
              f"- ABOVE_NOISE/BELOW_NOISE)")



