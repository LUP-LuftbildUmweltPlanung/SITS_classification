# -*- coding: utf-8 -*-
"""
Created on Tue Aug 22 20:30:26 2023

@author: benjaminstoeckigt
"""

import glob

from pytorch.predict import predict


args_predict = {
    'project_name': "eo4nature_testkachelspeed3",
    "process_folder": "/drive_mount/HL_loss_dev/FINAL_TEST/process/",
    'model_path': '/drive_mount/HL_loss_dev/FINAL_TEST/process/results/_SITSModels/green_indicators_CC/transformer_rmsewtrack_sigmascale0/best_model.pth', # Path to Model,
    'model_path2': '/drive_mount/HL_loss_dev/FINAL_TEST/process/results/_SITSModels/green_indicators_CC/transformer_rmseWtrack_sigmscale05/best_model.pth',#'/drive_mount/HL_loss_dev/FINAL_TEST/process/results/_SITSModels/green_indicators/transformer_ugsc_extremes_median_thermalhybrid/best_model.pth', #'/drive_mount/HL_loss_dev/FINAL_TEST/process/results/_SITSModels/patchtest_3year_class/transformer/best_model.pth', # if multiple models are based on the same time series, you can safe preprocessing satellite data
    'model_path3': None,
    'aois': glob.glob("/drive_mount/HL_loss_dev/FINAL_TEST/*ZWEI*.shp"), # aois can be path or list. Path for Force Tile folder or list // process structure and shapefiles must be correct
    'years': None, # Oberservation Year (last year of the timeseries), that should be defined for every AOI Shapefile - if "None" Years will be extracted from aoi FileName YYYY
    'reference_folder' : None,#"/drive_mount/HL_loss_dev/FINAL_TEST/process/results/_SITSrefdata/green_indicators_UGSC", # Set Path if you want to predict the Test CSV File /path/to/_SITSrefdata/projectname
    'chunksize': 10000,  # adjust if CUDA memory error, 5years ts -> 5000
    'row_block': 500, # rows of a tile read and predicted at once, default for whole force tile = 3000 (~4 GB for 500 rows of a 3-year ts)
    'nthread_read': 6,     # FORCE thread split for the TSA run on this machine. Balance the
    'nthread_compute': 3,   # I/C/O shares FORCE prints during the run
    'nthread_write': 3,     
    'tmp_cleanup': False, # clean processed sentinel-2 timeSeries after prediction of individual tile
    'thermal_time_prediction': "/drive_mount/HL_loss_dev/concatenated_gdd_start20150101_end20260630_3035_filled_int16.tif", #"/uge_mount/Freddy/data/thermal_encoding/concatenated_gdd_start2015_3035.tif", # #set None if not using
    'force_dir': "/force",
    # --- classification only ---
    'probability': False,      # True = one band per class, False = argmax, "top_3" = [class,prob] x3
    # --- regression only ---
    'hlg_output_std': True,    # regression_hlgauss only: second band with the width of the predicted
                               # bin distribution (model uncertainty)
    'decoder_override': None,   # None = use the decoder the model was selected with
    'clip_below': 0.04,        # clip fraction of (v_max - v_min) above v_min; None = off
    'clip_above': 0.04,        # clip fraction of (v_max - v_min) below v_max; None = off
    'output_dtype': "uint8",   # "float32" | "uint8" | "uint16"
    'output_scale': None,      # DN = round(value * scale), same factor for all bands. None = auto:
    }

if __name__ == '__main__':
    predict(args_predict)











