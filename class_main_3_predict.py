# -*- coding: utf-8 -*-
"""
Created on Tue Aug 22 20:30:26 2023

@author: benjaminstoeckigt
"""

import os
import glob
import time

from pytorch.predict import predict


args_predict = {
    'project_name': "biotope_types_v3_1",
    "process_folder": "/uge_mount/Freddy/process/",
    'model_path': '/uge_mount/Freddy/process//results/_SITSModels/biotope_types_v3_1/transformer/model_e40.pth', # Path to Model,
    'model_path2': None, # if multiple models are based on the same time series, you can safe preprocessing satellite data
    'model_path3': None,
    'aois': glob.glob("/uge_mount/Freddy/data/temp_sealed_surface/tiles_2021_clip.shp"), # aois can be path or list. Path for Force Tile folder or list // process structure and shapefiles must be correct
    'years': None, # Oberservation Year (last year of the timeseries), that should be defined for every AOI Shapefile - if "None" Years will be extracted from aoi FileName YYYY
    'reference_folder' : None, # Set Path if you want to predict the Test CSV File /path/to/_SITSrefdata/projectname
    'probability': False, # just gets recognized if classification, True = prob for every class, False = no prob, "top_3" = prob for the 3 classes with highest prob
    'chunksize': 2000,  # 5years ts -> 2000
    'tmp_cleanup': True, # clean processed sentinel-2 timeSeries after prediction of individual tile
    'thermal_time_prediction': "/uge_mount/Freddy/data/thermal_encoding/concatenated_gdd_start20150101_end20250630_3035_new.tif", #"/uge_mount/Freddy/data/thermal_encoding/concatenated_gdd_start2015_3035.tif", # #set None if not using
    'force_dir': "/force",
    }

if __name__ == '__main__':
    predict(args_predict)











