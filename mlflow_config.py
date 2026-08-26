# mlflow_config.py
import os
import mlflow
import socket

# config file from minio
os.environ["MLFLOW_S3_ENDPOINT_URL"] = "..."
os.environ["MLFLOW_S3_IGNORE_TLS"] = "true"
os.environ["AWS_ACCESS_KEY_ID"] = "..."
os.environ["AWS_SECRET_ACCESS_KEY"] = "..."
MLFLOW_TRACKING_URI = "..."
MLFLOW_EXPERIMENT_NAME = None
MLFLOW_RUN_NAME = None
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

# Authentication (required if --app-name=basic-auth is enabled)
os.environ["MLFLOW_TRACKING_USERNAME"] = "..."      # or your custom username
os.environ["MLFLOW_TRACKING_PASSWORD"] = "..."   # or your custom password


