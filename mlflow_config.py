# Placeholders only. Real values come from environment variables (never commit
# credentials). tracking/mlflow_setup.py raises if use_mlflow=True and no valid
# MLFLOW_TRACKING_URI is found here or in the environment.
import os

# Tracking target. Must carry a scheme: "http://host:5000", "file:///abs/path", "sqlite:///db".
# None -> fall back to the MLFLOW_TRACKING_URI environment variable.
MLFLOW_TRACKING_URI = None
MLFLOW_EXPERIMENT_NAME = None
MLFLOW_RUN_NAME = None

# Optional: artifact store / auth. Only exported when set - a placeholder like "..."
# in these variables would break artifact upload against a real server.
_ENV = {
    "MLFLOW_S3_ENDPOINT_URL": None,
    "MLFLOW_S3_IGNORE_TLS": None,
    "AWS_ACCESS_KEY_ID": None,
    "AWS_SECRET_ACCESS_KEY": None,
    "MLFLOW_TRACKING_USERNAME": None,
    "MLFLOW_TRACKING_PASSWORD": None,
}
for _k, _v in _ENV.items():
    if _v is not None:
        os.environ[_k] = _v