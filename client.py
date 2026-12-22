"""Predict from six readings using the saved model or a configured endpoint."""
import argparse
import json
import tarfile
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
deployment_schema = json.loads((ROOT / "feature_schema.json").read_text())
deployment_features = deployment_schema["processed_features"]
config = json.loads((ROOT / "model_config.json").read_text())
if config["feature_order"] != deployment_features:
    raise ValueError("Model and feature schema differ")
deployment_encoder = joblib.load(ROOT / "type_encoder.joblib")


def prepare_input(readings):

    required = deployment_schema["original_features"]

    # Check missing fields
    for field in required:
        if field not in readings:
            raise ValueError(f"Missing field: {field}")

    # Reject unexpected fields
    extra = set(readings) - set(required)

    if extra:
        raise ValueError(f"Unexpected fields: {extra}")

    # Validate machine type
    machine_type = readings["Type"]

    if machine_type not in ["L", "M", "H"]:
        raise ValueError("Unsupported Type. Use L, M or H.")

    # Validate numerical readings
    numeric_values = {}

    for field in required[1:]:

        try:
            value = float(readings[field])

        except (ValueError, TypeError, OverflowError):
            raise ValueError(f"Non-numeric value: {field}")

        if not np.isfinite(value):
            raise ValueError(f"Non-finite value: {field}")

        numeric_values[field] = value

    # Apply saved encoder
    type_data = pd.DataFrame({
        "Type": [machine_type]
    })

    encoded = deployment_encoder.transform(type_data)

    encoded_df = pd.DataFrame(
        encoded,
        columns=deployment_encoder.get_feature_names_out(
            ["Type"]
        )
    )

    # Combine encoded and numerical features
    numeric_df = pd.DataFrame([numeric_values])

    processed = pd.concat(
        [encoded_df, numeric_df],
        axis=1
    )

    # Preserve training feature order
    processed = processed[deployment_features]

    return processed


def load_model():
    import xgboost as xgb
    with tarfile.open(ROOT / "saved_model/model.tar.gz") as archive:
        data = archive.extractfile("xgboost-model").read()
    model = xgb.Booster(params={"nthread": 1})
    model.load_model(bytearray(data))
    model.set_param({"nthread": 1})
    return model


def predict(readings, endpoint=None, region="us-east-1", model=None):
    frame = prepare_input(readings)
    if endpoint:
        import boto3
        runtime = boto3.client("sagemaker-runtime", region_name=region)
        response = runtime.invoke_endpoint(
            EndpointName=endpoint, ContentType="text/csv", Accept="text/csv",
            Body=frame.to_csv(header=False, index=False).strip().encode()
        )
        score = float(response["Body"].read())
    else:
        import xgboost as xgb
        if model is None:
            model = load_model()
        score = float(model.predict(xgb.DMatrix(frame.to_numpy(), nthread=1))[0])
    if not 0 <= score <= 1:
        raise ValueError("Invalid score")
    return {"score": score, "class": int(score >= config["threshold"]),
            "model_version": config["model_version"], "threshold": config["threshold"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--endpoint", help="Existing endpoint hosting the same v1 model")
    parser.add_argument("--region", default="us-east-1")
    args = parser.parse_args()
    print(json.dumps(predict(json.loads(args.input.read_text()), args.endpoint, args.region), indent=2))
