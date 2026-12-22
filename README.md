# Machine failure classification with SageMaker XGBoost

A technician supplies six readings for a single observation. The client returns a failure class, score, threshold and configured model version. The model classifies the current observation. It cannot forecast the date of a future fault.

## Reproduce the saved model locally

Start in the repository root with a clean Python environment. The original SageMaker kernel was conda_python3 on Linux with Python 3.10.20. Use only trusted model and joblib files. The offline path requires no cloud account.

    python -m venv .venv

Activate with `.venv\Scripts\activate.bat` in Windows Command Prompt or `source .venv/bin/activate` in Bash. Then run

    python -m pip install -r requirements-local.txt
    python client.py examples/technician.json
    python -m unittest -v

Expected result for the example is class 0, score approximately 0.000626, threshold 0.30 and model IT7207-XGBoost-v1. See DATA_DICTIONARY.md for units and feature order. The tests exercise the saved artifact, six labelled cases, four invalid inputs and the archived cloud predictions. They do not invoke AWS.

## Original experiment

The notebook checks the dataset checksum and uses stratified splits with seed 42, yielding 7,000 training, 1,500 validation and 1,500 test observations. It fits the type encoder only on training records. The model uses SageMaker XGBoost 1.7-1, binary:logistic, 40 rounds, depth 5, eta 0.2 and log loss. Lowering the threshold from 0.50 to 0.30 raised validation recall from 72.55% to 78.43% and F1 from 78.72% to 80.00%. The test set was held aside during selection.

| Test model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Majority class | 96.60% | 0% | 0% | 0% |
| XGBoost at 0.30 | 98.60% | 84.09% | 72.55% | 77.89% |

Of 51 failures, 37 were detected and 14 missed. Seven alerts were false alarms. The baseline issued no alerts, so precision was set to zero. Results in evaluation_results come from the original endpoint. The logistic score has no independent calibration. Synthetic records and a random split may overestimate performance on unfamiliar equipment. Technician review remains necessary.

## Optional AWS reproduction

Only use an approved sandbox. Cloud operations can incur costs. Work in a separate copy because training and export overwrite local artifacts and results. Do not use Run All. The public notebook has cleared outputs and omits private backup and budget cells. Use the numbered headings.

1. Open IT7207_Capstone.ipynb in SageMaker JupyterLab from the project root. Review requirements.txt for the original environment versions. Install the approved packages in the active kernel with `%pip install -r requirements.txt` and restart if needed. Use `%pip check`. The notebook assumes JupyterLab and SageMaker SDK 2.189.0.
2. Run steps 1–17 for data preparation and baseline validation. For an authorised cloud run, select us-east-1 and set `%env IT7207_AWS=yes` in the kernel before step 18. The default role comes from SageMaker. IT7207_ROLE_ARN can specify an authorised alternative. Use IT7207_BUCKET or enter the assigned bucket at the prompt. Never put credentials or private identifiers into the repository.
3. Run 18–23 once. The input files have no headers and put the target first. A unique prefix separates each run. Repeat only 24 until Completed. Check the failure reason if unsuccessful. Steps 25–33 download the artifact, evaluate thresholds and package the model.
4. Run 34–38B once, then poll 38C until InService. Confirm the configuration uses one ml.m5.xlarge. Steps 39A–44 invoke the endpoint, measure response times and compare predictions with the saved model. To use the standalone client with the same model, install boto3 from the full requirements and use the approved credentials and actual endpoint name in place of ENDPOINT_NAME.

       python client.py examples/technician.json --endpoint ENDPOINT_NAME --region us-east-1

5. Run 45A to delete the first endpoint. For the recreation test run 45B once, poll 45C until InService, then run 46 with the same readings. Step 47 removes the replacement endpoint. If interrupted, check the console and delete any endpoint created for this run. Wait for deletion before removing the configuration and model in 48. Record permission denials and contact the tutor if needed. The original sandbox denied DeleteModel. Keep required artifacts and clean up permitted S3 objects after export.
6. Steps 48B–54 verify the files and evaluate the deployed results. Export your work before ending the lab. Clear notebook outputs before sharing and review staged changes and Git history for private information. Match the submission to a specific Git commit or release tag.

## Sources

Matzka, S. (2020). [AI4I 2020 Predictive Maintenance Dataset](https://doi.org/10.24432/C5HS5C), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The source CSV is included unchanged. The encoded data and evaluation results are derived from it.

The training and S3 workflow adapts the AWS Academy Module 3 demonstration *Training a Model Using Amazon SageMaker* to a binary machine failure task. Course solution notebooks are excluded.
