# Databricks job

The Databricks version of the pipeline (bonus 3):

- `databricks.yml`: the bundle and its job
- `notebooks/01_prepare_spark.py`: builds the table and the features with Spark, and fits the per-series models
- `notebooks/02_train_register.py`: trains the ensemble, registers it and writes the forecasts

The explanations are in the notebooks' own comments, in notebook 09 (the PySpark version), and in
the Databricks section of the main README (how to deploy it and how the cloud run went).
