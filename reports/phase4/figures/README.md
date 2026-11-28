# Focused weather-model figures

These figures compare XGBoost-weather, original one-hot MLP-C, and tuned
source-input MLP-C on November 2025 frozen holdout, seed 6740. All three use the
25 G1–G4 source predictors and the same 519,971 targets. Both MLP-C arms use
ordinary cross-entropy; the one-hot and tuned source-input training settings
differ, so this is not an isolated embedding comparison.

The confusion figure uses observed rows and predicted columns. Each remaining
figure pairs three-class calibration with observed proportions, mean predicted
probabilities and argmax shares. Values come from the existing public detail
aggregates, with no fitting, recalibration or new model selection.

The PNGs are exact exports of the first weather comparison figures in
`notebooks/04_weather_mlp_analysis.ipynb`. To regenerate after executing and
publishing that notebook:

```sh
python scripts/phase4_build_notebook.py --export-weather-figures reports/phase4/figures
```
