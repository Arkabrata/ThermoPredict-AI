"""ThermoPredict-AI: serving code for the trained models (Phase 5).

The research scripts in scripts/ train and evaluate models. This package only
loads the saved artefacts and predicts; it never trains and never reads data files.
"""

FEATURES = ("AT", "V", "AP", "RH")
TARGET = "PE"
