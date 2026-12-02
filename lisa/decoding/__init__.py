"""Offline decoding of behavior from feature files (Methods, "Neural decoding and performance evaluation").

Every feature file of a session (``<results>/features/<dataset>/<session>/<feature>.npz``) is decoded with the same five
folds of trials. Four decoders are used in the paper:

==============  ===========================================================================================
``ridge``       linear ridge regression on the current window (Fig. 3a, Supplementary Fig. S2c)
``krr``         kernel ridge regression with a Gaussian kernel on the current window (Fig. 3a, Supplementary Fig. S2c)
``lstm``        one-layer LSTM over the windows of a trial (Fig. 3b, Fig. 4, Supplementary Table 2)
``transformer`` causal transformer with a 1 s context (Fig. 3b, Fig. 4, Supplementary Table 2)
==============  ===========================================================================================

Modules: :mod:`lisa.decoding.cv` (folds, input scaling, R2), :mod:`lisa.decoding.ridge`, :mod:`lisa.decoding.krr`,
:mod:`lisa.decoding.nets` (LSTM and transformer) and :mod:`lisa.decoding.run` (one feature file with one decoder, result
files, reading results back).
"""
DECODERS = ("ridge", "krr", "lstm", "transformer")

# Datasets decoded in the paper, in the column order of Fig. 3, and their names in figures and tables.
DECODED_DATASETS = ("monkey_lni", "monkey_i", "monkey_n", "rat", "mouse")
DATASET_NAMES = {"monkey_lni": "Monkeys L + Ni", "monkey_i": "Monkey I", "monkey_n": "Monkey N", "rat": "Rat",
                 "mouse": "Mouse"}

# Features compared with LISA (Fig. 3b) and their labels; "lisa" stands for lisa_hp<corner of the session>.
FEATURES = ("lisa", "sbp", "mand", "esa", "tcr", "tcr25")
FEATURE_LABELS = {"lisa": "LISA", "sbp": "SBP", "mand": "MAND", "esa": "ESA", "tcr": "TCR -4.5", "tcr25": "TCR -2.5"}

__all__ = ["DECODERS", "DECODED_DATASETS", "DATASET_NAMES", "FEATURES", "FEATURE_LABELS"]
