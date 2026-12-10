"""Model families: a registry of estimators for tables of numbers, reusable outside this project.

Each family is declared once (``base.Family``): what it needs, its settings
with safe defaults, how it is saved. The modules import only the standard
library, numpy, scikit-learn, joblib and the optional libraries a family
names; they receive arrays and target names, never a type of this project.
``registry`` holds the families and the default choice.
"""
