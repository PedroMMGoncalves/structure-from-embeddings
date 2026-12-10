"""The battery of hazard heads: models of cover and height aimed at hazard groups 3 and 4 (closed and low stands).

Training on every cell of the 25 panel landscapes outside the fold plus
landscapes of the Portuguese reserve; test on the forest cells of the panel
(5 folds of whole landscapes, seed 2027); closed and low cells weighted 8
unless a variant says otherwise. A confirmation fits one model and scores it
on reserve landscapes kept out of every training and every choice.

Modules: ``base`` (folds, reserve order, the base of cells), ``roots``
(where the landscapes are read), ``variants`` (the YAML file of the
variants), ``prepare`` and ``prepare_extra`` (the files of the base),
``baselines`` (Sentinel-2 and ETH height), ``transfer`` (the transfer test),
``trees`` and ``network`` (the heads), ``measures`` and ``report`` (the
tables), ``intervals`` (landscape-block bootstrap) and ``work`` (memory
guard, claims and the worker loop).
"""
