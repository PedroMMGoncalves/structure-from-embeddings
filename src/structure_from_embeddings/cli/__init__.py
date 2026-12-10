"""Command-line interface: ``sfe`` and its five groups.

    sfe data landscapes | years | add | build | propose | plan
             | baselines | sample | features | yearly | covariates | fuels | reference | download-dgt
    sfe data providers list | show | add-local | fetch
    sfe evaluate structure | update | hazard | trajectory | spatial | attribution | fuels
    sfe evaluate hazard-heads prepare | fit | report | confirm | intervals
    sfe map train | test | models | predict | train-update | update | hazard | forest-table
    sfe figures curve | layers | prediction | scaling | scaling-regions | map-age
                | attribution | model-heads | landscape-maps | study-area
                | hazard-maps | hazard-landscapes | update-plane | update-maps | map-sheet
    sfe config init | show | set | check
    sfe config accounts list | set | test | remove
    sfe version

The Typer objects, the root callback and ``version`` are in ``cli.groups``,
the names of earlier versions and the groups that answer them in
``cli.legacy``, what the commands share in ``cli.common``. The commands are
in one module per group, and per product or research part of a group:

- ``sfe data``: ``cli.data_commands`` (landscapes, years, add, build, propose,
  plan), ``cli.research_data_commands`` (baselines, sample, features, yearly,
  covariates, fuels, reference, download-dgt), ``cli.provider_commands``
  (``providers``);
- ``sfe map``: ``cli.model_commands`` (train, test, models),
  ``cli.map_predict_commands`` (predict), ``cli.map_update_commands``
  (train-update, update), ``cli.map_commands`` (hazard, forest-table);
- ``sfe figures``: ``cli.figures_commands`` (the research figures),
  ``cli.sheet_commands`` (map-sheet);
- ``sfe evaluate``: ``cli.evaluate_commands``, ``cli.hazard_heads_commands``
  (``hazard-heads``); ``sfe config``:
  ``cli.config_commands`` and ``cli.account_commands`` (``accounts``).

Importing this package registers them, in the order of each group's help.
"""

from __future__ import annotations

# the command modules register their commands on the groups when imported, in this order
from . import account_commands as account_commands  # isort: skip
from . import config_commands as config_commands  # isort: skip
from . import data_commands as data_commands  # isort: skip
from . import research_data_commands as research_data_commands  # isort: skip
from . import provider_commands as provider_commands  # isort: skip
from . import evaluate_commands as evaluate_commands  # isort: skip
from . import hazard_heads_commands as hazard_heads_commands  # isort: skip
from . import model_commands as model_commands  # isort: skip
from . import map_predict_commands as map_predict_commands  # isort: skip
from . import map_update_commands as map_update_commands  # isort: skip
from . import map_commands as map_commands  # isort: skip
from . import figures_commands as figures_commands  # isort: skip
from . import sheet_commands as sheet_commands  # isort: skip
from .groups import app

__all__ = ["app"]
