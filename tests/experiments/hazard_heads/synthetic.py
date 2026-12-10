"""A small synthetic work folder of the hazard-head battery: 10 panel and 4 reserve landscapes of 6 x 6 cells."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from structure_from_embeddings.experiments.hazard_heads.base import TERRAIN, TYPES

SIDE = 6
PANEL = [f"p{i:02d}" for i in range(10)]
RESERVE = [f"r{i}" for i in range(4)]
WIDTH = 6

VARIANTS = """
registries: {panel: configs/landscapes.yaml, reserve: [configs/landscapes_pool.yaml]}
transfer_regions: {configs/landscapes_pool_navarra.yaml: Navarra, configs/landscapes_spain.yaml: Spain}
reference:
  reference: {kind: reference, reserve: 2}
variants:
  quick: {fits: [height, cover], model: {max_iter: 5}}
  quick_context: {fits: [height, cover], x: [emb, type, ctx, fire, terrain], model: {max_iter: 5}}
  quick_low: {fits: [low], model: {max_iter: 5}}
  quick_four: {fits: [four], model: {max_iter: 5}}
  mlp: {kind: mlp}
confirm:
  c_quick: {kind: mlp, base: c_, holdout: 1}
transfer:
  x_quick: {kind: mlp, base: c_, transfer: t_}
  x_nav: {kind: mlp, base: bn_, transfer: t_}
  x_nav_diagnostic: {kind: mlp, base: bn_, transfer: t_, diagnostic: true}
confirm_table:
  quick: [c_quick]
intervals:
  panel:
    against: reference
    rows: {reference: [reference], network: [mlp]}
"""


def cells(names: list[str], seed: int, panel: bool) -> tuple[pd.DataFrame, np.ndarray]:
    """The meta rows and embeddings of ``names``: cover and height carried by the first two embedding columns."""
    rng = np.random.default_rng(seed)
    row, col = (a.ravel() for a in np.mgrid[0:SIDE, 0:SIDE])
    frames, embs = [], []
    for name in names:
        n = row.size
        cover = rng.uniform(0.0, 1.0, n)
        height = rng.uniform(2.0, 20.0, n)
        kinds = np.array([*TYPES, None], dtype=object)[rng.integers(0, len(TYPES) + 1, n)]
        frame = pd.DataFrame({"cell_id": [f"{name}:{r}:{c}" for r, c in zip(row, col, strict=True)],
                              "landscape": name, "row": row, "col": col, "cover": cover, "height": height,
                              "type": kinds, "fire_years_since": 60.0, "fire_count": 0.0,
                              "fire_share_10y": 0.0, "fire_share_20y": 0.0})
        for j, key in enumerate(TERRAIN):
            frame[key] = rng.normal(j, 1.0, n)
        frame["panel"] = panel
        e = rng.normal(0.0, 1.0, (n, WIDTH)).astype(np.float32)
        e[:, 0], e[:, 1] = cover, height / 20.0
        frames.append(frame)
        embs.append(e)
    return pd.concat(frames, ignore_index=True), np.vstack(embs)


def make_work(folder: Path) -> Path:
    """Write the bases b_ and c_ (the same cells), the panel files and the reserve pool of the reference."""
    folder.mkdir(parents=True, exist_ok=True)
    meta_p, emb_p = cells(PANEL, 1, True)
    meta_r, emb_r = cells(RESERVE, 2, False)
    meta = pd.concat([meta_p, meta_r], ignore_index=True)
    emb = np.vstack([emb_p, emb_r])
    for prefix in ("b_", "c_"):
        meta.to_parquet(folder / f"{prefix}meta.parquet", index=False)
        np.save(folder / f"{prefix}emb.npy", emb)
        np.save(folder / f"{prefix}ctx.npy", emb[:, ::-1].copy())
    meta_p.drop(columns=[*TERRAIN, "panel"]).to_parquet(folder / "meta.parquet", index=False)
    np.save(folder / "emb.npy", emb_p)
    meta_r[["landscape", "cover", "height"]].to_parquet(folder / "reserve_meta.parquet")
    np.save(folder / "reserve_emb.npy", emb_r)
    (folder / "variants.yaml").write_text(VARIANTS, encoding="utf-8")
    return folder


def fake_hat(folder: Path, name: str, shift: float, seed: int, n: int | None = None) -> Path:
    """Predictions of cover and height for the panel cells: the LiDAR values plus noise and a height shift."""
    meta = pd.read_parquet(folder / "b_meta.parquet")
    n = int(meta["panel"].sum()) if n is None else n
    rng = np.random.default_rng(seed)
    hat = pd.DataFrame({"cover_hat": meta["cover"].to_numpy()[:n] + rng.normal(0, 0.1, n),
                        "height_hat": meta["height"].to_numpy()[:n] + shift + rng.normal(0, 1.0, n)})
    path = folder / name
    hat.to_parquet(path)
    return path


TRANSFER = {"Navarra": ["nav0", "nav1"], "Spain": ["cyl0"]}


def make_transfer(folder: Path) -> Path:
    """Add the transfer base t_ (two Navarra landscapes, one Spanish) and the trajectories of b_ and t_."""
    frames, embs = [], []
    for region, names in TRANSFER.items():
        meta, emb = cells(names, 3 + len(frames), False)
        frames.append(meta[["cell_id", "row", "col", "cover", "height", "landscape"]].assign(
            region=region, panel=False, type=None))
        embs.append(emb)
    meta = pd.concat(frames, ignore_index=True)
    emb = np.vstack(embs)
    meta.to_parquet(folder / "t_meta.parquet", index=False)
    for key, values in (("emb", emb), ("ctx", emb[:, ::-1].copy()), ("traj", np.hstack([emb, emb, emb]))):
        np.save(folder / f"t_{key}.npy", values)
    b = np.load(folder / "b_emb.npy")
    np.save(folder / "b_traj.npy", np.hstack([b, b, b]))
    return folder
