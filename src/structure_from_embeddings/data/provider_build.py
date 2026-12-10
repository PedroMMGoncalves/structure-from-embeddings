"""Build landscapes through the provider registry: tiles listed, fetched, gridded, released (SPEC_v1 5.1.4-5.4).

For each landscape of a batch, in order:

1. its provider and survey: those of its registry entry (``source:
   provider``), or, for a box landscape built with ``--from-providers``, the
   provider that serves most of its box and the survey whose years hold its
   year;
2. its tiles: the provider's index (read online when it needs a request,
   cached for 30 days) within its polygon or box. No tile: the landscape
   fails ("No tile of {provider} covers {name}");
3. the budget, before the first byte: the total download under
   ``--max-download-gb`` unless allowed, and the disk above the reserve for
   the two largest downloads (one is gridded while the next is fetched), or
   for all of them when the point clouds are kept, plus the tables;
4. its tiles fetched into the store of the workspace (the next landscape's
   are fetched while this one is gridded), verified and resumable; local
   files are read in place;
5. its table gridded from the points (``data.point_targets``); a file that
   fails to decode is fetched once more;
6. its downloads released once it is gridded, unless the point clouds are
   kept or a later landscape of the batch needs them (a landscape that
   fails keeps its tiles for the rerun).

A provider that needs an account logs in once per run (a missing account is
a ConfigError naming tool 0.2). A landscape that fails is reported and the
others still run; a disk shortfall part way stops the batch, which then
resumes from what it fetched and gridded. A rerun keeps, without listing or
fetching a tile, every landscape built earlier by the grid rule of the
package (``GRID_RULE`` in its ``build.json``) and every landscape skipped
earlier for the year of its points (``--force`` grids either again). A
landscape built under an earlier rule, or with no rule recorded, is listed,
fetched and gridded again like a new one (the budget, the disk check, a
cancel and the resume apply to it), and the log says why. A table
that no point build wrote (a box landscape built from the published terrain
models: no ``build.json`` that says ``built``) is never replaced without
``--force``: the batch is refused before any request. With ``--force`` it is
kept with the ``targets/rules.json`` of the build that wrote it, and the
records of that build are removed when the new table is written. The side
tables of a table built again are set aside (``set_aside_side_tables`` of
``data.tables``, then ``set_aside_missing_cells`` once the new table is
written).
``<data root>/landscapes.gpkg`` gives every provider landscape of the
registry with its status.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ..base.constants import EMBEDDING_YEARS
from ..base.errors import Cancelled, ConfigError, DataError, ResourceError
from ..base.manifest import sha256_file
from ..catalog.budget import GB, Budget, check_download_cap
from ..catalog.coverage import WGS84, bbox_area, cover
from ..catalog.fetch import Fetched, Fetcher, FetchReport, store_folder
from ..catalog.indexes import Tile, find_tiles, index_cache, readable_offline, tiles_within
from ..catalog.providers import LATEST, Provider, Survey, find_provider
from ..geo.area import reproject
from ..lidar.blocks import GRID_RULE, ClassRule
from .landscapes import Landscape
from .point_targets import (
    Cloud,
    build_from_points,
    clear_build,
    landscape_grid,
    read_build,
    table_from_products,
    year_warning,
)
from .tables import keep_earlier_table, set_aside_side_tables

STATUS_FILE = "landscapes.gpkg"  # <data root>/landscapes.gpkg: the provider landscapes and their status
STATUS_LAYER = "landscapes"
TABLE_BYTES_PER_CELL = 4_000  # a row of table_40m.csv with its embeddings: 2,290 on arga, with room
RASTER_BYTES_PER_CELL = 2 * 400 * 4  # the 2 m terrain and surface, float32 before compression: 1,840 measured
PRODUCT_BYTES_PER_CELL = 16_000  # the other kept products (DATA.md): 8,960 on arga, 9,460 on palma_tilos, with room


@dataclass
class Planned:
    """One landscape of a batch: its provider, survey and tiles, and what became of it."""

    landscape: Landscape
    provider: Provider
    survey: Survey
    tiles: list[Tile] = field(default_factory=list)
    status: str = "pending"  # built, kept (built earlier), skipped, failed
    detail: str = ""
    record: dict[str, Any] | None = None


@dataclass
class BatchReport:
    """The landscapes of a batch, the bytes downloaded and the warnings."""

    planned: list[Planned]
    downloaded: int = 0
    warnings: list[str] = field(default_factory=list)
    stopped: str = ""

    def named(self, *statuses: str) -> list[Planned]:
        return [item for item in self.planned if item.status in statuses]


def resolve(landscape: Landscape, providers: Sequence[Provider], warnings: list[str]) -> tuple[Landscape, Provider,
                                                                                              Survey]:
    """The provider and survey of a landscape; a box landscape gets the provider that serves most of its box."""
    if landscape.provider:
        provider = find_provider(providers, landscape.provider)
        return landscape, provider, provider.survey(landscape.survey or LATEST)
    found = cover(bbox_area(landscape.bbox, landscape.name), providers, crs=landscape.crs)
    if not found.parts:
        raise DataError(f"no provider serves the box of {landscape.name}")
    part = max(found.parts, key=lambda p: p.share)
    if part.share < 0.999:
        warnings.append(f"{part.provider.id} serves {part.share:.0%} of {landscape.name}: the rest has no point cloud")
    survey = next((s for s in part.provider.surveys if s.years[0] <= landscape.year <= s.years[1]), part.survey)
    moved = replace(landscape, source="provider", provider=part.provider.id, survey=survey.id)
    return moved, part.provider, survey


def _outline(landscape: Landscape) -> Any:
    """The landscape's polygon (or the box of its grid) in its grid CRS."""
    from shapely import wkt  # noqa: PLC0415
    from shapely.geometry import box  # noqa: PLC0415

    if landscape.shape:
        return wkt.loads(landscape.shape)
    grid = landscape_grid(landscape)
    return box(grid.left, grid.top - grid.rows * grid.cell_m, grid.left + grid.cols * grid.cell_m, grid.top)


def landscape_tiles(landscape: Landscape, provider: Provider, survey: Survey, *, cache: Path | None,
                    session: Any, check: Callable[[], None] | None = None) -> list[Tile]:
    """The tiles of the survey within the landscape's polygon or box."""
    outline = _outline(landscape)
    bbox = reproject(outline, landscape.crs, WGS84)[0].bounds
    found = find_tiles(provider, survey, bbox, cache=cache, session=session, check=check)
    return tiles_within(found, reproject(outline, landscape.crs, provider.crs)[0])


def _early_skip(landscape: Landscape, survey: Survey) -> str | None:
    """The warning of a landscape whose year cannot be an embedding year, known before any download."""
    if landscape.year_from == "given":
        return year_warning(landscape.name, landscape.year)
    if survey.years[1] < min(EMBEDDING_YEARS) or survey.years[0] > max(EMBEDDING_YEARS):
        return year_warning(landscape.name, survey.years[0] if survey.years[1] < min(EMBEDDING_YEARS)
                            else survey.years[1])
    return None


def _skipped_earlier(landscape: Landscape, provider: Provider, survey: Survey,
                     record: Mapping[str, Any]) -> str | None:
    """The warning of a landscape that an earlier run gridded and skipped for its year, while the skip holds.

    The year came from the points of the same provider and survey, so a rerun
    keeps the skip without listing or fetching a tile, as it keeps a built
    landscape. A year given since then, or a year that is now an embedding
    year, plans the landscape again; ``--force`` grids it again.
    """
    if record.get("status") != "skipped" or record.get("year") is None or landscape.year_from == "given":
        return None
    if (record.get("provider"), record.get("survey")) != (provider.id, survey.id):
        return None
    return year_warning(landscape.name, int(record["year"]))


class Batch:
    """One run of ``data build`` over provider landscapes (module docstring)."""

    def __init__(self, data_root: str | Path, workspace: str | Path, providers: Sequence[Provider], *,
                 accounts: Any = None, max_download_gb: float | None = 20.0, allow_above_budget: bool = False,
                 keep: bool = False, force: bool = False, reserve_gb: float = 20.0,
                 check: Callable[[], None] | None = None, progress: Callable[[str, int, int, str], None] | None = None,
                 log: Callable[[str], None] = print, session_for: Callable[..., Any] | None = None,
                 make_fetcher: Callable[..., Fetcher] | None = None, usage: Callable[[str], Any] | None = None) -> None:
        self.data_root, self.workspace = Path(data_root), Path(workspace)
        self.providers = list(providers)
        self.accounts = accounts
        self.max_download_gb, self.allow = max_download_gb, allow_above_budget
        self.keep, self.force = keep, force
        self.budget = Budget(reserve_gb, usage)
        self._check = check or (lambda: None)
        self._progress = progress or (lambda phase, done, total, text: None)
        self.log = log
        self._session_for = session_for
        self._make_fetcher = make_fetcher or Fetcher
        self._stop = threading.Event()
        self._sessions: dict[str, Any] = {}
        self._fetchers: dict[str, Fetcher] = {}

    def check(self) -> None:
        self._check()
        if self._stop.is_set():
            raise Cancelled("the batch stopped")

    def _session(self, provider: Provider) -> Any:
        if provider.local:
            return None
        if provider.id not in self._sessions:
            if self._session_for is None:
                from ..catalog.account_check import session_for  # noqa: PLC0415

                self._session_for = session_for
            self._sessions[provider.id] = self._session_for(provider, self.accounts)
        return self._sessions[provider.id]

    def fetcher(self, provider: Provider) -> Fetcher:
        if provider.id not in self._fetchers:
            session = self._session(provider)
            relogin = None if provider.local or self._session_for is None else (
                lambda: self._session_for(provider, self.accounts, fresh=True))  # type: ignore[misc]
            self._fetchers[provider.id] = self._make_fetcher(
                provider, self.workspace, session=session, budget=self.budget, relogin=relogin, check=self.check,
                log=self.log, fresh_source=self._renewer(provider))
        return self._fetchers[provider.id]

    def _renewer(self, provider: Provider) -> Callable[[Tile, Any], str | None] | None:
        """A new address of a tile from a new search of its index, without the cache; None for a provider whose
        indexes are read offline. The DGT search gives download addresses that work once."""
        if provider.local or all(readable_offline(survey) for survey in provider.surveys):
            return None

        def renew(tile: Tile, session: Any) -> str | None:
            from shapely.geometry import box  # noqa: PLC0415

            survey = provider.survey(tile.survey)
            if readable_offline(survey):
                return None
            bbox = reproject(box(*tile.bounds), provider.crs, WGS84)[0].bounds
            found = find_tiles(provider, survey, bbox, cache=None, session=session, check=self.check)
            return next((t.source for t in found if t.name == tile.name), None)

        return renew

    # ------------------------------------------------------------------ planning

    def plan(self, landscapes: Sequence[Landscape]) -> BatchReport:
        from .build import BOTH_RECORDS  # noqa: PLC0415
        from .build import rules_record as plain_rules  # noqa: PLC0415  the record of a table no point build wrote

        report = BatchReport([])
        foreign: list[Path] = []  # tables that no point build wrote
        for landscape in landscapes:
            moved, provider, survey = resolve(landscape, self.providers, report.warnings)
            item = Planned(moved, provider, survey)
            report.planned.append(item)
            built = read_build(moved.directory(self.data_root))
            table = moved.table_path(self.data_root)
            if table.is_file():
                plain = plain_rules(moved, self.data_root)
                both = built is not None and built.get("status") == "built" and plain is not None
                by_points = built is not None and built.get("status") == "built" and not both  # neither vouches
                rule = built.get("grid_rule") if built is not None and by_points else None
                if not self.force and not by_points:
                    foreign.append(table)
                    continue
                if not self.force and rule == GRID_RULE:
                    item.status, item.record = "kept", built
                    item.detail = "; ".join(built.get("warnings") or []) if built else ""
                    report.warnings.extend((built or {}).get("warnings") or [])  # its table still carries them
                    self.log(f"{moved.name}: table exists, skipped (use --force to rebuild)")
                    continue
                if rule != GRID_RULE:  # an earlier rule, or a table no point build wrote (with --force): kept
                    why = (f"grid rule {rule!r}, now {GRID_RULE!r}" if rule else "no grid rule recorded") \
                        if by_points else BOTH_RECORDS if both else "a table that no point build wrote"
                    record = built if by_points else {"build.json": built, "rules.json": plain} if both else plain
                    kept = keep_earlier_table(table, record, why)
                    action = "building it again" if not self.force else "replaced with --force"
                    self.log(f"{moved.name}: built under an earlier rule ({why}): {action}; the earlier table is "
                             f"kept as {kept}")
                    aside = set_aside_side_tables(moved.directory(self.data_root), record, why, same_grid=by_points)
                    if aside:
                        self.log(f"{moved.name}: side tables of the earlier table set aside: "
                                 f"{', '.join(str(path) for path in aside)}")
            made = None if self.force or not built or table.is_file() else table_from_products(
                moved, self.data_root, built, provider=provider.id, survey=survey.id, log=self.log)
            if made is not None:  # no point cloud needed
                item.status, item.record = "built", made.record
                item.detail = "made from its kept products, without its point clouds"
                report.warnings.extend(made.warnings)
                continue
            earlier = None if self.force or not built else _skipped_earlier(moved, provider, survey, built)
            if earlier is not None:
                item.status, item.detail, item.record = "skipped", earlier, built
                report.warnings.append(earlier)
                self.log(f"{moved.name}: skipped by an earlier run (use --force to grid it again)")
                continue
            skip = _early_skip(moved, survey)
            if skip is not None:
                item.status, item.detail = "skipped", skip
                report.warnings.append(skip)
        if foreign:
            more = f" and {len(foreign) - 3} more" if len(foreign) > 3 else ""
            raise ConfigError(f"{', '.join(str(path) for path in foreign[:3])}{more}: a table that was not built "
                              "from a provider's points (no build.json that says built, or one beside the "
                              "targets/rules.json of the other build) is not replaced: give "
                              "--force to replace it, or another --data-root to build beside it")
        cache = index_cache(self.workspace)
        for number, item in enumerate(report.named("pending"), 1):
            self._progress("tiles", number - 1, len(report.named("pending")), f"listing the tiles of "
                                                                             f"{item.landscape.name}")
            item.tiles = landscape_tiles(item.landscape, item.provider, item.survey, cache=cache,
                                         session=self._session(item.provider), check=self.check)
            if not item.tiles:
                item.status = "failed"
                item.detail = f"No tile of {item.provider.id} covers {item.landscape.name}"
        return report

    def need(self, report: BatchReport) -> tuple[float, float]:
        """The bytes still to download in all, and the disk the batch needs above the reserve."""
        unique: dict[tuple[str, str, str], tuple[Fetcher, Tile]] = {}
        per_landscape: list[float] = []
        extra = 0.0
        for item in report.named("pending"):
            fetcher = self.fetcher(item.provider)
            per_landscape.append(float(fetcher.need_bytes(item.tiles)))
            for tile in item.tiles:
                unique[(item.provider.id, tile.survey, tile.name)] = (fetcher, tile)
            cells = int(landscape_grid(item.landscape).mask.sum())
            extra += cells * (TABLE_BYTES_PER_CELL + RASTER_BYTES_PER_CELL + PRODUCT_BYTES_PER_CELL)
        total = float(sum(fetcher.need_bytes([tile]) for fetcher, tile in unique.values()))
        largest = sorted(per_landscape, reverse=True)[:2]
        return total, (total if self.keep else float(sum(largest))) + extra

    def unknown_sizes(self, report: BatchReport) -> dict[str, int]:
        """By provider, the tiles still to fetch whose size is unknown: `need` counts each as 0 bytes."""
        unique: dict[tuple[str, str, str], tuple[Fetcher, Tile]] = {}
        for item in report.named("pending"):
            for tile in item.tiles:
                unique[(item.provider.id, tile.survey, tile.name)] = (self.fetcher(item.provider), tile)
        counts: dict[str, int] = {}
        for (provider_id, _survey, _name), (fetcher, tile) in unique.items():
            if fetcher.unknown_sizes([tile]):
                counts[provider_id] = counts.get(provider_id, 0) + 1
        return counts

    # ------------------------------------------------------------------ the run

    def run(self, landscapes: Sequence[Landscape]) -> BatchReport:
        report = self.plan(landscapes)
        active = report.named("pending")
        if not active:
            return report
        total, disk = self.need(report)
        check_download_cap(total, self.max_download_gb, allowed=self.allow)
        remote = [item for item in active if not item.provider.local]
        if remote:
            self.budget.require(store_folder(self.workspace, remote[0].provider, remote[0].survey.id), disk)
        unknown = self.unknown_sizes(report)
        for provider_id, count in unknown.items():
            report.warnings.append(f"{provider_id} gives no size for {count} tile(s): the download budget and the disk "
                                   "check count only the tiles of known size; give bytes_per_km2 in its entry to "
                                   "count them")
        more = f", and {sum(unknown.values())} tile(s) of unknown size" if unknown else ""
        self.log(f"{len(active)} landscape(s) to build; {total / GB:.2f} GB to download{more}")
        later: dict[int, set[tuple[str, str]]] = {
            i: {(item.provider.id, tile.name) for item in active[i + 1:] for tile in item.tiles}
            for i in range(len(active))}
        try:
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="sfe-prefetch") as pool:
                pending: dict[int, Future[FetchReport]] = {}

                def start(index: int) -> None:
                    if index < len(active):
                        pending[index] = pool.submit(self._fetch, active[index])

                start(0)
                try:
                    for index, item in enumerate(active):
                        self._progress("landscapes", index, len(active), item.landscape.name)
                        fetched = pending.pop(index).result()
                        report.downloaded += sum(r.downloaded for r in fetched.results)
                        if fetched.stopped == "disk":
                            report.stopped = fetched.detail
                            item.status, item.detail = "failed", fetched.detail
                            break
                        start(index + 1)
                        report.warnings.extend(self._build(item, fetched))
                        if item.status in ("built", "skipped"):  # a failed landscape keeps its tiles for the rerun
                            self._release(item, fetched, later[index])
                    self._progress("landscapes", len(active), len(active), "done")
                finally:
                    self._stop.set()  # a prefetch still running stops at its next check
        finally:
            self._stop.clear()
        if report.stopped:
            raise ResourceError(f"{report.stopped}; {len(report.named('built'))} landscape(s) built: run again to "
                                "resume")
        return report

    def _fetch(self, item: Planned) -> FetchReport:
        fetcher = self.fetcher(item.provider)
        return fetcher.fetch(item.tiles, progress=lambda done, total, text: self._progress("download", done, total,
                                                                                            text))

    def _cloud(self, result: Fetched) -> Cloud:
        assert result.path is not None
        digest = result.sha256 or sha256_file(result.path)
        return Cloud(result.tile.name, result.path, digest, result.path.stat().st_size, result.tile.year)

    def _build(self, item: Planned, fetched: FetchReport) -> list[str]:
        """Grid one landscape from its fetched tiles; its warnings (a failure is its status and detail)."""
        failed = [r for r in fetched.results if not r.usable]
        if failed:
            names = ", ".join(f"{r.tile.name} ({r.error or r.status})" for r in failed[:5])
            item.status, item.detail = "failed", f"{len(failed)} of {len(item.tiles)} tiles failed: {names}"
            self.log(f"{item.landscape.name}: {item.detail}")
            return []
        by_name = {r.tile.name: r.tile for r in fetched.results}
        fetcher = self.fetcher(item.provider)

        def refetch(cloud: Cloud) -> Cloud:
            again = fetcher.refetch(by_name[cloud.name])
            if not again.usable:
                raise DataError(f"{cloud.name} failed to decode and could not be fetched again: {again.error}")
            return self._cloud(again)

        if self.force:  # gridded again: its blocks go, its table and products stay until the new ones are written
            clear_build(item.landscape, self.data_root)
        try:
            built = build_from_points(
                item.landscape, [self._cloud(r) for r in fetched.results], self.data_root,
                rule=ClassRule.from_entry(item.provider.classification),
                provider={"id": item.provider.id, "survey": item.survey.id, "attribution": item.provider.attribution,
                          "licence": item.provider.licence.get("name")},
                survey_years=item.survey.years, check=self.check,
                progress=lambda done, total, text: self._progress("blocks", done, total, text),
                refetch=None if item.provider.local else refetch, log=self.log)
        except (Cancelled, ResourceError, ConfigError):
            raise
        except Exception as exc:  # noqa: BLE001 - reported, the others still run
            item.status, item.detail = "failed", f"{type(exc).__name__}: {exc}"
            self.log(f"{item.landscape.name}: {item.detail}")
            return []
        item.status, item.record = built.status, built.record
        item.detail = "; ".join(built.warnings)
        return list(built.warnings)

    def _release(self, item: Planned, fetched: FetchReport, needed_later: set[tuple[str, str]]) -> None:
        free = [r for r in fetched.results if (item.provider.id, r.tile.name) not in needed_later]
        freed = self.fetcher(item.provider).release(free, keep=self.keep)
        if freed:
            self.log(f"{item.landscape.name}: {freed / GB:.2f} GB of point clouds released")


def write_status(data_root: str | Path, landscapes: Sequence[Landscape], report: BatchReport | None = None) -> Path:
    """``<data root>/landscapes.gpkg``: each provider landscape with its provider, survey, year, cells and status."""
    import geopandas as gpd  # noqa: PLC0415

    from ..geo.vectors import write_layers  # noqa: PLC0415

    now = {item.landscape.name: item for item in report.planned} if report is not None else {}
    rows: dict[str, list[Any]] = {k: [] for k in ("name", "provider", "survey", "year", "months", "cells", "status",
                                                 "detail")}
    shapes = []
    for landscape in landscapes:
        item = now.get(landscape.name)
        record = (item.record if item is not None else None) or read_build(landscape.directory(data_root)) or {}
        status = item.status if item is not None else (
            record.get("status") if record and landscape.table_path(data_root).is_file() or
            record.get("status") == "skipped" else "not built")
        rows["name"].append(landscape.name)
        rows["provider"].append(record.get("provider") or landscape.provider)
        rows["survey"].append(record.get("survey") or landscape.survey)
        rows["year"].append(int(record.get("year") or landscape.year))
        rows["months"].append(", ".join(record.get("months", {})))
        rows["cells"].append(int((record.get("cells") or {}).get("with_targets", 0)))
        rows["status"].append("built" if status == "kept" else str(status))
        rows["detail"].append(item.detail if item is not None else "")
        shapes.append(reproject(_outline(landscape), landscape.crs, WGS84)[0])
    frame = gpd.GeoDataFrame(rows, geometry=gpd.GeoSeries(shapes, crs=WGS84), crs=WGS84)
    return write_layers(Path(data_root) / STATUS_FILE, {STATUS_LAYER: frame})


__all__ = [
    "STATUS_FILE",
    "STATUS_LAYER",
    "Batch",
    "BatchReport",
    "Planned",
    "landscape_tiles",
    "resolve",
    "write_status",
]
