"""The provider registry: who serves LiDAR point clouds, where, and how (SPEC_v1 5.1.1).

There is one YAML file per provider. The entries shipped with the package are
in ``structure_from_embeddings/providers``; a user's own entries, among them
the local point clouds of ``sfe data providers add-local``, are in
``<workspace>/providers``. A user entry that reuses a shipped id is refused
unless it says ``replaces: <id>``. Worked examples of entries that are not
shipped carry ``example: true`` and are never loaded.

Every fact about a provider lives in its entry: its coverage, the CRS of its
point clouds and of the 40 m lattice of the areas it serves, its classes, its
surveys and their tile indexes, where a tile's file name puts the tile
(``tile.naming``, `catalog.naming`), its access and its licence. Nothing here
assumes a country. This module reads and checks entries with the standard
library and PyYAML only; ``catalog.coverage`` finds who covers an area and
``catalog.indexes`` lists the tiles.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..base.errors import ConfigError
from .naming import TileNaming, naming_from

SCHEMA = 1
ID_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,58}[a-z0-9])?$")
EPSG_PATTERN = re.compile(r"^EPSG:\d+$")
COUNTRY_PATTERN = re.compile(r"^[A-Z]{2}$")  # ISO 3166-1 alpha-2
REGION_PATTERN = re.compile(r"^[A-Z]{2}-[A-Z0-9]{1,3}$")  # ISO 3166-2
ACCESS_TYPES = ("account", "direct", "local")
ACCESS_TESTS = ("login-search", "index-query", "head", "folder")
# login: the login method of catalog.account_check.LOGINS; legacy: the table of the old credentials.toml whose
# user and password the account imports once (base.accounts)
ACCESS_KEYS = ("type", "account", "signup", "test", "login", "legacy")
FORMATS = ("las", "laz", "copc.laz")
YEAR_FROM = ("index", "gps-time", "survey", "header")
WITHHELD = ("drop", "keep")
# the index kinds an entry may name: stac, file and folder have readers in version 1; wfs and template are
# named by the worked examples and get a reader with the first verified entry that needs one
INDEX_KINDS = ("stac", "file", "folder", "wfs", "template")
INDEX_KEYS = {"stac": ("url", "collection"), "file": ("url",), "folder": ("path", "tiles"),
              "wfs": ("url", "layer"), "template": ("url", "tiles")}
FROM_INDEX = "from-index"  # a coverage taken from the tile footprints of the index
MEASURE = "[measure]"  # a number still to be measured
TO_BE_VERIFIED = "[tbv]"  # a fact still to be verified online, kept in the entries; never shown as a licence
UNCONFIRMED = "to be confirmed with the provider"  # what a page or a message says in its place
LATEST = "latest"
LOCAL_PRIORITY = 100  # local entries win wherever they overlap another provider
LIMITS = {"parallel": 1, "retries": 3, "timeout_s": 600.0}
FOLDER = "providers"  # <workspace>/providers holds the user's entries
SUFFIXES = (".yaml", ".yml")
REQUIRED = ("schema", "id", "name", "priority", "verified", "coverage", "access", "crs", "grid_crs", "format",
            "classification", "year_from", "surveys", "licence")
OPTIONAL = ("country", "region", "vertical", "tile", "limits", "points_per_m2", "bytes_per_km2", "notes",
            "replaces", "min_returns", "example")


@dataclass(frozen=True)
class Survey:
    """One flight campaign of a provider: its id, its first and last year, and its tile index."""

    id: str
    years: tuple[int, int]
    index: Mapping[str, Any]

    @property
    def kind(self) -> str:
        return str(self.index["kind"])

    def years_text(self) -> str:
        first, last = self.years
        return str(first) if first == last else f"{first}-{last}"


@dataclass(frozen=True)
class Provider:
    """A checked provider entry; ``path`` is its YAML file and ``origin`` ``shipped`` or ``user``."""

    id: str
    name: str
    priority: int
    verified: str | None
    coverage: str
    access: Mapping[str, Any]
    crs: str
    grid_crs: str
    format: str
    classification: Mapping[str, Any]
    year_from: str
    surveys: tuple[Survey, ...]
    licence: Mapping[str, Any]
    path: Path
    origin: str = "shipped"
    country: str | None = None
    region: str | None = None
    vertical: str | None = None
    tile: Mapping[str, Any] = field(default_factory=dict)
    limits: Mapping[str, Any] = field(default_factory=lambda: dict(LIMITS))
    points_per_m2: float | None = None
    bytes_per_km2: float | None = None
    notes: str = ""
    replaces: str | None = None
    min_returns: int | None = None
    example: bool = False

    @property
    def local(self) -> bool:
        """Whether the entry is a folder of the user's own point clouds."""
        return str(self.access["type"]) == "local"

    @property
    def folder(self) -> Path:
        """The folder of the entry file: relative paths in the entry start here."""
        return self.path.parent

    def resolve(self, relative: str) -> Path:
        """A path of the entry (coverage, tile list, footprints), relative to its file unless absolute."""
        given = Path(relative)
        return given if given.is_absolute() else self.folder / given

    def survey(self, name: str = LATEST) -> Survey:
        """The named survey, or the latest (by its last, then its first year); ConfigError for an unknown name."""
        if name == LATEST:
            return max(self.surveys, key=lambda survey: (survey.years[1], survey.years[0], survey.id))
        for survey in self.surveys:
            if survey.id == name:
                return survey
        raise ConfigError(f"{self.id} has no survey {name!r}; its surveys: "
                          f"{', '.join(survey.id for survey in self.surveys)}")

    @property
    def naming(self) -> TileNaming | None:
        """How a tile's file name gives its corner (``tile.naming`` as a mapping, checked on load), or None."""
        value = self.tile.get("naming")
        return naming_from(value) if isinstance(value, Mapping) else None

    @property
    def attribution(self) -> str:
        """The attribution a product made from these point clouds carries."""
        return str(self.licence.get("attribution") or self.name)

    def summary(self) -> dict[str, Any]:
        """The entry as the list commands and the toolbox show it."""
        return {
            "id": self.id, "name": self.name, "country": self.country, "region": self.region,
            "priority": self.priority, "verified": self.verified, "access": self.access["type"],
            "account": self.access.get("account"), "local": self.local, "origin": self.origin,
            "grid_crs": self.grid_crs, "crs": self.crs, "format": self.format,
            "surveys": [{"id": s.id, "years": list(s.years), "index": s.kind} for s in self.surveys],
            "licence": dict(self.licence), "file": str(self.path),
        }


def _fail(source: Path | str, key: str, problem: str) -> ConfigError:
    return ConfigError(f"provider entry {source}: {key} {problem}")


def _mapping(value: Any, source: Path | str, key: str, allowed: Iterable[str] | None = None) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise _fail(source, key, f"must be a mapping, not {value!r}")
    found = {str(k): v for k, v in value.items()}
    if allowed is not None:
        unknown = sorted(set(found) - set(allowed))
        if unknown:
            raise _fail(source, key, f"has unknown keys {', '.join(unknown)}; allowed: {', '.join(allowed)}")
    return found


def _text(value: Any, source: Path | str, key: str, pattern: re.Pattern[str] | None = None) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _fail(source, key, f"must be text, not {value!r}")
    if pattern is not None and not pattern.match(value):
        raise _fail(source, key, f"{value!r} does not match {pattern.pattern}")
    return value


def _choice(value: Any, source: Path | str, key: str, choices: tuple[str, ...]) -> str:
    if value not in choices:
        raise _fail(source, key, f"must be one of {', '.join(choices)}, not {value!r}")
    return str(value)


def _integer(value: Any, source: Path | str, key: str, low: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or (low is not None and value < low):
        raise _fail(source, key, f"must be a whole number{f' of {low} or more' if low is not None else ''}, "
                                 f"not {value!r}")
    return value


def _number(value: Any, source: Path | str, key: str, *, measure: bool = False) -> float | None:
    if measure and isinstance(value, str) and value.strip() == MEASURE:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise _fail(source, key, f"must be a positive number{f' or {MEASURE!r}' if measure else ''}, not {value!r}")
    return float(value)


def _class_list(value: Any, source: Path | str, key: str, *, empty: bool) -> tuple[int, ...]:
    if not isinstance(value, list) or (not value and not empty) or not all(
            isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 255 for v in value):
        raise _fail(source, key, f"must be a list of classes from 0 to 255, not {value!r}")
    return tuple(value)


def _verified(value: Any, source: Path | str) -> str | None:
    if value is False:
        return None
    if isinstance(value, dt.date):
        return value.isoformat()
    if isinstance(value, str):
        try:
            return dt.date.fromisoformat(value).isoformat()
        except ValueError:
            pass
    raise _fail(source, "verified", f"must be false or the date of the last online check (YYYY-MM-DD), not {value!r}")


def _survey(value: Any, source: Path | str, number: int) -> Survey:
    key = f"surveys[{number}]"
    raw = _mapping(value, source, key, ("id", "years", "index"))
    for name in ("id", "years", "index"):
        if name not in raw:
            raise _fail(source, key, f"has no {name}")
    survey_id = raw["id"]
    if isinstance(survey_id, int) and not isinstance(survey_id, bool):
        survey_id = str(survey_id)
    survey_id = _text(survey_id, source, f"{key}.id")
    years = raw["years"]
    if (not isinstance(years, list) or len(years) != 2
            or not all(isinstance(y, int) and not isinstance(y, bool) for y in years) or years[0] > years[1]):
        raise _fail(source, f"{key}.years", f"must be [first, last], not {years!r}")
    index = _mapping(raw["index"], source, f"{key}.index")
    kind = _choice(index.get("kind"), source, f"{key}.index.kind", INDEX_KINDS)
    for name in INDEX_KEYS[kind]:
        if name not in index:
            raise _fail(source, f"{key}.index", f"of kind {kind} needs {name}")
    return Survey(survey_id, (int(years[0]), int(years[1])), index)


def _check_naming(tile: Mapping[str, Any], surveys: tuple[Survey, ...], source: Path | str) -> None:
    """``tile.naming`` is text, or a naming the reader can use; a tile list needs one, and ``size_m``."""
    naming = tile.get("naming")
    if isinstance(naming, Mapping):
        try:
            naming_from(naming)
        except ValueError as exc:
            raise _fail(source, "tile.naming", str(exc)) from exc
    elif naming is not None and not isinstance(naming, str):
        raise _fail(source, "tile.naming", f"must be text or a mapping, not {naming!r}")
    listed = [survey.id for survey in surveys if survey.kind == "file"]
    if not listed:
        return
    if not isinstance(naming, Mapping):
        raise _fail(source, "tile.naming", f"must say where the file name of a tile puts its corner, for the tile "
                                           f"list of survey {listed[0]}: {{pattern: \"<file name with {{x}} and "
                                           f"{{y}}>\", unit_m: <metres per unit>, corner: lower-left or upper-left}} "
                                           f"(docs/PROVIDERS.md), not {naming!r}")
    if tile.get("size_m") is None:
        raise _fail(source, "tile.size_m", f"is needed by the tile list of survey {listed[0]}")


def parse_entry(raw: Any, source: Path | str, *, origin: str = "shipped") -> Provider:
    """A Provider from the content of an entry file, every key checked (ConfigError naming the file and key)."""
    entry = _mapping(raw, source, "entry", (*REQUIRED, *OPTIONAL))
    missing = [key for key in REQUIRED if key not in entry]
    if missing:
        raise _fail(source, "entry", f"lacks {', '.join(missing)}")
    if entry["schema"] != SCHEMA:
        raise _fail(source, "schema", f"must be {SCHEMA}, not {entry['schema']!r}")
    access = _mapping(entry["access"], source, "access", ACCESS_KEYS)
    kind = _choice(access.get("type"), source, "access.type", ACCESS_TYPES)
    test = _choice(access.get("test"), source, "access.test", ACCESS_TESTS)
    if kind == "account":
        _text(access.get("account"), source, "access.account", ID_PATTERN)
    if test == "login-search" or access.get("login") is not None:
        _text(access.get("login"), source, "access.login", ID_PATTERN)
    if access.get("legacy") is not None:
        _text(access.get("legacy"), source, "access.legacy", ID_PATTERN)
    local = kind == "local"
    for key in (() if local else ("country", "tile")):
        if key not in entry:
            raise _fail(source, "entry", f"lacks {key} (only a local entry may leave it out)")
    country = None if entry.get("country") is None else _text(entry["country"], source, "country", COUNTRY_PATTERN)
    region = None if entry.get("region") is None else _text(entry["region"], source, "region", REGION_PATTERN)
    if region is not None and (country is None or not region.startswith(country + "-")):
        raise _fail(source, "region", f"{region} is not a region of the country {country}")
    classification = _mapping(entry["classification"], source, "classification",
                              ("ground", "vegetation", "exclude", "withheld"))
    ground = _class_list(classification.get("ground"), source, "classification.ground", empty=False)
    exclude = _class_list(classification.get("exclude", []), source, "classification.exclude", empty=True)
    classes: dict[str, Any] = {"ground": ground, "exclude": exclude}
    if "vegetation" in classification:  # else the ASPRS 3, 4 and 5 of lidar.blocks.VEGETATION_CLASSES
        classes["vegetation"] = _class_list(classification["vegetation"], source, "classification.vegetation",
                                            empty=False)
    for first, second in (("ground", "exclude"), ("ground", "vegetation"), ("vegetation", "exclude")):
        both = sorted(set(classes.get(first, ())) & set(classes.get(second, ())))
        if both:
            raise _fail(source, "classification", f"lists classes {both} as {first} and as "
                                                  f"{'excluded' if second == 'exclude' else second}")
    classes["withheld"] = _choice(classification.get("withheld", "drop"), source, "classification.withheld",
                                  WITHHELD)
    tile = _mapping(entry.get("tile") or {}, source, "tile", ("size_m", "naming"))
    size = tile.get("size_m")
    if size is not None and (not isinstance(size, list) or len(size) != 2 or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 for v in size)):
        raise _fail(source, "tile.size_m", f"must be [width, height] in metres, not {size!r}")
    limits = {**LIMITS, **_mapping(entry.get("limits") or {}, source, "limits", tuple(LIMITS))}
    _integer(limits["parallel"], source, "limits.parallel", 1)
    _integer(limits["retries"], source, "limits.retries", 0)
    _number(limits["timeout_s"], source, "limits.timeout_s")
    surveys_raw = entry["surveys"]
    if not isinstance(surveys_raw, list) or not surveys_raw:
        raise _fail(source, "surveys", "must be a list of one survey or more")
    surveys = tuple(_survey(value, source, number) for number, value in enumerate(surveys_raw))
    ids = [survey.id for survey in surveys]
    if len(set(ids)) != len(ids):
        raise _fail(source, "surveys", f"repeat an id: {ids}")
    _check_naming(tile, surveys, source)
    licence = _mapping(entry["licence"], source, "licence", ("name", "url", "attribution"))
    _text(licence.get("name"), source, "licence.name")
    coverage = _text(entry["coverage"], source, "coverage")
    if coverage != FROM_INDEX and not coverage.lower().endswith((".geojson", ".json")):
        raise _fail(source, "coverage", f"must be {FROM_INDEX} or a GeoJSON file, not {coverage!r}")
    example = entry.get("example", False)
    if not isinstance(example, bool):
        raise _fail(source, "example", f"must be true or false, not {example!r}")
    return Provider(
        id=_text(entry["id"], source, "id", ID_PATTERN),
        name=_text(entry["name"], source, "name"),
        priority=_integer(entry["priority"], source, "priority"),
        verified=_verified(entry["verified"], source),
        coverage=coverage,
        access=access,
        crs=_text(entry["crs"], source, "crs", EPSG_PATTERN),
        grid_crs=_text(entry["grid_crs"], source, "grid_crs", EPSG_PATTERN),
        format=_choice(entry["format"], source, "format", FORMATS),
        classification=classes,
        year_from=_choice(entry["year_from"], source, "year_from", YEAR_FROM),
        surveys=surveys,
        licence=licence,
        path=Path(source),
        origin=origin,
        country=country,
        region=region,
        vertical=None if entry.get("vertical") is None else _text(entry["vertical"], source, "vertical",
                                                                    EPSG_PATTERN),
        tile=tile,
        limits=limits,
        points_per_m2=None if entry.get("points_per_m2") is None else _number(entry["points_per_m2"], source,
                                                                              "points_per_m2"),
        bytes_per_km2=None if entry.get("bytes_per_km2") is None else _number(entry["bytes_per_km2"], source,
                                                                              "bytes_per_km2", measure=True),
        notes=str(entry.get("notes") or ""),
        replaces=None if entry.get("replaces") is None else _text(entry["replaces"], source, "replaces", ID_PATTERN),
        min_returns=None if entry.get("min_returns") is None else _integer(entry["min_returns"], source,
                                                                           "min_returns", 1),
        example=example,
    )


def read_entry(path: str | Path, *, origin: str = "shipped") -> Provider:
    """The checked entry of one YAML file (ConfigError when it cannot be read or is not a valid entry)."""
    import yaml  # noqa: PLC0415

    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"provider entry {path} cannot be read: {exc}") from exc
    return parse_entry(raw, path, origin=origin)


def shipped_folder() -> Path:
    """The folder of the entries shipped with the package."""
    return Path(__file__).resolve().parents[1] / FOLDER


def user_folder(workspace: str | Path) -> Path:
    """``<workspace>/providers``: the user's own entries, local point clouds among them."""
    return Path(workspace) / FOLDER


def entry_files(folder: Path) -> list[Path]:
    """The entry files of a folder, sorted; none when the folder does not exist."""
    if not folder.is_dir():
        return []
    return sorted(path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in SUFFIXES)


def _check_files(provider: Provider) -> None:
    """The files an entry names exist: its coverage, and the tile list or footprints of a local index."""
    if provider.coverage != FROM_INDEX and not provider.resolve(provider.coverage).is_file():
        raise ConfigError(f"provider entry {provider.path}: coverage file {provider.resolve(provider.coverage)} "
                          "not found")
    for survey in provider.surveys:
        name = {"folder": "tiles", "template": "tiles"}.get(survey.kind)
        if name is None and survey.kind == "file" and "://" not in str(survey.index["url"]):
            name = "url"
        if name is not None and not provider.resolve(str(survey.index[name])).is_file():
            raise ConfigError(f"provider entry {provider.path}: survey {survey.id} names "
                              f"{provider.resolve(str(survey.index[name]))}, which does not exist")


def load_providers(workspace: str | Path | None = None) -> list[Provider]:
    """The shipped entries and those of ``<workspace>/providers``, checked, highest priority first.

    A user entry with a shipped id needs ``replaces: <id>``, which drops the
    shipped entry; ``replaces`` may also name another shipped id. Two entries
    with one id, a worked example (``example: true``) and a file an entry
    names that does not exist are ConfigErrors naming the file.
    """
    shipped: dict[str, Provider] = {}
    for path in entry_files(shipped_folder()):
        provider = read_entry(path)
        if provider.id in shipped:
            raise ConfigError(f"two shipped provider entries have the id {provider.id}: "
                              f"{shipped[provider.id].path.name} and {path.name}")
        shipped[provider.id] = provider
    user: dict[str, Provider] = {}
    for path in entry_files(user_folder(workspace)) if workspace is not None else []:
        provider = read_entry(path, origin="user")
        if provider.example:
            raise ConfigError(f"{path} is a worked example (example: true) whose endpoints are not verified: "
                              "check them, then remove the line `example: true`, or remove the file")
        if provider.id in user:
            raise ConfigError(f"two provider entries have the id {provider.id}: {user[provider.id].path} and {path}")
        if provider.id in shipped and provider.replaces != provider.id:
            raise ConfigError(f"{path}: {provider.id} is the id of a shipped provider; give the entry another id, "
                              f"or add `replaces: {provider.id}` to use it in place of the shipped one")
        if provider.replaces is not None and provider.replaces not in shipped:
            raise ConfigError(f"{path}: replaces {provider.replaces}, which is not a shipped provider "
                              f"({', '.join(sorted(shipped))})")
        user[provider.id] = provider
    for provider in user.values():
        if provider.replaces is not None:
            shipped.pop(provider.replaces, None)
    found = [*shipped.values(), *user.values()]
    for provider in found:
        _check_files(provider)
    return sorted(found, key=lambda provider: (-provider.priority, provider.id))


def configured_providers() -> list[Provider]:
    """The providers of the workspace of the user settings (the shipped ones when no workspace is set)."""
    from ..base.settings import load_run_settings  # noqa: PLC0415

    return load_providers(load_run_settings().workspace)


def find_provider(providers: Iterable[Provider], provider_id: str) -> Provider:
    """The provider with this id (ConfigError listing the ids when there is none)."""
    listed = list(providers)
    for provider in listed:
        if provider.id == provider_id:
            return provider
    raise ConfigError(f"no provider {provider_id!r}; the providers: {', '.join(p.id for p in listed) or 'none'}")


def licence_text(name: object, missing: str = "not recorded") -> str:
    """A licence name as a sheet or a message shows it, without the entries' mark ``[tbv]``.

    ``"[tbv]"`` becomes "to be confirmed with the provider", ``"CC BY 4.0 [tbv]"``
    "CC BY 4.0 (to be confirmed with the provider)"; no name gives ``missing``.
    """
    text = str(name or "").strip()
    if TO_BE_VERIFIED not in text:
        return text or missing
    rest = " ".join(text.replace(TO_BE_VERIFIED, " ").split())
    return f"{rest} ({UNCONFIRMED})" if rest else UNCONFIRMED


__all__ = [
    "ACCESS_TESTS",
    "ACCESS_TYPES",
    "FOLDER",
    "FORMATS",
    "FROM_INDEX",
    "INDEX_KEYS",
    "INDEX_KINDS",
    "LATEST",
    "LIMITS",
    "LOCAL_PRIORITY",
    "MEASURE",
    "SCHEMA",
    "TO_BE_VERIFIED",
    "UNCONFIRMED",
    "YEAR_FROM",
    "Provider",
    "Survey",
    "configured_providers",
    "entry_files",
    "find_provider",
    "licence_text",
    "load_providers",
    "parse_entry",
    "read_entry",
    "shipped_folder",
    "user_folder",
]
