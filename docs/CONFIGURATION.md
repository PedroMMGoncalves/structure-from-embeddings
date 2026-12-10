# Configuration

`sfe` reads settings and credentials from two layers:

| Layer | Path | Contains |
| --- | --- | --- |
| User | `%APPDATA%\structure-from-embeddings\` (Windows) or `$XDG_CONFIG_HOME/structure-from-embeddings/` (Linux/macOS, `~/.config/...` when the variable is unset) | `settings.toml`, `credentials.toml` |
| Project-local | `<project>/config/local/` | `settings.toml`, `credentials.toml` (gitignored) |

The project root is `SFE_PROJECT` when it is set, else the current working
directory. `SFE_CONFIG_DIR` replaces the user folder.

Credentials live in two places, for two kinds of work. The **provider
accounts** (one per LiDAR provider that needs one, the password encrypted
for your Windows user; "Provider accounts" below) serve the toolbox and the
product commands that download from a provider; tool 0.2 Manage Accounts
writes them. **`credentials.toml`** ("Credentials" below) serves the
research builds and downloads (`sfe data build` of the research registries,
`sfe data download-dgt`). A DGT account kept in `credentials.toml` is
imported into the provider accounts at its first use, once, so that it is
stored in one place from then on.

## Write the templates: `sfe config init`

```powershell
sfe config init                 # the user folder (recommended: outside the git checkout)
sfe config init --scope local   # <project>/config/local/, for one project
```

Each writes `settings.toml` and `credentials.toml` and names them. An
existing file is kept unless `--force` is given; `--project-root` chooses
the project of `--scope local`. On Linux and macOS the credentials file gets
mode `0600`.

## Settings: the `[paths]` table

`settings.toml` holds one table, `[paths]`:

| Key | Default | Used for |
| --- | --- | --- |
| `data` | `data` | the default `--data-root` of every command that reads landscape data |
| `outputs` | `outputs` | the root of the default outputs: `sfe evaluate structure` writes to `<outputs>/evaluation`, `evaluate update` to `<outputs>/update`, `evaluate hazard` to `<outputs>/hazard`, and likewise `trajectory`, `spatial`, `attribution` and `fuels`; `sfe figures` writes to `<outputs>/figures` |
| `temp` | unset | `JOBLIB_TEMP_FOLDER`, where parallel model fits spill their training tables (several GB at a time), unless that variable is already set; unset, the system temporary folder is used |

Relative `data` and `outputs` resolve against the project root; `temp` is
used as written. The paths are read when a command runs, not when the CLI is
imported, so `SFE_PROJECT` and the settings files of the folder a command
runs in apply; an unreadable settings file stops a command that needs one of
these paths with exit 2. An option given on the command line (`--data-root`,
`--output`) always wins.

Settings are merged key by key: defaults, then the user `settings.toml`,
then the project-local `settings.toml`.

## Settings: the `[hazard_heads]` table

The research battery of hazard heads (`sfe evaluate hazard-heads prepare`,
[HAZARD.md](HAZARD.md#hazard-heads-rerunning-the-tables)) reads its
landscapes from several folders, set here rather than in the code:

```toml
[hazard_heads]
data_roots = ["/data/landscapes", "/more/landscapes"]  # built landscapes, searched in order
reference_root = "/data/reference"   # <name>/reference_40m.parquet and <name>/burned_40m.csv
yearly_root = ["/data/yearly", "/more/yearly"]  # <name>/embeddings_10m_<year>.npz, searched in order
base_folders = ["/fast/ssd/hazard_heads", "/big/disk/hazard_heads"]  # base files kept outside the work folder
```

| Key | Default | Used for |
| --- | --- | --- |
| `data_roots` | `[paths.data]` | the folders of built landscapes, searched in order for each landscape |
| `reference_root` | the first data root | the land-cover reference and burned shares of each landscape (one folder or a list, searched in order for each landscape; new tables go to the first) |
| `yearly_root` | unset | the folders of the yearly 10 m embeddings (one or a list; a landscape's folder is taken from the first that holds it, and `yearly-embeddings` writes into the first): the trajectory, sequence and transfer steps |
| `base_folders` | unset | folders searched in order, after the work folder, for a base file (`b_emb.npy`, `c_meta.parquet`, ...); the first that holds a file is read |

The fits of the temporal head read their base in random chunks: a base read
from a USB hard disk took about 18 minutes per epoch of `ct_temporal`, so
the fastest disk comes first in `base_folders` (a solid-state copy of the
bases being fitted), and the canonical copy on the large disk after it.

Relative paths resolve against the project root. The options
`--data-root`, `--reference-root` and `--yearly-root` of the command replace
the keys; a folder that does not exist stops the command with exit 2,
naming it. `sfe figures map-sheet --predictions` reads the landscape it
draws from the same roots.

## Settings: the `[figures]` table

The locator of the map sheet of a landscape (`sfe figures map-sheet
--predictions`, `sfe figures hazard-maps`,
[HAZARD.md](HAZARD.md#the-map-sheet-of-a-test-landscape)) draws country
outlines from a vector file:

```toml
[figures]
basemap = "/data/basemaps/ne_10m_admin_0_countries.zip"  # any file geopandas reads
```

| Key | Default | Used for |
| --- | --- | --- |
| `basemap` | unset | the outlines of the locator; unset, the locator shows the landscapes only |

A relative path resolves against the project root; `--basemap` replaces the
key, and a file that does not exist stops the command (exit 2 for the
setting, exit 3 for the option).

The `[grid]` and `[dgt]` tables of earlier templates (`grid.crs`,
`grid.resolution_m`, `dgt.collections`) were removed in 0.3.0: no command
read them. The grid is 40 m in the landscape CRS, and `sfe data download-dgt`
takes its collections from `--collections`. Settings files that still hold
those tables load without error; the tables are ignored.

## Run settings: `sfe config set` and `sfe config check`

```powershell
sfe config set --workspace E:\sfe --threads 1 --device auto --disk-reserve-gb 20 --no-keep-point-clouds
sfe config check                # add --online for one request per embedding source
```

`sfe config set` writes the options given into the user `settings.toml`
and keeps every other line, comments included; the workspace is made when
missing and must be writable. Toolbox tool 0.1 runs both commands.

| Key | Default | Used for |
| --- | --- | --- |
| `paths.workspace` | unset | caches, the list caches of the toolbox dialogs (`cache/lists`), your LiDAR provider entries and local point clouds (`providers`, [PROVIDERS.md](PROVIDERS.md)), plans, landscapes, models and run folders |
| `run.threads` | unset | the thread cap of every numeric library when neither `--threads` nor the environment sets one |
| `run.device` | `auto` | `auto`, `cpu` or `cuda` |
| `run.disk_reserve_gb` | `20` | disk space kept free: work that would use it is refused |
| `run.keep_point_clouds` | `false` | keep downloaded point clouds after a build |

`sfe config check` prints one row per fact (Python; package and toolbox
contract; the extras; torch, CUDA and the GPU; the family `auto` will pick;
workspace, free disk and synced folder; threads; the LiDAR providers), each
OK, a warning or an error with its fix, and exits 2 when a row is an error
(a provider entry that cannot be read is one). `--json-out` writes
the rows as the `items` of a JSON result.

## Run folders: `--run-dir`, `--progress`, `--threads`

The root options go before the group (`sfe --run-dir out/lousa_run map
predict ...`). `--run-dir` gives the command a folder with `run.lock` (one
process at a time; the lock of a process that is gone is taken over, also
when its PID now belongs to a process that started later),
`progress.jsonl` (every event), `request.json` (the stamps of each resumable
command: its values and the sha256 of its inputs, of every file of a
shapefile: `.shp`, `.shx`, `.dbf`, `.prj`, `.cpg`) and `state/` (the
finished units). The same command run again with the same values keeps what is
finished; other values are refused, naming them (exit 2), while a finished
unit exists; `--force` starts again. A file `cancel.request` in the folder
stops the command at its next safe point, or within 5 s, with exit 5.
`--progress events` also prints each event on stdout as `@@sfe {json}`, with
a heartbeat at least every 15 s, for the toolbox. `--threads N` sets every
numeric library to N threads.

## Credentials

DGT downloads need an account on the DGT data portal (CDD). Fill only the
`[dgt]` section of `credentials.toml`:

```toml
[dgt]
username = "your-cdd-user@example.org"
password = "your-cdd-password"
```

Precedence for credentials:

1. the environment variables `DGT_CDD_USERNAME` / `DGT_CDD_PASSWORD` (best
   for CI and shared machines);
2. `<project>/config/local/credentials.toml`;
3. the user `credentials.toml`.

```powershell
$env:DGT_CDD_USERNAME = "..."
$env:DGT_CDD_PASSWORD = "..."
```

Credentials are read when a research download authenticates (`sfe data
download-dgt`) and by `sfe config show`; the provider accounts below import
the `[dgt]` entry once.

## Provider accounts: `sfe config accounts`

The tools of version 1 keep one account per LiDAR provider that needs one
(toolbox tool 0.2 Manage Accounts runs the same commands):

```powershell
$env:SFE_SECRET = "..."                       # or leave it unset to be asked, hidden
sfe config accounts set pt-dgt --user your-cdd-user@example.org
sfe config accounts test pt-dgt               # the login and a search for one item; nothing is downloaded
sfe config accounts list                      # the state of every provider's account; no request
sfe config accounts remove pt-dgt
```

| Item | Rule |
| --- | --- |
| File | `%LOCALAPPDATA%\structure-from-embeddings\accounts.ini`; `SFE_ACCOUNTS` moves it. Refused in the workspace, a project folder (`SFE_PROJECT`, a folder with an `.aprx`), a git repository or a synced folder |
| Content | one section per provider account (`access.account` of the entry): `user = ...`, `password = dpapi:<base64>`; a `token` or `key` field is encrypted too; your comments stay; a test adds `result`, `detail` and `tested` |
| Encryption | Windows DPAPI for the current user, with a fixed application entropy: only you, on this machine, can read the password back. Other systems have no DPAPI: give the account in the environment variables instead |
| Environment | `SFE_<ID>_USER` and `SFE_<ID>_PASSWORD` (the id in upper case, `-` as `_`, e.g. `SFE_PT_DGT_USER`) win over the file |
| Old credentials | for pt-dgt, `DGT_CDD_USERNAME` / `DGT_CDD_PASSWORD` still count, and the `[dgt]` table of a `credentials.toml` above is imported and encrypted at its first use, once; the old file stays (remove its password yourself) |
| States | no account needed, missing, saved but not tested, accepted, refused (with the HTTP code), unreachable (with the error); `sfe config check` shows them for every provider that needs an account |
| Secrets | `set` reads the password from `SFE_SECRET` (and removes it from its own environment) or from a hidden prompt; it is never printed, logged or written to `--json-out` or a run folder |

`sfe config accounts test` exits 2 when the account is missing and 3 when the
provider refuses it ("pt-dgt refused the login (HTTP 401): check the account
at https://cdd.dgterritorio.gov.pt") or does not answer ("pt-dgt did not
answer: check the network or proxy").

## Inspect: `sfe config show`

```powershell
sfe config show
```

prints, as JSON, the project root (`--project-root` or the default above),
the two configuration folders, the merged settings and the credential source;
the password is always `***`.

## Names from before 0.3.0

The package was called `fuelgeofm` before 0.3.0. When the new names are
absent, the old ones are still read, with a deprecation warning, so that
stored settings and credentials keep working:

| Now | Read when it is absent |
| --- | --- |
| `SFE_PROJECT` | `FUELGEOFM_PROJECT` |
| `SFE_CONFIG_DIR` | `FUELGEOFM_CONFIG_DIR` |
| user folder `structure-from-embeddings` | user folder `fuelgeofm` (beside it; new files are always written to the new folder) |

## Rules

- Never commit `credentials.toml`, `config/local/`, `.env` or a filled example.
- The repository contains only `config/credentials.example.toml` (placeholders).
- The user-level file is outside OneDrive/git by default on Windows
  (`%APPDATA%`), which is safer than a project folder.
- For a shared machine, use environment variables or a secret manager.
