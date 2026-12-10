# Requirements and installation

[User guide](Home.md) · previous: [The structural fire hazard groups](Hazard-groups.md) · next: [First configuration](Configuration.md)

## What is needed

- Python 3.11 or newer for the core package; 3.12 or newer for the TESSERA
  embeddings. The installer of the toolbox uses Python 3.13, the version of
  the lock file.
- For the toolbox: ArcGIS Pro 3.x on Windows and a project with a map.
- A network connection for the LiDAR downloads and for reading the
  embeddings.
- A drive outside a synced folder (OneDrive, Dropbox, Google Drive, iCloud)
  for the workspace. The check of the machine warns when the workspace is
  synced, because caches and products would be uploaded.
- A GPU is optional. With a CUDA device and torch, the family `auto` picks a
  network; without one it picks gradient-boosted trees on the CPU.

Disk, as stated in the [quick start](../TOOLBOX_QUICKSTART.md):

| Item | Room |
| --- | --- |
| The Python environment | a few GB |
| A landscape while it is built | 0.3 to 1 GB per km² (the point-cloud tiles it touches, deleted once gridded unless kept) |
| A built landscape | about 8.5 MB per km² (its table and the products extracted from its point clouds, always kept) |
| Maps | about 0.5 MB per km² |

A map is made one tile of 10 km at a time; each tile needs about 2.3 GB of
memory, whatever the size of the study area.

## Route for Windows and ArcGIS Pro

The script `scripts/install.ps1` makes the package's own Python environment
with [uv](https://docs.astral.sh/uv/), which must be installed first. The
Python of ArcGIS Pro is never changed.

1. Open PowerShell in the repository folder.
2. Run the installer:

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\install.ps1
   ```

   Add `-Device cuda` for an NVIDIA GPU. `-Target` chooses another folder
   and `-DryRun` prints the commands without running them.
3. The script creates `%LOCALAPPDATA%\structure-from-embeddings\venv` with
   Python 3.13, installs torch (one pinned version, the CPU or the CUDA
   build), the pinned dependencies of `requirements-lock.txt` (every model
   family, XGBoost and TabM among them) and the package, checks that the
   package starts and prints the path of its `python.exe`.
4. In ArcGIS Pro: Catalog pane, Toolboxes, Add Toolbox, and choose
   `shells\arcgis\structure-from-embeddings.pyt`. Keep the folder
   `shells\arcgis` together: the toolbox imports the files beside it.

Running the installer again updates the same environment.

## Route for plain Python

From the repository folder, in an environment of Python 3.12 or newer:

```bash
python -m pip install -e ".[all]"
sfe version
```

The extra `all` installs what the full workflow needs (rasters and vectors,
point clouds, downloads, figures, both embedding sources). The network model
families need torch, which is the separate extra `nn`; for a GPU, install
the CUDA build of torch from download.pytorch.org. The table of extras is in
the [README](../../README.md#install). A command that needs a missing package
stops with exit code 2 and names the extra to install.

The command is `sfe`. Where the script is not on the path,
`python -m structure_from_embeddings.cli` is the same program.
