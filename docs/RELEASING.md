# Releasing

A release is a tag `v<version>` on `master`. The tag starts
`.github/workflows/release.yml`, which builds the wheel and the sdist,
checks them, installs the wheel in a clean environment, runs the command
and the unit tests against the installed package, and attaches both files
to a GitHub release. The steps below can also be run by hand, which is how
they are checked while the CI of the repository does not run.

## Checklist

1. **Version.** The one place it is written is `__version__` in
   `src/structure_from_embeddings/__init__.py` (hatchling reads it);
   `CITATION.cff` repeats it (`tests/test_governance.py`,
   `tests/test_release.py`).
2. **Changelog.** The section of the version in `CHANGELOG.md` gets its
   date instead of "unreleased".
3. **Checks on the release commit.**

   ```bash
   python -m ruff check src tests scripts
   python -m mypy
   python -m pytest -q -m "not integration"
   SFE_RUN_LIVE=1 python -m pytest -q tests/integration   # with the accounts of tests/integration/README.md
   ```

4. **Build and check the distributions.**

   ```bash
   python -m build
   python scripts/check_release.py dist --tag v<version>
   ```

   The check fails when a version differs (package, wheel, sdist,
   `CITATION.cff`, tag), when the wheel lacks `LICENSE` or `NOTICE` (the
   DGT client is a port under the GPL; `NOTICE` keeps its attribution), holds
   anything but the package or is larger than 5 MB, and when the sdist
   holds a file of the ignored `outputs` folder.

5. **Clean install.** In a new virtual environment, outside the checkout:

   ```bash
   python -m venv clean
   clean/bin/python -m pip install "dist/structure_from_embeddings-<version>-py3-none-any.whl[dev,all]"
   clean/bin/sfe --help
   SFE_CONFIG_DIR="$PWD/config" clean/bin/sfe config init
   ```

   Then, from the root of the checkout, the unit tests against the installed
   package (a non-editable install does not put `src` on the path):

   ```bash
   clean/bin/python -c "import structure_from_embeddings as p; print(p.__file__)"   # in site-packages
   clean/bin/python -m pytest -q -m "not integration"
   ```

6. **Tag.** `git tag -a v<version> -m "structure-from-embeddings <version>"`
   and `git push origin v<version>`; the workflow makes the GitHub release.
   Without the workflow: `gh release create v<version> dist/* --notes "See CHANGELOG.md."`.
7. **DOI.** With the repository linked to Zenodo, the GitHub release is
   archived and given a DOI. `CITATION.cff` then gets `doi:` and
   `date-released:`, in a commit after the tag.
8. **User guide.** `python scripts/publish_wiki.py <folder of the wiki repository>`,
   then commit and push there.
