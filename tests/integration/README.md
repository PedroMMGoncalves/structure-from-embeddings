# Integration tests

These tests talk to real services and are **not** run by default.

```powershell
$env:SFE_RUN_LIVE = "1"
pytest -m integration
```

- `test_live_dgt.py` authenticates to the DGT CDD and performs a STAC search for
  a tiny bbox. It does **not** download tiles.
- Credentials come from `sfe config init` (user profile, recommended),
  `config/local/credentials.toml`, or the environment.
- If credentials are missing, the test skips; it never prints a password.
- No test writes credentials to disk or to the repository.

CI never runs these tests: no job of `.github/workflows/ci.yml` sets
`SFE_RUN_LIVE`, and the workflow reads no secret, so a pull request (from a
fork or not) cannot reach an account. They are run by hand, on a machine
that holds the accounts.

- `test_live_providers.py` lists the tiles of one small box of each shipped
  LiDAR provider and asks for one header (pt-dgt: the first kilobyte).
- `test_live_embeddings.py` reads a 200 m box near Caramulo for 2024 from
  AlphaEarth (64 bands, values in [-1, 1]) and from the pinned TESSERA store
  (128 bands), and counts the AlphaEarth COGs of each year 2017-2025 in UTM
  zone 29N. Both sources are public; no account is needed.
