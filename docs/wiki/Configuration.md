# First configuration

[User guide](Home.md) · previous: [Requirements and installation](Installation.md) · next: [A first map in ArcGIS Pro](ArcGIS-Pro-route.md)

## Settings and the workspace

The run settings are saved once and read by every command:

```bash
sfe config set --workspace D:/sfe-workspace --threads 1 --device auto --disk-reserve-gb 20
sfe config check
```

The workspace is made when missing. The disk reserve (20 GB by default) is
space kept free: work that would use it is refused. Downloaded point clouds
are not kept after a build unless `--keep-point-clouds` is given.

`sfe config set` changes only the options given. `sfe config check` prints
one row per fact of the machine (Python, the package, the extras, torch and
the GPU, the family `auto` picks, the workspace, free disk, synced folder,
threads, the LiDAR providers and the state of their accounts). Each row is
OK, a warning or an error with its fix; the command exits with code 2 when a
row is an error. `--online` adds one request per embedding source and per
provider index, and downloads nothing.

In ArcGIS Pro, tool **0.1 Check Settings** runs both commands.

## Threads

On a machine shared with other work, set the threads to 1. Without a cap,
the check warns ("no thread cap set"). The root option `--threads` sets the
threads of one command and goes before the group:

```bash
sfe --threads 1 map train ...
```

## Accounts of providers

Some providers need an account, others none. Of the shipped entries, the
Portuguese national survey (`pt-dgt`) needs an account of its data portal;
the Spanish regional surveys need none. `sfe data providers list` shows
every entry, and `sfe config accounts list` the state of each account.

1. Create the account on the provider's portal.
2. Save it. The password is read from a hidden prompt (or from the
   environment variable `SFE_SECRET`); it is never printed, logged or
   written to a run folder:

   ```bash
   sfe config accounts set pt-dgt --user USER_NAME
   ```

3. Test it. The test makes one request (the login and a search for one
   item) and downloads nothing:

   ```bash
   sfe config accounts test pt-dgt
   ```

The account is kept in the user profile, outside the workspace and the
project, with the password encrypted for the current Windows user. On other
systems the account is given in environment variables instead
(`SFE_<ID>_USER` and `SFE_<ID>_PASSWORD`, for example `SFE_PT_DGT_USER`). In
ArcGIS Pro, tool **0.2 Manage Accounts** does the same with the action
**Save and test**.

Credentials are never stored in the repository or in the workspace. The
files, the precedence and the separate `credentials.toml` of the research
downloads are described in [CONFIGURATION.md](../CONFIGURATION.md).
