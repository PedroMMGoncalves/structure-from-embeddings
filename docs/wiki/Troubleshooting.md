# Messages and their fixes

[User guide](Home.md) · previous: [How good the maps are](Map-quality.md) · next: [Frequent questions](Frequent-questions.md)

| Message or symptom | Cause and fix |
| --- | --- |
| "Allow this toolbox code to run?" when the toolbox is opened | ArcGIS Pro asks before it runs the code of any Python toolbox. Answer Yes for this toolbox. |
| "Run 0.1 Check Settings first." | No tool runs before 0.1 has saved the environment and the workspace. Run 0.1; run it again after an install or an update. |
| A dialog says a list is more than 7 days old | The lists of years, providers, landscapes and models come from caches that 0.1 writes. Run 0.1 again. |
| "no workspace is set" (an error row of the check) | Run `sfe config set --workspace <folder>`, or tool 0.1. |
| "the workspace is synced: caches and products will be uploaded" | The workspace lies in OneDrive, Dropbox, Google Drive or iCloud. Choose a workspace outside it. |
| "no thread cap set" | Set the threads per process: `sfe config set --threads 1` on a shared machine. |
| "No account for pt-dgt: run 0.2 Manage Accounts" | The provider needs an account. Save and test it ([First configuration](Configuration.md)). |
| "pt-dgt refused the login (HTTP 401)" | The user name or password is wrong. Check the account on the provider's portal and save it again. |
| "pt-dgt did not answer" | Check the network or the proxy, then test the account again. |
| "... GB to download is above the 20 GB budget" | The build would download more than the cap. Build fewer landscapes at a time, raise `--max-download-gb`, or allow it (`--allow-above-budget`, the Allow tick of tool 1.4). |
| "Disk: ... GB needed on ..., ... GB free above the reserve of ... GB" | Free space, lower the reserve in the settings, or choose a workspace on another drive. |
| "No tile of {provider} covers {name}" | The landscape lies where the provider's survey has no tile. Move the polygon, or check the plan of 1.1. |
| "No survey covers a full square of 2 km" | No proposed square fits inside one survey. Use a smaller side, or a larger study area. |
| A landscape is skipped with a warning about its year | The LiDAR year has no embeddings. Only landscapes flown in an embedding year can train (`sfe data years`). |
| Tiles that failed are named and the command exits with code 3 | A transfer failed after its retries. Run the command again: the files already there are skipped and the failed tiles are tried again. |
| A command exits with code 2 and names an extra | An optional package is missing. Install the extra named ([Requirements and installation](Installation.md)). |
| A command exits with code 4 before a map is read | The memory of one tile (about 2.3 GB) or the disk is not available. Free memory or disk and run again. |
| Model fits take very long on a shared machine | The numeric libraries use more threads than the machine can give. Set the threads to 1 ([First configuration](Configuration.md)). |
| A sheet fails after tool 3.3 finished the maps | The maps are finished. Run 3.5 Draw Map Sheet on the hazard raster. |
