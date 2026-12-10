# Frequent questions

[User guide](Home.md) · previous: [Messages and their fixes](Troubleshooting.md) · next: [Glossary](Glossary.md)

**Does the study area need LiDAR?** No. LiDAR is needed for the landscapes
the model learns from. A share of the study area that no provider covers is
a warning in the plan, not an error.

**How many landscapes are needed?** At least 3 for a model to be tested, 8
or more for a test with useful ranges; 12 is the default of the proposal.
A first try with a few squares shows the whole path before a larger build.

**Which years can be mapped?** The embedding years, listed by
`sfe data years`. A year outside them is refused.

**How is a cancelled run resumed?** Run the same tool or command again with
the same values. Built landscapes are kept, gridded blocks are reused, a
stopped download resumes, and a map resumes at the tiles it had not done
(on the command line, with `--run-dir`). In the toolbox, allowing
geoprocessing to overwrite outputs starts again instead; in 1.4 a rerun
always resumes, and a landscape is rebuilt by deleting its folder.

**Can the downloaded point clouds be kept?** Yes: `--keep-point-clouds` of
the build, or the setting of `sfe config set`. By default they are deleted
once their landscape is gridded; the products extracted from them are kept
in every case. Local point clouds are never deleted.

**Can a model be reused for other areas and years?** Yes. A model folder is
trained once and given to any number of maps with `--model-file`. Its test
describes landscapes like its training landscapes ([How good the maps are](Map-quality.md)).

**Why is group 4 rare or absent on the map?** The closed and low stands of
group 4 are rare in the research landscapes and are the group found least well ([How good the maps are](Map-quality.md)). Absence of group 4 on a map is not evidence of its absence on the
ground.

**Where is the log of a toolbox run?** In `<output>_run` beside the output:
`run.log`, the request, the JSON result of each command and `summary.json`.

**Is the model of the toolbox the model of the documented results?** No. The
toolbox trains one of the families of `sfe map models` on the embeddings of
the flight year. The retained model of the research also reads the earlier
years and context, and is fitted by research commands only
([How good the maps are](Map-quality.md)).

**Is the hazard map a fire risk map?** No. It classifies the potential of
the vegetation structure under one fire scenario. It holds no ignition, no
weather and no values at risk, and it is not an official map
([SCIENTIFIC_LIMITS.md](../SCIENTIFIC_LIMITS.md)).
