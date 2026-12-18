# Data pipeline

Each risk runs as an ordered list of stages: `score`, `pyramid`, `buildings`, `regions`. A risk without a `score` has its store written by its own ETL, run first. Storage is the hand-off: each stage reads what an earlier one wrote. `pyramid` and `buildings` each read only the risk store (`store.icechunk`); `regions` reads the buildings file. A stage runs in process, or as one Coiled batch job with `--coiled`.

Fire runs `score`, `pyramid`, `buildings` and `regions` (`pixi run fire-all`).

Hurricane runs `score`, `pyramid`, `buildings` and `regions` (`pixi run hurricane-all`). Its `score` turns the CHAZ wind hazard maps of Meiler et al. (2026) into expected annual damage through the NA2 impact function of Eberenz et al. (2021), for ERA5 (1981-2019) and the six-GCM median of one scenario and variant (`[kwargs.score]`) in 2041-2060 and 2081-2100, on CONUS at 1/24 degree.

It reads `input/hurricane/meiler-et-al-2026/wind-hazard.icechunk`, which the hurricane input ETL builds from the raw CHAZ netCDFs, one group per metric and representation. The groups all commit to one repo, so they run one after another:

```bash
pixi run hurricane-inputs                                  # copy raw netCDFs, then build all 7 groups into input/
pixi run hurricane-inputs scratch/<you>                    # same, into a scratch store
pixi run hurricane-etl --metric return_periods --overwrite  # rebuild one group (an existing group raises without --overwrite)
```

Raw files already copied from `ocr-explore/CHAZ/` cover everything except the exceedance-intensity raster. To pull missing files from Dryad (`pixi run hurricane-fetch fetch <metric>`), set `DRYAD_TOKEN`. Get one from your Dryad "My account" page: create an API account, then copy a token from that page (valid 10 h).

## Run a deployment

A deployment is one committed TOML file under `runs/<risk>/`:

```bash
ocr run runs/flood/v2.0.0.toml --dry-run      # print the plan, check inputs, run nothing
ocr run runs/flood/v2.0.0.toml                # or: pixi run flood-all
```

```toml
risk = "flood"
version = "v2.0.0"
stages = ["score", "pyramid", "buildings", "regions"]
coiled = true

[kwargs.score]
run = "noaa-200612-202512"

[kwargs.buildings]          # keyword args of the stage's utils, checked before any job starts
point_strategy = "ST_Centroid"

[job.buildings]             # optional coiled.batch.run overrides, over `ocr.cli.JOBS`
vm_type = ["r7g.8xlarge"]
```

## Stage kwargs

`[kwargs.<stage>]` in a run file, or `--kwargs '{"<stage>": {...}}'`, sets keyword args of the stage's utils (`STAGE_KWARGS` in `ocr/stages.py`): score the risk's own (`RiskSpec.score`); pyramid `write_multiscales`, `create_pyramid`; buildings `write_buildings`, `write_buildings_lod`; regions `write_regions`. Names and types are checked before any job starts; a bad name fails and the error lists the valid ones. `--kwargs` on `ocr run` merges key by key over the file's `[kwargs.<stage>]`.

| kwarg | default | meaning |
| --- | --- | --- |
| `score.run` (flood) | `noaa-200612-202512` | FDP refit model run to mosaic |
| `score.hucs` (flood) | all 18 | HUC-2 watersheds, e.g. `["03"]` (a subset, see below) |
| `score.scenario` (hurricane) | `"ssp370"` | CMIP6 scenario (`ssp245`, `ssp370`, `ssp585`) for future periods |
| `score.variant` (hurricane) | `"CRH"` | CHAZ humidity variant (`CRH` or `SD`) |
| `pyramid.levels` | `"auto"` | number of levels, or `"auto"` |
| `pyramid.branch` | `"main"` | icechunk branch to write |
| `buildings.bbox` | CONUS | lon/lat subset (see below) |
| `buildings.point_strategy` | `"ST_Centroid"` | or `"ST_PointOnSurface"` |
| `buildings.memory_limit`, `.workers` | DuckDB's | DuckDB limits for the LOD step |
| `regions.levels` | all | e.g. `["states", "counties"]` |

`[job.<stage>]` takes any `JobConfig` field (`ocr/cli.py`), e.g. `vm_type`, `disk_size`, `env`, `tag`, `spot_policy`, `job_timeout`, over the defaults in `ocr.cli.JOBS`.

## Rerun some stages

Rerun with the same file's settings, using `--stages` and `--kwargs`:

```bash
ocr run runs/flood/v2.0.0.toml --stages regions --kwargs '{"regions": {"levels": ["counties"]}}'
```

Or name everything on the command line:

```bash
ocr stage --version v2.0.0 --coiled flood pyramid
```

`ocr run --help` and `ocr stage --help` list more examples.

- Stages always run in pipeline order, whatever order you give them.
- A failed stage stops the run; later stages don't start. Rerun from it with `--stages`.
- A stage you skip must already have its input in storage, or the run fails before it starts. So must TIGER (`pixi run regions-etl`) for `buildings`, `regions`, and hurricane `score`.
- A stage the risk has no code for also fails before any job starts.
- `--overwrite` deletes a stage's old output first, where that applies (`score`, `pyramid`, `regions`). `buildings` and `regions` replace their files on every run; pass `--overwrite` to `regions` after a smaller run (`bbox`, fewer `levels`) so no old files stay.
- Coiled jobs print their job and cluster id and a `coiled batch logs <cluster id>` command when submitted.
- `--vm TYPE` sets the Coiled VM type for every stage in the run.

## Storage and environment

| variable | meaning |
| --- | --- |
| `OCR_STORAGE_BUCKET`, `OCR_STORAGE_REGION` | S3 bucket and region. Forwarded to Coiled jobs. |
| `OCR_STORAGE_LOCAL_ROOT` | Write under a local directory instead of S3. Not allowed with `--coiled`. |

A run file can set `prefix = "..."`, the output prefix (default `output`; inputs stay under `input/`). The prefix has no env var: it comes from the run file or `ocr stage --prefix`, and Coiled jobs get it as `--prefix`.

Scratch runs: use a prerelease version (`v2.0.0-scratch`, `v0.0.0-nrh`), or a scratch `prefix`. The version must be semver with a leading `v`.

Local smoke run: `OCR_STORAGE_LOCAL_ROOT=~/ocr-data pixi run flood-local` (`runs/flood/local.toml`).

Subset: `hucs` on flood's `score` builds the store from only those watersheds, cropped to them. `bbox` (lon/lat xmin, ymin, xmax, ymax) on `buildings` keeps only buildings inside it, and `regions` then covers only those, with partial stats for regions cut by the box; pair it with `hucs` so buildings outside the watersheds aren't sampled as empty. So a subset never replaces production outputs, `hucs` and `bbox` need a scratch `prefix` or a prerelease version (the run fails before it starts otherwise):

```bash
ocr stage --version v2.0.0-dev --kwargs '{"buildings": {"bbox": [-122.5, 37.7, -122.3, 37.8]}}' flood buildings
```

One watershed end to end on Coiled (South Atlantic-Gulf, buildings around Charleston):

```bash
ocr stage --version v0.0.0-fdp-test --prefix scratch/<you> --coiled \
  --kwargs '{"score": {"hucs": ["03"]}, "buildings": {"bbox": [-80.2, 32.6, -79.8, 33.0]}}' \
  flood score pyramid buildings regions
```

## Fire score

`score` writes the fire store one region of the 30 m grid at a time. With `--coiled` it is one Coiled map job, one VM per region, all regions at once. Each region commits to the store with its `region_id` in the commit metadata, so:

- After the job, the regions missing from the commit history are resubmitted, up to 3 rounds; a round that writes none of its regions stops the run. If any are still missing, the run fails with their ids and `pyramid` doesn't start.
- A rerun writes only the missing regions. `--overwrite` deletes the store first and writes every region; with `region_ids` it raises before deleting anything.
- A run that writes any region first drops the pyramid levels (groups 1..N), so they never go stale over group "0"; rerun `pyramid` after. A rerun with nothing missing keeps them.
- `region_ids` subsets `score` for dev runs (`--kwargs '{"score": {"region_ids": ["y14_x5"]}}'`). `pyramid` still coarsens the full CONUS grid; unwritten regions are NaN.

## How it works

`ocr run` and `ocr stage` (`ocr/cli.py`) run a risk's stages one at a time, in `STAGES` order (`ocr/stages.py`). There is no graph and no scheduler, only a for-loop in `execute()`. Paths are under `<prefix>/<risk>/v<version>/` (prefix default `output`) (`OutputPaths.store`, `.buildings`, `.regions`).

| stage | util | reads | writes |
| --- | --- | --- | --- |
| score | `RiskSpec.score`; fire calls it once per part from `RiskSpec.score_parts` | risk inputs (not checked) | `store.icechunk` group "0" |
| pyramid | `write_multiscales` | `store.icechunk` | `store.icechunk` groups 1..N |
| buildings | `write_buildings` | `store.icechunk` | `vector/buildings.geoparquet` |
| regions | `write_regions` | `vector/buildings.geoparquet` | `vector/regions/` |

The store is written by `score`, or by the risk's own ETL when it has no score. Flood's score (`ocr.risks.flood.refit`) mosaics the per-watershed outputs of the FDP refit (`input-data/tensor/fdp/`) into `fdp`, `fdp_se`, `contribution(driver, y, x)` (int16, packed) and `dominant_driver` (uint8 class codes, the argmax of `contribution`). `dominant_driver` is a derived variable (`RiskSpec.derived`): `pyramid` recomputes it on each level from that level's averaged contributions, and `regions` skips it. `buildings` samples everything, one `contribution_<driver>` column per driver. Score also writes group `point`: the same 13 layers (`fdp`, `fdp_se` and the 11 contributions) at full resolution in one `values(layer, y, x)` array, chunked 13 × 32 × 32 so a map click reads every layer of a cell in one small request. `pyramid --overwrite` drops only the numbered level groups, so `point` survives it. Before anything runs, `preflight()` does the checks listed under [Rerun some stages](#rerun-some-stages), so a bad stage name, kwarg or subset never boots a VM.

Fire `score` is the one map job (`run_score`): `score_parts` plans the regions missing from the store's commit metadata (`region_id`), one task per region (`COILED_BATCH_TASK_INPUT`), all at once. After every task finishes it plans again, up to `SCORE_ROUNDS`, then raises with the missing ids. Only round 1 gets `--overwrite`; tasks never get `--overwrite` or kwargs.

## Change the pipeline

New stage: a function `(spec, out, overwrite, **kw)` in `STAGES` at its place in run order, plus its row in `preflight` if it reads another stage's output. New risk: `Risk` (`ocr/config.py`), a `RISKS` entry and `runs/<risk>/vX.Y.Z.toml`.

`test_run_files_dry_run` dry-runs every `runs/**/*.toml`. After a change, run:

```bash
pixi run -e dev pytest tests/test_cli.py tests/test_stages.py tests/flood/test_refit.py tests/hurricane/
```
