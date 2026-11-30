# Input dataset ingestion

This guide covers how to ingest and process input datasets for the Open Climate Risk (OCR) project using the unified CLI infrastructure.

## Overview

The input dataset infrastructure provides a consistent interface for ingesting tensor (raster/Icechunk) datasets. Buildings and region boundaries are built by `ocr.buildings` and `ocr.regions`.

## Quick start

### Discovery

List all available datasets:

```bash
pixi run ocr-ingest list-datasets
```

### Processing

Process a dataset (always dry run first to preview):

```bash
# Preview operations (recommended first step)
pixi run ocr-ingest run-all scott-et-al-2024 --dry-run

# Execute the full pipeline
pixi run ocr-ingest run-all scott-et-al-2024

# Use Coiled for distributed processing
pixi run ocr-ingest run-all scott-et-al-2024 --use-coiled
```

## Available datasets

Our processed input dataset have been transfered to a public AWS bucket in `us-west-2` hosted by the [Source Cooperative](https://radiant.earth/blog/2023/10/what-is-source-cooperative/) project.

### Tensor datasets (raster/Icechunk)

#### scott-et-al-2024

**USFS Wildfire Risk to Communities (2nd Edition)**

- **RDS ID**: RDS-2020-0016-02
- **Version**: 2024-V2
- **Source**: [USFS Research Data Archive](https://www.fs.usda.gov/rds/archive/catalog/RDS-2020-0016-2)
- **Resolution**: 30m (EPSG:4326), native 270m (EPSG:5070)
- **Coverage**: CONUS
- **Variables**: BP (Burn Probability), CRPS (Conditional Risk to Potential Structures), CFL (Conditional Flame Length), Exposure, FLEP4, FLEP8, RPS (Relative Proportion Spread), WHP (Wildfire Hazard Potential)

**Pipeline**:

1. Download 8 TIFF files from USFS Box (one per variable)
2. Merge TIFFs into Icechunk store (EPSG:5070, native resolution)
3. Reproject to EPSG:4326 at 30m resolution

**Usage**:

```bash
# Full pipeline
pixi run ocr-ingest run-all scott-et-al-2024 --dry-run
pixi run ocr-ingest run-all scott-et-al-2024 --use-coiled

# Individual steps
pixi run ocr-ingest download scott-et-al-2024
pixi run ocr-ingest process scott-et-al-2024 --use-coiled
```

:::{note}
`download` caches the TIFFs in the system temp dir of the machine running `ocr-ingest`. On a Coiled VM (`coiled run`), pass `--env TMPDIR=/scratch` so they land on the VM disk, not the small overlay `/tmp`.
:::

**Outputs**:

- Raw TIFFs: `s3://us-west-2.opendata.source.coop/carbonplan/carbonplan-ocr/input/fire-risk/tensor/USFS/RDS-2020-0016-02/input_tif/`
- Native Icechunk: `s3://us-west-2.opendata.source.coop/carbonplan/carbonplan-ocr/input/fire-risk/tensor/USFS/RDS-2020-0016-02_all_vars_merge_icechunk/`
- Reprojected: `s3://us-west-2.opendata.source.coop/carbonplan/carbonplan-ocr/input/fire-risk/tensor/USFS/scott-et-al-2024-30m-4326.icechunk/`

---

#### riley-et-al-2025

**USFS Probabilistic Wildfire Risk - 2011 & 2047 climate runs**

- **RDS ID**: RDS-2025-0006
- **Version**: 2025
- **Source**: [USFS Research Data Archive](https://www.fs.usda.gov/rds/archive/catalog/RDS-2025-0006)
- **Resolution**: 30m (EPSG:4326), native 270m (EPSG:5070)
- **Coverage**: CONUS
- **Variables**: Multiple climate scenarios (2011 baseline, 2047 projections)

**Pipeline**:

1. Download TIFF files for both time periods
2. Process and merge into Icechunk stores
3. Reproject to EPSG:4326 at 30m resolution

**Usage**:

```bash
pixi run ocr-ingest run-all riley-et-al-2025 --use-coiled
```

**Outputs**:

- Reprojected: `s3://us-west-2.opendata.source.coop/carbonplan/carbonplan-ocr/input/fire-risk/tensor/USFS/riley-et-al-2025-30m-4326.icechunk/`

---

#### dillon-et-al-2023

**USFS Spatial Datasets of Probabilistic Wildfire Risk Components (270m, 3rd Edition)**

- **RDS ID**: RDS-2016-0034-3
- **Version**: 2023
- **Source**: [USFS Research Data Archive](https://www.fs.usda.gov/rds/archive/catalog/RDS-2016-0034-3)
- **Resolution**: 30m (EPSG:4326), native 270m (EPSG:5070)
- **Coverage**: CONUS
- **Variables**: BP, FLP1-6 (Flame Length Probability levels)

**Pipeline**:

1. Download ZIP archive and extract TIFFs
2. Upload TIFFs to S3 and merge into Icechunk
3. Reproject to EPSG:4326 at 30m resolution

**Usage**:

```bash
pixi run ocr-ingest run-all dillon-et-al-2023 --use-coiled
```

**Outputs**:

- Raw TIFFs: `s3://us-west-2.opendata.source.coop/carbonplan/carbonplan-ocr/input/fire-risk/tensor/USFS/dillon-et-al-2023/raw-input-tiffs/`
- Native Icechunk: `s3://us-west-2.opendata.source.coop/carbonplan/carbonplan-ocr/input/fire-risk/tensor/USFS/dillon-et-al-2023/processed-270m-5070.icechunk/`
- Reprojected: `s3://us-west-2.opendata.source.coop/carbonplan/carbonplan-ocr/input/fire-risk/tensor/USFS/dillon-et-al-2023/processed-30m-4326.icechunk/`

## CLI reference

### Commands

- **`list-datasets`**: Show all available datasets
- **`download <dataset>`**: Download raw source data (tensor datasets only)
- **`process <dataset>`**: Process and upload to S3/Icechunk
- **`run-all <dataset>`**: Complete pipeline (download + process + cleanup)

### Global options

- **`--dry-run`**: Preview operations without executing (recommended before any real run)
- **`--debug`**: Enable debug logging for troubleshooting

### Tensor dataset options

- **`--use-coiled`**: Use Coiled for distributed processing (USFS datasets)

## Configuration

### Environment variables

All settings can be overridden via environment variables:

```bash
# S3 configuration
export OCR_INPUT_DATASET_S3_BUCKET=my-bucket
export OCR_INPUT_DATASET_S3_REGION=us-east-1
export OCR_INPUT_DATASET_BASE_PREFIX=custom/prefix

# Processing options
export OCR_INPUT_DATASET_DEBUG=true

# Temporary storage
export OCR_INPUT_DATASET_TEMP_DIR=/path/to/temp
```

### Configuration class

The `InputDatasetConfig` class (Pydantic model) provides:

- Type validation for all settings
- Automatic environment variable loading (prefix: `OCR_INPUT_DATASET_`)
- Default values for all options
- Case-insensitive environment variable names

## Troubleshooting

### Dry run first

Always test with `--dry-run` before executing:

```bash
ocr-ingest run-all <dataset> --dry-run
```

This previews all operations without making changes.
