# External dataset onboarding

This folder is for raw third-party datasets before normalization.

## Folder usage
- `Dataset1_Flow/`: place CSV files with flow-level columns (for example: `id.orig_h`, `proto`, `flow_duration`, `traffic`, `is_attack`).
- `Dataset2_Packet/`: place CSV files with packet-level columns (for example: `No.`, `Time`, `Source`, `Destination`, `Protocol`, `Length`, `Info`, `Type`, `Type of attack`).

## Label alignment for current modeling notebook
The notebook currently expects:
- multiclass target: `anomaly.layer`
- binary target: `anomaly.label`

Recommended mapping:
- Dataset 1:
  - `is_attack` -> `anomaly.label` (0/1)
  - `traffic` -> `anomaly.layer` (class name or layer label)
- Dataset 2:
  - `Type of attack` -> `anomaly.layer`
  - derive `anomaly.label`: 0 for normal/benign rows, 1 otherwise

## Important schema note
- You do not need identical columns to run the notebook on one dataset at a time.
- If you merge different datasets into one training table, align to a common feature set first (typically the intersection of engineered numeric features), otherwise you will get many missing values and unstable training.

## Normalize and export to OriginalDatasetUpdated
From the repository root, run:

```bash
python scripts/normalize_external_datasets.py
```

This command reads CSV files from:
- `ExternalDatasets/Dataset1_Flow/`
- `ExternalDatasets/Dataset2_Packet/`

And writes model-ready files to:
- `OriginalDatasetUpdated/ExternalDataset1_Flow_v11.csv`
- `OriginalDatasetUpdated/ExternalDataset2_Packet_v11.csv`
- `OriginalDatasetUpdated/ExternalDatasets_Combined_v11.csv`
