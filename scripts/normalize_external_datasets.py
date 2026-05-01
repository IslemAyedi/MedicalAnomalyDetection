from __future__ import annotations

import argparse
import ipaddress
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

BENIGN_TOKENS = {
    "0",
    "normal",
    "benign",
    "none",
    "no",
    "no_attack",
    "no attack",
    "false",
    "clean",
    "legitimate",
    "background",
}


def iter_csv_files(folder: Path) -> list[Path]:
    if not folder.exists() or not folder.is_dir():
        return []
    return sorted(p for p in folder.glob("*.csv") if p.is_file())


def load_csv_folder(folder: Path) -> pd.DataFrame:
    files = iter_csv_files(folder)
    if not files:
        return pd.DataFrame()

    frames: list[pd.DataFrame] = []
    for csv_path in files:
        try:
            frame = pd.read_csv(csv_path, low_memory=False)
            frame["source_file"] = csv_path.name
            frames.append(frame)
        except Exception as exc:
            print(f"[WARN] Skipping {csv_path}: {exc}")

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    unnamed = [c for c in out.columns if c.lower().startswith("unnamed")]
    if unnamed:
        out = out.drop(columns=unnamed, errors="ignore")
    return out


def normalize_text(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip()


def binary_from_any(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return (pd.to_numeric(series, errors="coerce").fillna(0) > 0).astype(int)

    text = series.astype(str).str.strip().str.lower()
    return (~text.isin(BENIGN_TOKENS)).astype(int)


def first_existing_column(df: pd.DataFrame, candidates: Iterable[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def build_dataset1(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    out = clean_columns(df)

    is_attack_col = first_existing_column(out, ["is_attack", "is attack", "label", "anomaly.label"])
    if is_attack_col is None:
        raise ValueError("Dataset1_Flow is missing a binary attack column (expected: is_attack).")

    layer_col = first_existing_column(
        out,
        ["traffic", "Type of attack", "Type", "anomaly.layer", "anomaly.name"],
    )

    out["anomaly.label"] = binary_from_any(out[is_attack_col])

    if layer_col is None:
        out["anomaly.layer"] = np.where(out["anomaly.label"].eq(0), "normal", "attack")
    else:
        out["anomaly.layer"] = normalize_text(out[layer_col]).replace({"": "unknown"})

    out["anomaly.name"] = out["anomaly.layer"]
    out["source_dataset"] = "Dataset1_Flow"

    return out


def to_numeric_time(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().mean() > 0.8:
        return numeric

    td = pd.to_timedelta(series, errors="coerce").dt.total_seconds()
    if td.notna().mean() > 0.5:
        return td

    dt = pd.to_datetime(series, errors="coerce")
    if dt.notna().mean() > 0.5:
        base = dt.min()
        return (dt - base).dt.total_seconds()

    return numeric


def ip_to_int(series: pd.Series) -> pd.Series:
    values = []
    for value in series.astype(str):
        candidate = value.strip()
        try:
            values.append(int(ipaddress.ip_address(candidate)))
        except Exception:
            values.append(np.nan)
    return pd.Series(values, index=series.index, dtype="float64")


def build_dataset2(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    out = clean_columns(df)

    layer_col = first_existing_column(out, ["Type of attack", "Type", "anomaly.layer", "anomaly.name"])
    if layer_col is None:
        out["anomaly.layer"] = "unknown"
    else:
        out["anomaly.layer"] = normalize_text(out[layer_col]).replace({"": "unknown"})

    out["anomaly.label"] = binary_from_any(out["anomaly.layer"])
    out["anomaly.name"] = out["anomaly.layer"]

    if "No." in out.columns:
        out["packet_no"] = pd.to_numeric(out["No."], errors="coerce")
    if "Time" in out.columns:
        out["time_seconds"] = to_numeric_time(out["Time"])
    if "Length" in out.columns:
        out["packet_length"] = pd.to_numeric(
            out["Length"].astype(str).str.replace(r"[^0-9.+-]", "", regex=True),
            errors="coerce",
        )
    if "Protocol" in out.columns:
        out["protocol_code"] = pd.factorize(normalize_text(out["Protocol"]).str.lower())[0]
    if "Type" in out.columns:
        out["type_code"] = pd.factorize(normalize_text(out["Type"]).str.lower())[0]
    if "Source" in out.columns:
        out["source_ip_int"] = ip_to_int(out["Source"])
    if "Destination" in out.columns:
        out["destination_ip_int"] = ip_to_int(out["Destination"])
    if "Info" in out.columns:
        out["info_len"] = out["Info"].astype(str).str.len()

    out["source_dataset"] = "Dataset2_Packet"
    return out


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[OK] Wrote {path} ({len(df):,} rows, {len(df.columns)} cols)")


def resolve_path(repo_root: Path, value: str) -> Path:
    p = Path(value)
    if p.is_absolute():
        return p
    return repo_root / p


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Normalize ExternalDatasets/Dataset1_Flow and ExternalDatasets/Dataset2_Packet "
            "and export model-ready CSV files into OriginalDatasetUpdated."
        )
    )
    parser.add_argument(
        "--repo-root",
        default=str(Path(__file__).resolve().parents[1]),
        help="Repository root path.",
    )
    parser.add_argument(
        "--dataset1-dir",
        default="ExternalDatasets/Dataset1_Flow",
        help="Folder containing flow-level CSV files.",
    )
    parser.add_argument(
        "--dataset2-dir",
        default="ExternalDatasets/Dataset2_Packet",
        help="Folder containing packet-level CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        default="OriginalDatasetUpdated",
        help="Destination folder for normalized CSV files.",
    )
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    dataset1_dir = resolve_path(repo_root, args.dataset1_dir)
    dataset2_dir = resolve_path(repo_root, args.dataset2_dir)
    output_dir = resolve_path(repo_root, args.output_dir)

    raw1 = load_csv_folder(dataset1_dir)
    raw2 = load_csv_folder(dataset2_dir)

    if raw1.empty and raw2.empty:
        raise SystemExit("No CSV files found in Dataset1_Flow or Dataset2_Packet.")

    output_dir.mkdir(parents=True, exist_ok=True)

    normalized_parts = []

    if not raw1.empty:
        norm1 = build_dataset1(raw1)
        norm1 = norm1.dropna(subset=["anomaly.layer", "anomaly.label"])
        write_csv(norm1, output_dir / "ExternalDataset1_Flow_v11.csv")
        normalized_parts.append(norm1)
    else:
        print(f"[INFO] No CSV files found in {dataset1_dir}")

    if not raw2.empty:
        norm2 = build_dataset2(raw2)
        norm2 = norm2.dropna(subset=["anomaly.layer", "anomaly.label"])
        write_csv(norm2, output_dir / "ExternalDataset2_Packet_v11.csv")
        normalized_parts.append(norm2)
    else:
        print(f"[INFO] No CSV files found in {dataset2_dir}")

    if normalized_parts:
        combined = pd.concat(normalized_parts, ignore_index=True, sort=False)
        write_csv(combined, output_dir / "ExternalDatasets_Combined_v11.csv")


if __name__ == "__main__":
    main()
