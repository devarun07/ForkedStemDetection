
"""
Code written by ChatGPT 

Batch-parse all files in a directory (Karttaselain GPX exports that may have
unbound 'karttaselain:' prefix), convert trackpoints to UTM35N (EPSG:32635),
and compute mean easting/northing per file.

Also optionally writes one LAS trajectory per input file (UTM35N X/Y and ele->Z).

Outputs:
  - per-file summary CSV/XLSX: <out_prefix>_summary.csv/.xlsx
  - optional per-file point CSV/XLSX (disabled by default)
  - optional per-file LAS trajectory (disabled by default)

Deps:
  pip install pyproj pandas openpyxl laspy numpy
"""

from __future__ import annotations

import argparse
import re
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, List, Dict, Tuple

import numpy as np
import pandas as pd
import laspy
from pyproj import Transformer, CRS


def _local_name(tag: str) -> str:
    if tag.startswith("{") and "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _read_text(path: Path) -> str:
    data = path.read_bytes()
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("utf-8", errors="replace")


def _patch_unbound_karttaselain_prefix(xml_text: str) -> str:
    # If file uses karttaselain: but doesn't declare xmlns:karttaselain, inject one into <gpx ...>
    if "karttaselain:" not in xml_text:
        return xml_text
    if re.search(r"\bxmlns:karttaselain\s*=", xml_text):
        return xml_text

    m = re.search(r"<gpx\b[^>]*>", xml_text)
    if not m:
        return xml_text

    gpx_tag = m.group(0)
    if gpx_tag.endswith("/>"):
        patched = gpx_tag[:-2] + ' xmlns:karttaselain="urn:karttaselain"/>'
    else:
        patched = gpx_tag[:-1] + ' xmlns:karttaselain="urn:karttaselain">'
    return xml_text[: m.start()] + patched + xml_text[m.end() :]


def parse_gpx_trackpoints(path: Path) -> List[Dict]:
    xml_text = _patch_unbound_karttaselain_prefix(_read_text(path))

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as e:
        raise RuntimeError(f"XML parse failed for {path.name}: {e}")

    points: List[Dict] = []
    for el in root.iter():
        if _local_name(el.tag) != "trkpt":
            continue
        if "lat" not in el.attrib or "lon" not in el.attrib:
            continue

        lat = float(el.attrib["lat"])
        lon = float(el.attrib["lon"])

        ele: Optional[float] = None
        t: Optional[str] = None
        for child in list(el):
            lname = _local_name(child.tag)
            if lname == "ele" and child.text:
                try:
                    ele = float(child.text.strip())
                except ValueError:
                    ele = None
            elif lname == "time" and child.text:
                t = child.text.strip()

        points.append({"lat": lat, "lon": lon, "ele": ele, "time": t})

    return points


def points_to_utm35n(points: List[Dict], transformer: Transformer) -> pd.DataFrame:
    rows = []
    for idx, p in enumerate(points, start=1):
        e, n = transformer.transform(p["lon"], p["lat"])  # always_xy=True => lon,lat
        rows.append(
            {
                "idx": idx,
                "time": p.get("time"),
                "lat": p["lat"],
                "lon": p["lon"],
                "ele": p.get("ele"),
                "easting": float(e),
                "northing": float(n),
            }
        )
    return pd.DataFrame(rows)


def drop_duplicate_consecutive(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    key_cols = ["lat", "lon", "time", "ele"]
    # Treat NaNs as equal for duplicate detection by filling with sentinel strings/numbers
    tmp = df[key_cols].copy()
    tmp["time"] = tmp["time"].fillna("")
    tmp["ele"] = tmp["ele"].fillna(np.nan)

    changed = (tmp.shift(1) != tmp).any(axis=1)
    return df.loc[changed].reset_index(drop=True)


def process_file(
    path: Path,
    transformer: Transformer,
    drop_dupes: bool,
) -> Tuple[pd.DataFrame, Dict]:
    pts = parse_gpx_trackpoints(path)
    if not pts:
        return pd.DataFrame(), {
            "file": path.name,
            "status": "no_trkpt",
            "n_points": 0,
            "mean_easting": None,
            "mean_northing": None,
        }

    df = points_to_utm35n(pts, transformer)
    if drop_dupes:
        df = drop_duplicate_consecutive(df)

    summary = {
        "file": path.name,
        "status": "ok",
        "n_points": int(len(df)),
        "mean_easting": float(df["easting"].mean()) if len(df) else None,
        "mean_northing": float(df["northing"].mean()) if len(df) else None,
    }
    return df, summary


def _iso_to_unix_seconds(t: Optional[str]) -> Optional[float]:
    """Parse GPX ISO8601 time -> Unix seconds (UTC). Returns None if missing/unparseable."""
    if not t:
        return None
    s = t.strip()
    try:
        if s.endswith("Z"):
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        else:
            dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return None


def write_trajectory_las(
    df_points: pd.DataFrame,
    out_path: Path,
    epsg: int = 32635,
    drop_missing_ele: bool = False,
) -> None:
    """
    Write one trajectory to LAS using easting/northing/ele.
    Stores a time-like value in gps_time (LAS point format 1):
      - seconds since first valid timestamp if GPX time exists
      - else point index as float
    """
    if df_points.empty:
        return

    if "easting" not in df_points.columns or "northing" not in df_points.columns:
        raise ValueError("df_points must include 'easting' and 'northing' columns")

    df = df_points.copy()

    # Elevation handling
    if "ele" not in df.columns:
        df["ele"] = 0.0

    if drop_missing_ele:
        df = df[df["ele"].notna()].reset_index(drop=True)
        if df.empty:
            return
    else:
        df["ele"] = df["ele"].fillna(0.0)

    # gps_time: seconds since start if possible; otherwise index
    if "time" in df.columns:
        unix = df["time"].apply(_iso_to_unix_seconds).astype("float64")
        if unix.notna().any():
            t0 = float(unix.dropna().iloc[0])
            gps_time = (unix.fillna(t0) - t0).to_numpy(dtype=np.float64)
        else:
            gps_time = np.arange(1, len(df) + 1, dtype=np.float64)
    else:
        gps_time = np.arange(1, len(df) + 1, dtype=np.float64)

    # Header: point format 1 includes gps_time
    header = laspy.LasHeader(point_format=1, version="1.2")

    # Scale/offset: improve storage precision and keep integers in range
    header.scales = np.array([0.001, 0.001, 0.001])  # 1 mm
    header.offsets = np.array(
        [float(df["easting"].min()), float(df["northing"].min()), float(df["ele"].min())]
    )

    # CRS (WKT VLR) if available
    try:
        header.add_crs(CRS.from_epsg(epsg))
    except Exception:
        pass

    las = laspy.LasData(header)
    las.x = df["easting"].to_numpy(dtype=np.float64)
    las.y = df["northing"].to_numpy(dtype=np.float64)
    #las.z = df["ele"].to_numpy(dtype=np.float64)
    las.z = np.full(len(df), 150.0, dtype=np.float64)
    las.gps_time = gps_time

    out_path.parent.mkdir(parents=True, exist_ok=True)
    las.write(str(out_path))


def main() -> int:
    ap = argparse.ArgumentParser(description="Batch compute mean UTM35N easting/northing per GPX file.")
    ap.add_argument(
        "directory",
        type=str,
        help="Directory containing Karttaselain GPX files",
    )
    ap.add_argument(
        "--out-prefix",
        default="karttaselain",
        help="Prefix for summary outputs (default: karttaselain)",
    )
    ap.add_argument(
        "--drop-duplicate-consecutive",
        action="store_true",
        help="Drop consecutive duplicate points before averaging",
    )
    ap.add_argument(
        "--write-per-file-points",
        action="store_true",
        help="Also write per-file point tables (CSV/XLSX) next to summary",
    )
    ap.add_argument(
        "--write-las",
        action="store_true",
        help="Write one LAS trajectory per input file (UTM35N easting/northing/ele).",
    )
    ap.add_argument(
        "--las-out-dir",
        default="",
        help="Optional output directory for LAS files (default: current working directory).",
    )
    ap.add_argument(
        "--drop-missing-ele",
        action="store_true",
        help="Drop points with missing elevation before writing LAS (default: fill missing ele with 0.0).",
    )
    args = ap.parse_args()

    directory = Path(args.directory)
    if not directory.is_dir():
        print(f"ERROR: Not a directory: {directory}", file=sys.stderr)
        return 2

    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32635", always_xy=True)

    summaries: List[Dict] = []
    for file_path in sorted(directory.iterdir()):
        if not file_path.is_file():
            continue

        try:
            df_points, summary = process_file(
                file_path,
                transformer=transformer,
                drop_dupes=args.drop_duplicate_consecutive,
            )
            summaries.append(summary)

            if args.write_per_file_points and not df_points.empty:
                base = f"{args.out_prefix}_{file_path.stem}"
                df_points.to_csv(f"{base}_utm35n.csv", index=False, encoding="utf-8")
                df_points.to_excel(f"{base}_utm35n.xlsx", index=False)

            if args.write_las and not df_points.empty:
                las_dir = Path(args.las_out_dir) if args.las_out_dir else Path(".")
                out_las = las_dir / f"{args.out_prefix}_{file_path.stem}_utm35n.las"
                write_trajectory_las(
                    df_points,
                    out_las,
                    epsg=32635,
                    drop_missing_ele=args.drop_missing_ele,
                )

        except Exception as e:
            summaries.append(
                {
                    "file": file_path.name,
                    "status": f"error: {type(e).__name__}",
                    "n_points": 0,
                    "mean_easting": None,
                    "mean_northing": None,
                    "error": str(e),
                }
            )    

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# Example usage
# cd to current pwd
# python3 process_gpx_trajectories.py /home/arun/Desktop/EvoForkedTrees/Karttaselain/temp  --write-las --las-out-dir="Data/" 
