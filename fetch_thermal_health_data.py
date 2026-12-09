"""Fetch public coastal Bangladesh meteorology and write causal-source provenance."""

from __future__ import annotations

import argparse
import csv
import json
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
CATALOG = ROOT / "causal_data_sources.csv"
NASA_API = "https://power.larc.nasa.gov/api/temporal/hourly/point"

DATA_SOURCES = [
    {
        "Dataset_Name": "NASA POWER Hourly Point Meteorology",
        "Category": "Meteorological",
        "Provider_Organization": "NASA Langley Research Center",
        "Spatial_Temporal_Coverage": "Hourly gridded point series for coastal Khulna, Bangladesh (22.5 N, 89.5 E); user-selected dates",
        "Direct_URL_Link": "https://power.larc.nasa.gov/api/temporal/hourly/point?parameters=T2M%2CRH2M%2CALLSKY_SFC_SW_DWN%2CWS10M&community=AG&longitude=89.5&latitude=22.5&start=20240520&end=20240522&format=JSON&time-standard=UTC",
        "License_or_Access_Type": "Public API; NASA POWER data are free/open under CC BY 4.0; attribute NASA POWER",
        "How_Used_In_Model": "Ambient hourly dry-bulb temperature, relative humidity, solar radiation, and wind covariates. These gridded estimates are not worksite WBGT or individual exposure/physiology.",
    },
    {
        "Dataset_Name": "ERA5-HEAT Derived UTCI Historical",
        "Category": "Meteorological / thermal comfort",
        "Provider_Organization": "Copernicus Climate Change Service (C3S)",
        "Spatial_Temporal_Coverage": "Global historical ERA5-derived UTCI and mean radiant temperature; hourly gridded product",
        "Direct_URL_Link": "https://cds.climate.copernicus.eu/datasets/derived-utci-historical?tab=documentation",
        "License_or_Access_Type": "Copernicus Climate Data Store access; check selected product metadata and current CC-BY terms",
        "How_Used_In_Model": "Optional alternate ambient thermal-load exposure / sensitivity analysis; UTCI and mean radiant temperature are not worker heat-strain measurements.",
    },
    {
        "Dataset_Name": "ERA5-HEAT Historical Time Series",
        "Category": "Meteorological / thermal comfort",
        "Provider_Organization": "Copernicus Climate Change Service (C3S)",
        "Spatial_Temporal_Coverage": "Global historical time series of ERA5-derived thermal comfort indices",
        "Direct_URL_Link": "https://cds.climate.copernicus.eu/datasets/derived-utci-historical-timeseries?tab=analysis_ready_data",
        "License_or_Access_Type": "Copernicus Climate Data Store; product page identifies CC-BY; verify the selected resource terms",
        "How_Used_In_Model": "Candidate independent UTCI/MRT exposure sensitivity source; not substituted for measured WBGT or worker physiology.",
    },
    {
        "Dataset_Name": "Climate Change and Workplace Heat Stress: Technical Report and Guidance",
        "Category": "Occupational health guidance",
        "Provider_Organization": "World Health Organization and World Meteorological Organization",
        "Spatial_Temporal_Coverage": "Global guidance, publication page and report",
        "Direct_URL_Link": "https://www.who.int/publications/i/item/9789240099814",
        "License_or_Access_Type": "Public report; publication-specific copyright and credited-material terms apply",
        "How_Used_In_Model": "Context for occupational heat pathways and prevention; not a Bangladesh worker-level dataset or causal effect estimate.",
    },
    {
        "Dataset_Name": "Heat at Work: Implications for Safety and Health",
        "Category": "Occupational health / labor",
        "Provider_Organization": "International Labour Organization",
        "Spatial_Temporal_Coverage": "Global report and evidence synthesis",
        "Direct_URL_Link": "https://researchrepository.ilo.org/esploro/outputs/report/Heat-at-work-implications-for-safety/995381672402676",
        "License_or_Access_Type": "Public report; verify item notice; ILO knowledge products commonly use CC BY 4.0 subject to exceptions",
        "How_Used_In_Model": "Motivates candidate heat-health and workplace-control variables; not individual worker observations.",
    },
    {
        "Dataset_Name": "NIOSH Criteria for a Recommended Standard: Occupational Exposure to Heat and Hot Environments (2016)",
        "Category": "Occupational health standard / guidance",
        "Provider_Organization": "U.S. National Institute for Occupational Safety and Health (NIOSH / CDC)",
        "Spatial_Temporal_Coverage": "United States recommended-standard guidance, 2016",
        "Direct_URL_Link": "https://www.cdc.gov/niosh/docs/2016-106/",
        "License_or_Access_Type": "Public U.S. government guidance; not Bangladesh law; check third-party material notices",
        "How_Used_In_Model": "Provides interpretation and candidate control/effect-modifier definitions for workload, acclimatization, exposure duration, and work/rest.",
    },
    {
        "Dataset_Name": "ISO 7243:2017 Ergonomics of the Thermal Environment — WBGT",
        "Category": "Occupational heat measurement standard",
        "Provider_Organization": "International Organization for Standardization (ISO)",
        "Spatial_Temporal_Coverage": "International standard; 2017 edition",
        "Direct_URL_Link": "https://www.iso.org/standard/67188.html",
        "License_or_Access_Type": "Public catalogue summary; full standard copyrighted and generally requires purchase or authorized access",
        "How_Used_In_Model": "Measurement-method reference for WBGT; ambient gridded meteorology is not treated as WBGT.",
    },
    {
        "Dataset_Name": "ISO 7933:2023 Predicted Heat Strain (PHS)",
        "Category": "Occupational heat measurement standard",
        "Provider_Organization": "International Organization for Standardization (ISO)",
        "Spatial_Temporal_Coverage": "International standard; 2023 edition",
        "Direct_URL_Link": "https://www.iso.org/standard/78240.html",
        "License_or_Access_Type": "Public catalogue summary; full standard copyrighted and generally requires purchase or authorized access",
        "How_Used_In_Model": "Method reference for predicted heat-strain interpretation; not used to impute or claim observed individual physiology.",
    },
]

CATALOG_COLUMNS = (
    "Dataset_Name",
    "Category",
    "Provider_Organization",
    "Spatial_Temporal_Coverage",
    "Direct_URL_Link",
    "License_or_Access_Type",
    "How_Used_In_Model",
)


def _request(url: str) -> bytes:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "AGU-26-causal-research/1.0", "Accept": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        return response.read()


def write_catalog(path: str | Path = CATALOG) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CATALOG_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(DATA_SOURCES)
    return destination


def fetch_hourly_weather(
    start: str,
    end: str,
    latitude: float = 22.5,
    longitude: float = 89.5,
    output_path: str | Path = RAW_DIR / "bangladesh_hourly_weather.csv",
) -> Path:
    """Download and normalize NASA POWER hourly covariates to CSV."""
    start_date = date.fromisoformat(start)
    end_date = date.fromisoformat(end)
    if end_date < start_date or (end_date - start_date).days > 366:
        raise ValueError("Choose an inclusive date range no longer than 367 days.")
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError("Latitude/longitude are outside valid geographic bounds.")
    parameters = "T2M,RH2M,ALLSKY_SFC_SW_DWN,WS10M"
    query = urllib.parse.urlencode(
        {
            "parameters": parameters,
            "community": "AG",
            "longitude": longitude,
            "latitude": latitude,
            "start": start_date.strftime("%Y%m%d"),
            "end": end_date.strftime("%Y%m%d"),
            "format": "JSON",
            "time-standard": "UTC",
        }
    )
    document: dict[str, Any] = json.loads(_request(f"{NASA_API}?{query}"))
    parameter_data = document.get("properties", {}).get("parameter", {})
    required = ("T2M", "RH2M", "ALLSKY_SFC_SW_DWN", "WS10M")
    if any(name not in parameter_data for name in required):
        raise ValueError("NASA POWER response did not contain all requested weather parameters.")
    rows = []
    for timestamp in sorted(parameter_data["T2M"]):
        values = {name: parameter_data[name].get(timestamp) for name in required}
        if any(value is None or float(value) <= -900 for value in values.values()):
            continue
        rows.append(
            {
                "timestamp": f"{timestamp[:4]}-{timestamp[4:6]}-{timestamp[6:8]}T{timestamp[8:10]}:00:00Z",
                "air_temperature_c": float(values["T2M"]),
                "relative_humidity_pct": float(values["RH2M"]),
                "solar_radiation_w_m2": float(values["ALLSKY_SFC_SW_DWN"]),
                "wind_speed_m_s": float(values["WS10M"]),
            }
        )
    if not rows:
        raise ValueError("NASA POWER returned no complete hourly observations for the selected period.")
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2024-05-20", help="First date, YYYY-MM-DD.")
    parser.add_argument("--end", default="2024-06-30", help="Last date, YYYY-MM-DD.")
    parser.add_argument("--latitude", type=float, default=22.5)
    parser.add_argument("--longitude", type=float, default=89.5)
    parser.add_argument("--output", type=Path, default=RAW_DIR / "bangladesh_hourly_weather.csv")
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    arguments = parser.parse_args()
    catalog = write_catalog(arguments.catalog)
    print(f"Saved source catalog: {catalog}")
    try:
        weather = fetch_hourly_weather(
            arguments.start,
            arguments.end,
            arguments.latitude,
            arguments.longitude,
            arguments.output,
        )
        print(f"Saved hourly NASA POWER observations: {weather}")
    except (OSError, urllib.error.URLError, json.JSONDecodeError, ValueError) as error:
        parser.exit(1, f"NASA POWER fetch failed: {error}\n")


if __name__ == "__main__":
    main()
