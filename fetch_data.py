"""Fetch public weather and road-context data and regenerate source provenance."""

from __future__ import annotations

import argparse
import csv
import json
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
POWER_URL = (
    "https://power.larc.nasa.gov/api/temporal/daily/point?"
    "parameters=T2M,PRECTOTCORR,ALLSKY_SFC_SW_DWN&community=AG"
    "&longitude=89.5&latitude=22.5&start=20240520&end=20240630&format=JSON"
)
OVERPASS_ENDPOINT = "https://overpass-api.de/api/interpreter"
OVERPASS_QUERY = (
    '[out:json][timeout:45];'
    '(way["highway"~"primary|secondary|tertiary"]'
    '(22.0,88.8,23.1,90.2););out tags geom;'
)

SOURCES = [
    {
        "Dataset_Name": "NASA POWER Daily Point Meteorology",
        "Category": "Meteorological",
        "Provider_Organization": "NASA Langley Research Center",
        "Spatial_Temporal_Coverage": "Khulna coastal GBM proxy point (22.5 N, 89.5 E); 20 May–30 June 2024",
        "Direct_URL_Link": POWER_URL,
        "License_or_Access_Type": "Public NASA POWER API; open access",
        "How_Used_In_Model": "Fetched to data/raw/nasa_power_remal.json; daily precipitation and solar radiation affect simulated route disruption and PV availability; temperature is retained but unused.",
    },
    {
        "Dataset_Name": "OpenStreetMap road ways via Overpass API",
        "Category": "Infrastructure / transport",
        "Provider_Organization": "OpenStreetMap contributors / Overpass API",
        "Spatial_Temporal_Coverage": "Primary, secondary and tertiary roads in a coastal Khulna–Satkhira–Bagerhat bounding box; current OSM snapshot at ingestion",
        "Direct_URL_Link": OVERPASS_ENDPOINT,
        "License_or_Access_Type": "OpenStreetMap ODbL 1.0; Overpass API usage policy applies",
        "How_Used_In_Model": "Optional road-network context fetched to data/raw/osm_roads.json; the current simulator uses explicit assumed route times and does not claim to route on this extract.",
    },
    {
        "Dataset_Name": "Bangladesh Common Operational Dataset – Administrative Boundaries",
        "Category": "Geospatial / administrative",
        "Provider_Organization": "UN OCHA Humanitarian Data Exchange",
        "Spatial_Temporal_Coverage": "Bangladesh administrative levels 0–3; dataset version and coverage per HDX resource",
        "Direct_URL_Link": "https://data.humdata.org/dataset/401d3fae-4262-48c9-891f-461fd776d49b/resource/8989425b-1c58-4407-9d4e-fbd89737295b",
        "License_or_Access_Type": "Public access; follow dataset-specific terms and attribution",
        "How_Used_In_Model": "Source for replacing the illustrative community locations and boundaries during spatial calibration; not downloaded automatically.",
    },
    {
        "Dataset_Name": "WorldPop Bangladesh population counts, 2020, 100 m",
        "Category": "Population",
        "Provider_Organization": "WorldPop, University of Southampton",
        "Spatial_Temporal_Coverage": "Bangladesh, 2020; approximately 100 m grid",
        "Direct_URL_Link": "https://hub.worldpop.org/geodata/summary?id=6336",
        "License_or_Access_Type": "Public dataset; verify the dataset page's license and attribution before reuse",
        "How_Used_In_Model": "Candidate population raster for replacing the explicitly illustrative community populations; not downloaded or treated as a Remal affected-population estimate.",
    },
    {
        "Dataset_Name": "WHO Global Cholera and AWD Dashboard data downloads",
        "Category": "Health / disease surveillance",
        "Provider_Organization": "World Health Organization",
        "Spatial_Temporal_Coverage": "Public country-level cholera reporting; downloadable 2023–2024 data as described by WHO",
        "Direct_URL_Link": "https://who-global-cholera-and-awd-dashboard-1-who.hub.arcgis.com/pages/data-download",
        "License_or_Access_Type": "Public dashboard downloads; follow WHO source attribution and terms",
        "How_Used_In_Model": "Identifies a health-surveillance source for local calibration; this environment's dynamic AWD surge is a stochastic scenario assumption, not fitted to WHO observations.",
    },
    {
        "Dataset_Name": "Bangladesh Humanitarian Situation Report No. 5 – Cyclone Remal",
        "Category": "Cyclone / humanitarian context",
        "Provider_Organization": "UNICEF Bangladesh",
        "Spatial_Temporal_Coverage": "Bangladesh cyclone response, report dated 9 June 2024",
        "Direct_URL_Link": "https://www.unicef.org/documents/bangladesh-humanitarian-situation-report-no-5-cyclone-remal-09-june-2024",
        "License_or_Access_Type": "Public report; UNICEF copyright and reuse terms apply",
        "How_Used_In_Model": "Remal event-context reference; not a source of synthetic per-community demand or simulated clinical outcomes.",
    },
]


def _request(url: str, data: bytes | None = None, timeout: int = 60) -> bytes:
    request = urllib.request.Request(
        url,
        data=data,
        headers={
            "User-Agent": "AGU-26-research-simulation/1.0 (public data ingestion)",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def fetch_data(include_osm: bool = True) -> list[str]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    try:
        payload = _request(POWER_URL)
        document = json.loads(payload)
        (RAW_DIR / "nasa_power_remal.json").write_text(
            json.dumps(document, indent=2) + "\n", encoding="utf-8"
        )
        print("Saved NASA POWER daily weather data.")
    except (OSError, urllib.error.URLError, json.JSONDecodeError) as error:
        failures.append(f"NASA POWER: {error}")
        print(f"Warning: NASA POWER fetch failed: {error}")

    if include_osm:
        try:
            payload = _request(
                OVERPASS_ENDPOINT,
                data=urllib.parse.urlencode({"data": OVERPASS_QUERY}).encode(),
                timeout=90,
            )
            document = json.loads(payload)
            (RAW_DIR / "osm_roads.json").write_text(
                json.dumps(document, indent=2) + "\n", encoding="utf-8"
            )
            print("Saved OpenStreetMap road context.")
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as error:
            failures.append(f"OpenStreetMap Overpass: {error}")
            print(f"Warning: OSM Overpass fetch failed: {error}")

    sources_path = ROOT / "data_sources.csv"
    with sources_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=list(SOURCES[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(SOURCES)
    print(f"Saved source catalog: {sources_path}")
    print(f"Data access time (UTC): {datetime.now(timezone.utc).isoformat()}")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-osm",
        action="store_true",
        help="Skip the optional Overpass request if external network access is limited.",
    )
    args = parser.parse_args()
    fetch_data(include_osm=not args.skip_osm)


if __name__ == "__main__":
    main()
