"""Fetch public IAM weather/road context and regenerate its provenance catalog."""

from __future__ import annotations

import argparse
import csv
import json
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from fetch_thermal_health_data import fetch_hourly_weather


ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
CATALOG = ROOT / "iam_data_sources.csv"
OVERPASS_ENDPOINT = "https://overpass-api.de/api/interpreter"
OVERPASS_QUERY = (
    '[out:json][timeout:60];'
    '(way["highway"~"primary|secondary|tertiary"]'
    '(21.5,88.0,23.5,91.0););out tags geom;'
)
CATALOG_COLUMNS = (
    "Dataset_Name",
    "Category",
    "Provider_Organization",
    "Spatial_Temporal_Coverage",
    "Direct_URL_Link",
    "License_or_Access_Type",
    "How_Used_In_Model",
)

DATA_SOURCES = [
    {
        "Dataset_Name": "NASA POWER Hourly Point Meteorology",
        "Category": "Meteorological / thermal exposure",
        "Provider_Organization": "NASA Langley Research Center",
        "Spatial_Temporal_Coverage": "Hourly gridded point series at 22.5 N, 89.5 E, coastal Khulna; dates selected at fetch time",
        "Direct_URL_Link": "https://power.larc.nasa.gov/api/temporal/hourly/point?parameters=T2M%2CRH2M%2CALLSKY_SFC_SW_DWN%2CWS10M&community=AG&longitude=89.5&latitude=22.5&start=20240520&end=20240522&format=JSON&time-standard=UTC",
        "License_or_Access_Type": "Public API; NASA POWER data are free/open under CC BY 4.0; attribute NASA POWER",
        "How_Used_In_Model": "Fetched to data/raw/bangladesh_hourly_weather.csv and read by the hourly IAM for temperature, humidity, solar radiation, and wind; it is ambient gridded weather, not personal WBGT or physiology.",
    },
    {
        "Dataset_Name": "OpenStreetMap roads via Overpass API",
        "Category": "Infrastructure / transport",
        "Provider_Organization": "OpenStreetMap contributors / Overpass API",
        "Spatial_Temporal_Coverage": "Primary, secondary, and tertiary road ways in a coastal GBM bounding box; current snapshot at fetch time",
        "Direct_URL_Link": "https://overpass-api.de/api/interpreter",
        "License_or_Access_Type": "OpenStreetMap ODbL 1.0; Overpass API usage policy applies",
        "How_Used_In_Model": "Optional road geometry is saved as data/raw/iam_osm_roads.json for network calibration; simulated route access remains an explicit scenario assumption and is not claimed to be routed on this extract.",
    },
    {
        "Dataset_Name": "Bangladesh Roads – Humanitarian Data Exchange",
        "Category": "Infrastructure / transport",
        "Provider_Organization": "Local Government Engineering Department; WFP, MapAction, and UN OCHA",
        "Spatial_Temporal_Coverage": "Bangladesh road lines with road type, condition, width, and administrative attributes; dataset version per HDX",
        "Direct_URL_Link": "https://data.humdata.org/dataset/2c29f508-b78b-4d84-98f6-04d78219f1cf",
        "License_or_Access_Type": "Public humanitarian dataset; follow dataset-specific terms and attribution",
        "How_Used_In_Model": "Reference for replacing assumed road connectivity and disruption with locally validated network data; not currently downloaded or calibrated.",
    },
    {
        "Dataset_Name": "Bangladesh Health Facilities – HDX / LGED",
        "Category": "Health infrastructure",
        "Provider_Organization": "Bangladesh Local Government Engineering Department; WFP, MapAction, and UN OCHA",
        "Spatial_Temporal_Coverage": "Bangladesh health facility locations; dataset version and facility coverage per HDX",
        "Direct_URL_Link": "https://data.humdata.org/dataset/bangladesh-health-facilities-by-lged",
        "License_or_Access_Type": "Public humanitarian dataset; follow dataset-specific terms and attribution",
        "How_Used_In_Model": "Reference for replacing illustrative depots/facility nodes and access routes; not currently used as a facility inventory.",
    },
    {
        "Dataset_Name": "OpenInfraMap Bangladesh electricity infrastructure",
        "Category": "Power / infrastructure",
        "Provider_Organization": "OpenStreetMap contributors / OpenInfraMap",
        "Spatial_Temporal_Coverage": "Mapped Bangladesh power plants and lines; current OpenStreetMap snapshot",
        "Direct_URL_Link": "https://openinframap.org/stats/area/Bangladesh",
        "License_or_Access_Type": "OpenStreetMap ODbL 1.0; map data attribution required",
        "How_Used_In_Model": "Reference for future depot-grid and microgrid siting/calibration; outage probabilities and backup-power capacities are scenario assumptions.",
    },
    {
        "Dataset_Name": "Bangladesh Common Operational Dataset – Administrative Boundaries",
        "Category": "Geospatial / administrative",
        "Provider_Organization": "UN OCHA Humanitarian Data Exchange",
        "Spatial_Temporal_Coverage": "Bangladesh administrative levels 0–3; coverage/version described on dataset page",
        "Direct_URL_Link": "https://data.humdata.org/dataset/401d3fae-4262-48c9-891f-461fd776d49b/resource/8989425b-1c58-4407-9d4e-fbd89737295b",
        "License_or_Access_Type": "Public access; follow dataset-specific terms and attribution",
        "How_Used_In_Model": "Reference for replacing illustrative union/community nodes with validated boundaries; not automatically downloaded or represented as current simulator geometry.",
    },
    {
        "Dataset_Name": "WorldPop Bangladesh population counts, 2020, 100 m",
        "Category": "Population / demographics",
        "Provider_Organization": "WorldPop, University of Southampton",
        "Spatial_Temporal_Coverage": "Bangladesh, 2020; approximately 100 m gridded population counts",
        "Direct_URL_Link": "https://hub.worldpop.org/geodata/summary?id=25280",
        "License_or_Access_Type": "Public dataset; confirm dataset-page license and attribution before reuse",
        "How_Used_In_Model": "Candidate for replacing illustrative community populations in spatial calibration; current scenario population constants are assumptions, not WorldPop-derived estimates.",
    },
    {
        "Dataset_Name": "Bangladesh Salinity Information System",
        "Category": "Water quality / salinity",
        "Provider_Organization": "Bangladesh Salinity Research Center, Batiaghata, Khulna; Bangladesh Open Data",
        "Spatial_Temporal_Coverage": "River salinity selectable by year, district, upazila, and river; coverage depends on station observations",
        "Direct_URL_Link": "https://data.gov.bd/dataset/salinity-information-system/resource/441ba431-1d65-4989-8e94-c3472d1a517e",
        "License_or_Access_Type": "Public catalog entry; license is not specified in the dataset metadata",
        "How_Used_In_Model": "Reference for future salinity-baseline calibration; current intrusion and contamination dynamics are synthetic scenario assumptions.",
    },
    {
        "Dataset_Name": "NOAA IBTrACS v04r01 best-track archive",
        "Category": "Cyclone track / meteorology",
        "Provider_Organization": "NOAA National Centers for Environmental Information",
        "Spatial_Temporal_Coverage": "Global tropical cyclone best tracks; archive spans multiple basins and years",
        "Direct_URL_Link": "https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/ibtracs.ALL.list.v04r01.csv",
        "License_or_Access_Type": "Public NOAA data; attribution requested",
        "How_Used_In_Model": "Reference for event-track verification and future hazard calibration; scenario surge and wind profiles here are not fitted to IBTrACS.",
    },
    {
        "Dataset_Name": "Copernicus Emergency Management Service Mapping",
        "Category": "Flood / satellite mapping",
        "Provider_Organization": "European Commission Copernicus Emergency Management Service",
        "Spatial_Temporal_Coverage": "Event-based satellite mapping activations, including Bangladesh flood/cyclone events when activated",
        "Direct_URL_Link": "https://emergency.copernicus.eu/news/flooding-in-bangladesh-may-to-june-2024/",
        "License_or_Access_Type": "Public map products; product-specific attribution and reuse terms apply",
        "How_Used_In_Model": "Reference catalogue for validating inundation extent; flood depths and inland reach are scenario assumptions, not extracted from a Remal footprint.",
    },
    {
        "Dataset_Name": "WHO Global Cholera and AWD Dashboard data downloads",
        "Category": "Public health / disease surveillance",
        "Provider_Organization": "World Health Organization",
        "Spatial_Temporal_Coverage": "Public country-level cholera and acute watery diarrhea reporting; coverage varies by reporting period",
        "Direct_URL_Link": "https://who-global-cholera-and-awd-dashboard-1-who.hub.arcgis.com/pages/data-download",
        "License_or_Access_Type": "Public dashboard downloads; follow WHO attribution and terms",
        "How_Used_In_Model": "Health-surveillance reference for calibration; simulated infection and commodity demand are stochastic assumptions, not estimates fitted to WHO reports.",
    },
    {
        "Dataset_Name": "UNICEF Bangladesh Cyclone Remal Situation Report No. 5",
        "Category": "Cyclone / public health and response context",
        "Provider_Organization": "UNICEF Bangladesh",
        "Spatial_Temporal_Coverage": "Bangladesh response situation, report dated 9 June 2024",
        "Direct_URL_Link": "https://www.unicef.org/documents/bangladesh-humanitarian-situation-report-no-5-cyclone-remal-09-june-2024",
        "License_or_Access_Type": "Public report; UNICEF copyright and reuse terms apply",
        "How_Used_In_Model": "Event-response context for scenario design; no per-union clinical demand or outcome is inferred from this report.",
    },
]


def write_catalog(path: str | Path = CATALOG) -> Path:
    """Write all source references whether or not network access is available."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CATALOG_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(DATA_SOURCES)
    return destination


def _request(url: str, data: bytes, timeout: int = 90) -> bytes:
    request = urllib.request.Request(
        url,
        data=data,
        headers={
            "User-Agent": "AGU-26-IAM-research/1.0 (public data ingestion)",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def fetch_data(
    start: str = "2024-05-20",
    end: str = "2024-06-30",
    include_osm: bool = True,
    catalog_path: str | Path = CATALOG,
) -> list[str]:
    """Generate the catalog and fetch NASA hourly weather plus optional OSM roads."""
    catalog = write_catalog(catalog_path)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    try:
        weather_path = RAW_DIR / "bangladesh_hourly_weather.csv"
        fetch_hourly_weather(start, end, output_path=weather_path)
        print(f"Saved NASA POWER hourly weather: {weather_path}")
    except (OSError, urllib.error.URLError, json.JSONDecodeError, ValueError) as error:
        failures.append(f"NASA POWER: {error}")
        print(f"Warning: NASA POWER fetch failed: {error}")

    if include_osm:
        try:
            response = _request(
                OVERPASS_ENDPOINT,
                urllib.parse.urlencode({"data": OVERPASS_QUERY}).encode(),
            )
            document = json.loads(response)
            roads_path = RAW_DIR / "iam_osm_roads.json"
            roads_path.write_text(json.dumps(document) + "\n", encoding="utf-8")
            print(f"Saved OpenStreetMap road context: {roads_path}")
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as error:
            failures.append(f"OpenStreetMap Overpass: {error}")
            print(f"Warning: OpenStreetMap fetch failed: {error}")
    print(f"Saved IAM data-source catalog: {catalog}")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2024-05-20", help="First NASA date, YYYY-MM-DD.")
    parser.add_argument("--end", default="2024-06-30", help="Last NASA date, YYYY-MM-DD.")
    parser.add_argument("--skip-osm", action="store_true", help="Skip the optional road extract.")
    parser.add_argument(
        "--catalog-only",
        action="store_true",
        help="Regenerate iam_data_sources.csv without network requests.",
    )
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    args = parser.parse_args()
    if args.catalog_only:
        print(f"Saved IAM data-source catalog: {write_catalog(args.catalog)}")
        return
    fetch_data(args.start, args.end, not args.skip_osm, args.catalog)


if __name__ == "__main__":
    main()
