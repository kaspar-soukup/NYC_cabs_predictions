"""Download complete NYC TLC trip and taxi zone files using curl."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
from time import sleep


BASE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data"
MISC_URL = BASE_URL.replace("/trip-data", "/misc")
ZONE_FILES = ("taxi_zone_lookup.csv", "taxi_zones.zip")
SERVICES = ("yellow", "green", "fhvhv")
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "tlc"

# Start in December 2022 to give the January 2023 forecasts lag history
CORE_MONTHS = ["2022-12"] + [
    f"{year}-{month:02d}" for year in (2023, 2024) for month in range(1, 13)
]
PILOT_MONTHS = ["2023-12", "2024-01"]
FULL_MONTHS = ["2022-11", *CORE_MONTHS, "2025-01"]


def filename_for(service, month):
    return f"{service}_tripdata_{month}.parquet"


def add_month_options(parser):
    parser.add_argument("--pilot", action="store_true", help="Only Dec 2023 and Jan 2024")
    parser.add_argument("--skip-november-2022", action="store_true",
                        help="Skip the Nov 2022 boundary files")


def months_for(args, include_boundaries=True):
    if args.pilot:
        return PILOT_MONTHS
    months = FULL_MONTHS if include_boundaries else CORE_MONTHS
    return [month for month in months if month != "2022-11" or not args.skip_november_2022]


def fetch(url, destination):
    # Resume partial downloads and publish the file only after curl succeeds
    partial = destination.with_name(f"{destination.name}.part")
    subprocess.run(
        ["curl", "-fsSL", "--retry", "4", "-C", "-", "-o", str(partial), url],
        check=True,
    )
    partial.replace(destination)


def download(filename):
    print(f"Downloading {filename}", flush=True)
    base_url = MISC_URL if filename in ZONE_FILES else BASE_URL
    try:
        fetch(f"{base_url}/{filename}", OUTPUT_DIR / filename)
    except subprocess.CalledProcessError:
        print(f"Failed: {filename}", flush=True)
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_month_options(parser)
    parser.add_argument("--include-boundaries", action="store_true", help="Include Nov 2022 and Jan 2025")
    parser.add_argument("--delay", type=float, default=0, metavar="SECONDS",
                        help="Download one file at a time and pause between transfers")
    args = parser.parse_args()
    if args.delay < 0:
        parser.error("--delay must be nonnegative")

    # Skip finished files so reruns pick up where the download left off
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    months = months_for(args, args.include_boundaries)
    filenames = [filename_for(service, month) for month in months for service in SERVICES]
    filenames.extend(ZONE_FILES)
    pending = [name for name in filenames if not (OUTPUT_DIR / name).is_file()]
    print(f"{len(filenames) - len(pending)} already downloaded, {len(pending)} to fetch", flush=True)

    # A delay switches to sequential transfers to pace requests to TLC
    if args.delay:
        failed = 0
        for name in pending:
            failed += not download(name)
            sleep(args.delay)
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            failed = sum(not succeeded for succeeded in pool.map(download, pending))
    if failed:
        parser.exit(1, f"{failed} download(s) failed. Rerun to retry.\n")


if __name__ == "__main__":
    main()
