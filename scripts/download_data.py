"""Download the DepMap files this project needs from the figshare release.

Files that are already present with the right checksum are skipped, and a partly
downloaded file is continued from where it stopped, so the script can be re-run
after an interruption.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import time
from pathlib import Path

import requests
from tqdm import tqdm

from depmarker.config import DEPMAP_RELEASE, FIGSHARE_API, FIGSHARE_ARTICLE_ID, RAW_DIR, RAW_FILES

log = logging.getLogger("download_data")
CHUNK = 1 << 20
ATTEMPTS = 30


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, dest: Path, size: int) -> None:
    """Download to dest through a .part file, resuming it after a dropped connection."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, ATTEMPTS + 1):
        done = tmp.stat().st_size if tmp.exists() else 0
        if done == size:
            break
        if done > size:
            done = 0
        try:
            headers = {"Range": f"bytes={done}-"} if done else {}
            with requests.get(url, headers=headers, stream=True, timeout=60) as r:
                r.raise_for_status()
                if r.status_code != 206:  # the server sent the whole file again
                    done = 0
                with (
                    tmp.open("ab" if done else "wb") as f,
                    tqdm(
                        total=size, initial=done, unit="B", unit_scale=True, desc=dest.name
                    ) as bar,
                ):
                    for block in r.iter_content(CHUNK):
                        f.write(block)
                        bar.update(len(block))
        except requests.RequestException as err:
            wait = min(120, 10 * attempt)
            log.warning("%s: %s; trying again in %d s", dest.name, type(err).__name__, wait)
            time.sleep(wait)
    if not tmp.exists() or tmp.stat().st_size != size:
        raise SystemExit(f"could not download {dest.name} after {ATTEMPTS} attempts")
    tmp.replace(dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RAW_DIR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    meta = requests.get(FIGSHARE_API.format(article_id=FIGSHARE_ARTICLE_ID), timeout=60)
    meta.raise_for_status()
    listing = {f["name"]: f for f in meta.json()["files"]}
    args.out.mkdir(parents=True, exist_ok=True)

    for name in RAW_FILES.values():
        if name not in listing:
            raise SystemExit(f"{name} is not in the {DEPMAP_RELEASE} figshare record")
        entry, dest = listing[name], args.out / name
        if dest.exists() and md5sum(dest) == entry["computed_md5"]:
            log.info("%s already downloaded", name)
            continue
        fetch(entry["download_url"], dest, entry["size"])
        if md5sum(dest) != entry["computed_md5"]:
            raise SystemExit(f"checksum mismatch for {name}; delete it and re-run")
    log.info("%s files are in %s", DEPMAP_RELEASE, args.out)


if __name__ == "__main__":
    main()
