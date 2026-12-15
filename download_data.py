"""Fetch MovieLens Latest Small once for the demo and evaluation."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import requests

DATA = Path(__file__).resolve().with_name("data")
URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
# Pin the September 2018 release used for the results in README.md.
SHA256 = "696d65a3dfceac7c45750ad32df2c259311949efec81f0f144fdfb91ebc9e436"
FILES = ("movies.csv", "ratings.csv", "README.txt")


class DataError(Exception):
    """MovieLens could not be downloaded or saved."""


def ensure_data():
    missing = [name for name in FILES if not (DATA / name).is_file()]
    if not missing:
        return

    try:
        response = requests.get(URL, timeout=(10, 60))
        response.raise_for_status()
        if sha256(response.content).hexdigest() != SHA256:
            raise DataError("The MovieLens download does not match the September 2018 release.")

        # A failed write must never leave a partial CSV in the cache.
        DATA.mkdir(exist_ok=True)
        with ZipFile(BytesIO(response.content)) as archive, TemporaryDirectory(dir=DATA) as tmp:
            for name in missing:
                path = Path(tmp) / name
                path.write_bytes(archive.read(f"ml-latest-small/{name}"))
                path.replace(DATA / name)
    except (requests.RequestException, OSError) as exc:
        raise DataError(
            "Could not prepare MovieLens data. Check your connection and write access "
            f"to data/, then run `python download_data.py` again. {exc}"
        ) from exc


if __name__ == "__main__":
    try:
        ensure_data()
    except DataError as exc:
        raise SystemExit(str(exc))
    print(f"MovieLens Latest Small is ready in {DATA}")
