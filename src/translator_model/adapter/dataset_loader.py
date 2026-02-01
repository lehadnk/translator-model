from typing import Iterator, Tuple

import fsspec
import pandas as pd
from fastparquet import ParquetFile


def create_translation_pairs_generator(
    parquet_path: str, limit: int | None = None
) -> Iterator[Tuple[str, str]]:
    df = pd.read_parquet(parquet_path)
    cnt = 0

    for en, ru in zip(df["translation.en"], df["translation.ru"]):
        if pd.notna(en) and pd.notna(ru):
            yield str(en), str(ru)
            cnt += 1
            if limit is not None and limit >= cnt:
                return


def get_rows_total(parquet_path: str):
    fs, path = fsspec.core.url_to_fs(parquet_path)

    with fs.open(path, "rb") as f:
        pf = ParquetFile(f)
        total = pf.count()
        return total
