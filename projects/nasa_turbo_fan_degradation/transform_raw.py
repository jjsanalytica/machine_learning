import pandas as pd
from pathlib import Path

RAW_DIR = Path(r"C:\Users\jacks\repos\data_sets\nasa_turbo_fan_degradation\raw")
INTERIM_DIR = Path(r"C:\Users\jacks\repos\data_sets\nasa_turbo_fan_degradation\interim")

SENSOR_COLUMNS = (
    ['engine_id', 'cycle', 'setting_1', 'setting_2', 'setting_3']
    + [f'sensor_{i}' for i in range(1, 22)]
)

DATASETS = ['FD001', 'FD002', 'FD003', 'FD004']


def convert_sensor_file(txt_path: Path, parquet_path: Path) -> pd.DataFrame:
    """Convert a train_FDxxx.txt or test_FDxxx.txt file to parquet."""
    df = pd.read_csv(
        txt_path,
        sep=r'\s+',
        header=None,
        names=SENSOR_COLUMNS,
    )

    # Cast dtypes explicitly so parquet preserves them
    df['engine_id'] = df['engine_id'].astype('int32')
    df['cycle'] = df['cycle'].astype('int32')
    for col in df.columns:
        if col.startswith(('setting_', 'sensor_')):
            df[col] = df[col].astype('float32')

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(parquet_path, index=False)
    return df


def convert_rul_file(txt_path: Path, parquet_path: Path) -> pd.DataFrame:
    """Convert a RUL_FDxxx.txt file to parquet.

    RUL files contain one number per row — the true remaining useful life
    for each test engine. The row number (1-indexed) corresponds to the
    engine_id in the test file.
    """
    df = pd.read_csv(
        txt_path,
        sep=r'\s+',
        header=None,
        names=['RUL'],
    )
    df.insert(0, 'engine_id', range(1, len(df) + 1))

    df['engine_id'] = df['engine_id'].astype('int32')
    df['RUL'] = df['RUL'].astype('int32')

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(parquet_path, index=False)
    return df


def convert_all(raw_dir: Path, interim_dir: Path) -> None:
    """Convert all 12 raw text files to parquet, preserving dtypes."""
    for dataset in DATASETS:
        print(f"\n{dataset}:")

        train_df = convert_sensor_file(
            raw_dir / f"train_{dataset}.txt",
            interim_dir / f"train_{dataset}.parquet",
        )
        print(f"  train: {len(train_df):,} rows, {train_df['engine_id'].nunique()} engines")

        test_df = convert_sensor_file(
            raw_dir / f"test_{dataset}.txt",
            interim_dir / f"test_{dataset}.parquet",
        )
        print(f"  test:  {len(test_df):,} rows, {test_df['engine_id'].nunique()} engines")

        rul_df = convert_rul_file(
            raw_dir / f"RUL_{dataset}.txt",
            interim_dir / f"RUL_{dataset}.parquet",
        )
        print(f"  RUL:   {len(rul_df):,} values")


if __name__ == "__main__":
    convert_all(RAW_DIR, INTERIM_DIR)
    print("\nDone. Parquet files written to:")
    print(f"  {INTERIM_DIR}")