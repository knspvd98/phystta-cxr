"""Split selection for the NIH four-finding expert panel."""

import pandas as pd


def expert_test_rows(table: pd.DataFrame) -> pd.DataFrame:
    columns = [name for name in table.columns if name.strip().casefold() == "set id"]
    if len(columns) != 1:
        raise ValueError("Expected one Set ID column")
    mask = table[columns[0]].astype(str).str.strip().str.casefold() == "test"
    if not mask.any():
        raise ValueError("No expert test rows")
    return table.loc[mask].copy()
