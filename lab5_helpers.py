import numpy as np
import pandas as pd
from scipy import stats


def spot_watchers(sessions, spots, id_column):
    parts = []
    for network, network_spots in spots.groupby("network_code"):
        viewing = sessions.loc[sessions.network_code.eq(network)]
        for spot in network_spots.itertuples():
            ids = viewing.loc[
                viewing.start_ts.le(spot.start_ts)
                & viewing.end_ts.gt(spot.start_ts),
                id_column,
            ].drop_duplicates()
            parts.append(
                pd.DataFrame({id_column: ids.to_numpy(), "spot_id": spot.spot_id})
            )
    return pd.concat(parts, ignore_index=True)


def lift_summary(test, control):
    test = np.asarray(test, dtype=float)
    control = np.asarray(control, dtype=float)
    test_rate = test.mean()
    control_rate = control.mean()
    difference = test_rate - control_rate
    se = np.sqrt(
        test_rate * (1 - test_rate) / len(test)
        + control_rate * (1 - control_rate) / len(control)
    )
    return pd.Series(
        {
            "Test homes": len(test),
            "Control homes": len(control),
            "Test rate": test_rate,
            "Control rate": control_rate,
            "Lift (%)": 100 * difference / control_rate,
            "CI low (%)": 100 * (difference - 1.96 * se) / control_rate,
            "CI high (%)": 100 * (difference + 1.96 * se) / control_rate,
            "p-value": stats.ttest_ind(test, control, equal_var=False).pvalue,
            "Incremental homes": difference * len(test),
        }
    )
