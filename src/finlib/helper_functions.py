
import numpy as np
import pandas as pd

def per_period_summary(paths: np.ndarray, threshold: float = 0.0) -> pd.DataFrame:
    """
    Returns a dataframe with some summary statistics for each period across all 
    paths. The input paths has shape (num_paths, num_periods). Reduction occurs 
    ACROSS paths (axis=0), yielding a 1D array of length num_periods. The Index of
    the outputted dataframe is the period number, 1, 2, ..., n. 
    
    Returns a DataFrame with columns:
    - Mean: mean across paths for each period
    - Median: median across paths for each period
    - CI Lower: 2.5th percentile across paths for each period
    - CI Upper: 97.5th percentile across paths for each period
    - Fraction Above: fraction of paths above threshold for each period
    - Fraction Below: fraction of paths below threshold for each period
    - Net Diffusion Index: Fraction Above - Fraction Below for each period
    """
    lo, hi = np.quantile(paths, [0.025, 0.975], axis=0)   # vectorized, not df.apply
    frac_above = (paths > threshold).mean(axis=0)
    frac_below = (paths < threshold).mean(axis=0)
    n = paths.shape[1]
    return pd.DataFrame(
        {
            "Mean": paths.mean(axis=0),
            "Median": np.median(paths, axis=0),
            "CI Lower": lo,
            "CI Upper": hi,
            "Fraction Above": frac_above,
            "Fraction Below": frac_below,
            "Net Diffusion Index": frac_above - frac_below,
        },
        index=pd.RangeIndex(1, n + 1, name="period"),
    )