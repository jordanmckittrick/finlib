
import numpy as np
from numpy.typing import NDArray

def crp_performance(crp: NDArray[np.float64], market: NDArray[np.float64]) -> NDArray[np.float64]:
    """Per-period gross return of a constant rebalanced portfolio.

    Contracts a market 3D tensor against a fixed weights vector over the asset
    axis. ``crp`` has shape ``(k,)``; ``market`` has shape ``(M, k, n)`` with
    the asset axis in the MIDDLE. Returns shape ``(M, n)``, ready for
    EnsembleOfReturnsPaths.from_gross.

    M is the number of paths / simulations / scenarios, 
    k is the number of assets, 
    n is the number of periods / time steps.
    """
    crp = np.asarray(crp, dtype=float)
    if crp.shape != (market.shape[1],):
        raise ValueError(
            f"crp must be a 1-D vector of shape (k,) = ({market.shape[1]},); "
            f"got shape {crp.shape}. Pass weights as (k,), not (k, 1)."
        )
    return np.einsum("j,mjn->mn", crp, market)