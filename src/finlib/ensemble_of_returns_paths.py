"""Wealth-path quantities.
 
Shape conventions
-----------------
Time is always the LAST axis. Shape ``(n,)`` is a single path of ``n``
periods; ``(M, n)`` is an ensemble of ``M`` paths. Derived quantities reduce
over the last axis, so per-path statistics are scalars for 1-D input and
shape-``(M,)`` arrays for 2-D input. The container is never squeezed: a
``(1, n)`` input is an ensemble containing one path and yields shape-``(1,)``
results. Degenerate shapes such as ``(M, 1)`` and ``(1, 1)`` are valid.
 
Quantities come in two kinds. PER-PERIOD series (``log_returns``,
``gross_returns``) are raw, one entry per period, and are not cumulative.
CUMULATIVE series each have a ``running_x`` form over time and a ``final_x``
endpoint, defined as ``running_x[..., -1]`` so the two cannot disagree.
 
Length convention: every series is length ``n`` EXCEPT ``running_wealth``,
which is length ``n + 1`` because it (and only it) includes the starting
wealth ``W_0`` -- a real data point on a wealth curve. The remaining series
are not padded with a trivial leading value (a ``1`` on a ratio, a ``0`` on
a log), since that would be vacuous; just remember the single exception.
 
Type conventions
----------------
Units are natural-log (nats) throughout; divide by ``np.log(2)`` at the
display boundary to quote bits. Public constructors accept ``ArrayLike``
(lists, tuples, any dtype) and normalize ONCE to read-only ``float64``
arrays; internals then trust that invariant rather than re-checking
("parse, don't validate" -- annotations document intent, but Python does
not enforce them at runtime, so ``np.asarray`` at the boundary is the
runtime half of the contract). Field annotations below state the
normalized, post-``__init__`` types.
 
``PerPath`` marks a statistic that is a scalar (``np.float64``) for a
single path and shape ``(M,)`` for an ensemble.
"""
 
from __future__ import annotations
 
from dataclasses import dataclass
from functools import cached_property
from typing import TypeAlias
 
import numpy as np
from numpy.typing import ArrayLike, NDArray
import pandas as pd
 
__all__ = ["EnsembleOfReturnsPaths"]
 
FloatArray: TypeAlias = NDArray[np.float64]
PerPath: TypeAlias = np.float64 | FloatArray
 
 
@dataclass(frozen=True, eq=False)
class EnsembleOfReturnsPaths:
    """An immutable path, or ensemble of paths, of per-period log returns.
 
    The canonical representation is ``log_returns[i] = ln(W_i / W_{i-1})``,
    the per-period log gross return in nats. Construct directly from log
    returns or via a named coordinate change: :meth:`from_gross`,
    :meth:`from_wealth`, :meth:`from_log_wealth`,
    :meth:`from_running_growth_rate`. All four are bijective: each input
    determines the path exactly (``w0`` supplied separately where the input
    does not contain it).
 
    Parameters
    ----------
    log_returns : ArrayLike
        Per-period log gross returns, shape ``(n,)`` or ``(M, n)``.
        Normalized to a read-only float64 array.
    w0 : float or ArrayLike, optional
        Starting wealth, default 1.0. Either a scalar applied to every
        path, or shape ``(M,)`` giving each path its own (requires 2-D
        ``log_returns``).
 
    Raises
    ------
    ValueError
        If ``log_returns`` is not 1-D or 2-D, has zero periods, ``w0`` is
        not strictly positive, or an array ``w0`` does not match the
        ensemble shape.
    """
 
    log_returns: FloatArray
    w0: float | FloatArray = 1.0
 
    def __post_init__(self) -> None:
        lr = np.asarray(self.log_returns, dtype=float)
        if lr.ndim not in (1, 2):
            raise ValueError(
                "log_returns must be 1-D (single path) or 2-D (M, n) "
                f"ensemble; got ndim={lr.ndim}."
            )
        if lr.shape[-1] < 1:
            raise ValueError("a path needs at least one period.")
        lr = lr.copy()  # defensive: caller's array stays theirs
        lr.flags.writeable = False  # freeze contents, not just the reference
 
        w0 = np.asarray(self.w0, dtype=float)
        if np.any(w0 <= 0.0):
            raise ValueError("w0 must be strictly positive.")
        if w0.ndim == 0:
            w0_norm: float | FloatArray = float(w0)
        elif w0.ndim == 1 and lr.ndim == 2 and w0.shape == (lr.shape[0],):
            w0_norm = w0.copy()
            w0_norm.flags.writeable = False
        else:
            raise ValueError(
                "w0 must be a scalar, or shape (M,) matching a 2-D "
                f"(M, n) log_returns; got w0 shape {w0.shape} with "
                f"log_returns shape {lr.shape}."
            )
 
        # frozen=True blocks normal assignment, so __post_init__ writes
        # through object.__setattr__ -- the standard frozen-dataclass idiom.
        object.__setattr__(self, "log_returns", lr)
        object.__setattr__(self, "w0", w0_norm)
 
    # ------------------------------------------------------------------ #
    # Constructors: bijective coordinate changes on the same path.        #
    # Named explicitly so the object never sniffs its input and guesses.  #
    # ------------------------------------------------------------------ #
    @classmethod
    def from_gross(cls, gross: ArrayLike, w0: float | ArrayLike = 1.0) -> EnsembleOfReturnsPaths:
        """Construct from per-period gross returns ``1 + r``.
 
        Parameters
        ----------
        gross : ArrayLike
            Gross returns (e.g. 1.5 for +50%, 0.667 for -33.3%), shape
            ``(n,)`` or ``(M, n)``. Must be strictly positive.
        w0 : float or ArrayLike, optional
            Starting wealth; scalar or shape ``(M,)``.
 
        Raises
        ------
        ValueError
            If any gross return is <= 0 (a loss of 100% or more, for
            which the log return is undefined).
        """
        gross_arr = np.asarray(gross, dtype=float)
        if np.any(gross_arr <= 0.0):
            raise ValueError(
                "gross returns must be strictly positive; a value <= 0 "
                "means losing 100% or more, for which the log return is "
                "undefined."
            )
        return cls(np.log(gross_arr), w0)
 
    @classmethod
    def from_wealth(cls, wealth: ArrayLike) -> EnsembleOfReturnsPaths:
        """Construct from a wealth series ``W_0, W_1, ..., W_n``.
 
        Parameters
        ----------
        wealth : ArrayLike
            Strictly positive wealth levels with time as the last axis,
            shape ``(n + 1,)`` or ``(M, n + 1)`` -- one entry more than the
            number of periods. ``w0`` is read from the first entry, so the
            path is fully determined.
 
        Raises
        ------
        ValueError
            If fewer than two wealth points are given, or any is <= 0.
        """
        wealth_arr = np.asarray(wealth, dtype=float)
        if wealth_arr.shape[-1] < 2:
            raise ValueError("need at least two wealth points (W_0 and W_1).")
        if np.any(wealth_arr <= 0.0):
            raise ValueError("wealth must be strictly positive.")
        return cls(np.diff(np.log(wealth_arr), axis=-1), w0=wealth_arr[..., 0])
 
    @classmethod
    def from_log_wealth(cls, log_wealth: ArrayLike) -> EnsembleOfReturnsPaths:
        """Construct from a log-wealth series ``ln W_0, ..., ln W_n``.
 
        Parameters
        ----------
        log_wealth : ArrayLike
            Log wealth levels with time as the last axis, shape
            ``(n + 1,)`` or ``(M, n + 1)``. ``w0`` is recovered as
            ``exp(log_wealth[..., 0])``.
 
        Raises
        ------
        ValueError
            If fewer than two points are given.
        """
        lw = np.asarray(log_wealth, dtype=float)
        if lw.shape[-1] < 2:
            raise ValueError("need at least two log-wealth points.")
        return cls(np.diff(lw, axis=-1), w0=np.exp(lw[..., 0]))
 
    @classmethod
    def from_running_growth_rate(
        cls, running_growth_rate: ArrayLike, w0: float | ArrayLike = 1.0
    ) -> EnsembleOfReturnsPaths:
        """Construct from the running growth-rate series.
 
        Inverts ``g_i = (1/i) * sum_{j<=i} l_j`` exactly via
        ``l_i = i * g_i - (i - 1) * g_{i-1}``, recovering the full path.
 
        Parameters
        ----------
        running_growth_rate : ArrayLike
            Running mean log return ``g_1, ..., g_n`` in nats per period,
            shape ``(n,)`` or ``(M, n)``.
        w0 : float or ArrayLike, optional
            Starting wealth; not contained in the rates, so supply it if
            not 1.
        """
        g = np.asarray(running_growth_rate, dtype=float)
        period_index = np.arange(1, g.shape[-1] + 1, dtype=float)
        cumulative_log = period_index * g  # i * g_i = sum of first i log returns
        return cls(np.diff(cumulative_log, axis=-1, prepend=0.0), w0)
 
    # ------------------------------------------------------------------ #
    # Shape helpers                                                       #
    # ------------------------------------------------------------------ #
    @property
    def num_periods(self) -> int:
        """Number of periods ``n`` (length of the time axis)."""
        return self.log_returns.shape[-1]
 
    @property
    def num_paths(self) -> int:
        """Number of paths ``M`` (1 for a 1-D single path)."""
        return 1 if self.log_returns.ndim == 1 else self.log_returns.shape[0]
 
    # ------------------------------------------------------------------ #
    # Per-period series (length n). Siblings of the log_returns field;    #
    # not cumulative, so no running_/final_ form.                         #
    # ------------------------------------------------------------------ #
    @cached_property
    def gross_returns(self) -> FloatArray:
        """Per-period gross returns ``1 + r_i = exp(log_returns)``.
 
        The per-period sibling of the ``log_returns`` field, and the inverse
        of the :meth:`from_gross` transform.
 
        Returns
        -------
        FloatArray
            Shape ``(n,)`` or ``(M, n)``.
        """
        return np.exp(self.log_returns)
 
    # ------------------------------------------------------------------ #
    # Running (cumulative) series. Vectorised over the leading path axis  #
    # -- no Python loop over paths.                                       #
    # ------------------------------------------------------------------ #
    @cached_property
    def running_log_wealth_ratio(self) -> FloatArray:
        """``ln(W_i / W_0)`` for ``i = 1..n``: cumulative sum of log returns.
 
        Returns
        -------
        FloatArray
            Shape ``(n,)`` or ``(M, n)``.
        """
        return np.cumsum(self.log_returns, axis=-1)
 
    @cached_property
    def running_growth_rate(self) -> FloatArray:
        """``g_i = ln(W_i / W_0) / i`` for ``i = 1..n``, in nats per period.
 
        Returns
        -------
        FloatArray
            Shape ``(n,)`` or ``(M, n)``.
        """
        period_index = np.arange(1, self.num_periods + 1, dtype=float)
        return self.running_log_wealth_ratio / period_index
 
    @cached_property
    def running_cagr(self) -> FloatArray:
        """Compound per-period growth rate through time ``i``: ``exp(g_i) - 1``.
 
        The constant net return that, compounded ``i`` times, turns
        ``W_0`` into ``W_i``. "Annual" only if a period is one year; no
        calendar is assumed. Uses ``expm1`` to stay accurate when ``g_i``
        is small.
 
        Returns
        -------
        FloatArray
            Shape ``(n,)`` or ``(M, n)``.
        """
        return np.expm1(self.running_growth_rate)
 
    @cached_property
    def running_wealth(self) -> FloatArray:
        """Wealth trajectory ``W_0, W_1, ..., W_n``.
 
        Returns
        -------
        FloatArray
            Shape ``(n + 1,)`` or ``(M, n + 1)``: one entry longer than
            the path because the starting wealth ``W_0`` is included. This
            is the sole series of length ``n + 1``.
        """
        # W_i / W_0 = exp(ln(W_i / W_0)) for i = 1..n; the i = 0 entry is
        # exp(0) = 1, supplied by prepending a zero. zeros_like on a
        # one-period slice gives that column the right shape -- (1,) for a
        # single path, (M, 1) for an ensemble -- without any branching.
        leading_zero = np.zeros_like(self.log_returns[..., :1])
        log_ratio = np.concatenate([leading_zero, self.running_log_wealth_ratio], axis=-1)
        wealth_over_w0 = np.exp(log_ratio)
 
        if not isinstance(self.w0, np.ndarray):
            return self.w0 * wealth_over_w0
        # Per-path w0 of shape (M,): numpy broadcasts by aligning shapes
        # from the RIGHT, so (M,) against (M, n + 1) would misalign. Adding
        # a trailing length-1 axis makes it (M, 1): path axes align and the
        # value broadcasts across the n + 1 time points.
        else:
            return self.w0[:, np.newaxis] * wealth_over_w0
 
    @cached_property
    def running_wealth_ratio(self) -> FloatArray:
        """Wealth as a multiple of the start, ``W_i / W_0`` for ``i = 1..n``.
 
        Computed as ``exp(running_log_wealth_ratio)``, so ``W_0`` cancels and
        there is no dependence on whether ``w0`` is scalar or per-path.
 
        Returns
        -------
        FloatArray
            Shape ``(n,)`` or ``(M, n)`` -- length ``n``, NOT ``n + 1``.
            Unlike :attr:`running_wealth`, the trivial ``W_0 / W_0 = 1`` at
            ``i = 0`` is omitted, matching the other running series.
        """
        return np.exp(self.running_log_wealth_ratio)
 
    @cached_property
    def running_net_return(self) -> FloatArray:
        """Net total return through time ``i``: ``W_i / W_0 - 1``.
 
        Returns
        -------
        FloatArray
            Shape ``(n,)`` or ``(M, n)``.
        """
        return self.running_wealth_ratio - 1.0
 
    # ------------------------------------------------------------------ #
    # Final (endpoint) values, each defined as running_x[..., -1].        #
    # ------------------------------------------------------------------ #
    @property
    def final_log_wealth_ratio(self) -> PerPath:
        """``ln(W_n / W_0)``.
 
        Returns
        -------
        PerPath
            Scalar for a single path; shape ``(M,)`` for an ensemble.
        """
        return self.running_log_wealth_ratio[..., -1]
 
    @property
    def final_growth_rate(self) -> PerPath:
        """``ln(W_n / W_0) / n``, in nats per period.
 
        Returns
        -------
        PerPath
            Scalar for a single path; shape ``(M,)`` for an ensemble.
        """
        return self.running_growth_rate[..., -1]
 
    @property
    def final_cagr(self) -> PerPath:
        """``exp(final_growth_rate) - 1``: see :attr:`running_cagr`.
 
        Returns
        -------
        PerPath
            Scalar for a single path; shape ``(M,)`` for an ensemble.
        """
        return self.running_cagr[..., -1]
 
    @property
    def final_wealth(self) -> PerPath:
        """``W_n``.
 
        Returns
        -------
        PerPath
            Scalar for a single path; shape ``(M,)`` for an ensemble.
        """
        return self.running_wealth[..., -1]
 
    @property
    def final_wealth_ratio(self) -> PerPath:
        """``W_n / W_0``: the total growth multiple over the whole path.
 
        Returns
        -------
        PerPath
            Scalar for a single path; shape ``(M,)`` for an ensemble.
        """
        return self.running_wealth_ratio[..., -1]
 
    @property
    def final_net_return(self) -> PerPath:
        """``W_n / W_0 - 1``: net total return over the whole path.
 
        Returns
        -------
        PerPath
            Scalar for a single path; shape ``(M,)`` for an ensemble.
        """
        return self.running_net_return[..., -1]
 
    # ------------------------------------------------------------------ #
    # Path statistics                                                    #
    # ------------------------------------------------------------------ #
    @cached_property
    def log_return_variance(self) -> PerPath:
        """Sample variance (``ddof=1``) of the per-period log returns.
 
        The sigma^2 in the volatility-drag relation ``g ~ mu - sigma^2/2``.
        Needs ``num_periods >= 2``; a single period yields ``nan`` (with a
        numpy warning).
 
        Returns
        -------
        PerPath
            Scalar for a single path; shape ``(M,)`` for an ensemble.
        """
        return self.log_returns.var(axis=-1, ddof=1)
 
    @cached_property
    def max_drawdown(self) -> PerPath:
        """Largest peak-to-trough decline of the wealth curve.
 
        Reported as a positive fraction: 0.25 means a 25% drawdown; 0.0
        means wealth never fell below a previous peak.
 
        Returns
        -------
        PerPath
            Scalar for a single path; shape ``(M,)`` for an ensemble.
        """
        wealth = self.running_wealth
        # Running maximum: peak wealth reached so far at each time.
        # (maximum.accumulate is to max what cumsum is to addition.)
        peak = np.maximum.accumulate(wealth, axis=-1)
        # wealth / peak <= 1 is "fraction of the historical peak retained";
        # its worst (minimum) value over the path gives the max drawdown.
        return 1.0 - (wealth / peak).min(axis=-1)
 
    # ------------------------------------------------------------------ #
    # Cross-sectional (across-path) summary                               #
    # ------------------------------------------------------------------ #
    def summarize_across_paths(
        self,
        ensemble_array: NDArray[np.float64],
        threshold: float = 0.0,
    ) -> pd.DataFrame:
        """Reduce an ensemble of per-period series across paths.
 
        Computes, at each period, the cross-sectional distribution of
        ``ensemble_array`` over the ``M`` paths: central tendency, an empirical
        95% band, and the diffusion statistics relative to ``threshold``.
        This reduces over the PATH axis (``axis=0``); time is the index.
 
        Parameters
        ----------
        ensemble_array : NDArray[np.float64]
            A per-period quantity drawn from THIS object, shape
            ``(M, L)`` -- e.g. ``self.running_growth_rate`` (``L = n``) or
            ``self.running_wealth`` (``L = n + 1``). Passed explicitly so
            the threshold and the quantity stay coupled at the call site;
            requires the 2-D (ensemble) form.
        threshold : float, optional
            The break-even level for the diffusion statistics: 0.0 for
            growth rates / log quantities, 1.0 for wealth-relative levels.
 
        Returns
        -------
        pd.DataFrame
            One row per period (index 1..L, name ``"period"``), with
            columns ``Mean``, ``Median``, ``CI Lower``, ``CI Upper``,
            ``Fraction Above``, ``Fraction Below``, ``Net Diffusion Index``.
            The 95% band is the empirical 2.5/97.5 percentiles across
            paths -- asymmetric in general, not a parametric interval.
 
        Raises
        ------
        ValueError
            If ``ensemble_array`` is not 2-D (a single path has no cross-section).
        """
        ensemble_array = np.asarray(ensemble_array, dtype=float)
        if ensemble_array.ndim != 2:
            raise ValueError(
                "summarize_across_paths needs a 2-D (M, L) ensemble series; "
                f"got ndim={ensemble_array.ndim}. A single path has no cross-section "
                "to reduce over."
            )
        lo, hi = np.quantile(ensemble_array, [0.025, 0.975], axis=0)
        fraction_above = (ensemble_array > threshold).mean(axis=0)
        fraction_below = (ensemble_array < threshold).mean(axis=0)
        periods = pd.RangeIndex(1, ensemble_array.shape[1] + 1, name="period")
        return pd.DataFrame(
            {
                "Mean": ensemble_array.mean(axis=0),
                "Median": np.median(ensemble_array, axis=0),
                "CI Lower": lo,
                "CI Upper": hi,
                "Fraction Above": fraction_above,
                "Fraction Below": fraction_below,
                "Net Diffusion Index": fraction_above - fraction_below,
            },
            index=periods,
        )