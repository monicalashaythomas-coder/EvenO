"""
Ensemble decision layer -- Even/Odd variant.

Same guiding principle and refinements as digit_over_bot's ensemble.py (see
that file's docstring for the full rationale: inverse-variance combination
of quantitative votes, chi-square as a direction-only gate never a
magnitude vote, multiple-testing discipline via min_edge + SE multiple +
minimum agreement count, live EV check happens later in executor.py, and a
calibration circuit breaker in learner.py).

Two real differences from the Over/Under ensemble, both because Even/Odd
splits the digit space exactly in half:

1. No barrier. p_fair is fixed at 0.5 -- always 5 even digits, 5 odd
   digits -- so there's no BARRIER setting to thread through, and no
   dependency on which barrier value was chosen.
2. Bidirectional. digit_over_bot's ensemble only ever proposes "Over" and
   skips outright when the edge points the other way ("this bot only
   trades Over"), because Over/Under's p_fair depends on the barrier and
   Under isn't symmetric with it in this codebase. Even/Odd has no such
   asymmetry -- a combined edge favoring Even fires DIGITEVEN, one
   favoring Odd fires DIGITODD. Every signal is usable, not just half of
   them.

Three more model layers on top of what's described above, added to widen
the ensemble beyond "does the marginal distribution look off" (chi-square)
and "does one specific recent history look off" (Markov):

- Ljung-Box (src/stats/ljung_box.py) and the runs test
  (src/stats/runs_test.py) are GATES, exactly like chi-square -- they
  detect whether a specific kind of structure (joint multi-lag
  autocorrelation; lag-1 streak/alternation behavior) is present and which
  way it points, but don't feed the inverse-variance edge combination
  themselves. They only count toward `agreement_count` when significant
  AND pointing the same way as the combined quantitative edge.
- ARMA (src/stats/arma.py) IS a quantitative vote, same shape as zscore and
  each Markov order -- it produces its own edge/se and enters the
  inverse-variance combination and the significant-agreement count exactly
  like they do.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from src.stats import arma
from src.stats.chi_square import ChiSquareResult, goodness_of_fit
from src.stats.ljung_box import LjungBoxResult, joint_autocorrelation_test
from src.stats.markov import MarkovEstimate, MarkovLayer
from src.stats.runs_test import RunsTestResult, runs_test
from src.stats.zscore import ZScoreResult, even_proportion_test

P_FAIR = 0.5


class Direction(str, Enum):
    EVEN = "EVEN"
    ODD = "ODD"


@dataclass
class ModelVote:
    name: str
    available: bool
    edge: float | None = None          # p_hat - 0.5, signed (positive => favors Even)
    se: float | None = None
    significant: bool = False
    weight: float = 1.0


@dataclass
class EnsembleResult:
    symbol: str
    p_fair: float
    n: int
    votes: list[ModelVote]
    combined_edge: float | None
    combined_se: float | None
    direction: Direction | None
    agreement_count: int
    votes_available: int
    should_trade: bool
    reasons: list[str] = field(default_factory=list)
    chi2: ChiSquareResult | None = None
    zscore: ZScoreResult | None = None
    markov_per_order: dict[int, MarkovEstimate | None] = field(default_factory=dict)
    ljung_box: LjungBoxResult | None = None
    runs: RunsTestResult | None = None


class Ensemble:
    def __init__(
        self,
        alpha: float,
        min_edge: float,
        min_edge_sigma_multiple: float,
        min_models_agreeing: int,
        min_markov_state_count: float,
        ljung_box_lags: int = 10,
        arma_ar_order: int = 3,
        arma_ma_order: int = 1,
        arma_min_n: int = 150,
    ) -> None:
        self.alpha = alpha
        self.min_edge = min_edge
        self.min_edge_sigma_multiple = min_edge_sigma_multiple
        self.min_models_agreeing = min_models_agreeing
        self.min_markov_state_count = min_markov_state_count
        self.ljung_box_lags = ljung_box_lags
        self.arma_ar_order = arma_ar_order
        self.arma_ma_order = arma_ma_order
        self.arma_min_n = arma_min_n

    def evaluate(
        self,
        symbol: str,
        digits_window: list[int],
        markov: MarkovLayer,
        model_weights: dict[str, float],
    ) -> EnsembleResult:
        n = len(digits_window)
        reasons: list[str] = []

        chi2 = goodness_of_fit(digits_window, self.alpha)
        zscore = even_proportion_test(digits_window, self.alpha)
        markov_orders = markov.predict_per_order(digits_window, self.min_markov_state_count)
        ljung_box = joint_autocorrelation_test(digits_window, self.ljung_box_lags, self.alpha)
        runs = runs_test(digits_window, self.alpha)
        arma_result = arma.evaluate(
            digits_window, self.arma_ar_order, self.arma_ma_order, self.alpha, self.arma_min_n
        )

        votes: list[ModelVote] = []

        if zscore is not None:
            votes.append(
                ModelVote(
                    name="zscore",
                    available=True,
                    edge=zscore.edge,
                    se=(P_FAIR * (1 - P_FAIR) / zscore.n) ** 0.5,
                    significant=zscore.significant,
                    weight=model_weights.get("zscore", 1.0),
                )
            )
        else:
            votes.append(ModelVote(name="zscore", available=False))

        if arma_result is not None:
            votes.append(
                ModelVote(
                    name="arma",
                    available=True,
                    edge=arma_result.edge,
                    se=arma_result.se,
                    significant=arma_result.significant,
                    weight=model_weights.get("arma", 1.0),
                )
            )
        else:
            votes.append(ModelVote(name="arma", available=False))

        for order in sorted(markov_orders.keys()):
            est = markov_orders[order]
            name = f"markov_order_{order}"
            if est is None:
                votes.append(ModelVote(name=name, available=False))
                continue
            p_hat = est.p_even()
            se = max((p_hat * (1 - p_hat) / max(est.state_count, 1.0)) ** 0.5, 1e-6)
            edge = p_hat - P_FAIR
            significant = abs(edge) >= 2.0 * se
            votes.append(
                ModelVote(
                    name=name,
                    available=True,
                    edge=edge,
                    se=se,
                    significant=significant,
                    weight=model_weights.get(name, 1.0),
                )
            )

        quant_votes = [v for v in votes if v.available and v.edge is not None and v.se]
        if quant_votes:
            precision_sum = sum(v.weight / (v.se**2) for v in quant_votes)
            combined_edge = sum(v.weight * v.edge / (v.se**2) for v in quant_votes) / precision_sum
            combined_se = (1.0 / precision_sum) ** 0.5
        else:
            combined_edge = None
            combined_se = None

        proposed_even = (combined_edge or 0.0) > 0

        chi2_vote_agrees = False
        if chi2 is not None:
            chi2_direction_even = chi2.even_direction_score > 0
            chi2_vote_agrees = chi2.significant and (chi2_direction_even == proposed_even)

        lb_vote_agrees = False
        if ljung_box is not None and ljung_box.significant:
            ref_idx = -ljung_box.dominant_lag
            if abs(ref_idx) <= len(digits_window):
                ref_even = digits_window[ref_idx] % 2 == 0
                lb_direction_even = ref_even if ljung_box.dominant_direction > 0 else not ref_even
                lb_vote_agrees = lb_direction_even == proposed_even

        runs_vote_agrees = False
        if runs is not None:
            runs_vote_agrees = runs.significant and (runs.predicted_even == proposed_even)

        direction = None
        if combined_edge is not None:
            direction = Direction.EVEN if proposed_even else Direction.ODD

        agreement_count = 0
        votes_available = 0
        for v in votes:
            if not v.available or v.edge is None:
                continue
            votes_available += 1
            same_direction = (v.edge > 0) == proposed_even
            if same_direction and v.significant:
                agreement_count += 1
        for gate_present, gate_agrees in (
            (chi2 is not None, chi2_vote_agrees),
            (ljung_box is not None, lb_vote_agrees),
            (runs is not None, runs_vote_agrees),
        ):
            if gate_present:
                votes_available += 1
                if gate_agrees:
                    agreement_count += 1

        should_trade = False
        abs_edge = abs(combined_edge) if combined_edge is not None else None
        if combined_edge is None or combined_se is None or abs_edge is None:
            reasons.append("insufficient data for a combined estimate")
        elif abs_edge < self.min_edge:
            reasons.append(f"|combined edge| {abs_edge:.4f} below floor {self.min_edge:.4f}")
        elif abs_edge < self.min_edge_sigma_multiple * combined_se:
            reasons.append(
                f"|combined edge| {abs_edge:.4f} doesn't clear "
                f"{self.min_edge_sigma_multiple:g}x its own SE ({combined_se:.4f})"
            )
        elif agreement_count < self.min_models_agreeing:
            reasons.append(
                f"only {agreement_count}/{votes_available} independent models agree "
                f"(need {self.min_models_agreeing})"
            )
        else:
            should_trade = True
            reasons.append(
                f"{agreement_count}/{votes_available} models agree on {direction.value}, "
                f"edge={combined_edge:+.4f} ({combined_edge / combined_se:+.1f} SE)"
            )

        return EnsembleResult(
            symbol=symbol,
            p_fair=P_FAIR,
            n=n,
            votes=votes,
            combined_edge=combined_edge,
            combined_se=combined_se,
            direction=direction,
            agreement_count=agreement_count,
            votes_available=votes_available,
            should_trade=should_trade,
            reasons=reasons,
            chi2=chi2,
            zscore=zscore,
            markov_per_order=markov_orders,
            ljung_box=ljung_box,
            runs=runs,
        )


def _fmt_vote(v: ModelVote) -> str:
    if not v.available:
        return f"{v.name}=n/a"
    sig = "*" if v.significant else " "
    return f"{v.name}={v.edge:+.4f}{sig}(se={v.se:.4f},w={v.weight:.2f})"


def _fmt_chi2(chi2: ChiSquareResult | None) -> str:
    if chi2 is None:
        return "chi2=n/a"
    sig = "*" if chi2.significant else " "
    direction = "even" if chi2.even_direction_score > 0 else "odd"
    return f"chi2=p{chi2.p_value:.3f}{sig}({direction})"


def _fmt_ljung_box(lb: LjungBoxResult | None) -> str:
    if lb is None:
        return "lb=n/a"
    sig = "*" if lb.significant else " "
    return f"lb=p{lb.p_value:.3f}{sig}(lag{lb.dominant_lag},r={lb.dominant_direction:+.3f})"


def _fmt_runs(runs: RunsTestResult | None) -> str:
    if runs is None:
        return "runs=n/a"
    sig = "*" if runs.significant else " "
    call = "even" if runs.predicted_even else "odd"
    return f"runs=z{runs.z:+.2f}{sig}({call})"


def describe(result: EnsembleResult) -> str:
    votes_str = " ".join(_fmt_vote(v) for v in result.votes)
    chi2_str = _fmt_chi2(result.chi2)
    lb_str = _fmt_ljung_box(result.ljung_box)
    runs_str = _fmt_runs(result.runs)
    if result.combined_edge is not None and result.combined_se is not None:
        se = result.combined_se
        combined_str = (
            f"combined={result.combined_edge:+.4f}"
            f"(se={se:.4f}, {result.combined_edge / se if se else 0.0:+.1f}SE)"
        )
    else:
        combined_str = "combined=n/a"
    verdict = f"TRADE {result.direction.value}" if result.should_trade and result.direction else "skip"
    reason = result.reasons[-1] if result.reasons else ""
    return (
        f"{result.symbol} n={result.n} | {votes_str} {chi2_str} {lb_str} {runs_str} | {combined_str} "
        f"| agree={result.agreement_count}/{result.votes_available} | {verdict}: {reason}"
    )
