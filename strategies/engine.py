"""
Strategy Engine v3
Multi-timeframe: 1m, 5m, 15m, 1h, 4h
Strategies: Scalping + Swing + Price Action + Ichimoku + Supertrend + Elliott Wave
Requires AI + multi-TF score >= threshold to enter.
"""
import pandas as pd
from typing import Dict, List, Optional, Tuple
from loguru import logger

from core.indicators import IndicatorEngine
from ai.ensemble import AIEnsembleV3
from config.settings import settings


class StrategyResult:
    def __init__(self, action: str, direction: str, confidence: float, reason: str, indicators: Dict):
        self.action = action
        self.direction = direction
        self.confidence = confidence
        self.reason = reason
        self.indicators = indicators

    def __repr__(self):
        return f"<{self.action} {self.direction} {self.confidence:.0%} — {self.reason}>"


class MultiTFAnalyzer:
    """Scores a direction across all timeframes"""

    def score(self, engines: Dict[str, IndicatorEngine], direction: str) -> Tuple[float, List[str]]:
        total_score = 0.0
        all_signals = []
        weights = {"1m": 0.1, "5m": 0.2, "15m": 0.35, "1h": 0.25, "4h": 0.1}

        for tf, eng in engines.items():
            weight = weights.get(tf, 0.2)
            score, signals = eng.get_multi_tf_score(direction)
            total_score += score * weight
            all_signals.extend([f"{tf}:{s}" for s in signals])

        return round(total_score, 2), all_signals


class ScalpingStrategy:
    name = "Scalp"

    def analyze(self, ind: Dict) -> Optional[Tuple[str, float]]:
        score = 0

        # Long conditions
        if ind.get("ema_8", 0) > ind.get("ema_21", 0):
            score += 1
        if 45 < (ind.get("rsi") or 50) < 65:
            score += 1
        if (ind.get("macd_histogram") or 0) > 0:
            score += 1
        if (ind.get("volume_ratio") or 1) > 1.3:
            score += 1
        if ind.get("strong_buying"):
            score += 1.5
        if ind.get("hammer") or ind.get("bullish_engulfing") or ind.get("morning_star"):
            score += 1
        if ind.get("supertrend_dir", 0) == 1:
            score += 1
        if ind.get("ha_bullish") and (ind.get("ha_streak") or 0) >= 3:
            score += 1

        if score >= 5:
            return "long", min(score / 8, 0.95)

        score = 0
        if ind.get("ema_8", 0) < ind.get("ema_21", 0):
            score += 1
        if 35 < (ind.get("rsi") or 50) < 55:
            score += 1
        if (ind.get("macd_histogram") or 0) < 0:
            score += 1
        if (ind.get("volume_ratio") or 1) > 1.3:
            score += 1
        if ind.get("strong_selling"):
            score += 1.5
        if ind.get("shooting_star") or ind.get("bearish_engulfing") or ind.get("evening_star"):
            score += 1
        if ind.get("supertrend_dir", 0) == -1:
            score += 1
        if not ind.get("ha_bullish") and (ind.get("ha_streak") or 0) <= -3:
            score += 1

        if score >= 5:
            return "short", min(score / 8, 0.95)

        return None


class SwingStrategy:
    name = "Swing"

    def analyze(self, ind_15m: Dict, ind_1h: Dict) -> Optional[Tuple[str, float]]:
        adx = ind_1h.get("adx") or 0
        if adx < 22:
            return None

        score = 0
        if adx > 30: score += 1

        bull_align = (ind_1h.get("ema_8", 0) > ind_1h.get("ema_21", 0) > ind_1h.get("ema_50", 0))
        bear_align = (ind_1h.get("ema_8", 0) < ind_1h.get("ema_21", 0) < ind_1h.get("ema_50", 0))

        price_above_vwap = ind_1h.get("close", 0) > (ind_1h.get("vwap") or ind_1h.get("close", 0))
        plus_di = ind_1h.get("plus_di") or 0
        minus_di = ind_1h.get("minus_di") or 0

        if bull_align and price_above_vwap and plus_di > minus_di:
            score += 2
            if ind_1h.get("ichi_above_cloud"): score += 1.5
            if ind_1h.get("ichi_tk_cross_bull"): score += 1
            if ind_15m.get("likely_wave3_bull"): score += 1.5
            if score >= 5:
                return "long", min(score / 7, 0.92)

        score = 0
        if adx > 30: score += 1
        if bear_align and not price_above_vwap and minus_di > plus_di:
            score += 2
            if ind_1h.get("ichi_below_cloud"): score += 1.5
            if ind_1h.get("ichi_tk_cross_bear"): score += 1
            if ind_15m.get("likely_wave3_bear"): score += 1.5
            if score >= 5:
                return "short", min(score / 7, 0.92)

        return None


class ElliottWaveStrategy:
    name = "Elliott"

    def analyze(self, ind: Dict) -> Optional[Tuple[str, float]]:
        if ind.get("wave5_exhaustion"):
            return None  # Don't enter on exhaustion

        if ind.get("likely_wave3_bull") and ind.get("ichi_above_cloud") and ind.get("supertrend_dir", 0) == 1:
            return "long", 0.85

        if ind.get("likely_wave3_bear") and ind.get("ichi_below_cloud") and ind.get("supertrend_dir", 0) == -1:
            return "short", 0.85

        return None


class StrategyEngine:
    def __init__(self):
        self.ai = AIEnsembleV3()
        self.mt_analyzer = MultiTFAnalyzer()
        self.scalping = ScalpingStrategy()
        self.swing = SwingStrategy()
        self.elliott = ElliottWaveStrategy()

    async def analyze(
        self,
        ohlcv_map: Dict[str, List],  # {"1m": [...], "5m": [...], "15m": [...], "1h": [...], "4h": [...]}
        symbol: str,
        funding_rate: float = 0.0,
        open_interest: float = 0.0,
    ) -> StrategyResult:

        # Build indicator engines per timeframe
        engines = {}
        for tf, ohlcv in ohlcv_map.items():
            if ohlcv and len(ohlcv) >= 50:
                engines[tf] = IndicatorEngine(ohlcv, funding_rate, open_interest)

        if "15m" not in engines:
            return StrategyResult("HOLD", "none", 0.0, "insufficient_15m_data", {})

        ind_15m = engines["15m"].get_latest()
        ind_1h = engines["1h"].get_latest() if "1h" in engines else {}
        ind_4h = engines["4h"].get_latest() if "4h" in engines else {}

        # AI prediction on primary timeframe
        ai_result = self.ai.predict(engines["15m"].get_dataframe())
        regime = self.ai.assess_market_regime(engines["15m"].get_dataframe())

        ai_signal = ai_result.get("signal", "HOLD")
        ai_conf = ai_result.get("confidence", 0.0)

        logger.debug(f"{symbol} | AI:{ai_signal}({ai_conf:.0%}) | Regime:{regime['regime']}")

        # Rule-based signals
        scalp = self.scalping.analyze(ind_15m)
        swing = self.swing.analyze(ind_15m, ind_1h) if ind_1h else None
        elliott = self.elliott.analyze(ind_15m)

        # Collect candidates
        candidates = []
        if scalp: candidates.append(("scalp", scalp[0], scalp[1]))
        if swing: candidates.append(("swing", swing[0], swing[1]))
        if elliott: candidates.append(("elliott", elliott[0], elliott[1]))

        for name, direction, conf in candidates:
            expected_ai = "BUY" if direction == "long" else "SELL"
            if ai_signal != expected_ai or ai_conf < 0.55:
                continue

            # Multi-timeframe score check
            mtf_score, mtf_signals = self.mt_analyzer.score(engines, direction)
            if mtf_score < 2.5:
                continue

            final_conf = (ai_conf * 0.5 + conf * 0.3 + min(mtf_score / 10, 1.0) * 0.2)
            reason = f"ai+{name} mtf={mtf_score:.1f} regime={regime['regime']} signals=[{','.join(mtf_signals[:5])}]"

            return StrategyResult(
                action="ENTER",
                direction=direction,
                confidence=round(final_conf, 3),
                reason=reason,
                indicators={**ind_15m, "regime": regime, "ai": ai_result, "ind_4h": ind_4h},
            )

        return StrategyResult(
            action="HOLD", direction="none", confidence=0.0,
            reason=f"no_consensus AI:{ai_signal}({ai_conf:.0%}) regime:{regime['regime']}",
            indicators={**ind_15m, "regime": regime, "ai": ai_result},
        )

    def check_exit(self, position: Dict, ind: Dict) -> Tuple[bool, str]:
        direction = position.get("direction", "long")
        rsi = ind.get("rsi") or 50

        if direction == "long":
            if rsi > 83: return True, "rsi_overbought"
            if ind.get("bearish_engulfing") or ind.get("three_black_crows"): return True, "reversal_pattern"
            if ind.get("supertrend_dir", 1) == -1 and ind.get("ichi_below_cloud"): return True, "trend_reversal"
            if ind.get("wave5_exhaustion") and rsi > 70: return True, "wave5_exhaustion"
        else:
            if rsi < 17: return True, "rsi_oversold"
            if ind.get("bullish_engulfing") or ind.get("three_white_soldiers"): return True, "reversal_pattern"
            if ind.get("supertrend_dir", -1) == 1 and ind.get("ichi_above_cloud"): return True, "trend_reversal"
            if ind.get("wave5_exhaustion") and rsi < 30: return True, "wave5_exhaustion"

        return False, ""
