"""
Advanced AI Ensemble v3
Five-model ensemble: LSTM + XGBoost + Reinforcement Learning + Random Forest + Gradient Boosting
Each model votes; final signal is weighted by historical accuracy of each model.
"""
import numpy as np
import pandas as pd
import pickle
import os
from typing import Dict, List, Tuple
from loguru import logger
from datetime import datetime

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import xgboost as xgb


class LSTMPredictor:
    """LSTM neural network for sequence-based price prediction"""

    def __init__(self, model_path: str):
        self.model_path = model_path
        self.model = None
        self.scaler = MinMaxScaler()
        self.sequence_length = 30
        self.is_trained = False

    def _build_model(self, input_shape):
        try:
            from tensorflow import keras
            model = keras.Sequential([
                keras.layers.LSTM(128, return_sequences=True, input_shape=input_shape),
                keras.layers.Dropout(0.2),
                keras.layers.LSTM(64, return_sequences=False),
                keras.layers.Dropout(0.2),
                keras.layers.Dense(32, activation="relu"),
                keras.layers.Dense(3, activation="softmax"),  # HOLD, BUY, SELL
            ])
            model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
            return model
        except Exception as e:
            logger.error(f"LSTM build error: {e}")
            return None

    def prepare_sequences(self, features: np.ndarray, labels: np.ndarray):
        X, y = [], []
        for i in range(self.sequence_length, len(features)):
            X.append(features[i - self.sequence_length:i])
            y.append(labels[i])
        return np.array(X), np.array(y)

    def train(self, df: pd.DataFrame, feature_cols: List[str], labels: np.ndarray) -> Dict:
        try:
            from tensorflow import keras
            features = df[feature_cols].fillna(0).values
            features_scaled = self.scaler.fit_transform(features)

            X, y = self.prepare_sequences(features_scaled, labels[len(labels) - len(features_scaled):])
            if len(X) < 50:
                return {"error": "insufficient_sequences"}

            split = int(len(X) * 0.8)
            X_train, X_test = X[:split], X[split:]
            y_train, y_test = y[:split], y[split:]

            self.model = self._build_model((self.sequence_length, X.shape[2]))
            if not self.model:
                return {"error": "model_build_failed"}

            self.model.fit(
                X_train, y_train, epochs=20, batch_size=32,
                validation_data=(X_test, y_test), verbose=0
            )

            _, acc = self.model.evaluate(X_test, y_test, verbose=0)
            self.is_trained = True
            self._save()
            logger.info(f"✅ LSTM trained | accuracy: {acc:.2%}")
            return {"accuracy": acc}
        except Exception as e:
            logger.error(f"LSTM training error: {e}")
            return {"error": str(e)}

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Returns probability array [hold, buy, sell]"""
        try:
            if not self.is_trained or self.model is None:
                return np.array([0.33, 0.33, 0.34])
            scaled = self.scaler.transform(features)
            if len(scaled) < self.sequence_length:
                return np.array([0.33, 0.33, 0.34])
            seq = scaled[-self.sequence_length:].reshape(1, self.sequence_length, -1)
            return self.model.predict(seq, verbose=0)[0]
        except Exception:
            return np.array([0.33, 0.33, 0.34])

    def _save(self):
        try:
            self.model.save(f"{self.model_path}/lstm_model.keras")
            with open(f"{self.model_path}/lstm_scaler.pkl", "wb") as f:
                pickle.dump(self.scaler, f)
        except Exception as e:
            logger.error(f"LSTM save error: {e}")

    def _load(self):
        try:
            from tensorflow import keras
            self.model = keras.models.load_model(f"{self.model_path}/lstm_model.keras")
            with open(f"{self.model_path}/lstm_scaler.pkl", "rb") as f:
                self.scaler = pickle.load(f)
            self.is_trained = True
            logger.info("✅ LSTM model loaded")
        except Exception:
            pass


class RLTradingAgent:
    """
    Reinforcement Learning agent using Stable Baselines3 PPO.
    Learns optimal trading policy from environment simulation.
    """

    def __init__(self, model_path: str):
        self.model_path = model_path
        self.model = None
        self.is_trained = False

    def train(self, df: pd.DataFrame, feature_cols: List[str]) -> Dict:
        try:
            from stable_baselines3 import PPO
            from stable_baselines3.common.env_util import make_vec_env
            import gymnasium as gym

            env = TradingEnv(df, feature_cols)
            self.model = PPO("MlpPolicy", env, verbose=0, n_steps=512, batch_size=64)
            from config.settings import settings
            self.model.learn(total_timesteps=settings.RL_TRAINING_TIMESTEPS)
            self.model.save(f"{self.model_path}/rl_ppo_model")
            self.is_trained = True
            logger.info("✅ RL agent trained")
            return {"status": "trained", "timesteps": settings.RL_TRAINING_TIMESTEPS}
        except Exception as e:
            logger.error(f"RL training error: {e}")
            return {"error": str(e)}

    def predict(self, obs: np.ndarray) -> np.ndarray:
        """Returns probability array [hold, buy, sell]"""
        try:
            if not self.is_trained or self.model is None:
                return np.array([0.33, 0.33, 0.34])
            action, _ = self.model.predict(obs, deterministic=True)
            proba = np.array([0.1, 0.1, 0.1])
            proba[int(action)] = 0.8
            proba = proba / proba.sum()
            return proba
        except Exception:
            return np.array([0.33, 0.33, 0.34])

    def _load(self):
        try:
            from stable_baselines3 import PPO
            self.model = PPO.load(f"{self.model_path}/rl_ppo_model")
            self.is_trained = True
            logger.info("✅ RL model loaded")
        except Exception:
            pass


class TradingEnv:
    """Simple gymnasium environment for RL training"""

    def __init__(self, df: pd.DataFrame, feature_cols: List[str]):
        try:
            import gymnasium as gym
            self.df = df[feature_cols].fillna(0)
            self.current_step = 0
            self.max_steps = len(df) - 1
            n_features = len(feature_cols)
            self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(n_features,), dtype=np.float32)
            self.action_space = gym.spaces.Discrete(3)  # 0=hold, 1=buy, 2=sell
        except Exception as e:
            logger.error(f"TradingEnv init error: {e}")

    def reset(self, seed=None):
        self.current_step = 0
        return self.df.iloc[0].values.astype(np.float32), {}

    def step(self, action):
        self.current_step += 1
        done = self.current_step >= self.max_steps

        if self.current_step < len(self.df):
            obs = self.df.iloc[self.current_step].values.astype(np.float32)
        else:
            obs = self.df.iloc[-1].values.astype(np.float32)

        # Simple reward: correct direction gets positive reward
        if self.current_step < self.max_steps:
            price_change = self.df["close"].iloc[self.current_step + 1] - self.df["close"].iloc[self.current_step] if "close" in self.df.columns else 0
            if action == 1 and price_change > 0:
                reward = abs(price_change) / self.df["close"].iloc[self.current_step] * 100
            elif action == 2 and price_change < 0:
                reward = abs(price_change) / self.df["close"].iloc[self.current_step] * 100
            else:
                reward = -0.001
        else:
            reward = 0

        return obs, reward, done, False, {}


class AIEnsembleV3:
    """
    Five-model ensemble AI:
    LSTM (35%) + XGBoost (25%) + RF (20%) + GB (15%) + RL (5%)
    Weights adjust based on each model's recent accuracy.
    """

    SIGNAL_MAP = {0: "HOLD", 1: "BUY", 2: "SELL"}
    BASE_WEIGHTS = {"lstm": 0.35, "xgb": 0.25, "rf": 0.20, "gb": 0.15, "rl": 0.05}

    def __init__(self, model_path: str = "models/"):
        self.model_path = model_path
        os.makedirs(model_path, exist_ok=True)

        self.lstm = LSTMPredictor(model_path)
        self.rl_agent = RLTradingAgent(model_path)

        self.xgb_model = xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, use_label_encoder=False,
            eval_metric="mlogloss", random_state=42
        )
        self.rf_model = RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_split=5, random_state=42, n_jobs=-1
        )
        self.gb_model = GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.05, max_depth=5, random_state=42
        )
        self.scaler = StandardScaler()
        self.weights = dict(self.BASE_WEIGHTS)
        self.is_trained = False
        self._load_models()

    # ─── Feature Engineering ─────────────────────────────────────────────────

    def _get_feature_cols(self) -> List[str]:
        return [
            "rsi", "rsi_bullish_div", "rsi_bearish_div",
            "macd_histogram", "macd_cross_up", "macd_cross_dn",
            "stoch_k", "stoch_d",
            "ema_8", "ema_21", "ema_50", "adx", "plus_di", "minus_di",
            "bb_pct", "bb_width", "bb_squeeze",
            "atr_pct", "volume_ratio",
            "ha_bullish", "ha_streak",
            "ichi_above_cloud", "ichi_below_cloud", "ichi_bull_cloud",
            "ichi_tk_cross_bull", "ichi_tk_cross_bear",
            "supertrend_dir", "supertrend_cross_bull", "supertrend_cross_bear",
            "cvd_bull_div", "cvd_bear_div",
            "buy_pressure", "strong_buying", "strong_selling",
            "likely_wave3_bull", "likely_wave3_bear", "wave5_exhaustion",
            "bullish_engulfing", "bearish_engulfing",
            "three_white_soldiers", "three_black_crows",
            "morning_star", "evening_star",
        ]

    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = self._get_feature_cols()
        available = [c for c in cols if c in df.columns]
        features = df[available].copy()
        for col in cols:
            if col not in features.columns:
                features[col] = 0
        # Add return features
        for period in [3, 5, 10, 20]:
            features[f"return_{period}"] = df["close"].pct_change(period)
        return features[cols + [f"return_{p}" for p in [3, 5, 10, 20]]].fillna(0)

    def create_labels(self, df: pd.DataFrame, forward=3, threshold=0.004) -> np.ndarray:
        future = df["close"].pct_change(forward).shift(-forward)
        labels = np.zeros(len(df))
        labels[future > threshold] = 1
        labels[future < -threshold] = 2
        return labels

    # ─── Training ─────────────────────────────────────────────────────────────

    def train(self, df: pd.DataFrame) -> Dict:
        logger.info("🧠 Training 5-model AI ensemble...")
        features = self.prepare_features(df)
        labels = self.create_labels(df)
        feature_cols = features.columns.tolist()

        X = features.values
        y = labels[:len(X)]

        if len(X) < 100:
            return {"error": "insufficient_data", "samples": len(X)}

        X_scaled = self.scaler.fit_transform(X)
        split = int(len(X) * 0.8)
        X_train, X_test = X_scaled[:split], X_scaled[split:]
        y_train, y_test = y[:split], y[split:]

        results = {}

        # XGBoost
        try:
            self.xgb_model.fit(X_train, y_train)
            xgb_acc = accuracy_score(y_test, self.xgb_model.predict(X_test))
            results["xgb"] = xgb_acc
            logger.info(f"  XGBoost: {xgb_acc:.2%}")
        except Exception as e:
            logger.error(f"XGB training: {e}")
            results["xgb"] = 0

        # Random Forest
        try:
            self.rf_model.fit(X_train, y_train)
            rf_acc = accuracy_score(y_test, self.rf_model.predict(X_test))
            results["rf"] = rf_acc
            logger.info(f"  Random Forest: {rf_acc:.2%}")
        except Exception as e:
            logger.error(f"RF training: {e}")
            results["rf"] = 0

        # Gradient Boosting
        try:
            self.gb_model.fit(X_train, y_train)
            gb_acc = accuracy_score(y_test, self.gb_model.predict(X_test))
            results["gb"] = gb_acc
            logger.info(f"  Gradient Boosting: {gb_acc:.2%}")
        except Exception as e:
            logger.error(f"GB training: {e}")
            results["gb"] = 0

        # LSTM (uses raw unscaled features with its own scaler)
        lstm_result = self.lstm.train(features, feature_cols, y)
        results["lstm"] = lstm_result.get("accuracy", 0)

        # RL agent
        rl_result = self.rl_agent.train(df, feature_cols[:10])
        results["rl"] = 0.5  # RL accuracy is measured differently

        # Adjust ensemble weights by accuracy
        total_acc = sum(results.values()) or 1
        self.weights = {k: results.get(k, 0) / total_acc for k in self.BASE_WEIGHTS}

        self.is_trained = True
        self._save_models()

        ensemble_acc = sum(results.values()) / len(results)
        logger.info(f"✅ Ensemble trained | avg accuracy: {ensemble_acc:.2%}")

        return {
            "xgb_accuracy": results.get("xgb", 0),
            "rf_accuracy": results.get("rf", 0),
            "gb_accuracy": results.get("gb", 0),
            "lstm_accuracy": results.get("lstm", 0),
            "ensemble_accuracy": ensemble_acc,
            "samples": len(X),
            "trained_at": datetime.utcnow().isoformat(),
        }

    # ─── Prediction ───────────────────────────────────────────────────────────

    def predict(self, df: pd.DataFrame) -> Dict:
        if not self.is_trained:
            return self._rule_based_signal(df)

        try:
            features = self.prepare_features(df)
            X = self.scaler.transform(features.values[-1:])

            votes = np.zeros(3)

            # XGBoost
            if hasattr(self.xgb_model, "predict_proba"):
                proba = self.xgb_model.predict_proba(X)[0]
                votes += proba * self.weights.get("xgb", 0.25)

            # Random Forest
            if hasattr(self.rf_model, "predict_proba"):
                proba = self.rf_model.predict_proba(X)[0]
                votes += proba * self.weights.get("rf", 0.20)

            # Gradient Boosting
            if hasattr(self.gb_model, "predict_proba"):
                proba = self.gb_model.predict_proba(X)[0]
                votes += proba * self.weights.get("gb", 0.15)

            # LSTM
            lstm_proba = self.lstm.predict(features.values)
            votes += lstm_proba * self.weights.get("lstm", 0.35)

            # RL
            rl_obs = features.values[-1].astype(np.float32)
            rl_proba = self.rl_agent.predict(rl_obs)
            votes += rl_proba * self.weights.get("rl", 0.05)

            signal_idx = int(np.argmax(votes))
            confidence = float(votes[signal_idx])

            return {
                "signal": self.SIGNAL_MAP[signal_idx],
                "confidence": min(confidence, 0.99),
                "probabilities": {
                    "hold": float(votes[0]), "buy": float(votes[1]), "sell": float(votes[2])
                },
                "model": "ensemble_5x",
                "weights": self.weights,
            }
        except Exception as e:
            logger.error(f"Ensemble prediction error: {e}")
            return self._rule_based_signal(df)

    def _rule_based_signal(self, df: pd.DataFrame) -> Dict:
        try:
            row = df.iloc[-1]
            score = 0
            if row.get("rsi", 50) < 35: score += 2
            elif row.get("rsi", 50) > 65: score -= 2
            if row.get("macd_histogram", 0) > 0: score += 1
            else: score -= 1
            if row.get("supertrend_dir", 0) == 1: score += 1
            elif row.get("supertrend_dir", 0) == -1: score -= 1
            if row.get("ichi_above_cloud"): score += 1
            elif row.get("ichi_below_cloud"): score -= 1
            if row.get("volume_ratio", 1) > 1.5: score *= 1.3

            if score >= 3: return {"signal": "BUY", "confidence": min(score/8, 0.88), "model": "rule_based"}
            elif score <= -3: return {"signal": "SELL", "confidence": min(abs(score)/8, 0.88), "model": "rule_based"}
            return {"signal": "HOLD", "confidence": 0.5, "model": "rule_based"}
        except Exception:
            return {"signal": "HOLD", "confidence": 0.0, "model": "error"}

    def assess_market_regime(self, df: pd.DataFrame) -> Dict:
        try:
            row = df.iloc[-1]
            adx = float(row.get("adx", 20) or 20)
            atr_pct = float(row.get("atr_pct", 1.0) or 1.0)
            bb_width = float(row.get("bb_width", 0.02) or 0.02)
            funding = float(getattr(row, "funding_rate", 0) or 0)

            if adx > 35 and atr_pct < 2.5:
                regime, risk_mult = "strong_trend", 1.3
            elif adx > 25 and atr_pct < 2.0:
                regime, risk_mult = "trending", 1.1
            elif bb_width > 0.06 or atr_pct > 4.0:
                regime, risk_mult = "volatile", 0.4
            elif bb_width < 0.02:
                regime, risk_mult = "squeeze", 0.6  # wait for breakout
            else:
                regime, risk_mult = "ranging", 0.8

            # Adjust for extreme funding rate (overheated market)
            if abs(funding) > 0.001:
                risk_mult *= 0.7

            return {
                "regime": regime, "risk_multiplier": risk_mult,
                "adx": adx, "atr_pct": atr_pct,
                "bb_width": bb_width, "funding_rate": funding,
            }
        except Exception:
            return {"regime": "unknown", "risk_multiplier": 0.7}

    # ─── Persistence ──────────────────────────────────────────────────────────

    def _save_models(self):
        try:
            with open(f"{self.model_path}/xgb_model.pkl", "wb") as f: pickle.dump(self.xgb_model, f)
            with open(f"{self.model_path}/rf_model.pkl", "wb") as f: pickle.dump(self.rf_model, f)
            with open(f"{self.model_path}/gb_model.pkl", "wb") as f: pickle.dump(self.gb_model, f)
            with open(f"{self.model_path}/scaler.pkl", "wb") as f: pickle.dump(self.scaler, f)
            with open(f"{self.model_path}/weights.pkl", "wb") as f: pickle.dump(self.weights, f)
        except Exception as e:
            logger.error(f"Model save error: {e}")

    def _load_models(self):
        try:
            with open(f"{self.model_path}/xgb_model.pkl", "rb") as f: self.xgb_model = pickle.load(f)
            with open(f"{self.model_path}/rf_model.pkl", "rb") as f: self.rf_model = pickle.load(f)
            with open(f"{self.model_path}/gb_model.pkl", "rb") as f: self.gb_model = pickle.load(f)
            with open(f"{self.model_path}/scaler.pkl", "rb") as f: self.scaler = pickle.load(f)
            with open(f"{self.model_path}/weights.pkl", "rb") as f: self.weights = pickle.load(f)
            self.is_trained = True
            self.lstm._load()
            self.rl_agent._load()
            logger.info("✅ All AI models loaded")
        except FileNotFoundError:
            logger.info("No saved models found — will train on first run")
        except Exception as e:
            logger.warning(f"Model load error: {e}")
