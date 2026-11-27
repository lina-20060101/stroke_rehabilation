"""患者级预测的输入契约与固定岭回归。"""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SCALES = ["fma_ue_before", "arat_before"]
EEG = ["alpha_phase1", "alpha_phase2", "beta_phase1", "beta_phase2"]
FNIRS = ["hbo_um_phase1", "hbo_um_phase2"]
JOINT = SCALES + EEG + FNIRS
CURVED_SCALES = SCALES + ["fma_ue_curvature"]
PHYSIOLOGY_BANDS = {
    "eeg_alpha_mean": ("alpha_phase1", "alpha_phase2"),
    "eeg_beta_mean": ("beta_phase1", "beta_phase2"),
    "hbo_mean_um": ("hbo_um_phase1", "hbo_um_phase2"),
}


class EndpointRegressor:
    """有入组 FMA 时用其作为已知起点，无量表对照直接估计末次分数。"""

    def __init__(self, *, direct=False):
        self.direct = direct

    def fit(self, features, outcome):
        allowed = {*JOINT, *CURVED_SCALES, *PHYSIOLOGY_BANDS}
        if not features.columns.is_unique or not set(features).issubset(allowed):
            raise ValueError("输入列须为已声明的入组量表或早期脑信号特征")
        self.columns = list(features)
        target = outcome.loc[features.index].astype(float)
        self.use_baseline_offset = "fma_ue_before" in self.columns and not self.direct
        if self.use_baseline_offset:
            target = target - features.fma_ue_before
        self.pipeline = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            Ridge(alpha=10),
        )
        self.pipeline.fit(features, target)
        return self

    def predict(self, features):
        ordered = features.loc[:, self.columns]
        prediction = self.pipeline.predict(ordered)
        if self.use_baseline_offset:
            prediction = prediction + ordered.fma_ue_before.to_numpy(dtype=float)
        return np.clip(prediction, 0, 66)


class PrecisionFusion:
    """用低维生理和量表分支稳定 CNN 预测。两分支各预测一次同一患者的末次评分。"""

    @staticmethod
    def clinical_features(design):
        features = design[SCALES].astype(float).copy()
        level = features.fma_ue_before / 66.0
        features["fma_ue_curvature"] = level * (1 - level)
        return features

    @classmethod
    def physiology_features(cls, design):
        features = cls.clinical_features(design)
        for name, phases in PHYSIOLOGY_BANDS.items():
            features[name] = design[list(phases)].mean(axis=1)
        return features

    @staticmethod
    def paired(features):
        eeg = features[["eeg_alpha_mean", "eeg_beta_mean"]].notna().any(axis=1)
        return eeg & features.hbo_mean_um.notna()

    def fit(self, design, outcome):
        features = self.physiology_features(design)
        self.scales = EndpointRegressor().fit(features[CURVED_SCALES], outcome)
        paired = features.loc[self.paired(features)]
        self.physiology = EndpointRegressor().fit(paired, outcome) if not paired.empty else None
        return self

    def predict_clinical(self, design):
        return pd.Series(self.scales.predict(self.clinical_features(design)), index=design.index)

    def predict_physiology(self, design):
        predictions = pd.Series(np.nan, index=design.index, dtype=float)
        features = self.physiology_features(design)
        paired = features.loc[self.paired(features)]
        if self.physiology is not None and not paired.empty:
            predictions.loc[paired.index] = self.physiology.predict(paired)
        return predictions

    @staticmethod
    def blend(neural_prediction, tabular_prediction, cnn_weight):
        """缺少生理摘要时使用可用的 CNN 预测；缺少 CNN 时交由量表回退。"""
        mixed = cnn_weight * neural_prediction + (1 - cnn_weight) * tabular_prediction
        return mixed.where(tabular_prediction.notna(), neural_prediction)
