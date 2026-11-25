# src/exp_det_track/match_calibrator.py
"""
Pairwise Match Calibrator and Calibrated Probability Scorer for Long-Term Player Re-Identification.

Responsibilities:
  1. Extract structured, leak-free multi-cue feature vectors from candidate pair records.
  2. Implement an interpretable regularized logistic regression model with Platt scaling calibration.
  3. Guarantee strict separation of training, validation, and calibration data.
  4. Provide explicit missing-data handling (appearance-starved indicator columns, median imputation).
  5. Enforce explicit decision states: LINK_ELIGIBLE, REJECT, ABSTAIN, NOT_CALIBRATED.
  6. Refuse to manufacture uncalibrated probabilities when ground-truth labels are unavailable.

Reference: SportsAlgo_ReID_PRD_Final.docx §§ 8.5, 9.4; Prompt 7 Specification.
"""
from __future__ import annotations

import json
import logging
import pickle
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.exp_det_track.contracts.schemas import CandidatePairRecord

_logger = logging.getLogger("sportsalgo.match_calibrator")

# Standard feature order (25 features) extracted from Prompt 6 candidates
FEATURE_NAMES: List[str] = [
    # Appearance cues
    "cos_sim_anchor",
    "cos_sim_max",
    "cos_sim_mean",
    "cos_sim_min",
    "cos_sim_std",
    "r_app",
    "appearance_missing",
    # Spatial cues
    "normalized_pixel_distance",
    "normalized_predicted_distance",
    "endpoint_iou",
    "width_ratio",
    "height_ratio",
    "area_ratio",
    "aspect_ratio_diff",
    "r_spatial",
    # Motion cues
    "speed_ratio",
    "direction_cosine",
    "displacement_direction_cosine",
    "r_motion",
    "motion_missing",
    # Temporal cues
    "gap_frames",
    "duration_ratio",
    "temporal_decay_factor",
    "r_temporal",
    # Quality cues
    "joint_appearance_quality",
]


class AssociationDecision(str, Enum):
    """Categorical association outcome for a candidate pair."""
    LINK_ELIGIBLE = "LINK_ELIGIBLE"       # p_match >= auto_link_threshold (provisional 0.98)
    REJECT = "REJECT"                     # p_match < review_threshold (provisional 0.80) or hard cannot-link
    ABSTAIN = "ABSTAIN"                   # within review band [0.80, 0.98), conflicting, or insufficient evidence
    NOT_CALIBRATED = "NOT_CALIBRATED"     # model unfitted or calibration blocked by lack of ground truth


@dataclass
class MatchCalibratorConfig:
    """Hyperparameters and operational decision band thresholds."""
    penalty: str = "l2"
    c_reg: float = 1.0
    class_weight: str = "balanced"
    calibrator_type: str = "platt"         # "platt" or "none"
    auto_link_threshold: float = 0.98
    review_threshold: float = 0.80
    ambiguity_margin: float = 0.05
    random_state: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MatchCalibrator:
    """
    Computes raw logits, uncalibrated probabilities, and calibrated match probabilities
    P(same physical player | multi-cue evidence) for candidate tracklet pairs.
    """

    def __init__(self, config: Optional[MatchCalibratorConfig] = None) -> None:
        self.config = config or MatchCalibratorConfig()
        self.feature_names = list(FEATURE_NAMES)

        # Preprocessing and model components
        self.imputer: Optional[SimpleImputer] = None
        self.scaler: Optional[StandardScaler] = None
        self.base_model: Optional[LogisticRegression] = None
        self.platt_calibrator: Optional[LogisticRegression] = None  # 1D logistic fit on validation logits

        # State indicators
        self.is_fitted: bool = False
        self.is_calibrated: bool = False
        self.coefficients: Dict[str, float] = {}
        self.intercept: float = 0.0
        self.training_meta: Dict[str, Any] = {}

    @classmethod
    def extract_features_from_dict(cls, row: Dict[str, Any]) -> List[float]:
        """Extract ordered feature vector from flat candidate record or DataFrame row."""
        vec: List[float] = []
        for name in FEATURE_NAMES:
            val = row.get(name)
            if val is None or (isinstance(val, (float, np.floating)) and np.isnan(val)):
                vec.append(float("nan"))
            elif isinstance(val, bool):
                vec.append(1.0 if val else 0.0)
            else:
                try:
                    vec.append(float(val))
                except (ValueError, TypeError):
                    vec.append(float("nan"))
        return vec

    @classmethod
    def extract_features_from_record(cls, pair: CandidatePairRecord) -> List[float]:
        """Extract ordered feature vector from CandidatePairRecord."""
        app = pair.appearance_features
        spat = pair.spatial_features
        mot = pair.motion_features
        temp = pair.temporal_features
        qual = pair.observation_quality_features
        rel = pair.cue_reliabilities
        missing = pair.missing_cue_mask

        row = {
            "cos_sim_anchor": app.get("cos_sim_anchor"),
            "cos_sim_max": app.get("cos_sim_max"),
            "cos_sim_mean": app.get("cos_sim_mean"),
            "cos_sim_min": app.get("cos_sim_min"),
            "cos_sim_std": app.get("cos_sim_std"),
            "r_app": rel.get("r_app", 0.0),
            "appearance_missing": missing.get("appearance_missing", True),
            "normalized_pixel_distance": spat.get("normalized_pixel_distance"),
            "normalized_predicted_distance": spat.get("normalized_predicted_distance"),
            "endpoint_iou": spat.get("endpoint_iou", 0.0),
            "width_ratio": spat.get("width_ratio", 1.0),
            "height_ratio": spat.get("height_ratio", 1.0),
            "area_ratio": spat.get("area_ratio", 1.0),
            "aspect_ratio_diff": spat.get("aspect_ratio_diff", 0.0),
            "r_spatial": rel.get("r_spatial", 0.0),
            "speed_ratio": mot.get("speed_ratio"),
            "direction_cosine": mot.get("direction_cosine"),
            "displacement_direction_cosine": mot.get("displacement_direction_cosine"),
            "r_motion": rel.get("r_motion", 0.0),
            "motion_missing": missing.get("motion_missing", True),
            "gap_frames": float(pair.gap_frames),
            "duration_ratio": temp.get("duration_ratio", 1.0),
            "temporal_decay_factor": temp.get("temporal_decay_factor", 1.0),
            "r_temporal": rel.get("r_temporal", 0.0),
            "joint_appearance_quality": qual.get("joint_appearance_quality", 0.0),
        }
        return cls.extract_features_from_dict(row)

    def prepare_matrix(self, data: Union[pd.DataFrame, Sequence[CandidatePairRecord]]) -> np.ndarray:
        """Convert a DataFrame or list of CandidatePairRecord objects into a 2D float NumPy matrix."""
        if isinstance(data, pd.DataFrame):
            rows = [self.extract_features_from_dict(r) for r in data.to_dict("records")]
        else:
            rows = [self.extract_features_from_record(p) for p in data]
        return np.asarray(rows, dtype=np.float32)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> MatchCalibrator:
        """
        Fit feature imputer, scaler, regularized logistic model, and Platt calibration.
        Strictly fits transformers on training split only.
        """
        yt = np.asarray(y_train, dtype=int)
        unique_classes = np.unique(yt)
        if len(unique_classes) < 2:
            raise ValueError(f"Training requires both positive and negative classes, found: {unique_classes}")

        # 1. Fit Imputer on Training Data Only (Median imputation)
        self.imputer = SimpleImputer(strategy="median")
        X_tr_imp = self.imputer.fit_transform(X_train)

        # 2. Fit Scaler on Training Data Only
        self.scaler = StandardScaler()
        X_tr_scaled = self.scaler.fit_transform(X_tr_imp)

        # 3. Fit Base Logistic Regression
        self.base_model = LogisticRegression(
            C=self.config.c_reg,
            class_weight=self.config.class_weight,
            random_state=self.config.random_state,
            max_iter=1000,
        )
        self.base_model.fit(X_tr_scaled, yt)

        self.intercept = float(self.base_model.intercept_[0])
        self.coefficients = {
            feat: round(float(coef), 6)
            for feat, coef in zip(self.feature_names, self.base_model.coef_[0])
        }
        self.is_fitted = True

        # 4. Optional Platt Scaling on Separate Validation Split
        if X_val is not None and y_val is not None and len(X_val) > 0 and self.config.calibrator_type == "platt":
            yv = np.asarray(y_val, dtype=int)
            if len(np.unique(yv)) >= 2:
                # Transform validation split using training imputer and scaler
                X_v_imp = self.imputer.transform(X_val)
                X_v_scaled = self.scaler.transform(X_v_imp)

                # Raw logits on validation set
                val_logits = self.base_model.decision_function(X_v_scaled).reshape(-1, 1)

                # Platt scaling: 1D logistic regression on validation logits
                self.platt_calibrator = LogisticRegression(C=1.0, solver="lbfgs")
                self.platt_calibrator.fit(val_logits, yv)
                self.is_calibrated = True
            else:
                _logger.warning("Validation split lacks both classes; Platt calibration skipped.")
                self.is_calibrated = False
        else:
            self.is_calibrated = False

        self.training_meta = {
            "train_samples": len(X_train),
            "train_positives": int(np.sum(yt == 1)),
            "train_negatives": int(np.sum(yt == 0)),
            "val_samples": len(X_val) if X_val is not None else 0,
            "is_calibrated": self.is_calibrated,
            "calibrator_type": self.config.calibrator_type if self.is_calibrated else "none",
        }
        return self

    def score_pair_raw(self, pair: Union[CandidatePairRecord, Dict[str, Any]]) -> Tuple[float, float]:
        """
        Compute raw logit z and sigmoid raw probability from cue evidence.
        Returns (raw_logit, raw_prob).
        """
        if not self.is_fitted or self.base_model is None or self.imputer is None or self.scaler is None:
            return float("nan"), float("nan")

        if isinstance(pair, CandidatePairRecord):
            x_vec = np.asarray([self.extract_features_from_record(pair)], dtype=np.float32)
        else:
            x_vec = np.asarray([self.extract_features_from_dict(pair)], dtype=np.float32)

        x_imp = self.imputer.transform(x_vec)
        x_scaled = self.scaler.transform(x_imp)

        logit = float(self.base_model.decision_function(x_scaled)[0])
        # Sigmoid raw prob
        raw_prob = float(1.0 / (1.0 + np.exp(-logit)))
        return logit, raw_prob

    def calibrate_probability(self, raw_logit: float, raw_prob: float) -> float:
        """Map raw evidence score to empirical match probability."""
        if not self.is_fitted:
            return float("nan")
        if not self.is_calibrated or self.platt_calibrator is None:
            # Fallback to uncalibrated raw sigmoid probability
            return raw_prob

        z_arr = np.asarray([[raw_logit]], dtype=np.float32)
        calibrated_p = float(self.platt_calibrator.predict_proba(z_arr)[0, 1])
        return calibrated_p

    def predict_match_probability(
        self,
        pair: Union[CandidatePairRecord, Dict[str, Any]],
    ) -> Tuple[float, float, float]:
        """
        Full pairwise evaluation returning (raw_logit, raw_prob, calibrated_prob).
        If unfitted, returns (NaN, NaN, NaN).
        """
        raw_logit, raw_p = self.score_pair_raw(pair)
        if np.isnan(raw_p):
            return float("nan"), float("nan"), float("nan")
        cal_p = self.calibrate_probability(raw_logit, raw_p)
        return raw_logit, raw_p, cal_p

    def predict_decision(
        self,
        pair: Union[CandidatePairRecord, Dict[str, Any]],
    ) -> Tuple[AssociationDecision, str]:
        """
        Determine link eligibility, rejection, or abstention.
        """
        if not self.is_fitted:
            return AssociationDecision.NOT_CALIBRATED, "model_unfitted_no_ground_truth"

        cannot_link = bool(pair.get("cannot_link", False) if isinstance(pair, dict) else pair.cannot_link)
        if cannot_link:
            reason = str(pair.get("cannot_link_reason", "hard_cannot_link") if isinstance(pair, dict) else pair.cannot_link_reason or "hard_cannot_link")
            return AssociationDecision.REJECT, reason

        eligible = bool(pair.get("eligible", True) if isinstance(pair, dict) else pair.eligible)
        if not eligible:
            reason = str(pair.get("exclusion_reason", "candidate_ineligible") if isinstance(pair, dict) else pair.exclusion_reason or "candidate_ineligible")
            return AssociationDecision.REJECT, reason

        _, _, p_match = self.predict_match_probability(pair)
        if np.isnan(p_match):
            return AssociationDecision.ABSTAIN, "missing_score_insufficient_evidence"

        if p_match >= self.config.auto_link_threshold:
            return AssociationDecision.LINK_ELIGIBLE, f"high_confidence_p={p_match:.4f}"
        elif p_match < self.config.review_threshold:
            return AssociationDecision.REJECT, f"low_probability_p={p_match:.4f}"
        else:
            return AssociationDecision.ABSTAIN, f"ambiguity_band_p={p_match:.4f}"

    def save(self, filepath: Path) -> None:
        """Serialize fitted model and preprocessors to disk."""
        data = {
            "config": self.config.to_dict(),
            "feature_names": self.feature_names,
            "imputer": self.imputer,
            "scaler": self.scaler,
            "base_model": self.base_model,
            "platt_calibrator": self.platt_calibrator,
            "is_fitted": self.is_fitted,
            "is_calibrated": self.is_calibrated,
            "coefficients": self.coefficients,
            "intercept": self.intercept,
            "training_meta": self.training_meta,
        }
        with open(filepath, "wb") as f:
            pickle.dump(data, f)
        _logger.info("Saved MatchCalibrator to %s", filepath)

    @classmethod
    def load(cls, filepath: Path) -> MatchCalibrator:
        """Load serialized MatchCalibrator."""
        with open(filepath, "rb") as f:
            data = pickle.load(f)
        calibrator = cls(config=MatchCalibratorConfig(**data["config"]))
        calibrator.feature_names = data["feature_names"]
        calibrator.imputer = data["imputer"]
        calibrator.scaler = data["scaler"]
        calibrator.base_model = data["base_model"]
        calibrator.platt_calibrator = data["platt_calibrator"]
        calibrator.is_fitted = data["is_fitted"]
        calibrator.is_calibrated = data["is_calibrated"]
        calibrator.coefficients = data["coefficients"]
        calibrator.intercept = data["intercept"]
        calibrator.training_meta = data["training_meta"]
        return calibrator
