"""
TC-03: AI Operational State & Confidence Gate Verification
===========================================================
Type    : AI Test (Mock-based State Boundary Test)
Layer   : System
Target  : MusicGenrePredictor.predict() & Decision Gate Logic

PHILOSOPHY — "Show the shot, show the result":
  Injects controlled logit vectors into the classifier head to simulate exact
  confidence conditions and verify the 3-tier operational gate:
    • OK        : Confidence >= 0.80
    • UNCERTAIN : 0.60 <= Confidence < 0.80
    • FALLBACK  : Confidence < 0.60

Mock setup:
    • Preprocessing mock: returns tensor matching the deployed frontend + dummy XAI features
    • Classifier forward pass mock: returns calibrated logits tensor

Run:
    pytest tests/test_03_ai_confidence_gate.py -v -s
"""

import json
from unittest.mock import patch
import numpy as np
import pytest


class TestAIConfidenceGate:

    # ------------------------------------------------------------------
    # TC-03-A: Decision boundary OK branch (High confidence >= 0.80)
    # ------------------------------------------------------------------
    def test_decision_boundary_ok_branch(self, predictor):
        """
        GIVEN  : Model classifier produces logits with dominant probability for Blues (~0.95).
        WHEN   : predictor.predict() runs inference.
        THEN   : Status is 'OK', confidence >= predictor.confidence_threshold, predicted_genre is 'Blues'.
        """
        ok_th = predictor.confidence_threshold
        print(f"\n{'═'*65}")
        print(f"  ▶ INJECTION SETUP  [OK BRANCH — High Confidence]")
        print(f"    Target Class : Blues (index 0)")
        print(f"    Injected Logits: logit[0]=5.0, others=-10.0 → Softmax probability ~ 0.95")
        print(f"    Expected Gate: Status 'OK' (Threshold >= {ok_th:.2f})")

        dummy_tensor = np.zeros((1, 1, predictor.n_mels, predictor.target_frames), dtype=np.float32)
        dummy_explain = {
            "mfcc": 0.85, "delta_mfcc": 0.70, "chroma": 0.80, "spectral_centroid_hz": 2000.0
        }

        mock_logits = np.full((1, 10), -10.0, dtype=np.float32)
        mock_logits[0, 0] = 5.0  # High probability for Blues

        with patch.object(predictor, "preprocess_audio", return_value=(dummy_tensor, dummy_explain)), \
             patch.object(predictor.classifier, "forward", return_value=mock_logits):
            result = predictor.predict(b"dummy_audio_bytes")

        print(f"\n  ◀ EXECUTION RESULT")
        print(f"    status          : {result['status']}")
        print(f"    predicted_genre : {result['predicted_genre']}")
        print(f"    confidence      : {result['confidence']:.4f}")
        print(f"    Full Payload    :\n{json.dumps(result, ensure_ascii=False, indent=4, default=str)}")
        print(f"{'═'*65}\n")

        assert result["status"] == "OK", f"Expected 'OK', got {result['status']}"
        assert result["confidence"] >= ok_th, f"Expected >= {ok_th}, got {result['confidence']}"
        assert result["predicted_genre"] == "Blues"
        print(f"[PASS] Injected 0.95 → status='OK', conf={result['confidence']:.4f}")

    # ------------------------------------------------------------------
    # TC-03-B: Decision boundary UNCERTAIN branch (unc_th <= conf < ok_th)
    # ------------------------------------------------------------------
    def test_decision_boundary_uncertain_branch(self, predictor):
        """
        GIVEN  : Model classifier produces logits with midpoint probability for Jazz.
        WHEN   : predictor.predict() runs inference.
        THEN   : Status is 'UNCERTAIN', confidence in [unc_th, ok_th), predicted_genre is 'Jazz'.
        """
        ok_th = predictor.confidence_threshold
        unc_th = predictor.uncertain_threshold
        target_p = (ok_th + unc_th) / 2.0
        other_p = (1.0 - target_p) / 9.0

        print(f"\n{'═'*65}")
        print(f"  ▶ INJECTION SETUP  [UNCERTAIN BRANCH — Mid Confidence]")
        print(f"    Target Class : Jazz (index 5)")
        print(f"    Target Prob  : {target_p:.2f}")
        print(f"    Expected Gate: Status 'UNCERTAIN' ({unc_th:.2f} <= Conf < {ok_th:.2f})")

        dummy_tensor = np.zeros((1, 1, predictor.n_mels, predictor.target_frames), dtype=np.float32)
        dummy_explain = {
            "mfcc": 0.75, "delta_mfcc": 0.65, "chroma": 0.70, "spectral_centroid_hz": 2000.0
        }

        mock_logits = np.full((1, 10), float(np.log(other_p)), dtype=np.float32)
        mock_logits[0, 5] = float(np.log(target_p))  # index 5 = 'Jazz'

        with patch.object(predictor, "preprocess_audio", return_value=(dummy_tensor, dummy_explain)), \
             patch.object(predictor.classifier, "forward", return_value=mock_logits):
            result = predictor.predict(b"dummy_audio_bytes")

        print(f"\n  ◀ EXECUTION RESULT")
        print(f"    status          : {result['status']}")
        print(f"    predicted_genre : {result['predicted_genre']}")
        print(f"    confidence      : {result['confidence']:.4f}")
        print(f"{'═'*65}\n")

        assert result["status"] == "UNCERTAIN", f"Expected 'UNCERTAIN', got {result['status']}"
        assert unc_th <= result["confidence"] < ok_th, (
            f"Confidence {result['confidence']} not in [{unc_th}, {ok_th})"
        )
        assert result["predicted_genre"] == "Jazz"
        print(f"[PASS] Injected {target_p:.2f} → status='UNCERTAIN', conf={result['confidence']:.4f}")

    # ------------------------------------------------------------------
    # TC-03-C: Decision boundary FALLBACK branch (Low confidence < unc_th)
    # ------------------------------------------------------------------
    def test_decision_boundary_fallback_branch(self, predictor):
        """
        GIVEN  : Model classifier produces uniform logits (confidence ~ 0.10).
        WHEN   : predictor.predict() runs inference.
        THEN   : Status is 'FALLBACK', confidence < predictor.uncertain_threshold.
        """
        unc_th = predictor.uncertain_threshold
        print(f"\n{'═'*65}")
        print(f"  ▶ INJECTION SETUP  [FALLBACK BRANCH — Uniform Low Confidence]")
        print(f"    Injected Logits: All zeros [0, 0, ..., 0] → Softmax probability = 0.10 across 10 classes")
        print(f"    Expected Gate: Status 'FALLBACK' (Threshold < {unc_th:.2f})")

        dummy_tensor = np.zeros((1, 1, predictor.n_mels, predictor.target_frames), dtype=np.float32)
        dummy_explain = {
            "mfcc": 0.50, "delta_mfcc": 0.50, "chroma": 0.50, "spectral_centroid_hz": 1500.0
        }

        mock_logits = np.zeros((1, 10), dtype=np.float32)

        with patch.object(predictor, "preprocess_audio", return_value=(dummy_tensor, dummy_explain)), \
             patch.object(predictor.classifier, "forward", return_value=mock_logits):
            result = predictor.predict(b"dummy_audio_bytes")

        print(f"\n  ◀ EXECUTION RESULT")
        print(f"    status          : {result['status']}")
        print(f"    predicted_genre : {result['predicted_genre']}")
        print(f"    confidence      : {result['confidence']:.4f}")
        print(f"{'═'*65}\n")

        assert result["status"] == "FALLBACK", f"Expected 'FALLBACK', got {result['status']}"
        assert result["confidence"] < unc_th, f"Expected < {unc_th}, got {result['confidence']}"
        print(f"[PASS] Injected uniform 0.10 → status='FALLBACK', conf={result['confidence']:.4f}")

    # ------------------------------------------------------------------
    # TC-03-D: Boundary condition at exact confidence_threshold (inclusive)
    # ------------------------------------------------------------------
    def test_boundary_at_ok_threshold(self, predictor):
        """
        GIVEN  : Model output with probability right at predictor.confidence_threshold (boundary inclusive).
        WHEN   : predictor.predict() runs inference.
        THEN   : Status is 'OK'.
        """
        ok_th = predictor.confidence_threshold
        target_p = ok_th + 1e-4
        other_p = (1.0 - target_p) / 9.0
        dummy_tensor = np.zeros((1, 1, predictor.n_mels, predictor.target_frames), dtype=np.float32)
        dummy_explain = {"mfcc": 0.5, "delta_mfcc": 0.5, "chroma": 0.5, "spectral_centroid_hz": 1500.0}

        mock_logits = np.full((1, 10), float(np.log(other_p)), dtype=np.float32)
        mock_logits[0, 0] = float(np.log(target_p))

        with patch.object(predictor, "preprocess_audio", return_value=(dummy_tensor, dummy_explain)), \
             patch.object(predictor.classifier, "forward", return_value=mock_logits):
            result = predictor.predict(b"dummy_audio_bytes")

        print(f"\n  ◀ BOUNDARY {ok_th:.2f} RESULT: status='{result['status']}', conf={result['confidence']:.4f}")
        assert result["status"] == "OK"
        print(f"[PASS] Boundary at {ok_th:.2f} evaluated as 'OK'")
