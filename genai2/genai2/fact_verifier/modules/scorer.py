"""Final scoring and verdict rules."""

from __future__ import annotations

from typing import Dict


def compute_candidate_score(similarity: float, hard_score: float, entailment_prob: float, source_credibility: float) -> float:
    """Compute candidate score with adjusted weights - emphasize hard_score and entailment."""
    # Increased weight on hard_score (facts) and entailment (NLI), reduced on similarity
    return 0.20 * similarity + 0.40 * hard_score + 0.30 * entailment_prob + 0.10 * source_credibility


def decide_verdict(entailment_prob: float, contradiction_prob: float, hard_score: float) -> str:
    """Improved verdict decision with more lenient thresholds for factual verification."""
    # Refuted: strong contradiction signal
    if contradiction_prob >= 0.55 and (contradiction_prob - entailment_prob) >= 0.25:
        return "Refuted"
    
    # Supported: multiple paths to support - more lenient thresholds
    # Path 1: Good entailment + decent hard score
    if entailment_prob >= 0.45 and hard_score >= 0.40:
        return "Supported"
    # Path 2: Very high hard score (entities/numbers match well) + decent entailment
    if hard_score >= 0.60 and entailment_prob >= 0.35:
        return "Supported"
    # Path 3: High entailment + moderate hard score
    if entailment_prob >= 0.55 and hard_score >= 0.30:
        return "Supported"
    # Path 4: Excellent hard score (all facts match) even with lower entailment
    if hard_score >= 0.70 and entailment_prob >= 0.30:
        return "Supported"
    # Path 5: Very high entailment even with lower hard score (semantic match)
    if entailment_prob >= 0.65 and hard_score >= 0.25:
        return "Supported"
    # Path 6: Moderate scores but both above threshold (balanced evidence)
    if entailment_prob >= 0.40 and hard_score >= 0.50:
        return "Supported"
    
    return "Not Enough Evidence"


__all__ = ["compute_candidate_score", "decide_verdict"]



