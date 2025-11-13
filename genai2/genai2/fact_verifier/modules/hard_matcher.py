"""Hard matching scores for entities, numbers, and keywords.
Improved to be more lenient for similar content while checking core factual parts.
"""

from __future__ import annotations

from typing import Dict, List, Set
import math
import re
import spacy

_NLP = None

def _get_nlp():
    global _NLP
    if _NLP is None:
        try:
            _NLP = spacy.load("en_core_web_sm")
        except OSError:
            from spacy.cli import download
            download("en_core_web_sm")
            _NLP = spacy.load("en_core_web_sm")
    return _NLP


def _extract_core_facts(claim_text: str, entities: List[Dict]) -> Dict[str, Set[str]]:
    """Extract core factual elements that must match."""
    nlp = _get_nlp()
    doc = nlp(claim_text)
    
    core_facts = {
        "people": set(),
        "places": set(),
        "organizations": set(),
        "roles": set(),  # e.g., "prime minister", "president"
        "dates": set(),
    }
    
    # Extract from entities
    for e in entities:
        label = e.get("label", "")
        text = e.get("text", "").lower()
        if label == "PERSON":
            core_facts["people"].add(text)
        elif label == "GPE":
            core_facts["places"].add(text)
        elif label == "ORG":
            core_facts["organizations"].add(text)
        elif label == "DATE":
            core_facts["dates"].add(text)
    
    # Extract roles (common patterns)
    role_patterns = [
        r"\b(prime minister|president|chancellor|king|queen|emperor|empress|mayor|governor|senator|minister|secretary)\b",
        r"\b(ceo|founder|director|chairman|chairwoman|chairperson)\b",
    ]
    for pattern in role_patterns:
        matches = re.findall(pattern, claim_text, re.IGNORECASE)
        for match in matches:
            core_facts["roles"].add(match.lower())
    
    return core_facts


def _check_core_fact_match(core_facts: Dict[str, Set[str]], evidence_text: str) -> float:
    """Check if core facts match, with strict checking for people/roles."""
    if not any(core_facts.values()):
        return 1.0
    
    ev_low = evidence_text.lower()
    scores = []
    
    # People must match exactly (case-insensitive)
    if core_facts["people"]:
        people_matched = sum(1 for person in core_facts["people"] if person in ev_low)
        people_score = people_matched / len(core_facts["people"])
        scores.append(("people", people_score, 0.4))  # High weight for people
    
    # Roles must match (but allow variations)
    if core_facts["roles"]:
        roles_matched = 0
        for role in core_facts["roles"]:
            # Check for role or variations
            if role in ev_low:
                roles_matched += 1
            else:
                # Check for partial matches (e.g., "prime minister" vs "PM")
                role_words = role.split()
                if len(role_words) > 1:
                    # Check if all words appear nearby
                    pattern = r"\b" + r"\b.*\b".join(role_words) + r"\b"
                    if re.search(pattern, ev_low, re.IGNORECASE):
                        roles_matched += 0.8  # Partial credit
        roles_score = roles_matched / len(core_facts["roles"]) if core_facts["roles"] else 1.0
        scores.append(("roles", roles_score, 0.3))  # High weight for roles
    
    # Places and organizations - more lenient
    if core_facts["places"]:
        places_matched = sum(1 for place in core_facts["places"] if place in ev_low)
        places_score = places_matched / len(core_facts["places"])
        scores.append(("places", places_score, 0.15))
    
    if core_facts["organizations"]:
        orgs_matched = sum(1 for org in core_facts["organizations"] if org in ev_low)
        orgs_score = orgs_matched / len(core_facts["organizations"])
        scores.append(("organizations", orgs_score, 0.15))
    
    # Dates - must match
    if core_facts["dates"]:
        dates_matched = sum(1 for date in core_facts["dates"] if date in ev_low)
        dates_score = dates_matched / len(core_facts["dates"])
        scores.append(("dates", dates_score, 0.1))
    
    if not scores:
        return 1.0
    
    # Weighted average
    total_weight = sum(w for _, _, w in scores)
    weighted_score = sum(score * weight for _, score, weight in scores) / total_weight if total_weight > 0 else 0.0
    
    return weighted_score


def entity_match_score(claim_entities: List[Dict], evidence_text: str) -> float:
    """Improved entity matching - more lenient but checks core facts."""
    if not claim_entities:
        return 1.0
    
    ev_low = evidence_text.lower()
    matched = 0
    total = 0
    
    for e in claim_entities:
        label = e.get("label", "")
        if label in {"PERSON", "GPE", "ORG"}:
            total += 1
            entity_text = e.get("text", "").lower()
            
            # Exact match
            if entity_text in ev_low:
                matched += 1
            else:
                # Try partial match (e.g., "Barack Obama" vs "Obama")
                entity_words = entity_text.split()
                if len(entity_words) > 1:
                    # Check if at least one significant word matches
                    significant_words = [w for w in entity_words if len(w) > 3]
                    if significant_words:
                        if any(w in ev_low for w in significant_words):
                            matched += 0.7  # Partial credit for partial match
    
    return (matched / total) if total > 0 else 1.0


def _numeric_match_value(claim_val: float, ev_val: float) -> float:
    """Improved numeric matching with better tolerance for different formats."""
    # Exact match
    if claim_val == ev_val:
        return 1.0
    
    # Handle zero values
    if claim_val == 0:
        return 1.0 if ev_val == 0 else 0.0
    
    # For very large numbers (millions+), be more lenient
    abs_claim = abs(claim_val)
    if abs_claim >= 1000000:  # Millions and above
        rel = abs(ev_val - claim_val) / abs_claim
        if rel <= 0.10:  # 10% tolerance for large numbers
            return 1.0
        elif rel <= 0.20:  # 20% tolerance
            return 0.8
        elif rel <= 0.30:  # 30% tolerance
            return 0.6
        elif rel <= 0.50:  # 50% tolerance
            return 0.4
        return 0.0
    
    # For years (1000-2100 range), exact match or very close
    if 1000 <= abs_claim <= 2100:
        diff = abs(ev_val - claim_val)
        if diff == 0:
            return 1.0
        elif diff <= 1:  # Allow 1 year difference
            return 0.9
        elif diff <= 2:  # Allow 2 year difference
            return 0.7
        return 0.0
    
    # For percentages (0-100), be lenient
    if 0 <= abs_claim <= 100:
        rel = abs(ev_val - claim_val) / max(abs_claim, 1)
        if rel <= 0.05:  # 5% relative difference
            return 1.0
        elif rel <= 0.10:
            return 0.8
        elif rel <= 0.20:
            return 0.6
        elif abs(ev_val - claim_val) <= 2:  # Absolute difference of 2%
            return 0.5
        return 0.0
    
    # For other numbers, use relative difference
    rel = abs(ev_val - claim_val) / abs_claim
    if rel <= 0.05:  # 5% difference
        return 1.0
    elif rel <= 0.10:  # 10% difference
        return 0.8
    elif rel <= 0.20:  # 20% difference
        return 0.6
    elif rel <= 0.30:  # 30% difference
        return 0.4
    elif rel <= 0.50:  # 50% difference
        return 0.2
    return 0.0


def numeric_match_score(claim_numbers: List[Dict], evidence_numbers: List[Dict]) -> float:
    """Improved numeric matching - matches all claim numbers to evidence."""
    if not claim_numbers:
        return 1.0
    if not evidence_numbers:
        # If claim has numbers but evidence doesn't, this is a problem
        # But give some credit in case numbers are mentioned differently
        return 0.2
    
    # Match each claim number to best evidence number
    matched_scores = []
    used_evidence = set()
    
    for c in claim_numbers:
        cval = float(c.get("value", 0))
        best_match = 0.0
        best_idx = -1
        
        for idx, e in enumerate(evidence_numbers):
            if idx in used_evidence:
                continue
            eval_ = float(e.get("value", 0))
            match_score = _numeric_match_value(cval, eval_)
            if match_score > best_match:
                best_match = match_score
                best_idx = idx
        
        if best_match > 0:
            matched_scores.append(best_match)
            if best_idx >= 0:
                used_evidence.add(best_idx)
    
    # If no numbers matched well, return low score
    if not matched_scores:
        return 0.1
    
    # Average of all matched numbers, but require at least 50% of numbers to match
    avg_score = sum(matched_scores) / len(matched_scores)
    match_ratio = len(matched_scores) / len(claim_numbers)
    
    # Penalize if not all numbers matched
    if match_ratio < 0.5:
        return avg_score * 0.5  # Heavy penalty if less than half match
    elif match_ratio < 1.0:
        return avg_score * (0.5 + 0.5 * match_ratio)  # Partial penalty
    
    return avg_score


def keyword_coverage_score(claim_text: str, evidence_text: str) -> float:
    """Improved keyword coverage - more lenient, focuses on important words."""
    nlp = _get_nlp()
    claim_doc = nlp(claim_text)
    ev_doc = nlp(evidence_text)
    
    # Get important keywords (nouns, proper nouns, adjectives, numbers)
    claim_keywords = set()
    for token in claim_doc:
        if not token.is_stop and not token.is_punct and len(token.text) > 2:
            if token.pos_ in {"NOUN", "PROPN", "ADJ"} or token.like_num:
                claim_keywords.add(token.text.lower())
    
    ev_keywords = set()
    for token in ev_doc:
        if not token.is_stop and not token.is_punct and len(token.text) > 2:
            if token.pos_ in {"NOUN", "PROPN", "ADJ"} or token.like_num:
                ev_keywords.add(token.text.lower())
    
    if not claim_keywords:
        return 1.0
    
    # Check coverage
    covered = len(claim_keywords & ev_keywords)
    coverage = covered / len(claim_keywords)
    
    # More lenient: if at least 30% of keywords match, give decent score
    if coverage >= 0.5:
        return coverage
    elif coverage >= 0.3:
        return 0.5 + (coverage - 0.3) * 0.5 / 0.2  # Scale 0.3-0.5 to 0.5-1.0
    else:
        return coverage * 0.5 / 0.3  # Scale 0-0.3 to 0-0.5


def hard_score(claim_entities: List[Dict], claim_numbers: List[Dict], claim_text: str, evidence_text: str, evidence_numbers: List[Dict]) -> float:
    """Improved hard score - more lenient but checks core facts."""
    # Extract core facts
    core_facts = _extract_core_facts(claim_text, claim_entities)
    core_score = _check_core_fact_match(core_facts, evidence_text)
    
    # Traditional scores
    e = entity_match_score(claim_entities, evidence_text)
    n = numeric_match_score(claim_numbers, evidence_numbers)
    k = keyword_coverage_score(claim_text, evidence_text)
    
    # Weighted combination with emphasis on core facts and numbers
    # Core facts get highest weight (0.35), then entities (0.25), numbers (0.20), keywords (0.20)
    # Increased number weight since numbers are critical for factual claims
    final_score = 0.35 * core_score + 0.25 * e + 0.20 * n + 0.20 * k
    
    return final_score


__all__ = [
    "entity_match_score",
    "numeric_match_score",
    "keyword_coverage_score",
    "hard_score",
]



