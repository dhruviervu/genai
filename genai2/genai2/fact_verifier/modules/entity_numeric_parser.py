"""Entity and numeric parser.

Extracts entities (PERSON, GPE, ORG, DATE, etc.) and normalizes numbers/units.
"""

from __future__ import annotations

from typing import Any, Dict, List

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


NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000,
    "million": 1000000, "billion": 1000000000, "trillion": 1000000000000,
}

# Multipliers for large numbers
NUMBER_MULTIPLIERS = {
    "thousand": 1000, "k": 1000,
    "million": 1000000, "m": 1000000, "mil": 1000000,
    "billion": 1000000000, "b": 1000000000, "bn": 1000000000,
    "trillion": 1000000000000, "t": 1000000000000,
}


UNIT_ALIASES = {
    "meter": "m",
    "meters": "m",
    "metre": "m",
    "metres": "m",
    "m": "m",
    "kilometer": "km",
    "kilometers": "km",
    "km": "km",
    "foot": "ft",
    "feet": "ft",
    "ft": "ft",
}


def _normalize_number(token_text: str) -> float | None:
    """Normalize number text to float, handling words and formats."""
    text = token_text.lower().strip()
    
    # Handle word numbers
    if text in NUMBER_WORDS:
        return float(NUMBER_WORDS[text])
    
    # Handle numeric strings with commas
    try:
        cleaned = text.replace(",", "").replace(" ", "")
        return float(cleaned)
    except ValueError:
        pass
    
    return None


def _extract_large_numbers(text: str) -> List[Dict[str, Any]]:
    """Extract numbers with multipliers like '5 million', '2.5 billion'."""
    # Pattern: number (with optional decimals) + multiplier word
    pattern = re.compile(
        r"(\d+[\d,]*(?:\.\d+)?)\s*(thousand|million|billion|trillion|k|m|b|t|mil|bn)\b",
        re.IGNORECASE
    )
    results: List[Dict[str, Any]] = []
    for match in pattern.finditer(text):
        num_str = match.group(1).replace(",", "")
        multiplier_str = match.group(2).lower()
        try:
            base_value = float(num_str)
            multiplier = NUMBER_MULTIPLIERS.get(multiplier_str, 1)
            value = base_value * multiplier
            results.append({
                "value": value,
                "text": match.group(0),
                "original": f"{num_str} {multiplier_str}"
            })
        except ValueError:
            continue
    return results


def _extract_numbers_with_units(text: str) -> List[Dict[str, Any]]:
    pattern = re.compile(r"(\d+[\d,]*(?:\.\d+)?)\s*(km|kilometers|kilometer|m|meters|meter|ft|feet|foot)\b", re.I)
    results: List[Dict[str, Any]] = []
    for match in pattern.finditer(text):
        value = float(match.group(1).replace(",", ""))
        unit_raw = match.group(2).lower()
        unit = UNIT_ALIASES.get(unit_raw, unit_raw)
        results.append({"value": value, "unit": unit, "text": match.group(0)})
    return results


def parse_entities_and_numbers(text: str) -> Dict[str, Any]:
    """Extract entities and numbers from text, including large numbers and percentages."""
    nlp = _get_nlp()
    doc = nlp(text)

    ents: List[Dict[str, Any]] = []
    for ent in doc.ents:
        if ent.label_ in {"PERSON", "GPE", "ORG", "DATE", "CARDINAL", "QUANTITY", "MONEY", "PERCENT"}:
            ents.append({"text": ent.text, "label": ent.label_})

    # Extract all numeric values
    numbers: List[Dict[str, Any]] = []
    seen_values = set()  # Avoid duplicates
    
    # Extract from tokens
    for t in doc:
        val = _normalize_number(t.text)
        if val is not None and val not in seen_values:
            numbers.append({"value": val, "text": t.text})
            seen_values.add(val)
    
    # Extract large numbers (million, billion, etc.)
    large_numbers = _extract_large_numbers(text)
    for ln in large_numbers:
        if ln["value"] not in seen_values:
            numbers.append({"value": ln["value"], "text": ln["text"]})
            seen_values.add(ln["value"])
    
    # Extract percentages
    percent_pattern = re.compile(r"(\d+[\d,]*(?:\.\d+)?)\s*%", re.IGNORECASE)
    for match in percent_pattern.finditer(text):
        try:
            val = float(match.group(1).replace(",", ""))
            if val not in seen_values:
                numbers.append({"value": val, "text": match.group(0)})
                seen_values.add(val)
        except ValueError:
            continue
    
    # Extract years (4-digit numbers between 1000-2100)
    year_pattern = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")
    for match in year_pattern.finditer(text):
        try:
            val = float(match.group(1))
            if val not in seen_values:
                numbers.append({"value": val, "text": match.group(0)})
                seen_values.add(val)
        except ValueError:
            continue

    numbers_with_units = _extract_numbers_with_units(text)

    return {
        "entities": ents,
        "numbers": numbers,
        "numbers_with_units": numbers_with_units,
    }


__all__ = ["parse_entities_and_numbers"]



