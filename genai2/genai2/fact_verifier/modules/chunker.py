"""Chunker: sentence-level splitting and overlapping chunks."""

from __future__ import annotations

from typing import List

import re


def sentence_split(text: str) -> List[str]:
    # Simple sentence split to avoid model dependency here
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def make_overlapping_chunks(sentences: List[str], window: int = 3, overlap: int = 1) -> List[str]:
    """Create overlapping chunks with larger default window for better context."""
    chunks: List[str] = []
    if window <= 0:
        return chunks
    step = max(1, window - overlap)
    for i in range(0, len(sentences), step):
        chunk = sentences[i : i + window]
        if chunk:
            chunks.append(" ".join(chunk))
    return chunks


def retain_relevant_chunks(chunks: List[str], claim: str, entity_hint: str | None = None) -> List[str]:
    """Improved chunk retention - more lenient to capture more relevant evidence."""
    kept: List[str] = []
    # Extract important words (longer words, likely more meaningful)
    claim_words = set(w.lower() for w in re.findall(r"\w+", claim) if len(w) > 2)
    # Filter out common stop words
    stop_words = {"the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by", "is", "was", "are", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did", "will", "would", "should", "could", "may", "might", "must", "can"}
    claim_words = claim_words - stop_words
    
    # If no meaningful words, keep all chunks
    if not claim_words:
        return chunks
    
    for ch in chunks:
        text_low = ch.lower()
        # If entity hint matches, always include
        if entity_hint and entity_hint.lower() in text_low:
            kept.append(ch)
            continue
        
        # Very lenient: check if at least 3% of important words match or any keyword match
        # This helps capture evidence that might be relevant but uses different wording
        shared = claim_words.intersection(re.findall(r"\w+", text_low))
        threshold = max(1, int(0.03 * len(claim_words)))  # Lowered to 3%
        if len(shared) >= threshold:
            kept.append(ch)
        # Also include if chunk is long and has at least one keyword match
        elif len(ch) > 150 and len(shared) >= 1:
            kept.append(ch)
        # Include if it has any number from the claim (numbers are important)
        elif any(char.isdigit() for char in ch) and len(shared) >= 1:
            kept.append(ch)
    
    # If we filtered out too much, be even more lenient
    if len(kept) < len(chunks) * 0.1 and len(chunks) > 0:
        # Keep at least top 20% of chunks by keyword overlap
        chunk_scores = []
        for ch in chunks:
            text_low = ch.lower()
            shared = claim_words.intersection(re.findall(r"\w+", text_low))
            chunk_scores.append((len(shared), ch))
        chunk_scores.sort(reverse=True)
        kept = [ch for _, ch in chunk_scores[:max(5, len(chunks) // 5)]]
    
    return kept


__all__ = ["sentence_split", "make_overlapping_chunks", "retain_relevant_chunks"]

