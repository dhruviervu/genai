"""FastAPI for Fact Verifier."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI
from pydantic import BaseModel

# Ensure project root is on sys.path when executed from arbitrary CWD
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from fact_verifier.modules.claim_extractor import extract_claims
from fact_verifier.modules.entity_numeric_parser import parse_entities_and_numbers
from fact_verifier.modules.wiki_retriever import retrieve_wikipedia_text
from fact_verifier.modules.chunker import sentence_split, make_overlapping_chunks, retain_relevant_chunks
from fact_verifier.modules.embeddings import embed_texts, cosine_similarities
from fact_verifier.modules.hard_matcher import hard_score
from fact_verifier.modules.nli_verifier import nli_scores
from fact_verifier.modules.scorer import compute_candidate_score, decide_verdict
from fact_verifier.modules.explain import build_explanation


class VerifyRequest(BaseModel):
    text: str


class ClaimOut(BaseModel):
    text: str
    original_sentence: str
    confidence: float


class EvidenceOut(BaseModel):
    text: str
    similarity: float
    hard_score: float
    entailment: float
    contradiction: float
    source: str
    candidate_score: float


class ClaimVerdictOut(ClaimOut):
    verdict: str
    final_score: float
    best_evidence_text: Optional[str] = None
    highlighted_evidence: Optional[str] = None
    explanation: Optional[str] = None
    evidence_candidates: List[EvidenceOut] = []


class VerifyResponse(BaseModel):
    claims: List[ClaimVerdictOut]


app = FastAPI(title="Fact Verifier API", version="0.1.0")


def _gather_chunks_for_claim(claim_text: str, entity_hint: Optional[str], wiki_text: Optional[str], web_texts: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """Return list of (chunk_text, source_label) with larger context windows."""
    chunks: List[Tuple[str, str]] = []
    if wiki_text:
        sents = sentence_split(wiki_text)
        # Use larger window (3 sentences) for better context
        cks = make_overlapping_chunks(sents, window=3, overlap=1)
        rel = retain_relevant_chunks(cks, claim_text, entity_hint)
        chunks.extend([(r, "wikipedia") for r in rel])
    for url, text in web_texts:
        sents = sentence_split(text)
        cks = make_overlapping_chunks(sents, window=3, overlap=1)
        rel = retain_relevant_chunks(cks, claim_text, entity_hint)
        chunks.extend([(r, "web") for r in rel])
    return chunks


def _process_single_claim(c: Dict[str, Any]) -> Dict[str, Any]:
    """Process a single claim - extracted for parallel processing."""
    claim_text = c["text"]
    parsed_claim = parse_entities_and_numbers(claim_text)
    entities = parsed_claim["entities"]
    numbers = parsed_claim["numbers"]
    entity_hint = None
    for e in entities:
        if e.get("label") in {"GPE", "ORG", "PERSON"}:
            entity_hint = e.get("text")
            break
    
    # If no entity hint found, try to extract from claim text directly
    if not entity_hint:
        # Look for capitalized words (likely proper nouns)
        capitalized = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', claim_text)
        if capitalized:
            # Use first significant capitalized term
            for cap in capitalized:
                if len(cap) > 3 and cap.lower() not in ['the', 'and', 'for', 'with']:
                    entity_hint = cap
                    break

    wiki_text = retrieve_wikipedia_text(entities, claim_text)
    # Only use Wikipedia, no web fallback
    web_texts: List[Tuple[str, str]] = []

    chunks = _gather_chunks_for_claim(claim_text, entity_hint, wiki_text, web_texts)
    if not chunks:
        # No evidence
        return {
            **c,
            "verdict": "Not Enough Evidence",
            "final_score": 0.0,
            "best_evidence_text": None,
            "highlighted_evidence": None,
            "explanation": "No relevant evidence retrieved.",
            "evidence_candidates": [],
        }

    # Batch process embeddings for all chunks at once
    claim_vec = embed_texts([claim_text])[0]
    chunk_texts = [ct for ct, _ in chunks]
    chunk_vecs = embed_texts(chunk_texts)
    sims = cosine_similarities(claim_vec, chunk_vecs)

    indexed = [
        (i, chunk_texts[i], chunks[i][1], float(sims[i])) for i in range(len(chunk_texts))
    ]
    # Very lenient threshold - even low similarity might have relevant facts
    # Sort by similarity but keep more candidates
    indexed.sort(key=lambda x: x[3], reverse=True)
    # Keep top 30 candidates, but filter out only very low similarity (< 0.15)
    indexed = [x for x in indexed if x[3] >= 0.15]
    # Take top 25 for better evidence selection and bigger picture
    top = indexed[:25]

    evidence_candidates: List[EvidenceOut] = []
    best: Tuple[float, EvidenceOut, Dict[str, float]] | None = None
    
    # Aggregate scores from multiple evidence pieces for bigger picture
    aggregated_entailment = 0.0
    aggregated_contradiction = 0.0
    aggregated_hard_score = 0.0
    top_evidence_count = 0
    
    # Batch process NLI scores for top evidence (parallel processing)
    if not top:
        # No evidence to process
        return {
            **c,
            "verdict": "Not Enough Evidence",
            "final_score": 0.0,
            "best_evidence_text": None,
            "highlighted_evidence": None,
            "explanation": "No sufficiently similar evidence found.",
            "evidence_candidates": [],
        }
    
    def process_evidence(ev_data):
        idx, ev_text, source, sim = ev_data
        ev_parsed = parse_entities_and_numbers(ev_text)
        hs = hard_score(entities, numbers, claim_text, ev_text, ev_parsed["numbers"])
        nli = nli_scores(ev_text, claim_text)
        src_cred = 0.9 if source == "wikipedia" else 0.6
        cand = compute_candidate_score(sim, hs, nli["entailment"], src_cred)
        return (cand, ev_text, source, sim, hs, nli, ev_parsed)
    
    # Process evidence in parallel using ThreadPoolExecutor
    # Ensure max_workers is at least 1
    max_workers = max(1, min(10, len(top)))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        evidence_results = list(executor.map(process_evidence, top))
    
    for cand, ev_text, source, sim, hs, nli, ev_parsed in evidence_results:
        ev_out = EvidenceOut(
            text=ev_text,
            similarity=round(sim, 3),
            hard_score=round(hs, 3),
            entailment=round(nli["entailment"], 3),
            contradiction=round(nli["contradiction"], 3),
            source=source,
            candidate_score=round(cand, 3),
        )
        evidence_candidates.append(ev_out)
        
        # Track best individual candidate
        if best is None or cand > best[0]:
            best = (cand, ev_out, nli)
        
        # Aggregate top evidence (top 7 by candidate score) for bigger picture
        # Lower threshold to capture more evidence
        if top_evidence_count < 7 and cand > 0.25:
            aggregated_entailment += nli["entailment"]
            aggregated_contradiction += nli["contradiction"]
            aggregated_hard_score += hs
            top_evidence_count += 1
    
    if best is None:
        return {
            **c,
            "verdict": "Not Enough Evidence",
            "final_score": 0.0,
            "best_evidence_text": None,
            "highlighted_evidence": None,
            "explanation": "No sufficiently similar evidence.",
            "evidence_candidates": [e.model_dump() for e in evidence_candidates],
        }

    best_cand_score, best_ev_out, best_nli = best
    
    # Use aggregated scores if we have multiple evidence pieces (bigger picture)
    if top_evidence_count > 1:
        avg_entailment = aggregated_entailment / top_evidence_count
        avg_contradiction = aggregated_contradiction / top_evidence_count
        avg_hard_score = aggregated_hard_score / top_evidence_count
        # Use weighted average: 60% aggregated, 40% best individual
        final_entailment = 0.6 * avg_entailment + 0.4 * best_nli["entailment"]
        final_contradiction = 0.6 * avg_contradiction + 0.4 * best_nli["contradiction"]
        final_hard_score = 0.6 * avg_hard_score + 0.4 * best_ev_out.hard_score
    else:
        final_entailment = best_nli["entailment"]
        final_contradiction = best_nli["contradiction"]
        final_hard_score = best_ev_out.hard_score
    
    verdict = decide_verdict(final_entailment, final_contradiction, final_hard_score)
    exp = build_explanation(claim_text, best_ev_out.text, entities, numbers)
    return {
        **c,
        "verdict": verdict,
        "final_score": round(float(best_cand_score), 3),
        "best_evidence_text": best_ev_out.text,
        "highlighted_evidence": exp["highlighted_evidence"],
        "explanation": exp["explanation"],
        "evidence_candidates": [e.model_dump() for e in evidence_candidates],
    }


def run_verification(text: str) -> List[Dict[str, Any]]:
    """Run verification with parallel processing for multiple claims."""
    claims = extract_claims(text)
    if not claims:
        return []
    
    # Process claims in parallel (limited by CPU cores and network)
    # Use ThreadPoolExecutor for I/O-bound tasks (Wikipedia API calls)
    # Ensure max_workers is at least 1
    max_workers = max(1, min(len(claims), 4))  # Limit concurrent Wikipedia requests
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(_process_single_claim, claims))
    
    return results


@app.post("/verify", response_model=VerifyResponse)
async def verify(req: VerifyRequest) -> VerifyResponse:
    outputs = run_verification(req.text)
    claim_models = [ClaimVerdictOut(**o) for o in outputs]
    return VerifyResponse(claims=claim_models)


@app.get("/")
async def root() -> Dict[str, Any]:
    return {"status": "ok", "message": "Fact Verifier API"}


