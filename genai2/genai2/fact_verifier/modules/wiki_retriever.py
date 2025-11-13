"""Wikipedia retriever.

Identifies main entity heuristic and fetches Wikipedia page text.
Improved to use keywords from claims for better retrieval.
"""

from __future__ import annotations

from typing import Dict, Optional, List, Set
import re
import wikipedia
import spacy
from concurrent.futures import ThreadPoolExecutor, as_completed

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


def _extract_keywords(claim_text: str) -> Set[str]:
    """Extract important keywords from claim text."""
    nlp = _get_nlp()
    doc = nlp(claim_text)
    keywords = set()
    
    # Add named entities
    for ent in doc.ents:
        keywords.add(ent.text.lower())
    
    # Add important nouns and adjectives (non-stop words, length > 2)
    for token in doc:
        if not token.is_stop and not token.is_punct and len(token.text) > 2:
            if token.pos_ in {"NOUN", "PROPN", "ADJ"}:
                keywords.add(token.text.lower())
    
    # Add numbers
    for token in doc:
        if token.like_num:
            keywords.add(token.text.lower())
    
    return keywords


def _select_entity(entities: list[dict], claim_text: str) -> Optional[str]:
    priority = ["GPE", "ORG", "PERSON"]
    for label in priority:
        for e in entities:
            if e.get("label") == label:
                return e.get("text")
    # fallback: first capitalized noun-like token span
    m = re.search(r"\b([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*)\b", claim_text)
    return m.group(1) if m else None


def _fetch_wikipedia_page(title: str, searched: set) -> Optional[str]:
    """Fetch a single Wikipedia page - helper for parallel processing."""
    if title.lower() in searched:
        return None
    try:
        page = wikipedia.page(title, auto_suggest=False)
        content = page.content or ""
        if content:
            return content
    except Exception:
        pass
    return None


def _search_multiple_entities(entities: list[dict], claim_text: str, keywords: Set[str]) -> List[str]:
    """Search Wikipedia for multiple entities and keywords - optimized with parallel fetching."""
    pages_content = []
    searched = set()
    
    # Collect all search queries first
    search_queries = []
    priority = ["GPE", "ORG", "PERSON"]
    for label in priority:
        for e in entities:
            entity_text = e.get("text", "").strip()
            if entity_text and entity_text.lower() not in searched:
                searched.add(entity_text.lower())
                search_queries.append(entity_text)
    
    # Limit number of searches to avoid too many API calls
    search_queries = search_queries[:3]  # Max 3 entity searches
    
    # Parallel Wikipedia page fetching
    def fetch_pages_for_query(query: str):
        try:
            page_titles = wikipedia.search(query, results=3)  # Reduced from 5 to 3
            return page_titles[:2]  # Only fetch top 2 pages per entity
        except Exception:
            return []
    
    # Get page titles in parallel
    all_titles = []
    if search_queries:
        max_workers = max(1, min(3, len(search_queries)))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            title_results = list(executor.map(fetch_pages_for_query, search_queries))
            for titles in title_results:
                all_titles.extend(titles)
    
    # Fetch page contents in parallel
    if all_titles:
        max_workers = max(1, min(6, len(all_titles)))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_title = {executor.submit(_fetch_wikipedia_page, title, searched): title 
                              for title in all_titles if title.lower() not in searched}
            for future in as_completed(future_to_title):
                content = future.result()
                if content:
                    title = future_to_title[future]
                    pages_content.append(content)
                    searched.add(title.lower())
    
    # If we have enough content, skip additional searches for speed
    if len(pages_content) >= 2:
        return pages_content
    
    # Try combination search only if we don't have enough content
    if len(entities) >= 2 and len(pages_content) < 2:
        entity_texts = [e.get("text", "").strip() for e in entities[:2] if e.get("text", "").strip()]
        if len(entity_texts) == 2:
            combined_query = f"{entity_texts[0]} {entity_texts[1]}"
            if combined_query.lower() not in searched:
                try:
                    page_titles = wikipedia.search(combined_query, results=2)
                    for title in page_titles[:1]:  # Only fetch first result
                        content = _fetch_wikipedia_page(title, searched)
                        if content:
                            pages_content.append(content)
                            searched.add(title.lower())
                            break
                except Exception:
                    pass
    
    # If still no pages, try keyword-based search (limited)
    if not pages_content:
        sorted_keywords = sorted(keywords, key=len, reverse=True)
        for keyword in sorted_keywords[:2]:  # Reduced from 5 to 2
            if len(keyword) > 3 and keyword.lower() not in searched:
                try:
                    page_titles = wikipedia.search(keyword, results=2)
                    for title in page_titles[:1]:  # Only fetch first result
                        content = _fetch_wikipedia_page(title, searched)
                        if content:
                            pages_content.append(content)
                            searched.add(title.lower())
                            break
                    if pages_content:
                        break
                except Exception:
                    continue
    
    return pages_content


def retrieve_wikipedia_text(entities: list[dict], claim_text: str) -> Optional[str]:
    """Retrieve Wikipedia text using entities and keywords from claim - optimized with parallel fallback."""
    keywords = _extract_keywords(claim_text)
    
    # Try to get content from multiple sources
    pages_content = _search_multiple_entities(entities, claim_text, keywords)
    
    # If no pages found, try more aggressive fallback with parallel processing
    if not pages_content:
        # Try searching for key terms from the claim directly
        nlp = _get_nlp()
        doc = nlp(claim_text)
        
        # Extract important noun phrases and proper nouns
        important_terms = []
        for token in doc:
            # Get proper nouns and important nouns
            if token.pos_ == "PROPN" or (token.pos_ == "NOUN" and len(token.text) > 3):
                important_terms.append(token.text)
        
        # Also get noun phrases
        for chunk in doc.noun_chunks:
            if len(chunk.text) > 5 and chunk.text.lower() not in [t.lower() for t in important_terms]:
                important_terms.append(chunk.text)
        
        # Limit to top 3 terms for speed
        important_terms = important_terms[:3]
        
        # Parallel search for terms
        def search_term(term: str):
            if len(term) <= 3:
                return None
            try:
                page_titles = wikipedia.search(term, results=2)
                for title in page_titles[:1]:  # Only first result
                    content = _fetch_wikipedia_page(title, set())
                    if content:
                        return content
            except Exception:
                pass
            return None
        
        # Search terms in parallel
        if important_terms:
            max_workers = max(1, min(3, len(important_terms)))
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                results = list(executor.map(search_term, important_terms))
                for content in results:
                    if content:
                        pages_content.append(content)
                        break  # Found something, stop
    
    # Final fallback: try original entity method
    if not pages_content:
        entity = _select_entity(entities, claim_text)
        if entity:
            try:
                page_title = wikipedia.search(entity, results=1)
                if page_title:
                    content = _fetch_wikipedia_page(page_title[0], set())
                    if content:
                        pages_content = [content]
            except Exception:
                pass
    
    if not pages_content:
        return None
    
    # Combine all retrieved content
    combined_content = "\n\n".join(pages_content)
    
    # Clean content
    # drop infobox-like lines (naive)
    cleaned = re.sub(r"^\s*\{\{[\s\S]*?\}\}\s*$", "", combined_content, flags=re.M)
    # Remove references section
    cleaned = re.sub(r"==References==.*", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"==External links==.*", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"==See also==.*", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    
    return cleaned.strip()


__all__ = ["retrieve_wikipedia_text"]
