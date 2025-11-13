# Fact Verification Project - Complete Module & Model Summary

## Project Overview
This is an AI-powered fact verification system that extracts factual claims from text, retrieves evidence from Wikipedia, and verifies claims using multiple scoring mechanisms including semantic similarity, entity matching, and natural language inference.

---

## Architecture & Pipeline Flow

```
Input Text → Claim Extraction → Entity/Number Parsing → Wikipedia Retrieval 
→ Chunking → Embedding Similarity → Hard Matching → NLI Verification 
→ Scoring → Verdict Decision → Explanation Generation
```

---

## Core Modules & Components

### 1. **Claim Extractor** (`modules/claim_extractor.py`)

**Purpose**: Extracts atomic factual claims from free-form text.

**Model Used**:
- **spaCy `en_core_web_sm`** (English language model)
  - Used for sentence segmentation, POS tagging, dependency parsing

**Key Methods**:
- `extract_claims(text: str) -> List[Dict]`
  - Main entry point
  - Returns: `[{text, original_sentence, confidence}]`

**Internal Functions**:
- `_is_opinion(sentence_text: str) -> bool`
  - Filters subjective statements using opinion prefixes
  - Checks for: "i think", "i believe", "maybe", "perhaps", etc.

- `_split_by_conjunctions(span_text: str) -> List[str]`
  - Splits sentences on coordinating conjunctions ("and", "but")
  - Protects parentheses content
  - Creates atomic claims

- `_make_atomic_claims_from_sentence(sentence_text: str) -> List[str]`
  - Further splits multi-predicate sentences
  - Uses punctuation-based splitting (semicolons, colons)
  - Ensures each claim has at least one verb

**Features**:
- Filters out opinions and subjective statements
- Splits compound sentences into atomic claims
- Assigns confidence scores (0.6-0.9) based on splitting complexity

---

### 2. **Entity & Numeric Parser** (`modules/entity_numeric_parser.py`)

**Purpose**: Extracts named entities, numbers, and quantities from text.

**Model Used**:
- **spaCy `en_core_web_sm`**
  - Named Entity Recognition (NER)
  - Token-level analysis

**Key Methods**:
- `parse_entities_and_numbers(text: str) -> Dict`
  - Returns: `{entities: List[Dict], numbers: List[Dict], numbers_with_units: List[Dict]}`

**Entity Types Extracted**:
- `PERSON` - People names
- `GPE` - Geopolitical entities (countries, cities)
- `ORG` - Organizations
- `DATE` - Dates and time expressions
- `CARDINAL` - Numeric values
- `QUANTITY` - Quantities with units

**Number Processing**:
- `_normalize_number(token_text: str) -> float | None`
  - Converts word numbers ("one", "two") to numeric values
  - Handles comma-separated numbers

- `_extract_numbers_with_units(text: str) -> List[Dict]`
  - Extracts numbers with units (meters, kilometers, feet)
  - Normalizes unit aliases (meter/meters/m → "m")
  - Returns: `[{value, unit, text}]`

---

### 3. **Wikipedia Retriever** (`modules/wiki_retriever.py`)

**Purpose**: Retrieves relevant Wikipedia content for claims using keyword and entity-based search.

**Libraries Used**:
- **`wikipedia`** (Python Wikipedia library)
- **spaCy `en_core_web_sm`** (for keyword extraction)

**Key Methods**:
- `retrieve_wikipedia_text(entities: List[Dict], claim_text: str) -> Optional[str]`
  - Main retrieval function
  - Returns combined Wikipedia text content

**Internal Functions**:
- `_extract_keywords(claim_text: str) -> Set[str]`
  - Extracts keywords from claim:
    - Named entities
    - Important nouns and adjectives (non-stop words, length > 2)
    - Numbers

- `_select_entity(entities: List[Dict], claim_text: str) -> Optional[str]`
  - Selects primary entity with priority: GPE > ORG > PERSON
  - Fallback: regex-based capitalized noun extraction

- `_search_multiple_entities(entities: List[Dict], claim_text: str, keywords: Set[str]) -> List[str]`
  - Searches Wikipedia for multiple entities (up to 3 results per entity)
  - Falls back to keyword-based search if entity search fails
  - Returns list of page contents

**Features**:
- Multi-entity search (searches for all relevant entities)
- Keyword fallback mechanism
- Content cleaning (removes infoboxes, references, external links)
- Combines content from multiple Wikipedia pages

---

### 4. **Chunker** (`modules/chunker.py`)

**Purpose**: Splits retrieved text into overlapping chunks for evidence matching.

**Key Methods**:
- `sentence_split(text: str) -> List[str]`
  - Simple regex-based sentence splitting
  - Pattern: `(?<=[.!?])\s+`

- `make_overlapping_chunks(sentences: List[str], window: int = 2, overlap: int = 1) -> List[str]`
  - Creates overlapping chunks of sentences
  - Default: 2 sentences per chunk, 1 sentence overlap
  - Uses sliding window approach

- `retain_relevant_chunks(chunks: List[str], claim: str, entity_hint: Optional[str]) -> List[str]`
  - Filters chunks based on keyword overlap
  - **Improved**: More lenient matching (10% threshold instead of 15%)
  - Filters out stop words
  - Always includes chunks containing entity hints
  - Focuses on longer, meaningful words (> 2 characters)

**Features**:
- Overlapping chunks preserve context
- Stop word filtering for better keyword matching
- Entity-hint prioritization

---

### 5. **Embeddings** (`modules/embeddings.py`)

**Purpose**: Generates semantic embeddings and computes similarity scores.

**Model Used**:
- **SentenceTransformer: `sentence-transformers/all-mpnet-base-v2`**
  - Microsoft's MPNet-based model
  - 768-dimensional embeddings
  - Optimized for semantic similarity tasks

**Key Methods**:
- `embed_texts(texts: List[str]) -> np.ndarray`
  - Encodes texts into normalized embeddings
  - Returns: numpy array of shape (n_texts, 768)

- `cosine_similarities(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray`
  - Computes cosine similarity between query and matrix
  - Uses `sentence_transformers.util.cos_sim`
  - Returns: 1D array of similarity scores

**Features**:
- Lazy model loading (loads on first use)
- Normalized embeddings for efficient cosine similarity
- Batch processing support

---

### 6. **Hard Matcher** (`modules/hard_matcher.py`)

**Purpose**: Performs strict matching on entities, numbers, and keywords with core fact validation.

**Model Used**:
- **spaCy `en_core_web_sm`**
  - For keyword extraction and POS tagging

**Key Methods**:
- `hard_score(claim_entities, claim_numbers, claim_text, evidence_text, evidence_numbers) -> float`
  - Main scoring function
  - Returns: weighted score (0.0-1.0)

**Core Fact Extraction**:
- `_extract_core_facts(claim_text: str, entities: List[Dict]) -> Dict[str, Set[str]]`
  - Extracts:
    - **People**: Person names
    - **Places**: Geographic locations
    - **Organizations**: Company/institution names
    - **Roles**: "prime minister", "president", "CEO", etc.
    - **Dates**: Date expressions

- `_check_core_fact_match(core_facts: Dict, evidence_text: str) -> float`
  - **Strict matching for people and roles** (prevents false positives)
  - More lenient for places and organizations
  - Weighted scoring:
    - People: 40% weight
    - Roles: 30% weight
    - Places: 15% weight
    - Organizations: 15% weight

**Scoring Components**:
- `entity_match_score(claim_entities, evidence_text) -> float`
  - Exact and partial entity matching
  - Partial credit for partial matches (e.g., "Barack Obama" vs "Obama")

- `numeric_match_score(claim_numbers, evidence_numbers) -> float`
  - **More lenient**: Allows up to 20% difference with partial credit
  - Exact match: 1.0
  - 5% difference: 1.0
  - 10% difference: 0.8
  - 20% difference: 0.5

- `keyword_coverage_score(claim_text, evidence_text) -> float`
  - Extracts important keywords (nouns, proper nouns, adjectives, numbers)
  - Computes coverage ratio
  - **More lenient**: Scales 30-50% coverage to 0.5-1.0 range

**Final Score Weights**:
- Core facts: 40%
- Entity matching: 25%
- Keyword coverage: 25%
- Numeric matching: 10%

---

### 7. **NLI Verifier** (`modules/nli_verifier.py`)

**Purpose**: Uses Natural Language Inference to determine if evidence supports/contradicts claims.

**Model Used**:
- **`facebook/bart-large-mnli`**
  - BART (Bidirectional and Auto-Regressive Transformers) model
  - Fine-tuned on Multi-Genre Natural Language Inference (MNLI) dataset
  - 3-class classification: contradiction, neutral, entailment

**Key Methods**:
- `nli_scores(premise: str, hypothesis: str) -> Dict[str, float]`
  - Input: premise (evidence), hypothesis (claim)
  - Returns: `{contradiction: float, neutral: float, entailment: float}`
  - Max sequence length: 512 tokens

**Model Details**:
- Architecture: BART-large (400M parameters)
- Task: Textual entailment
- Output: Probability distribution over 3 classes

**Usage**:
- Evidence is treated as premise
- Claim is treated as hypothesis
- High entailment score → claim is supported
- High contradiction score → claim is refuted

---

### 8. **Scorer** (`modules/scorer.py`)

**Purpose**: Combines multiple signals to compute final candidate scores and determine verdicts.

**Key Methods**:
- `compute_candidate_score(similarity, hard_score, entailment_prob, source_credibility) -> float`
  - Weighted combination:
    - Semantic similarity: 25%
    - Hard score: 45%
    - Entailment probability: 20%
    - Source credibility: 10% (Wikipedia: 0.9, Web: 0.6)

- `decide_verdict(entailment_prob, contradiction_prob, hard_score) -> str`
  - **Improved thresholds** (more lenient):
    - **Refuted**: contradiction >= 0.60 AND (contradiction - entailment) >= 0.30
    - **Supported**: 
      - (entailment >= 0.55 AND hard_score >= 0.50) OR
      - (hard_score >= 0.70 AND entailment >= 0.45)
    - **Not Enough Evidence**: Otherwise

**Verdict Logic**:
- More lenient than before to catch remotely similar evidence
- Still requires core facts to match (via hard_score)

---

### 9. **Explain Module** (`modules/explain.py`)

**Purpose**: Generates human-readable explanations and highlights evidence.

**Key Methods**:
- `build_explanation(claim_text, evidence_text, entities, numbers) -> Dict[str, str]`
  - Returns: `{highlighted_evidence: str, explanation: str}`

**Functions**:
- `_highlight(text: str, terms: List[str]) -> str`
  - Highlights matching entities and numbers in evidence
  - Uses HTML `<mark>` tags
  - Case-insensitive matching

**Output**:
- Highlighted evidence with matched terms
- Explanation listing matched entities and numbers

---

### 10. **API Module** (`app/api.py`)

**Purpose**: Main orchestration logic and FastAPI endpoints.

**Framework**: FastAPI

**Key Function**:
- `run_verification(text: str) -> List[Dict[str, Any]]`
  - Main pipeline orchestration
  - Steps:
    1. Extract claims
    2. Parse entities/numbers for each claim
    3. Retrieve Wikipedia text
    4. Create overlapping chunks
    5. Compute semantic similarities (threshold: 0.25)
    6. Select top 15 candidates
    7. Score each candidate (hard_score, NLI, similarity)
    8. Select best evidence
    9. Decide verdict
    10. Generate explanation

**API Endpoints**:
- `POST /verify` - Main verification endpoint
- `GET /` - Health check

**Data Models** (Pydantic):
- `VerifyRequest`: Input text
- `ClaimOut`: Extracted claim
- `EvidenceOut`: Evidence candidate with scores
- `ClaimVerdictOut`: Final result with verdict
- `VerifyResponse`: List of claim verdicts

**Parameters**:
- Similarity threshold: **0.25** (lowered for leniency)
- Top candidates: **15** (increased for better selection)
- Wikipedia only (no web fallback)

---

### 11. **Streamlit UI** (`app/main_streamlit.py`)

**Purpose**: User-friendly web interface for fact verification.

**Framework**: Streamlit

**Features**:
- Modern, styled UI with custom CSS
- Color-coded verdict badges:
  - Green: Supported
  - Red: Refuted
  - Yellow: Not Enough Evidence
- Card-based layout for claims
- Score badges (final score, confidence)
- Highlighted evidence display
- Expandable explanations
- JSON trace for technical details

**UI Components**:
- Text area for input
- Verify button
- Results display with:
  - Claim cards
  - Verdict badges
  - Evidence boxes
  - Score indicators
  - Explanations

---

## Dependencies & Libraries

### Core NLP & ML
- **spaCy 3.7.2** - NLP processing, NER, POS tagging
- **sentence-transformers 2.7.0** - Semantic embeddings
- **transformers 4.45.2** - Hugging Face transformers (BART model)
- **torch >= 2.2.0** - PyTorch (backend for transformers)

### Retrieval
- **wikipedia 1.4.0** - Wikipedia API access

### Utilities
- **numpy 1.26.4** - Numerical operations
- **scipy 1.13.1** - Scientific computing
- **scikit-learn 1.5.2** - ML utilities
- **pydantic 2.9.2** - Data validation

### Web Frameworks
- **fastapi 0.115.2** - API framework
- **uvicorn 0.31.1** - ASGI server
- **streamlit 1.39.0** - Web UI framework

---

## Model Summary

| Model | Purpose | Dimensions/Size | Source |
|-------|---------|----------------|--------|
| `en_core_web_sm` | NLP processing, NER, POS | ~50MB | spaCy |
| `all-mpnet-base-v2` | Semantic embeddings | 768-dim | SentenceTransformers |
| `facebook/bart-large-mnli` | Natural Language Inference | 400M params | Hugging Face |

---

## Machine Learning (ML) Components

This project uses several transformer-based models and traditional NLP models for different tasks:

### 1. **Transformer-Based Models**

#### **MPNet (all-mpnet-base-v2)** - Semantic Embeddings
- **Architecture**: MPNet (Masked and Permuted Pre-training for Language Understanding)
- **Base**: Built on BERT/RoBERTa architecture with improvements
- **Purpose**: Generates semantic embeddings for similarity matching
- **Location**: `modules/embeddings.py`
- **Usage**: 
  - Encodes claims and evidence chunks into 768-dimensional vectors
  - Computes cosine similarity between claim and evidence embeddings
  - Used for semantic similarity filtering (threshold: 0.25)
- **Model Details**:
  - 768-dimensional output embeddings
  - Pre-trained on large-scale text corpora
  - Optimized for semantic similarity tasks
  - Normalized embeddings for efficient cosine similarity computation

#### **BART-Large-MNLI (facebook/bart-large-mnli)** - Natural Language Inference
- **Architecture**: BART (Bidirectional and Auto-Regressive Transformers)
- **Type**: Sequence-to-sequence transformer model
- **Purpose**: Determines if evidence supports, contradicts, or is neutral to claims
- **Location**: `modules/nli_verifier.py`
- **Usage**:
  - Takes evidence (premise) and claim (hypothesis) as input
  - Outputs probability distribution over 3 classes: contradiction, neutral, entailment
  - Max sequence length: 512 tokens
  - Used for final verification decision
- **Model Details**:
  - 400 million parameters
  - Fine-tuned on Multi-Genre Natural Language Inference (MNLI) dataset
  - 3-class classification: contradiction, neutral, entailment
  - Uses PyTorch backend via Hugging Face Transformers library

### 2. **Traditional NLP Models**

#### **spaCy en_core_web_sm** - Statistical NLP Processing
- **Type**: Statistical NLP model (not deep learning)
- **Purpose**: Text processing, named entity recognition, POS tagging, dependency parsing
- **Location**: Used in `modules/claim_extractor.py`, `modules/entity_numeric_parser.py`, `modules/hard_matcher.py`
- **Usage**:
  - Sentence segmentation
  - Named Entity Recognition (NER) - extracts PERSON, GPE, ORG, DATE, etc.
  - Part-of-Speech (POS) tagging
  - Dependency parsing
  - Keyword extraction
- **Model Details**:
  - ~50MB model size
  - Pre-trained on English text corpora
  - Provides word vectors and linguistic annotations

### 3. **ML Libraries & Frameworks**

- **Hugging Face Transformers (4.45.2)**: 
  - Provides BART model and tokenizer
  - AutoModelForSequenceClassification, AutoTokenizer
  
- **Sentence Transformers (2.7.0)**:
  - Wrapper around transformer models optimized for sentence embeddings
  - Provides SentenceTransformer class and utility functions
  
- **PyTorch (>=2.2.0)**:
  - Deep learning framework backend
  - Used for model inference (no training in this project)
  
- **scikit-learn (1.5.2)**:
  - ML utilities (though minimal direct usage in this project)

---

## Large Language Model (LLM) Components

**Note**: This project does **not** use traditional generative LLMs (like GPT, Claude, PaLM, etc.) for text generation. However, it does use large transformer models for classification tasks:

### **BART-Large as a Large Language Model**

While BART-large-mnli is technically a "large language model" (400M parameters, transformer-based), it is used differently from typical LLMs:

- **Not Used For**: Text generation, conversational AI, or open-ended tasks
- **Used For**: Classification task (Natural Language Inference)
- **Architecture**: Encoder-decoder transformer (similar to T5, but different from GPT's decoder-only)
- **Task Type**: Sequence classification (not generation)
- **Input/Output**: 
  - Input: Two text sequences (premise + hypothesis)
  - Output: Probability distribution over 3 classes

### **Why No Generative LLMs?**

The project uses specialized models optimized for specific tasks:
- **Semantic similarity**: MPNet embeddings (more efficient than using LLMs)
- **Textual entailment**: BART-MNLI (fine-tuned specifically for NLI, more accurate than general LLMs)
- **NLP processing**: spaCy (faster and lighter than LLMs for structured tasks)

This approach is more efficient and accurate for fact verification than using general-purpose generative LLMs, as it avoids:
- Higher computational costs
- Slower inference times
- Potential hallucination issues
- Need for prompt engineering

### **Model Usage in Pipeline**

1. **Claim Extraction** → spaCy (statistical NLP)
2. **Entity Parsing** → spaCy NER
3. **Semantic Similarity** → MPNet embeddings (transformer-based)
4. **NLI Verification** → BART-large-mnli (large transformer, 400M params)
5. **Scoring & Decision** → Rule-based combination of ML outputs

---

## Key Improvements Made

1. **Enhanced Retrieval**:
   - Keyword extraction from claims
   - Multi-entity Wikipedia search
   - Keyword-based fallback

2. **Improved Matching**:
   - Core fact validation (people, roles)
   - More lenient similarity thresholds
   - Partial entity matching
   - Better keyword coverage scoring

3. **Lenient but Accurate**:
   - Lower similarity threshold (0.25)
   - More lenient verdict thresholds
   - Still validates core facts strictly

4. **Better UI**:
   - Modern, styled interface
   - Clear visual feedback
   - Comprehensive information display

---

## Pipeline Summary

1. **Input** → Text with factual claims
2. **Claim Extraction** → Atomic claims using spaCy
3. **Entity Parsing** → Extract entities, numbers, dates
4. **Wikipedia Retrieval** → Search using entities and keywords
5. **Chunking** → Create overlapping sentence chunks
6. **Embedding** → Generate semantic embeddings
7. **Similarity Filtering** → Filter chunks (threshold: 0.25)
8. **Hard Matching** → Entity/number/keyword matching
9. **NLI Verification** → Entailment/contradiction detection
10. **Scoring** → Combine all signals
11. **Verdict** → Supported/Refuted/Not Enough Evidence
12. **Explanation** → Generate highlighted evidence and explanation

---

## Performance Characteristics

- **Similarity Threshold**: 0.25 (lenient)
- **Top Candidates**: 15
- **Verdict Thresholds**:
  - Supported: entailment >= 0.55 AND hard_score >= 0.50
  - Refuted: contradiction >= 0.60 AND (contradiction - entailment) >= 0.30
- **Core Fact Validation**: Strict for people/roles, lenient for others
- **Wikipedia Only**: No web fallback (as requested)

---

This system balances leniency (to catch remotely similar evidence) with accuracy (by validating core factual elements like specific people and roles).


