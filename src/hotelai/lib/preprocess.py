"""
Text Preprocessing Module for Hotel Review Analysis

This module provides comprehensive text preprocessing functionality for hotel reviews,
including normalization, cleansing, spell correction, sentence segmentation, and
stopword removal. It uses spaCy for NLP tasks and includes caching mechanisms
for performance optimization.

Processing includes:
- Unicode normalization and HTML entity decoding
- Contraction expansion and negation handling
- Spell correction with caching
- Dependency-based bigram extraction
- Sentence segmentation
- Stopword removal and text cleansing
"""

from __future__ import annotations
from typing import List, Sequence, Iterable, Optional
from functools import lru_cache

from spellchecker import SpellChecker
import unicodedata
import html
from tqdm import tqdm
from spacy.tokens import Doc

from hotelai.config import config
from hotelai.config.config import stopwords, SPELLCACHE
from sqlitedict import SqliteDict
import re

import threading
import time
import sqlite3

# Thread-local storage for database connections
_tls = threading.local()

# Initialize spell checker with English language and edit distance of 2
spell = SpellChecker(language='en', distance=2)


def normalize_text(text: str) -> str:
    """
    Normalize raw text through comprehensive preprocessing steps.

    Processing Steps:
        1. Unicode canonicalization and HTML entity decoding
        2. Apostrophe normalization and HTML/URL removal
        3. Contraction expansion
        4. Personal information masking
        5. Symbol/punctuation removal and emoji spacing
        6. Spell correction for alphabetic words
        7. Negation and intensifier standardization
        8. Whitespace normalization
    """
    t = text

    # Step 1: Unicode canonicalization & decode HTML entities
    t = unicodedata.normalize("NFKC", t)  # Canonical decomposition + composition
    t = html.unescape(t)  # Convert HTML entities like &amp; to &

    # Step 2: Normalize curly apostrophes to straight apostrophes
    t = config.APOSTROPHE_RE.sub("'", t)

    # Step 3: Remove HTML tags, URLs, and numbers
    t = config.HTML_RE.sub(" ", t)      # Remove HTML tags
    t = config.HTML_WS.sub(" ", t)      # Clean HTML whitespace
    t = config.URL_RE.sub(" ", t)       # Remove URLs
    t = config.NUMBER_RE.sub(" ", t)    # Remove numbers

    # Step 4: Remove literal escaped sequences like '\n' that appear in raw text
    t = config.ESCAPED_WS_RE.sub(" ", t)

    # Step 5: Expand contractions before stripping punctuation
    # This preserves apostrophes in contractions like "don't" -> "do not"
    t = config.CONTRACTIONS_RE.sub(
        lambda m: f" {config.contractions.get(m.group(0).lower(), m.group(0))} ", t
    )

    # Step 6: Remove personal information (emails, etc.)
    t = config.EMAIL_RE.sub(" ", t)

    # Step 7: Remove symbols/punctuation and space-pad emojis
    t = config.SYMBOL_RE.sub(" ", t)
    t = config.EMOJI_RE.sub(lambda m: f" {m.group(0)} ", t)  # Preserve emojis with spacing

    # Step 8: Apply spell correction to alphabetic words longer than 2 characters
    tokens = [(_correct_cached(w) if w.isalpha() and len(w) > 2 else w) for w in t.split()]
    t = " ".join(tokens)

    # Step 9: Standardize negations and intensifiers for sentiment analysis
    t = config.NEGATION_RE.sub("not", t)        # Normalize negations
    t = config.BOOSTER_RE.sub("very", t)        # Normalize intensifiers
    t = config.DOWNER_RE.sub("slightly", t)     # Normalize diminishers

    # Handle conflicting modifiers (not very -> not, not slightly -> not)
    t = t.replace("not very", "not").replace("not slightly", "not")

    # Step 10: Final whitespace normalization
    t = config.WS_RE.sub(" ", t).strip()
    return t


def cleanse_text(text: str) -> str:
    """
    Cleanse text using spaCy NLP processing.
    
    This function processes text through spaCy's NLP pipeline and applies
    the cleanse function to extract meaningful tokens and bigrams.
    
    Args:
        text: Input text to cleanse
        
    Returns:
        Cleansed text with lemmatized tokens and meaningful bigrams
    """
    if not text:
        return ""
    return cleanse(config.nlp(text))


def cleanse(doc: Doc) -> str:
    """
    Extract meaningful tokens and bigrams from a spaCy Doc object.
    """
    out = []
    
    # Track tokens that are already part of bigrams to avoid duplication
    consumed_indices = set()

    for i, token in enumerate(doc):
        if i in consumed_indices:
            continue

        # Rule 1: Create bigrams from sentiment modifiers (negations, boosters, downers)
        if token.lemma_.lower() in {'not', 'very', 'slightly'}:
            next_token = None
            
            # Look ahead to find the target word, skipping function words
            for j in range(i + 1, len(doc)):
                # Skip over punctuation, spaces, determiners, and some adverbs
                if doc[j].pos_ not in ["PUNCT", "SPACE", "DET", "ADV"]:
                    next_token = doc[j]
                    break
                elif j + 1 == len(doc):  # End of document
                    next_token = doc[j]
                    break

            # Create bigram if target is a content word
            if next_token and next_token.pos_ in ["ADJ", "VERB", "NOUN", "ADV"]:
                out.append(f"{token.lemma_.lower()}_{next_token.lemma_.lower()}")
                consumed_indices.add(i)
                consumed_indices.add(next_token.i)

        # Rule 2: Create dependency-based bigrams
        # amod: adjectival modifier (e.g., "good" modifying "food")
        # advmod: adverbial modifier (e.g., "quickly" modifying "responded")
        if (token.dep_ == "amod" and token.head.pos_ == "NOUN") or \
           (token.dep_ == "advmod" and token.head.pos_ == "VERB"):
            
            if token.head.i not in consumed_indices and token.head.lemma_.lower() not in stopwords:
                # Remove duplicate head word if it was already added as unigram
                if len(out) > 1 and out[-1] == token.head.lemma_.lower():
                    out.pop(-1)

                # Create modifier_head bigram
                out.append(f"{token.lemma_.lower()}_{token.head.lemma_.lower()}")
                consumed_indices.add(i)
                consumed_indices.add(token.head.i)
                continue

        # Skip if token was already consumed in a bigram
        if i in consumed_indices:
            continue

        # Rule 3: Add unigrams that pass filtering criteria
        if not (token.is_space or token.is_punct or len(token.text) < 2 or 
                token.lemma_.lower() in config.stopwords):
            out.append(token.lemma_.lower())

    return " ".join(out)


def sentencify_doc(texts: list[str]) -> list[list[str]]:
    """
    Split multiple texts into sentences using spaCy's sentence segmentation.

    Args:
        texts: List of text strings to split into sentences
        
    Returns:
        List of lists, where each inner list contains sentences from one input text
    """
    nlp = config.nlp

    # Use only sentence segmentation component if available for better performance
    use_senter = "senter" in nlp.pipe_names
    if use_senter:
        ctx = nlp.select_pipes(enable=["senter"])
    else:
        from contextlib import nullcontext
        ctx = nullcontext()

    out: List[List[str]] = []
    total = len(texts)
    
    # Process texts in parallel with progress tracking
    with ctx:
        for doc in tqdm(nlp.pipe(texts, n_process=-1, batch_size=64), 
                       total=total, desc="Sentencifying"):
            # Extract non-empty sentences from each document
            out.append([s.text.strip() for s in doc.sents if s.text.strip()])
    return out


def normalize_doc(texts: Sequence[str], max_workers: int | None = None) -> list[str]:
    """
    Normalize multiple texts with optional parallel processing.

    Args:
        texts: Sequence of text strings to normalize
        max_workers: Maximum number of worker threads (auto-calculated if None)
        
    Returns:
        List of normalized text strings
    """
    if max_workers is None:
        import os
        # Calculate optimal worker count: min(32, CPU_count * 5)
        max_workers = min(32, (os.cpu_count() or 4) * 5)

    total = len(texts)
    
    # TODO: Re-enable threading when stability issues are resolved
    # with ThreadPoolExecutor(max_workers=max_workers) as ex:
    #     return list(tqdm(ex.map(normalize_text, texts), total=total, desc="Normalizing (threads)"))
    
    # Sequential processing with progress tracking
    return [normalize_text(t) for t in tqdm(texts, total=total, desc="Normalizing")]


def cleanse_doc(texts: Sequence[str]) -> List[str]:
    """
    Cleanse multiple texts using spaCy NLP processing.
    
    This function processes a collection of texts through spaCy's NLP pipeline
    and applies the cleanse function to extract meaningful tokens and bigrams
    from each text.
    
    Args:
        texts: Sequence of text strings to cleanse
        
    Returns:
        List of cleansed text strings with lemmatized tokens and bigrams
    """
    cleansed_docs = []
    total = len(texts)

    # Process texts through spaCy pipeline in parallel
    spacy_docs = config.nlp.pipe(texts, n_process=-1, batch_size=50)
    
    # Apply cleansing to each processed document
    for doc in tqdm(spacy_docs, total=total, desc="Cleaning"):
        cleansed_docs.append(cleanse(doc))

    print(f"Done processing {total} documents")
    return cleansed_docs


def normalize_and_cleanse(texts: Sequence[str]) -> List[str]:
    """
    Apply both normalization and cleansing to multiple texts.

    Args:
        texts: Sequence of text strings to process
        
    Returns:
        List of normalized and cleansed text strings
    """
    normalized_texts = [normalize_text(t) for t in texts]
    return [cleanse_text(x) for x in normalized_texts]

def normalize_and_cleanse_single(text: str) -> str:
    """
    Apply both normalization and cleansing to a single text.

    Args:
        text: Text string to process
        
    Returns:
        Normalized and cleansed text string
    """
    return cleanse_text(normalize_text(text))

def sentencify(text: str) -> list[str]:
    """
    Split raw text into a list of sentence strings using spaCy.
    
    This function uses spaCy's sentence boundary detection to split text
    into individual sentences while preserving original punctuation and
    casing for downstream processing decisions.
    
    Args:
        text: Raw text string to split into sentences
        
    Returns:
        List of sentence strings (empty sentences filtered out)
        
    Note:
        - Automatically adjusts spaCy's max_length if text exceeds current limit
        - Uses only sentence segmentation component if available for performance
        - Preserves original formatting for downstream normalization flexibility
    """
    if not text:
        return []

    nlp = config.nlp
    
    # Adjust max_length if text is too long for current setting
    if len(text) + 1 > nlp.max_length:
        nlp.max_length = len(text) + 1

    # Use only sentence segmentation for better performance if available
    if "senter" in nlp.pipe_names:
        with nlp.select_pipes(enable=["senter"]):
            doc = nlp(text)
    else:
        doc = nlp(text)

    # Extract non-empty sentences
    return [s.text.strip() for s in doc.sents if s.text.strip()]


def normalize_sentences(text: str) -> list[str]:
    """
    Split text into sentences and normalize each sentence.
    Args:
        text: Raw text string to split and normalize
        
    Returns:
        List of normalized sentences (empty results filtered out)
    """
    sentences = sentencify(text)
    return [normalize_text(s).strip() for s in sentences if normalize_text(s).strip()]


# Private Methods for Spell Correction and Caching

def _get_db() -> SqliteDict:
    """
    Get thread-local SQLite database connection for spell correction caching.

    Returns:
        SqliteDict instance for the current thread
        
    Configuration:
        - Uses WAL (Write-Ahead Logging) mode for better concurrency
        - Auto-commit enabled for immediate persistence
        - 15-second timeout for database operations
    """
    db = getattr(_tls, "db", None)
    if db is None:
        _tls.db = SqliteDict(
            SPELLCACHE,
            autocommit=True,
            journal_mode="WAL",  # Write-Ahead Logging for better concurrency
            timeout=15.0,        # 15-second timeout for operations
        )
        db = _tls.db
    return db


def _db_get(k: str) -> Optional[str]:
    """
    Retrieve a cached spell correction from the database.
    
    Args:
        k: Word to look up in the spell correction cache
        
    Returns:
        Cached correction if found, None otherwise
    """
    return _get_db().get(k)


def _db_set(k: str, v: str) -> None:
    """
    Store a spell correction in the database cache with retry logic.

    Args:
        k: Word to cache
        v: Corrected version of the word
    """
    for i in range(5):  # Retry up to 5 times
        try:
            _get_db()[k] = v
            return
        except sqlite3.OperationalError as e:
            if "locked" in str(e).lower():
                # Exponential backoff: 0.05, 0.10, 0.15, 0.20, 0.25 seconds
                time.sleep(0.05 * (i + 1))
                continue
            raise  # Re-raise if not a locking error


def _close_thread_db() -> None:
    """
    Close the thread-local database connection.
    
    This function should be called when a thread is finished to properly
    clean up database connections and prevent resource leaks.
    """
    db = getattr(_tls, "db", None)
    if db is not None:
        db.close()
        delattr(_tls, "db")


def add_corrections_to_db(corrections: dict[str, str]) -> None:
    """
    Add manual word correction pairs to the spell correction database.
    
    This function allows manual override of spell checker corrections for
    domain-specific terms that might be overcorrected. Useful for hotel
    review terminology like 'wifi' -> 'wi-fi' instead of 'wifi' -> 'wife'.
    """
    _get_db()
    
    # Process corrections and add to database
    for original, corrected in corrections.items():
        original_lower = original.lower()
        corrected_lower = corrected.lower()
        
        # Store the correction in the database
        _db_set(original_lower, corrected_lower)
        
        print(f"Added correction: '{original_lower}' -> '{corrected_lower}'")
    
    # Clear the LRU cache to ensure new corrections take effect immediately
    _correct_cached.cache_clear()
    
    print(f"Successfully added {len(corrections)} corrections to the database")


@lru_cache(maxsize=500000)
def _correct_cached(w: str) -> str:
    """
    Apply spell correction with LRU caching and persistent storage.
    
    This function provides spell correction with two levels of caching:
    1. In-memory LRU cache for fastest access
    2. Persistent SQLite database for cross-session caching
    
    Args:
        w: Word to spell-check and potentially correct
        
    Returns:
        Original word if correct or too short, corrected word otherwise
        
    Caching Strategy:
        - LRU cache holds up to 500,000 entries in memory
        - SQLite database provides persistent caching across sessions
        - Only processes alphabetic words with 3+ characters
    """
    lw = w.lower()
    
    # Skip spell checking for non-alphabetic or short words
    if not lw.isalpha() or len(lw) < 3:
        return w

    # Check persistent cache first
    cached = _db_get(lw)
    if cached is not None:
        return cached

    # Check if word is already correct
    if lw in spell:
        _db_set(lw, lw)  # Cache the correct word
        return lw

    # Apply spell correction
    fixed = spell.correction(lw) or lw  # Use original if no correction found
    _db_set(lw, fixed)  # Cache the correction
    return fixed


def stream_sentences(sentence_list: list) -> Iterable[List[str]]:
    """
    Generator that yields normalized and cleansed sentences from a list.

    Args:
        sentence_list: List of sentence collections to process
        
    Yields:
        List of normalized and cleansed sentences for each input collection
    """
    for sentences in sentence_list:
        yield normalize_and_cleanse(sentences)

def de_phrase(texts: List[str], stopwords: Iterable[str] = config.stopwords) -> List[str]:
    """
    Convert bigram phrases back to individual words and remove stopwords.
    
    This function reverses the bigram formation process by converting
    underscore-separated phrases back to individual words, then filters
    out stopwords and short tokens.
    
    Args:
        texts: List of texts containing underscore-separated phrases
        stopwords: Iterable of stopwords to remove
        
    Returns:
        List of texts with phrases converted to words and stopwords removed
        
    Example:
        Input: ["good_food not_clean"]
        Output: ["good food clean"]  # "not" removed as stopword
    """
    sw = set(stopwords)
    out = []
    for text in texts:
        # Convert underscores to spaces to separate bigram components
        tokens = text.replace('_', ' ').split()
        # Filter out stopwords and short tokens
        out.append(' '.join(t for t in tokens if t not in sw and len(t) > 2))
    return out

def de_phrase_single(text: str, stopwords: Iterable[str] = config.stopwords) -> str:
    """
    Convert bigram phrases back to individual words for a single text.
    
    Args:
        text: Text containing underscore-separated phrases
        stopwords: Iterable of stopwords to remove
        
    Returns:
        Text with phrases converted to words and stopwords removed
    """
    sw = set(stopwords)
    tokens = text.replace('_', ' ').split()
    return ' '.join(t for t in tokens if t not in sw)

def normalize_and_remove_stopwords(texts: List[str], stopwords: Iterable[str] = config.stopwords) -> List[str]:
    """
    Normalize texts and remove stopwords with additional number filtering.
    
    This function applies text normalization followed by stopword removal
    and includes additional processing to remove numbers and normalize whitespace.
    
    Args:
        texts: List of texts to process
        stopwords: Iterable of stopwords to remove
        
    Returns:
        List of normalized texts with stopwords and numbers removed
        
    Processing Steps:
        1. Apply normalize_text() to each text
        2. Remove all digits from tokens
        3. Normalize whitespace
        4. Filter out stopwords and short tokens
        5. Convert to lowercase
    """
    sw = set(stopwords)
    out = []
    for text in texts:
        # Step 1: Apply standard normalization
        normalized = normalize_text(text)
        
        # Step 2: Remove digits from all tokens
        normalized = ' '.join([re.sub(r'\d+', '', s) for s in normalized.split() if s])
        
        # Step 3: Normalize whitespace (fix multiple spaces)
        normalized = re.sub(r'\s+', ' ', normalized).strip()
        
        # Step 4: Tokenize and filter
        tokens = normalized.split()
        out.append(' '.join(t.lower() for t in tokens if t.lower() not in sw and len(t) > 2))
    return out

def tokenize(texts: List[str]) -> List[List[str]]:
    """
    Split texts into token lists.
    
    This function converts a list of text strings into a list of token lists
    by splitting on whitespace, filtering out empty and non-string inputs.
    
    Args:
        texts: List of text strings to tokenize
        
    Returns:
        List of token lists (one per input text)
        
    Note:
        There's a bug in the current implementation - the variable 's' should be 'text'
    """
    # TODO: Fix bug - 's' should be 'text' in the isinstance check
    return [text.split() for text in texts if isinstance(text, str) and text.strip()]

if __name__ == "__main__":
    """
    Example usage and testing of the preprocessing functions.
    """

    # Sample hotel review texts for testing preprocessing pipeline
    samples = [
        "I can't believe how amazing this hotel is! I've never seen such a beautiful place. The staff were incredibly"
        + " friendly and the amenities were top-notch.",
        "The room was not clean and the service was terrible. I will never stay here again. Fortunately, there are many"
        + " other options in the area. It was a disappointing experience overall.",
        "The food was very good, but the service was slightly disappointing. The waiter was not attentive and we had to"
        + " wait a long time for our drinks. The ambiance was nice though. However, I would consider coming back for the"
        + " food alone.",
        "I don't think I'll be coming back to this restaurant. The ambiance was not great and the food was mediocre at"
        + " best. The only saving grace was the friendly staff. The prices were also quite high for what we got.",
        "The hotel was not very clean and the staff were not friendly. I would not recommend this place to anyone. "
        + "First of all, the room was dirty and smelled bad. Additionally, the location was not convenient. Overall, it"
        + " was a disappointing experience. Then again, I have had worse experiences at other hotels. Especially "
        + "considering the price we paid, I expected much better. In conclusion, I would not stay here again.",
        "just back travelling through us and canada finishing in washington for some reason our agent didn't book us into the four seasons as we normally would apparently this was the best hotel best hotel believe me its not even 2 We arrived at the mayflower one evening at 7 15",
        "I thought I couldn't go wrong with a suite what a mistake that was I paid in advance out of my own"
    ]

    print("=== Preprocessing Pipeline Demo ===\n")
    
    # Demonstrate individual text processing
    for i, s in enumerate(samples, 1):
        print(f"--- Sample {i} ---")
        print("Original: ", s)
        
        # Apply normalization
        n = normalize_text(s)
        print("Normalized: ", n)
        
        # Apply cleansing
        c = cleanse_text(n)
        print("Cleansed: ", c)
        print()


"""
--- Sample 1 ---
Original:  I can't believe how amazing this hotel is! I've never seen such a beautiful place. The staff were incredibly friendly and the amenities were top-notch.
Normalized:  I cannot believe how amazing this hotel is I have not seen such a beautiful place the staff were very friendly and the amenities were top notch
Cleansed:  not_believe amazing hotel not_see beautiful_place staff very_friendly amenity top_notch

--- Sample 2 ---
Original:  The room was not clean and the service was terrible. I will never stay here again. Fortunately, there are many other options in the area. It was a disappointing experience overall.
Normalized:  the room was not clean and the service was terrible I will not stay here again fortunately there are many other options in the area It was a disappointing experience overall
Cleansed:  room not_clean service terrible not_stay fortunately many_option area disappointing_experience overall

--- Sample 3 ---
Original:  The food was very good, but the service was slightly disappointing. The waiter was not attentive and we had to wait a long time for our drinks. The ambiance was nice though. However, I would consider coming back for the food alone.
Normalized:  the food was very good but the service was slightly disappointing the waiter was not attentive and we had to wait a long time for our drinks the ambiance was nice though however I would consider coming back for the food alone
Cleansed:  food very_good service slightly_disappointing waiter not_attentive wait long_time drink ambiance nice however_consider back_come food alone

--- Sample 4 ---
Original:  I don't think I'll be coming back to this restaurant. The ambiance was not great and the food was mediocre at best. The only saving grace was the friendly staff. The prices were also quite high for what we got.
Normalized:  I do not think I will be coming back to this restaurant the ambiance was not great and the food was mediocre at best the only saving grace was the friendly staff the prices were also very high for what we got
Cleansed:  not_think back_come restaurant ambiance not_great food mediocre good only_grace save friendly_staff price very_high

--- Sample 5 ---
Original:  The hotel was not very clean and the staff were not friendly. I would not recommend this place to anyone. First of all, the room was dirty and smelled bad. Additionally, the location was not convenient. Overall, it was a disappointing experience. Then again, I have had worse experiences at other hotels. Especially considering the price we paid, I expected much better. In conclusion, I would not stay here again.
Normalized:  the hotel was not clean and the staff were not friendly I would not recommend this place to anyone first of all the room was dirty and smelled bad additionally the location was not convenient overall it was a disappointing experience then again I have had worse experiences at other hotels especially considering the price we paid I expected very better In conclusion I would not stay here again
Cleansed:  hotel not_clean staff not_friendly not_recommend place room dirty smell bad additionally_smell location not_convenient overall disappointing_experience bad_experience other_hotel especially_consider price pay expect very_well conclusion not_stay

--- Sample 6 ---
Original:  just back travelling through us and canada finishing in washington for some reason our agent didn't book us into the four seasons as we normally would apparently this was the best hotel best hotel believe me its not even 2 We arrived at the mayflower one evening at 7 15
Normalized:  just back travelling through us and canada finishing in washington for some reason our agent did not book us into the four seasons as we normally would apparently this was the best hotel best hotel believe me its not even We arrived at the mayflower one evening at
Cleansed:  back_travel canada finish washington reason agent not_book season normally apparently good_hotel good_hotel believe not arrive mayflow_evening

--- Sample 7 ---
Original:  I thought I couldn't go wrong with a suite what a mistake that was I paid in advance out of my own
Normalized:  I thought I could not go wrong with a suite what a mistake that was I paid in advance out of my own
Cleansed:  think not_go wrong suite mistake pay advance
"""

"""
    # Demonstrate batch processing
    print("=== Batch Processing Demo ===")
    normalized_batch = normalize_doc(samples)
    print(f"Processed {len(normalized_batch)} texts in batch")
    
    print("\n=== Sentence-Level Processing Demo ===")
    for s in samples:
        print("Original: ", s)
        ns = normalize_sentences(s)
        for n in ns:
            ct = cleanse_text(n)
            print(f"  Normalized: {n:<70}  ->  Cleansed: {ct}")
"""