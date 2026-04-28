"""
HotelAI Configuration Module

This module contains all configuration settings, constants, and shared resources
for the HotelAI hotel review analysis system. It centralizes:
- File paths and directory structures
- NLP processing configurations
- Machine learning model settings
- Text processing patterns and dictionaries
- Hardware optimization settings
"""

import spacy
import re
import torch
import os

# ============================================================================
# DIRECTORY PATHS AND FILE LOCATIONS
# ============================================================================

# Central path configuration for all data, models, and configuration files
ROOTPATH = f"{os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))}/hotelai/"

# Configuration files directory (stopwords, settings, etc.)
CONFIG_DIR_PATH = ROOTPATH + "config/"

# Raw data directory (original datasets from TripAdvisor, Yelp, Hotel-Reviews, Kaggle, etc.)
RAW_DATA_PATH = ROOTPATH + "data/raw/"

# Processed data directory (cleaned, transformed datasets)
PROCESSED_DATA_PATH = ROOTPATH + "data/processed/"

# ============================================================================
# NLP PROCESSING CONFIGURATION
# ============================================================================

# SpaCy English language model for text processing
# Disabled components: NER (Named Entity Recognition) and textcat (Text Classification)
# for performance optimization since we only need tokenization and POS tagging
nlp = spacy.load("en_core_web_sm", disable=["ner", "textcat"])

# ============================================================================
# SENTIMENT ANALYSIS WORD LISTS
# ============================================================================

# Negation words and phrases that flip sentiment polarity
# Used in sentiment analysis to detect when positive words are negated
# Sorted for consistent processing and longer phrases matched first
negations = sorted(["not", "no", "never", "neither", "nor", "none", "nobody", "noone", "nothing", "nowhere",
                    # "cannot","cant","wont","dont","without","lacking","minus",  # Commented out contractions (handled separately)
                    "hardly", "scarcely", "barely", "rarely", "seldom", "little", "few",
                    "by no means", "in no way", "no longer", "not at all", "no more",
                    "far from", "anything but", "not exactly", "not quite", "not really",
                    "not very", "not much", "not many", "not enough"])

# Booster words that intensify sentiment (make positive more positive, negative more negative)
# Used to amplify the sentiment score of adjacent words
boosters = sorted(["very", "really", "extremely", "absolutely", "totally", "much",
                   "completely", "utterly", "highly", "incredibly", "amazingly", "enormously",
                   "super", "ridiculously", "deeply", "profoundly", "perfectly", "entirely",
                   "particularly", "fairly", "ultra", "mega", "quite", "truly", "largely"])

# Downer words that diminish sentiment intensity (make sentiments less strong)
# Used to reduce the sentiment score of adjacent words
downers = sorted(["slightly", "somewhat", "rather", "fairly", "mildly",
                  "partially", "a bit", "a little", "kind of", "sort of",
                  "almost", "nearly", "barely", "hardly", "scarcely", ])

# Contractions dictionary for text normalization
# Maps contracted forms to their expanded equivalents for consistent text processing
# Includes both apostrophe and non-apostrophe versions for robust matching
contractions = {"won't": "will not", "can't": "cannot", "ain't": "am not", "didn't": "did not", "doesn't": "does not",
                "haven't": "have not", "hasn't": "has not", "hadn't": "had not", "shouldn't": "should not", "wouldn't":
                    "would not", "couldn't": "could not", "mustn't": "must not", "mightn't": "might not",
                "shan't": "shall not", "needn't": "need not", "isn't": "is not", "n't": " not", "cant": "cannot",
                "wont": "will not", "aint": "am not", "didnt": "did not", "doesnt": "does not", "havent": "have not",
                "hasnt": "has not", "hadnt": "had not", "shouldnt": "should not", "wouldnt": "would not",
                "couldnt": "could not", "mustnt": "must not", "mightnt": "might not", "shant": "shall not",
                "neednt": "need not", "isnt": "is not", "dont": "do not", "i'm": "i am", "let's": "let us",
                "it's": "it is", "he's": "he is", "she's": "she is", "that's": "that is", "'re": " are",
                "'d": " would", "'ll": " will", "'ve": " have", "'m": " am", "'s": ""}

# Load stopwords from external file, excluding negations and downers
# Stopwords are common words ('the', 'and', 'or', etc.) that are typically removed during text processing
# We preserve negations and downers as they're important for sentiment analysis
with open(CONFIG_DIR_PATH + "stopwords.csv") as f:
    _raw_stopwords = f.read().splitlines()
stopwords = sorted([w.lower() for w in _raw_stopwords if w not in negations + downers])

# ============================================================================
# HARDWARE OPTIMIZATION SETTINGS
# ============================================================================

# Automatic device detection for optimal performance
# Priority: MPS (Apple Silicon) > CUDA (NVIDIA GPU) > CPU (fallback)
device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
f"device = {device}"

# Device mapping for model deployment (empty string means use default device)
device_map = {"": device or ("mps" if torch.backends.mps.is_available() else "cpu")}

# Data type optimization: float16 for GPU acceleration, float32 for CPU compatibility
dtype = torch.float16 if device in ("mps", "cuda") else torch.float32

# ============================================================================
# TEXT PROCESSING REGULAR EXPRESSIONS
# ============================================================================

# Compiled regex patterns for efficient text cleaning and normalization

# Numbers: matches any sequence of digits
NUMBER_RE = re.compile(r"(\d+)")

# Symbols: matches any non-word characters (punctuation, symbols, etc.)
SYMBOL_RE = re.compile(r"[\W_]+", flags=re.UNICODE)

# URLs: matches http/https URLs and www domains
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)

# HTML tags: matches any HTML tag structure
HTML_RE = re.compile(r"<[^>]+>")

# HTML whitespace entities: matches &nbsp; variations
HTML_WS = re.compile(r"&nbsp;|&nbsp", re.IGNORECASE)

# Whitespace: matches one or more whitespace characters
WS_RE = re.compile(r"\s+")

# Email addresses: matches standard email format
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# Emojis: matches Unicode emoji characters
EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff]", flags=re.UNICODE)

# Escaped whitespace: matches escaped characters like \n, \r, \t, etc.
ESCAPED_WS_RE = re.compile(r"\\[nrtvf]")

# Various apostrophe characters to normalize to standard apostrophe
APOSTROPHE_RE = re.compile(r"[’‘`´ʼ]")

# Contractions, negations, boosters, and downers compiled into regex patterns
CONTRACTIONS_RE = re.compile("|".join(map(re.escape, sorted(contractions, key=len, reverse=True))), flags=re.IGNORECASE)
NEGATION_RE = re.compile("|".join(map(re.escape, sorted(negations, key=len, reverse=True))), flags=re.IGNORECASE)
BOOSTER_RE = re.compile("|".join(map(re.escape, sorted(boosters, key=len, reverse=True))), flags=re.IGNORECASE)
DOWNER_RE = re.compile("|".join(map(re.escape, sorted(downers, key=len, reverse=True))), flags=re.IGNORECASE)


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def compile_wordlist(words):
    """
    Compile a list of words into an optimized regex pattern.
    
    Args:
        words: List of words/phrases to match
        
    Returns:
        Compiled regex pattern that matches any of the words with word boundaries
        
    """
    # prefer longer phrases first (e.g., "by no means" before "no")
    alts = [re.escape(w) for w in sorted(set(words), key=len, reverse=True)]
    # use non-word boundaries so we don't match inside other words
    pat = r'(?<!\w)(?:' + "|".join(alts) + r')(?!\w)'
    return re.compile(pat, flags=re.IGNORECASE)


# Recompiled patterns using optimized word boundary matching
NEGATION_RE = compile_wordlist(negations)
BOOSTER_RE = compile_wordlist(boosters)
DOWNER_RE = compile_wordlist(downers)

# ============================================================================
# DATA FILE PATHS AND LOCATIONS
# ============================================================================

# Directory paths
CONFIG_DIR_PATH = ROOTPATH + "config/"
RAW_DATA_PATH = ROOTPATH + "data/raw/"
PROCESSED_DATA_PATH = ROOTPATH + "data/processed/"

# ============================================================================
# RAW DATA FILES (Original datasets from various sources)
# ============================================================================

# TripAdvisor dataset files
RAW_TA_DATA_FILE = RAW_DATA_PATH + "tripAdvisor_hotel_reviews.csv"
RAW_TA_REVIEWS_FILE = RAW_DATA_PATH + "tripAdvisor_review_stars.csv"

# Yelp dataset files
RAW_YELP_DATA_FILE = RAW_DATA_PATH + "yelp_hotel_reviews.csv"
RAW_YELP_REVIEWS_FILE = RAW_DATA_PATH + "yelp_review_stars.csv"

# Combined hotel reviews file
RAW_HOTEL_REVIEWS_FILE = RAW_DATA_PATH + "hotel_review_stars.csv"

# ============================================================================
# PROCESSED DATA FILES (Cleaned and transformed datasets)
# ============================================================================

# Main processed datasets
PROCESSED_DATA_FILE = PROCESSED_DATA_PATH + "hotel_reviews.csv"
PROCESSED_REVIEWS_FILE = PROCESSED_DATA_PATH + "hotel_review_stars.csv"

# Aspect-specific analysis results
ASPECT_REVIEWS_FILE = PROCESSED_DATA_PATH + "aspect_reviews.csv"

# ============================================================================
# CACHE FILES (SQLite databases for performance optimization)
# ============================================================================

# Spell checking cache to avoid repeated API calls
SPELLCACHE = PROCESSED_DATA_PATH + "spell_cache.sqlite"

# Topic classification cache for LLM results
TOPICCACHE = PROCESSED_DATA_PATH + "topic_cache.sqlite"

# ============================================================================
# PICKLE FILES (Serialized Python objects for model persistence)
# ============================================================================

PICKLE_DIR = ROOTPATH + "data/pickles"

# Data processing artifacts
SAMPLE_SELECT_PICKLE = PICKLE_DIR + "/sample_select_top10.pickle"  # Top 10 sample selection
TFIDF_PICKLE = PICKLE_DIR + "/tfidf.pickle"                        # TF-IDF vectorizer
COUNT_PICKLE = PICKLE_DIR + "/count.pickle"                        # Count vectorizer

# ============================================================================
# MODEL DIRECTORIES AND CHECKPOINTS
# ============================================================================

MODEL_DIR = ROOTPATH + "models/"
MODEL_CHECKPOINT_DIR = MODEL_DIR + "checkpoints/"
MODEL_CHECKPOINT_FILE = MODEL_CHECKPOINT_DIR + "best_mlp.keras"    # Best MLP model checkpoint

# ============================================================================
# TRAINED MODEL FILES (Serialized machine learning models)
# ============================================================================

# Sentiment analysis models
SENTIMENT_MNB_MODEL_PICKLE = PICKLE_DIR + "/smnb_model.pickle"     # Multinomial Naive Bayes
SENTIMENT_LOG_MODEL_PICKLE = PICKLE_DIR + "/slog_model.pickle"     # Logistic Regression
SENTIMENT_MLP_MODEL_PICKLE = PICKLE_DIR + "/smlp_model.pickle"     # Multi-Layer Perceptron

# Topic modeling files
NEG_TOPIC_MODEL_PICKLE = PICKLE_DIR + "/ntopic_model.pickle"       # Negative sentiment topics
POS_TOPIC_MODEL_PICKLE = PICKLE_DIR + "/ptopic_model.pickle"       # Positive sentiment topics
ALL_TOPIC_MODEL_PICKLE = PICKLE_DIR + "/atopic_model.pickle"       # All sentiment topics

# Topic mapping files (CSV format for human readability)
NEG_TOPIC_MAP = PROCESSED_DATA_PATH + "/ntopic_map.csv"            # Negative topic mappings
POS_TOPIC_MAP = PROCESSED_DATA_PATH + "/ptopic_map.csv"            # Positive topic mappings
ALL_TOPIC_MAP = PROCESSED_DATA_PATH + "/atopic_map.csv"            # All topic mappings

# ============================================================================
# PREPROCESSED TEXT DATA (Cleaned sentence collections)
# ============================================================================

# Text processing results
CLEANSED_SENTENCES_PICKLE = PICKLE_DIR + "/cleansed_sentences.pickle"      # Basic cleaning applied
NORMALIZED_SENTENCES_PICKLE = PICKLE_DIR + "/normalized_sentences.pickle"  # Full normalization applied

# ============================================================================
# ASPECT ANALYSIS MODELS AND DATA
# ============================================================================

# Aspect classification model and centroids
ASPECT_MODEL = MODEL_DIR + "aspect_model.pickle"                   # Trained aspect classifier
ASPECT_CENTROIDS_PICKLE = PICKLE_DIR + "/aspect_centroids.pickle"  # Aspect cluster centroids

# ============================================================================
# ASPECT ANALYSIS CONFIGURATION
# ============================================================================

# Main aspect categories for hotel review analysis
ASPECT_TERMS = ["Service", "Cleanliness & Maintenance", "Location", "Amenities", "Value", "Food"]

# Comprehensive dictionary mapping aspect categories to relevant keywords
# Used for automatic aspect detection and classification in hotel reviews
ASPECT_DICT = {
    'Amenities': [
        'ac', 'amenity', 'amenitie', 'bath', 'bathtub', 'bed', 'chair', 'channel', 'charger',
        'closet', 'curtain', 'elevator', 'fridge', 'gym', 'hanger', 'heating', 'occitaine',
        'iron', 'jacuzzi', 'lamp', 'laundry', 'lift', 'linen', 'microwave', 'toiletries',
        'minibar', 'parking', 'patio', 'phone', 'pillow', 'pool', 'power', 'refrigerator',
        'robe', 'room', 'sauna', 'shampoo', 'shower', 'sink', 'soap', 'sofa', 'soundproof',
        'spa', 'spacious', 'steam', 'storage', 'suite', 'table', 'television', 'thermostat', 'toiletry',
        'towel', 'tv', 'wi', 'fi',
    ],
    'Cleanliness & Maintenance': [
        'ant', 'bin', 'bleach', 'bug', 'clean', 'cleanliness', 'cockroach', 'deodorize', 'infestation',
        'dirty', 'disinfect', 'dust', 'dusty', 'duvet', 'filthy', 'fragrant', 'grime',
        'infect', 'hair', 'hygiene', 'insect', 'launder', 'laundry', 'mildew', 'mold', 'musty',
        'odor', 'pillowcase', 'roach', 'sanitize', 'sanitary', 'sanitation', 'soiled', 'spotless', 'stain',
        'sticky', 'tile', 'toilet', 'towel', 'trash', 'unclean', 'undust', 'vacuum', 'broken', 'crack', 'defect',
        'deteriorate', 'disrepair', 'fault', 'faulty', 'fray', 'leak', 'maintenance', 'worn', 'rust', 'fix',
        'garbage', 'clogged', 'leaky', 'leakage', 'leaking', 'stained'
    ],
    'Food': [
        'bacon', 'bar', 'barista', 'beer', 'beverage', 'bland',
        'breakfast', 'buffet', 'cappuccino', 'cereal', 'cocktail', 'coffee',
        'croissant', 'delicious', 'dessert', 'dinner', 'dining', 'egg', 'flavor', 'eat', 'forage',
        'food', 'fruit', 'juice', 'kitchen', 'kettle', 'latte', 'lunch', 'menu', 'meal', 'omelette',
        'overcook', 'pizzas', 'portion', 'restaurant', 'salty', 'snack', 'sour', 'spicy', 'stale', 'sweet',
        'taste', 'tasty', 'tea', 'toast', 'variety', 'vegan', 'vegetarian', 'waffle', 'water', 'yogurt',
    ],
    'Location': [
        'accessible', 'airport', 'area', 'attraction', 'bar', 'bus', 'central', 'commute', 'convenient',
        'district', 'downtown', 'harbor', 'highway', 'landmark', 'location', 'mall', 'market',
        'metro', 'minute', 'mountain', 'neighborhood', 'nearby', 'nightlife', 'park', 'rail',
        'shop', 'shuttle', 'station', 'suburb', 'subway', 'taxi', 'traffic', 'tram', 'train',
        'unsafe', 'uptown', 'view', 'walk', 'walkability', 'walkable', 'waterfront',
    ],
    'Service': [
        'accommodat', 'apology', 'assistance', 'attention', 'attentive', 'attitude', 'book',
        'care', 'check', 'communicat', 'complain', 'concierge', 'courteous', 'courtesy', 'crew',
        'delay', 'helper', 'helpful', 'hospitality', 'host', 'impolite', 'incompetent', 'inefficient',
        'miscommunicat', 'mismanag', 'overbook', 'polite', 'porter', 'priority', 'professional', 'prompt',
        'queue', 'reception', 'reservation', 'resolve', 'response', 'responsive', 'rude', 'service', 'smile',
        'staff', 'supervisor', 'support', 'team', 'unprofessional', 'unresponsive', 'upgrade'
    ],
    'Value': [
        'affordable', 'bargain', 'bill', 'budget', 'charge', 'city', 'cost', 'coupon', 'credit', 'deal',
        'deposit', 'discount', 'expensive', 'fee', 'free', 'gratuity', 'loyalty', 'membership', 'nonrefundable',
        'overcharge', 'overprice', 'price', 'promo', 'rate', 'reasonable', 'receipt', 'refund', 'rate',
        'refundable', 'reward', 'steal', 'surcharge', 'tax', 'tip', 'tipp', 'value', 'voucher', 'worth'
    ],
}

# ============================================================================
# GEOGRAPHIC DATA (States and Cities for Location Analysis)
# ============================================================================

# List of supported states/provinces (US states + Canadian provinces)
STATE_LIST = ['AB', 'AZ', 'CA', 'CO', 'DC', 'DE', 'FL', 'ID', 'IL', 'IN', 'LA', 'MA', 'MD', 'MI', 'MO', 'NC', 'NJ',
              'NV', 'NY', 'OH', 'PA', 'TN', 'TX', 'WA']

# Dictionary mapping states/provinces to their major cities
# Used for location-based analysis and geographic clustering of reviews
STATE_DICT = {
    'AB': ['Edmonton', 'Enoch', 'Sherwood Park', 'Southeast Edmonton', 'St Albert', 'St. Albert'],
    'AZ': ['Green Valley', 'Marana', 'Oro Valley', 'Phoenix', 'Tucson', 'Tuscon'],
    'CA': ['Carpinteria', 'Goleta', 'Isla Vista', 'Los Angeles', 'San Diego', 'San Francisco', 'San Jose',
           'Santa Barbara', 'Summerland'],
    'CO': ['Denver'],
    'DC': ['Washington DC'],
    'DE': ['Bear', 'Claymont', 'Greenville', 'Hockessin', 'Montchanin', 'New Castle', 'Newark', 'Wilmington'],
    'FL': ['Apollo Beach', 'Belleair', 'Belleair Beach', 'Brandon', 'Clearwater', 'Clearwater Beach', 'Dover',
           'Dunedin', 'Gulfport', 'Holiday'],
    'ID': ['Boise', 'Eagle', 'Garden City', 'Meridian'],
    'IL': ['Alton', 'Belleville', 'Cahokia', 'Caseyville', 'Chicago', 'Collinsville', 'Columbia', 'Edwardsville',
           'Fairmont City', 'Fairview Heights'],
    'IN': ['Avon', 'Beech Grove', 'Brownsburg', 'Carmel', 'Fishers', 'Greenwood', 'Indianapolis', 'Lawrence',
           'Mooresville', 'New Whiteland'],
    'LA': ['Avondale', 'Belle Chasse', 'Chalmette', 'Gretna', 'Harahan', 'Harvey', 'Kenner', 'Luling', 'Marrero',
           'Metairie'],
    'MA': ['Boston'],
    'MD': ['Baltimore'],
    'MI': ['Detroit'],
    'MO': ['Arnold', 'Ballwin', 'Brentwood', 'Bridgeton', 'Chesterfield', 'Clayton', 'Creve Coeur', 'Earth City',
           'Fenton', 'Florissant'],
    'NC': ['Charlotte'],
    'NJ': ['Alloway', 'Bellmawr', 'Berlin', 'Blackwood', 'Bordentown', 'Brooklawn', 'Burlington', 'Camden',
           'Carneys Point', 'Cherry Hill'],
    'NV': ['Reno', 'Sparks', 'Verdi', 'Virginia City'],
    'NY': ['New York City'],
    'OH': ['Columbus'],
    'PA': ['Ambler', 'Ardmore', 'Aston', 'Audubon', 'Bala Cynwyd', 'Bensalem', 'Berwyn', 'Blue Bell', 'Boothwyn',
           'Boyertown'],
    'TN': ['Antioch', 'Ashland City', 'Brentwood', 'Franklin', 'Gallatin', 'Goodlettsville', 'Hendersonville',
           'Hermitage', 'Joelton', 'Kingston Springs'],
    'TX': ['Austin', 'Dallas', 'El Paso', 'Fort Worth', 'Houston', 'San Antonio'],
    'WA': ['Seattle'],
}

# ============================================================================
# LARGE LANGUAGE MODEL CONFIGURATION
# ============================================================================

# LLM model configuration for topic classification
LLM_MODEL_NAME = "Qwen/Qwen3-0.6B"                    # Qwen3 600M parameter model
LLM_MODEL_PATH = MODEL_DIR + LLM_MODEL_NAME           # Full path to LLM model

# ============================================================================
# LLM PROMPT TEMPLATES FOR TOPIC CLASSIFICATION
# ============================================================================

# Comprehensive prompt template with extensive examples and detailed instructions
# Used for high-accuracy topic classification with complex reasoning
topic_prompt_template_big = [
    {
        "role": "system",
        "content": (
            "You will receive a few isolated words from a hotel review. "
            "Return ONLY a short topic label (≤3 words), Title Case, no punctuation. "
            "Look at the words and think about what may be discussed. Maybe only some of the input words are relevant."
            "Do NOT repeat same input words as output. If no clear hotel-related topic is identifiable, return UNKNOWN.\n\n"
            "Preferred topic style (when applicable): "
            "Room & Bathroom, Bed & Bedding, Surroundings & Location, Sleep Quality, Ambiance, Cleanliness, Noise, "
            "Sleep Quality, Location, View, Amenities, Decor, Dining, Renovation, "
            "Price/Value, Staff & Service, Check-In/Checkout, Wi-Fi & Internet, Air Conditioning, Heating, Parking, "
            "Shuttle, Pool, Gym, Spa, Breakfast, Restaurant, Bar, Food & Beverage, Security, Accessibility, "
            "Positive Experience, Negative Experience, Room Cleanliness, Friendly & Helpful Staff, "
            "Kids Facilities, Business Facilities.\n\n"
            "If multiple topics are relevant, combine them with '&', e.g. 'Food & View'.\n\n"
            "Examples:\n"
            "input: 'big,deal,enough,inside,nice,not' -> 'UNKNOWN'\n"
            "input: 'empire,state building,liberty, statue, statue liberty, island' -> 'Location & Surroundings'\n"
            "input: 'great,pool,clean,car,grass' -> 'Clean Pool'\n"
            "input: 'check,fuss,mind,minimum,quickly' -> 'Check-In/Check-Out'\n"
            "input: 'friendly, staff, helpful, carpet, stay' -> 'Friendly & Helpful Staff'\n"
            "input: 'clean, spacious, bed, at, off, spotless' -> 'Room Cleanliness'\n"
            "input: 'dirty restaurant parking lot noisy' -> 'Negative Experience'\n"
            "input: '123 abc in different paper' -> 'UNKNOWN'\n"
            "input: 'good,not,pleasantly,stay,surprised,western' -> 'Positive Experience'\n"
            "input: 'artery,easy,edmonton,main,road,serve' -> 'Location'\n"
            "input: 'clean,condition,good,matter,not,order' -> 'Cleanliness'\n"
            "input: 'bit,brick,building,concrete,each,inside,not,pattern,room,taupe,wall' -> 'Decor'\n"
            "input: 'brick,drywall,hotel,look,management,update' -> 'Decor'\n"
            "input: 'expire,infect,interesting,lobby,note,security,software,use,worm' -> 'Security Software'\n"
            "input: 'wifi slow password lobby connection' -> 'Internet Connectivity'\n"
            "input: 'breakfast eggs stale buffet variety mountain' -> 'Breakfast'\n"
            "input: 'breakfast,buffet,cereal,continental,juice,morning,style,thing,usual' -> 'Breakfast'\n"
            "Return only the identified topic label. Max 2 words. No punctuation.\n"
            "Output must not be more that few words. If no clear hotel-related topic is identifiable, return an 'UNKNOWN'.\n"
            "Output format: <|assistant|>topic<|im_end|><|endoftext|>\n"
            "The output should make sense as a word or phrase in English, e.g. phrases like 'Inside Nice', 'Management & Update' etc. are not acceptable.\n"
            "Respect the output format strictly. If no clear topic, output UNKNOWN. When in doubt, always be safe saying UNKNOWN\n"
            "If confused or low confidence, return UNKNOWN\n"
        )
    },
    {
        "role": "user",
        "content": "<PLACEHOLDER>"
    }
]

# Simplified prompt template with fewer examples for faster processing
# Used for quick topic classification when speed is prioritized over accuracy
topic_prompt_template_small = [
    {
        "role": "system",
        "content": (
            "You will receive a few isolated words from a hotel review. "
            "Return ONLY a short topic label (≤3 words), Title Case, no punctuation. "
            "Look at the words and think about what may be discussed. Maybe only some of the input words are relevant."
            "Look at the addition information provided, and see if topic is related to thoughts there."
            "Do NOT repeat same input words as output. If no clear hotel-related topic is identifiable, return UNKNOWN.\n\n"
            "The output should make sense as a word or phrase in English.\n"
            "Look for quoted words in additional info (if any), maybe the topic is related to them."
            "Respect the output format strictly. If no clear topic, output UNKNOWN. If confused try picking the combinations of nouns in the token list to find topic\n"
            "If still confused or low confidence, return UNKNOWN\n"
        )
    },
    {
        "role": "user",
        "content": "<PLACEHOLDER>"
    }
]

# ============================================================================
# END OF CONFIGURATION
# ============================================================================