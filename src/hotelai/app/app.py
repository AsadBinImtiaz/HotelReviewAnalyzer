import os
from flask import Flask, jsonify, render_template, request, abort

# print current directory
print(f"Current directory: {os.getcwd()}")

# ---- your library imports (as in your main.py) ----
from hotelai.config import config
from hotelai.lib import data_util, sentiment_miner, topic_mining, aspect_miner, text_generator
from hotelai.lib.preprocess import normalize_and_cleanse_single, sentencify, de_phrase_single

# ---- init Flask ----
app = Flask(__name__)

# ---- init models (singletons) ----
_topic_miner = topic_mining.TopicMiner()
_sentiment_miner = sentiment_miner.SentimentMiner()
_aspect_miner = aspect_miner.AspectMiner()
_text_miner = text_generator.TextGenerator()

# ---- load sample select dict ----
_sample_select = data_util.load_pickled_object(config.SAMPLE_SELECT_PICKLE)

# ---- Warming up models ----
_topic_miner.get_all_topic_from_cleaned_text_str("Great hotel with friendly staff.")
_sentiment_miner.predict_sentiment_from_cleaned_sentence("Great hotel with friendly staff.")
_aspect_miner.assign_aspect_to_sentences(["Great hotel with friendly staff."])
_text_miner.get_topics_from_depheased_string_list(["Great hotel with friendly staff."])

# Warmup text generator (longer)
_text_miner.get_topics_from_tokens("warmup")

# --------------- helpers ---------------
def _states():
    return sorted(list(_sample_select.keys()))

def _cities(state):
    return sorted(list(_sample_select.get(state, {}).keys()))

def _hotels(state, city):
    return sorted(list(_sample_select.get(state, {}).get(city, {}).keys()))

def _review_ids(state, city, hotel):
    node = _sample_select.get(state, {}).get(city, {}).get(hotel, {})
    return sorted(list(node.keys()))

def _get_review_payload(state, city, hotel, review_id):
    try:
        item = _sample_select[state][city][hotel][review_id]
        return {
            "review_text": item.get("Review_Text", ""),
            "review_sents": item.get("Review_Sentences", []),
            "cleansed_text": item.get("Cleansed_Text", ""),
            "original_stars": item.get("Stars", None),
        }
    except KeyError:
        return None

def _analyze_review(review_text=None, review_sents=None, cleansed_text=None, original_stars=None):
    """
    Returns a JSON-serializable analysis payload for UI.
    """
    # If not provided, derive from text
    if review_text and (review_sents is None or cleansed_text is None):
        print("Cleaning review text ... ")
        review_sents = review_sents or sentencify(review_text)
        cleansed_text = cleansed_text or normalize_and_cleanse_single(review_text)

    # Topics (overall, pos, neg) from cleansed text
    print("Assigning topics to review ... ")
    all_topic, pos_topic, neg_topic = _topic_miner.get_all_topic_from_cleaned_text_str(cleansed_text)

    # Predicted stars from cleansed text
    print("Predicting sentiment in Star ratings ... ")
    predicted_stars = int(_sentiment_miner.predict_sentiment_from_cleaned_sentence(cleansed_text))

    # Aspect mining (sentence assignment)
    print("Predicting aspects for review ... ")
    aspect_map = _aspect_miner.assign_aspect_to_sentences(review_sents)

    print("Assigning sentiment to each aspect ... ")
    aspects = []
    for aspect_key, payload in aspect_map.items():
        raw_sents = payload.get("Raw", [])
        cleaned_sents = payload.get("Cleansed", [])

        # Aspect-level sentiment: join cleaned sents and score
        joined_cleaned = " ".join(cleaned_sents) if cleaned_sents else ""
        aspect_score = int(_sentiment_miner.predict_sentiment_from_cleaned_sentence(joined_cleaned)) if joined_cleaned else None

        # Aspect topics: list[str]
        aspect_topics = _text_miner.get_topics_from_depheased_string_list(cleaned_sents) if cleaned_sents else []

        aspects.append({
            "aspect": aspect_key,
            "sentences": raw_sents,
            "score": aspect_score,
            "topics": aspect_topics,
        })

    if original_stars:
        predicted_stars = int((original_stars+predicted_stars)/2)
    if predicted_stars > 4:
        neg_topic = ""
    elif predicted_stars <= 2:
        pos_topic = ""
    print("Done")

    return {
        "review_text": review_text,
        "original_stars": original_stars,  # may be None for user text
        "predicted_stars": predicted_stars,
        "topics": {
            "overall": all_topic,
            "positive": pos_topic,
            "negative": neg_topic,
        },
        "aspects": aspects
    }

# --------------- pages ---------------

@app.route("/")
def home():
    # Default land on Analyse
    return render_template("analyse.html")

@app.route("/analyse")
def analyse_page():
    return render_template("analyse.html")

@app.route("/write")
def write_page():
    return render_template("write.html")

# --------------- JSON API ---------------

@app.route("/api/states")
def api_states():
    return jsonify({"states": _states()})

@app.route("/api/cities")
def api_cities():
    state = request.args.get("state")
    if not state:
        abort(400, "Missing 'state'")
    return jsonify({"cities": _cities(state)})

@app.route("/api/hotels")
def api_hotels():
    state = request.args.get("state")
    city = request.args.get("city")
    if not state or not city:
        abort(400, "Missing 'state' or 'city'")
    return jsonify({"hotels": _hotels(state, city)})

@app.route("/api/reviews")
def api_reviews():
    state = request.args.get("state")
    city = request.args.get("city")
    hotel = request.args.get("hotel")
    if not state or not city or not hotel:
        abort(400, "Missing 'state', 'city', or 'hotel'")
    return jsonify({"review_ids": _review_ids(state, city, hotel)})

@app.route("/api/review")
def api_review():
    state = request.args.get("state")
    city = request.args.get("city")
    hotel = request.args.get("hotel")
    review_id = request.args.get("review_id")
    if not all([state, city, hotel, review_id]):
        abort(400, "Missing one of 'state', 'city', 'hotel', 'review_id'")

    payload = _get_review_payload(state, city, hotel, review_id)
    if not payload:
        abort(404, "Review not found")

    return jsonify(payload)

@app.route("/api/analyse", methods=["POST"])
def api_analyse():
    """
    Accepts either:
    - {"state":..., "city":..., "hotel":..., "review_id":...}
    - {"text": "..."}  # user-provided review
    """
    data = request.get_json(silent=True) or {}

    # Analyse known review by IDs
    if all(k in data for k in ("state", "city", "hotel", "review_id")):
        payload = _get_review_payload(data["state"], data["city"], data["hotel"], data["review_id"])
        if not payload:
            abort(404, "Review not found")
        result = _analyze_review(
            review_text=payload["review_text"],
            review_sents=payload["review_sents"],
            cleansed_text=payload["cleansed_text"],
            original_stars=payload["original_stars"],
        )
        return jsonify(result)

    # Analyse user-provided text
    text = data.get("text")
    if text and text.strip():
        sents = sentencify(text)
        cleansed = normalize_and_cleanse_single(text)
        result = _analyze_review(
            review_text=text.strip(),
            review_sents=sents,
            cleansed_text=cleansed,
            original_stars=None,
        )
        return jsonify(result)

    abort(400, "Bad request: provide either (state,city,hotel,review_id) or {text}")

# --------------- main ---------------

if __name__ == "__main__":
    # set FLASK_ENV=development for autoreload
    port = int(os.environ.get("PORT", 5555))
    print(f"Hotel Review Analyzer → http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=True)
