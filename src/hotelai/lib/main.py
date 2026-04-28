from hotelai.config import config
from hotelai.lib import data_util, sentiment_miner, topic_mining, aspect_miner, text_generator
from hotelai.lib.preprocess import normalize_and_cleanse_single, sentencify, de_phrase, de_phrase_single
import numpy as np

topic_miner = topic_mining.TopicMiner() # initialize topic miner. this will gives topics for a given text
sentiment_miner = sentiment_miner.SentimentMiner() # initialize sentiment miner. this will gives sentiment (stars) for a given text
aspect_miner = aspect_miner.AspectMiner() # initialize aspect miner. We will break down the review into sentences and assign each sentence to an aspect
text_miner = text_generator.TextGenerator() # initialize text generator. This will generate a topic for each sentence

sample_select = data_util.load_pickled_object(config.SAMPLE_SELECT_PICKLE) # preloaded dict of sample reviews for dropdowns on analyze page

text_miner.add_topics_to_db()

if __name__ == "__main__":

    review_text = """
    Without a doubt, one of the ugliest hotels I’ve ever seen and does not look anything like their web page advertises, however ugly doesn’t keep you from sleeping at night. This is a good place to go if you want a cheap, mostly clean but dated room to stay in right at the Seattle airport. There was a little mold in the shower stall grout and a few mystery stains throughout the room, but I’m practically a germophobe and slept comfortably at night. The rooms were quiet but then again I think the hotel was mostly empty. 
    Shuttle service was FAST, and the entire staff was friendly. The restaurant was one of the strangest looking places I’ve ever paid to eat in, but the food was surprisingly good and so was the value (for a hotel restaurant).
    The in-room heater was a little unusual (Setting 1 is highest heat, 10 is lowest heat, makes sense if set as an air conditioner though). The room didn’t smell at all and neither did the heater.
    I would stay here again if I needed a cheap room near the airport. A lot of the other people commented that the hotel needs a major facelift, but they’re probably not factoring in that would probably increase the room rates too. If you need a pretty place to stay, there is a Hilton right next door for a lot more money. When I booked the Clarion had lots of rooms in the $70-$80 range.
    I am most happy on the Staff & Service. Helpful, friendly, and efficient. Service was excellent. Smell was worst. Pet care was good. Pet fee was reasonable. Room was clean. Bed was comfortable. Breakfast was good. Location was great. Parking was free. 
    """
    print(review_text)
    exit()

    # sentencify takes one review at a time and breaks it down into sentences
    review_sents = sentencify(review_text) # This produces a list: ['Hello world.', 'This is a test.', 'Another sentence!', 'And another one.', 'A more complex sentence, with punctuation?', 'Yes: indeed.']
    print(f"Sentences:\n {review_sents}") # output: ['Hello world.', 'This is a test.', 'Another sentence!', 'And another one.', 'A more complex sentence, with punctuation?', 'Yes: indeed.']

    # normalize_and_cleanse_single takes one review at a time and normalizes and cleanses it
    # normalize_and_cleanse takes a list of reviews and normalizes and cleanses them
    cleansed_text = normalize_and_cleanse_single(review_text) # This produces a cleansed text: 'hello world test complex_sentence punctuation yes'
    print(f"Cleaned Text:\n{cleansed_text}") # output: hello world test complex sentence punctuation yes

    # de_phrase takes a list of strings and de-phrases them
    # de_phrase_single takes one string and de-phrases it
    de_phrased = de_phrase_single(cleansed_text)
    print(f"No N-grams:\n{de_phrased}")

    # On the analyze a review page, user will have possibility to select state, city, hotel from dropdowns

    # for state in list(sample_select.keys())[2:]: # on analyze page, user will have possibility to select state, city, hotel from dropdowns
    #     print(f"Processing state: {state}") # first user can select a state from the dropdown list
    #     for city in list(sample_select[state].keys()): # based on the selected state, user can select a city from the dropdown list
    #         print(f"  Processing city: {city}")
    #         for hotel in list(sample_select[state][city].keys()): # based on the selected city, user can select a hotel from the dropdown list
    #             print(f"    Processing hotel: {hotel}")
    #             for review_id in list(sample_select[state][city][hotel].keys()): # based on the selected hotel, user can select a review from the dropdown list
    #                 sample_review_text_dict = sample_select[state][city][hotel][review_id]
    #                 review_text = sample_review_text_dict["Review_Text"] # we will get the review text from the selected review. This is what user will see on the analyze page.
    #                 review_sents = sample_review_text_dict['Review_Sentences'] # we will get the review sentences from the selected review. These are created by calling sentencify function during preprocessing. these are already pre processed
    #                 cleansed_text = sample_review_text_dict['Cleansed_Text'] # we will get the cleansed text from the selected review. This is created by calling normalize_and_cleanse function during preprocessing. this is already pre processed
    #                 aspect_dict = aspect_miner.assign_aspect_to_sentences(review_sents) # This will break down the review into sentences and assign each sentence to an aspect
    #                 for aspect_key, aspect_sents in aspect_dict.items(): # For each aspect, we will get the sentences assigned to that aspect
    #                     cleaned_sents = aspect_dict[aspect_key]['Cleansed']
    #                     text_miner.get_topics_from_depheased_string_list(cleaned_sents) # For each aspect related sentence, we will get the topics assigned to that sentence

    """
    print("Loaded sample select:", len(sample_select))
    print("Sample States: ", list(sample_select.keys()))
    sample_state = list(sample_select.keys())[-1]
    print("Sample State: ", sample_state)
    print()

    print("Cities State in AB: ", list(sample_select[sample_state].keys()))
    sample_city = list(sample_select[sample_state].keys())[-1]
    print("Sample City in AB: ", sample_city)
    print()

    print("Hotels in AB, Edmonton: ", list(sample_select[sample_state][sample_city].keys()))
    sample_hotel = list(sample_select[sample_state][sample_city].keys())[-1]
    print("Sample Hotel in AB, Edmonton: ", sample_hotel)
    print()

    # select sample review ids
    sample_review_ids = list(sample_select[sample_state][sample_city][sample_hotel])
    sample_review_id = sample_review_ids[-1]
    print("Sample Review ID in AB, Edmonton, Hotel: ", sample_review_id)
    print()

    sample_review_text_dict = sample_select[sample_state][sample_city][sample_hotel][sample_review_id]
    review_text = sample_review_text_dict['Review_Text']
    review_sents = sample_review_text_dict['Review_Sentences']
    cleansed_text = sample_review_text_dict['Cleansed_Text']
    """
    print("Review Text: ", review_text)
    print()
    """
    Without a doubt, one of the ugliest hotels I’ve ever seen and does not look anything like their web page advertises, however ugly doesn’t keep you from sleeping at night. This is a good place to go if you want a cheap, mostly clean but dated room to stay in right at the Seattle airport. There was a little mold in the shower stall grout and a few mystery stains throughout the room, but I’m practically a germophobe and slept comfortably at night. The rooms were quiet but then again I think the hotel was mostly empty. 
    Shuttle service was FAST, and the entire staff was friendly. The restaurant was one of the strangest looking places I’ve ever paid to eat in, but the food was surprisingly good and so was the value (for a hotel restaurant).
    The in-room heater was a little unusual (Setting 1 is highest heat, 10 is lowest heat, makes sense if set as an air conditioner though). The room didn’t smell at all and neither did the heater.
    I would stay here again if I needed a cheap room near the airport. A lot of the other people commented that the hotel needs a major facelift, but they’re probably not factoring in that would probably increase the room rates too. If you need a pretty place to stay, there is a Hilton right next door for a lot more money. When I booked the Clarion had lots of rooms in the $70-$80 range.
    """

    #print("Cleansed Text: ", cleansed_text)
    #print()

    """
    doubt ugly_hotel not_look web page advertise ugly not_keep sleep night good_place want cheap_room clean date stay right seattle airport not_mold shower stall grout not_mystery stain room practically germanophobe comfortably_sleep night room quiet then_think hotel empty_service shuttle fast entire_staff friendly restaurant strange_place look ever_pay eat food surprisingly good value hotel restaurant room heater not_unusual setting high_heat low_heat sense set air conditioner room not_smell not_do heater here_stay cheap_room near airport lot other_people comment hotel major_facelift probably_factor not_factor probably_increase room rate pretty_place stay hilton right next_door lot more_money when_book clarion lot room 70 80 range
    """
    #print("Review Sentences: ", review_sents)
    #print()

    """
    [
        'Without a doubt, one of the ugliest hotels I’ve ever seen and does not look anything like their web page advertises, however ugly doesn’t keep you from sleeping at night.', 
        'This is a good place to go if you want a cheap, mostly clean but dated room to stay in right at the Seattle airport.', 
        'There was a little mold in the shower stall grout and a few mystery stains throughout the room, but I’m practically a germophobe and slept comfortably at night.', 
        'The rooms were quiet but then again I think the hotel was mostly empty.', 'Shuttle service was FAST, and the entire staff was friendly.', 
        'The restaurant was one of the strangest looking places I’ve ever paid to eat in, but the food was surprisingly good and so was the value (for a hotel restaurant).', 
        'The in-room heater was a little unusual (Setting 1 is highest heat, 10 is lowest heat, makes sense if set as an air conditioner though).', 
        'The room didn’t smell at all and neither did the heater.', 
        'I would stay here again if I needed a cheap room near the airport.', 
        'A lot of the other people commented that the hotel needs a major facelift, but they’re probably not factoring in that would probably increase the room rates too.', 
        'If you need a pretty place to stay, there is a Hilton right next door for a lot more money.', 
        'When I booked the Clarion had lots of rooms in the $70-$80 range.'
    ]
    """

    print("---- Topic Mining ----")
    all_topic, pos_topic, neg_topic = topic_miner.get_all_topic_from_cleaned_text_str(cleansed_text)
    print(f"Overall Topic: {all_topic}")
    print(f"Positive Topic: {pos_topic}")
    print(f"Negative Topic: {neg_topic}")

    """
    Overall Topic: Airport & Shuttle Services   # To be shown all the time
    Positive Topic: Airport & Shuttle Services  # To be shown if positive review score is 3 or more
    Negative Topic: Sleep Quality & Noise       # To be shown if negative review score is 3 or less
    """

    print("---- Sentiment Mining ----")
    sentiment = sentiment_miner.predict_sentiment_from_cleaned_sentence(cleansed_text)
    print(f"Predicted Stars: {sentiment}")
    #print(f"Original Stars: {sample_review_text_dict['Stars']}")
    print()

    """
    Predicted Stars: 3
    Original Stars: 3  # When user provides their own review in predict page (not in analyze page where users selects from drop downs), this will not be available 'N/A'
    """

    print("---- Aspect Mining ----")
    aspect_dict = aspect_miner.assign_aspect_to_sentences(review_sents)
    for aspect_key, aspect_sents in aspect_dict.items():
        raw_sents = aspect_dict[aspect_key]['Raw']
        cleaned_sents = aspect_dict[aspect_key]['Cleansed']

        print(f"Sentence: {aspect_key}")
        print(f"Aspect: {' '.join(raw_sents) if aspect_sents else ''}")

        aspect_score = sentiment_miner.predict_sentiment_from_cleaned_sentence(' '.join(cleaned_sents))
        print(f"Aspect Sentiment (Stars): {aspect_score}")

        topics = text_miner.get_topics_from_depheased_string_list(cleaned_sents)
        print(f"Aspect Topics: {topics}")

        print()

    """
    ---- Aspect Mining ----
    Sentence: Service
    Aspect: Shuttle service was fast, and the entire staff was friendly.
    Aspect Sentiment (Stars): 5
    Aspect Topics: ['Shuttle & Staff'] # Shown as a ',' connected list on the UI ','.join(topics)
    
    Sentence: Cleanliness & Maintenance
    Aspect: There was a little mold in the shower stall grout and a few mystery stains throughout the room, but i’m practically a germophobe and slept comfortably at night.
    Aspect Sentiment (Stars): 1
    Aspect Topics: []
    
    Sentence: Location
    Aspect: This is a good place to go if you want a cheap, mostly clean but dated room to stay in right at the seattle airport. I would stay here again if i needed a cheap room near the airport. If you need a pretty place to stay, there is a hilton right next door for a lot more money.
    Aspect Sentiment (Stars): 3
    Aspect Topics: ['Location & Stay', 'Check-In / Check-Out'] shown in us as 'Location & Stay', Check-In / Check-Out'
    
    ... and so on for other aspects
    """

    """
    UI Requirements
    
    HTML Page: on to is written "Hotel Review Analyzer"
    After the heading, on left side is a vertical bar with the following options:
    - Analyze a Review
    - Write a Review
    
    of the right, be default page is "Analyze a Review" page is shown
    
    Analyze a Review Page:
    |----------------------------------------------------------------|
    |                     Hotel Review Analyzer                      |
    |----------------------------------------------------------------|
    | Analyze |  Dropdowns: State, City, Hotel, Review ID            | 
    | Write   |  main content div                                    |
    |----------------------------------------------------------------| 
    
    Main content DIV: while processing, show a spinner or cool loading animation
    
    |----------------------------------------------------------------|
    |                     Analyzing the Review...                    |
    |----------------------------------------------------------------|
    
    After processing is done, show the following:
    |----------------------------------------------------------------|
    | Review Text    : <Full Review Text multiline>                  |
    |                  <Full Review Text multiline>                  |
    |                                                                |
    | Original Stars : <Stars if available, else N/A>                | # Green for 5, Light Green for 4, Blue for 3, Orange for 2, Red for 1
    | Predicted Stars: <Predicted Stars>                             | # Green for 5, Light Green for 4, Blue for 3, Orange for 2, Red for 1
    |                                                                |
    | Overall Topic : <Overall Topic>                                | # Blue
    | Positive Topic: <Positive Topic> (if Predicted Stars >= 3)     | # Green
    | Negative Topic: <Negative Topic> (if Predicted Stars <= 3)     | # Red
    |                                                                |
    | Aspect Analysis:                                               | # Table
    |    Aspect1        Aspect1         ....       AspectN           |
    | <Aspect1 sents> <Aspect2 Sents>   ....  <AspectN Sents>        |
    | <multiline>     <multiline>       ....    <multiline>          |
    | <sentences>     <sentences>       ....    <sentences>          |
    |                                                                |
    | Aspect1 Score  Aspect2 Score      ....   AspectN Score         | # Green for 5, Light Green for 4, Blue for 3, Orange for 2, Red for 1
    | Tags:                                                          |
    | <Aspect1 Tags>  <Aspect2 Tags>    ....   <AspectN Tags>        | # Comma separated list of topics for each aspect
    |----------------------------------------------------------------|
    """