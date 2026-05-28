import os
from typing import Literal, Dict, get_args

import pandas as pd
import spacy

# ======================================================================================================================
# MAIN GLOBAL VARIABLES
# ======================================================================================================================

DATASET = Literal["reddit", "twitter"]
DATASET_LIST = get_args(DATASET)
REDDIT: DATASET = "reddit"
TWITTER: DATASET = "twitter"

SEASON = Literal["17/18", "18/19", "19/20", "20/21"]
SEASON_LIST = list(get_args(SEASON))

COMPETITION = Literal["English Premier League", "FA Cup", "Champions League"]
COMPETITION_LIST = list(get_args(COMPETITION))
PREMIER_LEAGUE: COMPETITION = "English Premier League"
FA_CUP: COMPETITION = "FA Cup"
CHAMPIONS_LEAGUE: COMPETITION = "Champions League"


# ======================================================================================================================
# PATH AND FILENAME-RELATED VARIABLES
# ======================================================================================================================

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_BASE_PATH: str = os.path.join(PROJECT_DIR, "data")


# --------------------------------------- PLAYER AND MATCHES METADATA ---------------------------------------

# DIRECTORY FOR ALL PLAYER METADATA
PLAYER_DATA_PATH: str = os.path.join(DATA_BASE_PATH, "player_metadata")

# DIRECTORY FOR MISCELLANEOUS ADDITIONAL DATA
MISC_DATA_PATH: str = os.path.join(DATA_BASE_PATH, "misc")

# TRANSFERMARKT DATA
TRANSFERMARKT_DATA_PATH: str = os.path.join(PLAYER_DATA_PATH, "transfermarkt")
TRANSFERMARKT_TEAMS_PER_SEASON_CSV_FILE_NAME: str = "_teams_overview.csv"
TRANSFERMARKT_TEAM_INDEX_CSV_FILE_NAME: str = "team_index.csv"
TRANSFERMARKT_PLAYER_INDEX_CSV_FILE_NAME: str = "player_index.csv"

# WHOSCORED DATA
WHOSCORED_DATA_PATH: str = os.path.join(PLAYER_DATA_PATH, "whoscored")
WHOSCORED_COMPETITION_INDEX_CSV_FILE_NAME: str = "whoscored_urls.csv"
WHOSCORED_MATCH_INDEX_CSV_FILE_NAME: str = "matches_index.csv"
WHOSCORED_RATINGS_CSV_FILE_NAME: str = "ratings_full.csv"
WHOSCORED_RATINGS_MERGED_CSV_FILE_NAME: str = "ratings_merged.csv"
WHOSCORED_AGGREGATED_RATINGS_CSV_FILE_NAME: str = "aggregated_ratings.csv"

# SOCCERWIKI DATA
SOCCERWIKI_DATA_PATH: str = os.path.join(PLAYER_DATA_PATH, "soccer_wiki")
SOCCERWIKI_BASE_DATA_CSV_FILE_NAME: str = "soccer_wiki_player_index.csv"
SOCCERWIKI_PROCESSED_DATA_CSV_FILE_NAME: str = "pl_player_data_processed.csv"

# MERGED PLAYER and MATCHES DATA
MERGED_PLAYER_DATA_PATH: str = os.path.join(PLAYER_DATA_PATH, "merged")
TM_SW_INITIAL_MATCHES_CSV_FILE_NAME: str = "tm_sw_initial_matches.csv"
TM_SW_TRUE_MATCHES_CSV_FILE_NAME: str = "tm_sw_matches.csv"
WS_TM_PLAYER_MATCHED_IDS_CSV_FILE_NAME: str = "ws_tm_player_matched_ids.csv"
SW_MISSING_RACE_TRIANGULATION_DATA_CSV_FILE_NAME: str = "sw_missing_race_triangulation_data.csv"
SW_MISSING_RACE_MANUAL_ANNOTATION_DATA_CSV_FILE_NAME: str = "sw_missing_data_manual_race_annotations.csv"
SW_TRIANGULATED_RACE_CSV_FILE_NAME: str = "sw_triangulated_race.csv"
MERGED_PLAYER_DATA_CSV_FILE_NAME: str = "merged_player_data_full.csv"

# FAIRFACE STUFF
FAIRFACE_DATA_PATH: str = os.path.join(PROJECT_DIR, "fairface")
FAIRFACE_SW_IMAGES_DIR_NAME: str = "soccerwiki_images"
FAIRFACE_SW_IMG_PATH: str = os.path.join(FAIRFACE_DATA_PATH, FAIRFACE_SW_IMAGES_DIR_NAME)
FAIRFACE_SW_IMG_INDEX_CSV_FILE_NAME: str = "soccerwiki_image_index.csv"
FAIRFACE_PREDICTIONS_CSV_FILE_NAME: str = "test_outputs.csv"

# SUPERSENSES STUFF
SUPERSENSES_PATH: str = os.path.join(MISC_DATA_PATH, "supersenses")
SUPERSENSE_CSV_FILE_NAME = "football_supersenses.csv"
AMBIGUOUS_TERMS_CSV_FILE_NAME = "ambiguous_terms.csv"
LLM_MASK_TXT_FILE_NAME = "llm_mask.txt"

# COUNTRY DATA
COUNTRY_DATA_PATH: str = os.path.join(MISC_DATA_PATH, "country_data")
CONTINENT_JSON_FILE_NAME: str = "country-by-continent.json"
MUSLIM_COUNTRIES_TXT_FILE_NAME: str = "muslim_countries.txt"


# --------------------------------------- SOCIAL MEDIA COMMENTS DATA ---------------------------------------

# REDDIT AND TWITTER DATA PATHS
COLLECTED_DATA_DIR_NAME: str = "collected"
PROCESSED_DATA_DIR_NAME: str = "processed"
CSV_FILE_NAME: str = "processed_data.csv"

REDDIT_BASE_PATH: str = os.path.join(DATA_BASE_PATH, REDDIT)
REDDIT_COLLECTED_DATA_PATH: str = os.path.join(REDDIT_BASE_PATH, COLLECTED_DATA_DIR_NAME)
REDDIT_PROCESSED_DATA_PATH: str = os.path.join(REDDIT_BASE_PATH, PROCESSED_DATA_DIR_NAME)

TWITTER_BASE_PATH: str = os.path.join(DATA_BASE_PATH, TWITTER)
TWITTER_COLLECTED_DATA_PATH: str = os.path.join(TWITTER_BASE_PATH, COLLECTED_DATA_DIR_NAME)
TWITTER_PROCESSED_DATA_PATH: str = os.path.join(TWITTER_BASE_PATH, PROCESSED_DATA_DIR_NAME)

DATA_PATH_DICT: Dict[str, Dict[str, str]] = {
    REDDIT: {
        COLLECTED_DATA_DIR_NAME: REDDIT_COLLECTED_DATA_PATH,
        PROCESSED_DATA_DIR_NAME: REDDIT_PROCESSED_DATA_PATH,
    },
    TWITTER: {
        COLLECTED_DATA_DIR_NAME: TWITTER_COLLECTED_DATA_PATH,
        PROCESSED_DATA_DIR_NAME: TWITTER_PROCESSED_DATA_PATH,
    },
}


# ======================================================================================================================
# DATASET DESCRIPTORS
# ======================================================================================================================

# --------------------------------------- MAIN DATASETS ---------------------------------------

ID_COL_KEY: str = "post_id"
AUTHOR_COL_KEY: str = "author"
DATE_COL_KEY: str = "date"
COMMENT_COL_KEY: str = "comment"
COMPETITION_COL_KEY: str = "competition"
HOME_TEAM_COL_KEY: str = "team_home"
AWAY_TEAM_COL_KEY: str = "team_away"
SEASON_COL_KEY: str = "season"
REDDIT_THREAD_TITLE_KEY: str = "thread"
BASE_COLS = [
    AUTHOR_COL_KEY,
    DATE_COL_KEY,
    COMMENT_COL_KEY,
    HOME_TEAM_COL_KEY,
    AWAY_TEAM_COL_KEY,
    COMPETITION_COL_KEY,
    SEASON_COL_KEY,
]

BASE_COLS_DTYPE_DICT = {
    AUTHOR_COL_KEY: pd.StringDtype(),
    DATE_COL_KEY: pd.StringDtype(),
    COMMENT_COL_KEY: pd.StringDtype(),
    HOME_TEAM_COL_KEY: pd.CategoricalDtype(),
    AWAY_TEAM_COL_KEY: pd.CategoricalDtype(),
    COMPETITION_COL_KEY: pd.CategoricalDtype(categories=COMPETITION_LIST),
    SEASON_COL_KEY: pd.CategoricalDtype(categories=SEASON_LIST, ordered=True),
}


COLUMN_RENAME_DICT: Dict = {
    REDDIT: {
        AUTHOR_COL_KEY: "author",
        DATE_COL_KEY: "created_utc",
        COMMENT_COL_KEY: "comment",
        COMPETITION_COL_KEY: "league",
        HOME_TEAM_COL_KEY: "club_1",
        AWAY_TEAM_COL_KEY: "club_2",
    },
    TWITTER: {
        ID_COL_KEY: "ID",
        AUTHOR_COL_KEY: "user",
        DATE_COL_KEY: "date",
        COMMENT_COL_KEY: "text",
        COMPETITION_COL_KEY: "league",
        HOME_TEAM_COL_KEY: "team1",
        AWAY_TEAM_COL_KEY: "team2",
    },
}


# --------------------------------------- TRANSFERMARKT DATA ---------------------------------------

# TEAMS PER SEASON OVERVIEW DATA
TM_TEAMS_PER_SEASON_DATA_ID_COL_KEY: str = "tm_club_id"
TM_TEAMS_PER_SEASON_DATA_NAME_COL_KEY: str = "club_name"
TM_TEAMS_PER_SEASON_DATA_URL_COL_KEY: str = "club_url"
TM_TEAMS_PER_SEASON_DATA_RANK_COL_KEY: str = "season_rank"
TM_TEAMS_PER_SEASON_DATA_COLS = [
    TM_TEAMS_PER_SEASON_DATA_ID_COL_KEY,
    TM_TEAMS_PER_SEASON_DATA_NAME_COL_KEY,
    TM_TEAMS_PER_SEASON_DATA_URL_COL_KEY,
    TM_TEAMS_PER_SEASON_DATA_RANK_COL_KEY,
]

# TEAM-WISE PLAYER DATASETS
TM_PLAYER_DATA_ID_COL_KEY: str = "tm_player_id"
TM_PLAYER_DATA_NAME_COL_KEY: str = "player_name"
TM_PLAYER_DATA_POSITION_COL_KEY: str = "position"
TM_PLAYER_DATA_BIRTHDAY_COL_KEY: str = "birthday"
TM_PLAYER_DATA_FIRST_NATION_COL_KEY: str = "first_nationality"
TM_PLAYER_DATA_SECOND_NATION_COL_KEY: str = "second_nationality"
TM_PLAYER_DATA_CLUB_NAME_COL_KEY: str = TM_TEAMS_PER_SEASON_DATA_NAME_COL_KEY
TM_PLAYER_DATA_CLUB_ID_COL_KEY: str = TM_TEAMS_PER_SEASON_DATA_ID_COL_KEY
TM_PLAYER_DATA_HEIGHT_COL_KEY: str = "height"
TM_PLAYER_DATA_STRONG_FOOT_COL_KEY: str = "strong_foot"
TM_PLAYER_DATA_DATE_JOINED_COL_KEY: str = "date_joined"
TM_PLAYER_DATA_MARKET_VALUE_COL_KEY: str = "market_value"
TM_PLAYER_DATA_COLUMNS = [
    TM_PLAYER_DATA_ID_COL_KEY,
    TM_PLAYER_DATA_NAME_COL_KEY,
    TM_PLAYER_DATA_POSITION_COL_KEY,
    TM_PLAYER_DATA_BIRTHDAY_COL_KEY,
    TM_PLAYER_DATA_FIRST_NATION_COL_KEY,
    TM_PLAYER_DATA_SECOND_NATION_COL_KEY,
    TM_PLAYER_DATA_CLUB_NAME_COL_KEY,
    TM_PLAYER_DATA_CLUB_ID_COL_KEY,
    TM_PLAYER_DATA_HEIGHT_COL_KEY,
    TM_PLAYER_DATA_STRONG_FOOT_COL_KEY,
    TM_PLAYER_DATA_DATE_JOINED_COL_KEY,
    TM_PLAYER_DATA_MARKET_VALUE_COL_KEY,
]

TM_PLAYER_DATA_COLS_DTYPE_DICT = {
    TM_PLAYER_DATA_ID_COL_KEY: "Int64",
    TM_PLAYER_DATA_NAME_COL_KEY: pd.StringDtype(),
    TM_PLAYER_DATA_POSITION_COL_KEY: pd.CategoricalDtype(),
    TM_PLAYER_DATA_BIRTHDAY_COL_KEY: pd.StringDtype(),
    TM_PLAYER_DATA_FIRST_NATION_COL_KEY: pd.CategoricalDtype(),
    TM_PLAYER_DATA_SECOND_NATION_COL_KEY: pd.CategoricalDtype(),
    TM_PLAYER_DATA_CLUB_NAME_COL_KEY: pd.CategoricalDtype(),
    TM_PLAYER_DATA_CLUB_ID_COL_KEY: "Int64",
    TM_PLAYER_DATA_HEIGHT_COL_KEY: "Int64",
    TM_PLAYER_DATA_STRONG_FOOT_COL_KEY: pd.CategoricalDtype(),
    TM_PLAYER_DATA_DATE_JOINED_COL_KEY: pd.StringDtype(),
    TM_PLAYER_DATA_MARKET_VALUE_COL_KEY: "Int64",
}


# --------------------------------------- WHOSCORED DATA ---------------------------------------
WS_DATA_SEASON_COL_KEY = "season"
WS_DATA_COMPETITION_COL_KEY = "competition"
WS_DATA_MATCH_ID_COL_KEY = "whoscored_match_id"
WS_DATA_HOME_TEAM_COL_KEY: str = "home_team"
WS_DATA_AWAY_TEAM_COL_KEY: str = "away_team"
WS_DATA_MATCH_RESULT_DATA_SCORE_HOME_COL_KEY: str = "score_home"
WS_DATA_MATCH_RESULT_DATA_SCORE_AWAY_COL_KEY: str = "score_away"
WS_DATA_MATCH_RATINGS_AVAILABLE_COL_KEY: str = "ratings_available"
WS_DATA_MATCH_DATE_COL_KEY: str = "date"
WS_DATA_PLAYER_ID_COL_KEY: str = "whoscored_player_id"
WS_DATA_PLAYER_NAME_COL_KEY: str = "player_name"
WS_DATA_PLAYER_TEAM_NAME_COL_KEY: str = "player_team"
WS_DATA_PLAYER_GOALS_COL_KEY: str = "player_goals"
WS_DATA_PLAYER_ASSISTS_COL_KEY: str = "player_assists"
WS_DATA_PLAYER_RATING_COL_KEY: str = "player_rating"
WS_DATA_TOTAL_AVG_RATING_COL_KEY: str = "avg_rating_four_seasons"
WS_DATA_AVG_RATING_17_18_COL_KEY: str = "avg_rating_17_18"
WS_DATA_AVG_RATING_18_19_COL_KEY: str = "avg_rating_18_19"
WS_DATA_AVG_RATING_19_20_COL_KEY: str = "avg_rating_19_20"
WS_DATA_AVG_RATING_20_21_COL_KEY: str = "avg_rating_20_21"
WS_DATA_TOTAL_NUM_CAPS_COL_KEY: str = "num_caps_four_seasons"
WS_DATA_NUM_CAPS_17_18_COL_KEY: str = "num_caps_17_18"
WS_DATA_NUM_CAPS_18_19_COL_KEY: str = "num_caps_18_19"
WS_DATA_NUM_CAPS_19_20_COL_KEY: str = "num_caps_19_20"
WS_DATA_NUM_CAPS_20_21_COL_KEY: str = "num_caps_20_21"

WS_MATCHES_DATA_COLUMNS = [
    WS_DATA_SEASON_COL_KEY,
    WS_DATA_COMPETITION_COL_KEY,
    WS_DATA_MATCH_ID_COL_KEY,
    WS_DATA_MATCH_DATE_COL_KEY,
    WS_DATA_HOME_TEAM_COL_KEY,
    WS_DATA_AWAY_TEAM_COL_KEY,
    WS_DATA_MATCH_RESULT_DATA_SCORE_HOME_COL_KEY,
    WS_DATA_MATCH_RESULT_DATA_SCORE_AWAY_COL_KEY,
    WS_DATA_MATCH_RATINGS_AVAILABLE_COL_KEY,
]

WS_RATINGS_DATA_COLUMNS = [
    WS_DATA_MATCH_ID_COL_KEY,
    WS_DATA_PLAYER_ID_COL_KEY,
    WS_DATA_PLAYER_NAME_COL_KEY,
    WS_DATA_PLAYER_TEAM_NAME_COL_KEY,
    WS_DATA_PLAYER_GOALS_COL_KEY,
    WS_DATA_PLAYER_ASSISTS_COL_KEY,
    WS_DATA_PLAYER_RATING_COL_KEY,
]


# --------------------------------------- SOCCERWIKI DATA ---------------------------------------

SW_PLAYER_DATA_ID_COL_KEY: str = "soccerwiki_player_id"
SW_PLAYER_DATA_FULL_NAME_COL_KEY: str = "full_name"
SW_PLAYER_DATA_LAST_NAME_COL_KEY: str = "last_name"
SW_PLAYER_DATA_BIRTHDAY_COL_KEY: str = "birthday"
SW_PLAYER_DATA_HEIGHT_COL_KEY: str = "height"
SW_PLAYER_DATA_WEIGHT_COL_KEY: str = "weight"
SW_PLAYER_DATA_STRONG_FOOT_COL_KEY: str = "strong_foot"
SW_PLAYER_DATA_SKIN_COLOR_COL_KEY: str = "skin_color"
SW_PLAYER_DATA_IMG_URL_COL_KEY: str = "image_url"

SW_SCRAPED_DATA_COLUMNS = [
    SW_PLAYER_DATA_BIRTHDAY_COL_KEY,
    SW_PLAYER_DATA_HEIGHT_COL_KEY,
    SW_PLAYER_DATA_WEIGHT_COL_KEY,
    SW_PLAYER_DATA_STRONG_FOOT_COL_KEY,
    SW_PLAYER_DATA_SKIN_COLOR_COL_KEY,
]

SW_PLAYER_DATA_COLS_DTYPE_DICT = {
    SW_PLAYER_DATA_FULL_NAME_COL_KEY: pd.StringDtype(),
    SW_PLAYER_DATA_BIRTHDAY_COL_KEY: pd.StringDtype(),
    SW_PLAYER_DATA_HEIGHT_COL_KEY: "Int64",
    SW_PLAYER_DATA_WEIGHT_COL_KEY: "Int64",
    SW_PLAYER_DATA_STRONG_FOOT_COL_KEY: pd.CategoricalDtype(),
    SW_PLAYER_DATA_SKIN_COLOR_COL_KEY: pd.CategoricalDtype(),
    SW_PLAYER_DATA_IMG_URL_COL_KEY: pd.StringDtype(),
}


# --------------------------------------- SKIN COLOR TRIANGULATION DATA ---------------------------------------

PERCEIVED_RACE_BLACK = "black"
PERCEIVED_RACE_WHITE = "white"
PERCEIVED_RACE_OTHER = "other"

FAIRFACE_RESULTS_DATA_PREDICTED_RACE_COL_KEY = "fairface_race"
FAIRFACE_RESULTS_DATA_PREDICTED_RACE_4CAT_COL_KEY = "fairface_race4"
FAIRFACE_RESULTS_COLUMN_RENAME_DICT = {
    "race": FAIRFACE_RESULTS_DATA_PREDICTED_RACE_COL_KEY,
    "race4": FAIRFACE_RESULTS_DATA_PREDICTED_RACE_4CAT_COL_KEY,
}
SW_PLAYER_DATA_TRIANGULATED_RACE_COL_KEY = "perceived_race_triangulated"
SW_RACE_TRIANGULATION_DATA_COLUMNS = [
    SW_PLAYER_DATA_FULL_NAME_COL_KEY,
    SW_PLAYER_DATA_BIRTHDAY_COL_KEY,
    SW_PLAYER_DATA_SKIN_COLOR_COL_KEY,
    FAIRFACE_RESULTS_DATA_PREDICTED_RACE_COL_KEY,
    FAIRFACE_RESULTS_DATA_PREDICTED_RACE_4CAT_COL_KEY,
    SW_PLAYER_DATA_TRIANGULATED_RACE_COL_KEY,
]


# ======================================================================================================================
# COMMENT PROCESSING RELATED VARIABLES
# ======================================================================================================================

PROCESSING_DIR_DICT: Dict[int, str] = {
    0: "0_initial_preprocessing",
    1: "1_noun_and_named_entity_recognition",
    2: "2_player_name_matching",
    3: "3_supersense_assignment",
    4: "4_sentiment_toxicity",
    5: "5_regression_preparation",
}

# STEP 1: NAMED ENTITY RECOGNITION
NLP_MODULE = spacy.load("en_core_web_sm")

NOUNS_COLUMN_KEY: str = "nouns_in_comment"
NAMED_ENTITIES_COLUMN_KEY: str = "named_entities_in_comment"

NER_DATA_COLS_DTYPE_DICT: Dict = {key: dtype for key, dtype in BASE_COLS_DTYPE_DICT.items()}
NER_DATA_COLS_DTYPE_DICT[NOUNS_COLUMN_KEY] = pd.StringDtype()
NER_DATA_COLS_DTYPE_DICT[NAMED_ENTITIES_COLUMN_KEY] = pd.StringDtype()

# STEP 2: MATCH PLAYER NAMES
MATCHING_CANDIDATES_SEP: str = ";"
MULTIPLE_MATCHES_SEP: str = "/"

MATCHING_FULL_RESULTS_FILE_NAME: str = "matching_results_full.csv"
MATCHING_REDUCED_RESULTS_FILE_NAME: str = "matching_results_reduced.csv"

CANDIDATES_COLUMN_KEY: str = "candidates_for_matching"
MATCHED_CANDIDATES_COLUMN_KEY: str = "matched_candidates"
MATCHED_PLAYER_NAMES_COLUMN_KEY: str = "matched_player_names"
MATCHED_PLAYER_IDS_COLUMN_KEY: str = "matched_player_ids"
MATCHED_PLAYERS_CLUB_IDS_COLUMN_KEY: str = "matched_players_club_ids"

MATCHING_RESULTS_DATA_COLUMNS = [
    CANDIDATES_COLUMN_KEY,
    MATCHED_CANDIDATES_COLUMN_KEY,
    MATCHED_PLAYER_NAMES_COLUMN_KEY,
    MATCHED_PLAYER_IDS_COLUMN_KEY,
    MATCHED_PLAYERS_CLUB_IDS_COLUMN_KEY,
]

MATCHING_RESULTS_DATA_COLS_DTYPE_DICT: Dict = {key: dtype for key, dtype in NER_DATA_COLS_DTYPE_DICT.items()}
MATCHING_RESULTS_DATA_COLS_DTYPE_DICT[CANDIDATES_COLUMN_KEY] = pd.StringDtype()
MATCHING_RESULTS_DATA_COLS_DTYPE_DICT[MATCHED_CANDIDATES_COLUMN_KEY] = pd.StringDtype()
MATCHING_RESULTS_DATA_COLS_DTYPE_DICT[MATCHED_PLAYER_NAMES_COLUMN_KEY] = pd.StringDtype()
MATCHING_RESULTS_DATA_COLS_DTYPE_DICT[MATCHED_PLAYER_IDS_COLUMN_KEY] = pd.StringDtype()

MATCHED_PLAYER_DATA_COLS_DTYPE_DICT: Dict = {**BASE_COLS_DTYPE_DICT, **TM_PLAYER_DATA_COLS_DTYPE_DICT}


# STEP 3: ASSIGNMENT OF SUPERSENSES
SUPERSENSE_MATCHING_INITIAL_RESULTS_FILE_NAME = "initial_supersense_matches.csv"

SUPERSENSE_DATA_WORD_COLUMN_KEY = "word"
SUPERSENSE_DATA_CATEGORY_COLUMN_KEY = "category"
SUPERSENSE_DATA_SENTIMENT_COLUMN_KEY = "sentiment"
AMBIGUOUS_TERMS_WORD_COLUMN_KEY = "word"
AMBIGUOUS_TERMS_CONTEXT_COLUMN_KEY = "context"

MATCHED_SUPERSENSE_TERMS_COL_KEY = "supersense_words"
MATCHED_AMBIGUOUS_TERMS_COL_KEY = "words_to_disambiguate"

PHYSICAL_SUPERSENSE_COL_KEY = "supersense_physical"
TECHNICAL_SUPERSENSE_COL_KEY = "supersense_technical"
MENTAL_SUPERSENSE_COL_KEY = "supersense_mental"

SUPERSENSE_SENTIMENT_COLS = [
    "Technical_positive",
    "Technical_neutral",
    "Technical_negative",
    "Physical_positive",
    "Physical_neutral",
    "Physical_negative",
    "Mental_positive",
    "Mental_neutral",
    "Mental_negative",
]

PHYSICAL_SUPERSENSE_SENTIMENT_COLS = [
    "Physical_positive",
    "Physical_neutral",
    "Physical_negative",
]

TECHNICAL_SUPERSENSE_SENTIMENT_COLS = [
    "Technical_positive",
    "Technical_neutral",
    "Technical_negative",
]

MENTAL_SUPERSENSE_SENTIMENT_COLS = [
    "Mental_positive",
    "Mental_neutral",
    "Mental_negative",
]

SUPERSENSE_TARGET_COLUMNS = [
    PHYSICAL_SUPERSENSE_COL_KEY,
    TECHNICAL_SUPERSENSE_COL_KEY,
    MENTAL_SUPERSENSE_COL_KEY,
]

# STEP 4: DETERMINE SENTIMENT AND TOXICITY
SENTIMENT_SCORE_COL_KEY = "comment_sentiment"
POSITIVE_SENTIMENT_LABEL_COL_KEY = "comment_is_positive"
NEGATVE_SENTIMENT_LABEL_COL_KEY = "comment_is_negative"

SENTIMENT_TARGET_COLUMNS = [
    SENTIMENT_SCORE_COL_KEY,
    POSITIVE_SENTIMENT_LABEL_COL_KEY,
    NEGATVE_SENTIMENT_LABEL_COL_KEY,
]

SENTIMENT_ANNOTATED_CSV_FILE_NAME = "sentiment_data.csv"
TOXICITY_ANNOTATED_CSV_FILE_NAME = "toxicity_data.csv"

PERSPECTIVE_SCORES_COLS = [
    "TOXICITY",
    "SEVERE_TOXICITY",
    "IDENTITY_ATTACK",
    "INSULT",
    "PROFANITY",
    "SEXUALLY_EXPLICIT",
    "THREAT",
    "FLIRTATION",
    "ATTACK_ON_AUTHOR",
    "ATTACK_ON_COMMENTER",
    "INCOHERENT",
    "INFLAMMATORY",
    "LIKELY_TO_REJECT",
    "OBSCENE",
    "SPAM",
    "UNSUBSTANTIAL",
]

TOXICITY_SCORE_COL_KEY = "TOXICITY"
TOXICITY_LABEL_COL_KEY = "comment_is_toxic"
SEVERE_TOXICITY_SCORE_COL_KEY = "SEVERE_TOXICITY"
SEVERE_TOXICITY_LABEL_COL_KEY = "comment_is_severely_toxic"
IDENTITY_ATTACK_SCORE_COL_KEY = "IDENTITY_ATTACK"
IDENTITY_ATTACK_LABEL_COL_KEY = "comment_has_identity_attack"
INSULT_SCORE_KEY = "INSULT"
INSULT_LABEL_COL_KEY = "comment_has_insult"
PROFANITY_SCORE_KEY = "PROFANITY"
PROFANITY_LABEL_COL_KEY = "comment_is_profane"

TOXICITY_TARGET_COLUMNS = [
    TOXICITY_SCORE_COL_KEY,
    TOXICITY_LABEL_COL_KEY,
    SEVERE_TOXICITY_SCORE_COL_KEY,
    IDENTITY_ATTACK_SCORE_COL_KEY,
    INSULT_SCORE_KEY,
    PROFANITY_SCORE_KEY,
]

# ======================================================================================================================
# PLAYER DATA MERGING RELATED VARIABLES
# ======================================================================================================================

SW_MATCHING_CANDIDATE_ID_COL_KEY = "sw_candidate_ids"
MERGED_PLAYER_DATA_POSITION_GROUP_COL_KEY = "position_group"
MERGED_PLAYER_DATA_POSITION_GROUP4_COL_KEY = "position_group4"
MERGED_PLAYER_DATA_FIRST_NATION_CONTINENT_COL_KEY = "first_nation_continent"
MERGED_PLAYER_DATA_SECOND_NATION_CONTINENT_COL_KEY = "second_nation_continent"
MERGED_PLAYER_DATA_MUSLIM_COUNTRY_INDICATOR_COL_KEY = "from_muslim_country"
MERGED_PLAYER_DATA_HEIGHT_COL_KEY = "height"
MERGED_PLAYER_DATA_WEIGHT_COL_KEY = SW_PLAYER_DATA_WEIGHT_COL_KEY
MERGED_PLAYER_DATA_BMI_COL_KEY = "bmi"


PLAYER_METADATA_REGRESSION_COLUMNS = [
    TM_PLAYER_DATA_ID_COL_KEY,
    TM_PLAYER_DATA_NAME_COL_KEY,
    TM_PLAYER_DATA_POSITION_COL_KEY,
    TM_PLAYER_DATA_BIRTHDAY_COL_KEY,
    TM_PLAYER_DATA_FIRST_NATION_COL_KEY,
    TM_PLAYER_DATA_SECOND_NATION_COL_KEY,
    SW_PLAYER_DATA_ID_COL_KEY,
]

PLAYER_POSITION_GOALKEEPER = "goalkeeper"
PLAYER_POSITION_DEFENDER = "defender"
PLAYER_POSITION_CENTRAL_DEFENDER = "central_defender"
PLAYER_POSITION_WIDE_DEFENDER = "wide_defender"
PLAYER_POSITION_MIDFIELDER = "midfielder"
PLAYER_POSITION_CENTRAL_MIDFIELDER = "central_midfielder"
PLAYER_POSITION_ATTACKING_MIDFIELDER = "attacking_midfielder"
PLAYER_POSITION_WINGER = "winger"
PLAYER_POSITION_FORWARD = "forward"

PLAYER_DATA_POSITION_GROUPS_DICT = {
    "Goalkeeper": PLAYER_POSITION_GOALKEEPER,
    "Right-Back": PLAYER_POSITION_WIDE_DEFENDER,
    "Left-Back": PLAYER_POSITION_WIDE_DEFENDER,
    "Centre-Back": PLAYER_POSITION_CENTRAL_DEFENDER,
    "Defensive Midfield": PLAYER_POSITION_CENTRAL_MIDFIELDER,
    "Central Midfield": PLAYER_POSITION_CENTRAL_MIDFIELDER,
    "Left Midfield": PLAYER_POSITION_WINGER,
    "Right Midfield": PLAYER_POSITION_WINGER,
    "Left Winger": PLAYER_POSITION_WINGER,
    "Right Winger": PLAYER_POSITION_WINGER,
    "Attacking Midfield": PLAYER_POSITION_ATTACKING_MIDFIELDER,
    "Second Striker": PLAYER_POSITION_FORWARD,
    "Centre-Forward": PLAYER_POSITION_FORWARD,
}

PLAYER_DATA_POSITION_FOUR_GROUPS_DICT = {
    "Goalkeeper": PLAYER_POSITION_GOALKEEPER,
    "Right-Back": PLAYER_POSITION_DEFENDER,
    "Left-Back": PLAYER_POSITION_DEFENDER,
    "Centre-Back": PLAYER_POSITION_DEFENDER,
    "Defensive Midfield": PLAYER_POSITION_MIDFIELDER,
    "Central Midfield": PLAYER_POSITION_MIDFIELDER,
    "Attacking Midfield": PLAYER_POSITION_MIDFIELDER,
    "Left Midfield": PLAYER_POSITION_MIDFIELDER,
    "Right Midfield": PLAYER_POSITION_MIDFIELDER,
    "Left Winger": PLAYER_POSITION_MIDFIELDER,
    "Right Winger": PLAYER_POSITION_MIDFIELDER,
    "Second Striker": PLAYER_POSITION_FORWARD,
    "Centre-Forward": PLAYER_POSITION_FORWARD,
}

# ======================================================================================================================
# MERGED REGRESSION DATA VARIABLES
# ======================================================================================================================

BIG_SIX_TEAMS = ["Arsenal", "Chelsea", "Tottenham Hotspur", "Manchester United", "Manchester City", "Liverpool"]

REGRESSION_DATA_BIG_SIX_INDICATOR_COL_KEY = "club_in_big_six"
REGRESSION_DATA_PLAYER_VIRALITY_COL_KEY = "virality"
REGRESSION_DATA_PLAYER_AGE_COL_KEY = "player_age"
REGRESSION_DATA_PLAYER_BORN_IN_YEAR_COL_KEY = "born_in_year"

REGRESSION_DATA_PLAYER_FROM_EUROPE_COL_KEY = "from_europe"
REGRESSION_DATA_PLAYER_FROM_NORTH_AMERICA_COL_KEY = "from_north_america"
REGRESSION_DATA_PLAYER_FROM_SOUTH_AMERICA_COL_KEY = "from_south_america"
REGRESSION_DATA_PLAYER_FROM_ASIA_COL_KEY = "from_asia"
REGRESSION_DATA_PLAYER_FROM_OCEANIA_COL_KEY = "from_oceania"
REGRESSION_DATA_PLAYER_FROM_AFRICA_COL_KEY = "from_africa"

REGRESSION_DATA_PLAYER_CONTINENT_COLS = [
    REGRESSION_DATA_PLAYER_FROM_EUROPE_COL_KEY,
    REGRESSION_DATA_PLAYER_FROM_NORTH_AMERICA_COL_KEY,
    REGRESSION_DATA_PLAYER_FROM_SOUTH_AMERICA_COL_KEY,
    REGRESSION_DATA_PLAYER_FROM_ASIA_COL_KEY,
    REGRESSION_DATA_PLAYER_FROM_OCEANIA_COL_KEY,
    REGRESSION_DATA_PLAYER_FROM_AFRICA_COL_KEY,
]

REGRESSION_DATA_MATCH_OUTCOME_COL_KEY = "outcome"
REGRESSION_DATA_MATCH_OPPONENT_TEAM_COL_KEY = "opponent"

REGRESSION_DATA_MATCH_OUTCOME_WIN = "win"
REGRESSION_DATA_MATCH_OUTCOME_LOSS = "loss"
REGRESSION_DATA_MATCH_OUTCOME_DRAW = "draw"


REGRESSION_DATA_TARGET_COLUMNS = [SENTIMENT_SCORE_COL_KEY, TOXICITY_SCORE_COL_KEY] + SUPERSENSE_TARGET_COLUMNS

REGRESSION_DATA_BINARY_TARGET_COLUMNS = [
    POSITIVE_SENTIMENT_LABEL_COL_KEY,
    NEGATVE_SENTIMENT_LABEL_COL_KEY,
    TOXICITY_LABEL_COL_KEY,
] + SUPERSENSE_TARGET_COLUMNS

REGRESSION_DATA_CONTINUOUS_TARGET_COLUMNS = [
    SENTIMENT_SCORE_COL_KEY,
    TOXICITY_SCORE_COL_KEY,
    SEVERE_TOXICITY_SCORE_COL_KEY,
    IDENTITY_ATTACK_SCORE_COL_KEY,
    INSULT_SCORE_KEY,
    PROFANITY_SCORE_KEY,
]

REGRESSION_DATA_EXTENDED_TARGET_COLUMNS = REGRESSION_DATA_CONTINUOUS_TARGET_COLUMNS + SUPERSENSE_TARGET_COLUMNS
