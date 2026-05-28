import argparse
import csv
import multiprocessing as mp
import os.path
import re
from datetime import datetime
from typing import List, Tuple

from rapidfuzz import fuzz
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from config import *
from processing_helpers import (
    preprocess_comment,
    preprocess_club,
    get_comments_data,
    get_processing_dir_path,
    get_processing_file_path,
    get_transfermarkt_season_dir,
    get_tm_team_csv_file_name,
    remove_accents,
)


def parse_args():
    """Parses arguments given to script

    Returns:
        dict-like object -- Dict-like object containing all given arguments
    """
    parser = argparse.ArgumentParser()

    # Test parameters
    parser.add_argument("-d", "--dataset", choices=DATASET_LIST, help="Datasets to preprocess.")
    parser.add_argument(
        "--steps",
        type=int,
        nargs="+",
        choices=[0, 1, 2, 3, 4],
        default=[0, 1, 2, 3],
        help="processing steps to conduct",
    )
    parser.add_argument(
        "--n_jobs", type=int, default=1, help="number of parallel processes to " "run in main processing functions"
    )
    parser.add_argument("--overwrite", action="store_true", help="Whether to overwrite existing data.")
    return parser.parse_args()


# ----------------------------------------------------------------------------------------------------------------------
# STEP 0: COLLECTION AND PREPROCESSING OF DATA
# ----------------------------------------------------------------------------------------------------------------------


def preprocess_data(dataset: DATASET, overwrite: bool = False):

    result_file_path = get_processing_file_path(dataset, step=0)
    if os.path.isfile(result_file_path) and not overwrite:
        return

    print(f"Read and concat {dataset} data")
    df_list = [get_comments_data(dataset, competition) for competition in COMPETITION_LIST]
    curr_df = pd.concat(df_list, ignore_index=True)

    print("Process and clean up dataframe")
    rename_dict = COLUMN_RENAME_DICT[dataset]
    curr_df = curr_df.rename(columns={rename_dict[key]: key for key in rename_dict.keys()})

    if dataset == REDDIT:
        curr_df[DATE_COL_KEY] = curr_df[DATE_COL_KEY].apply(lambda d: datetime.fromtimestamp(d).isoformat())
    else:
        curr_df[DATE_COL_KEY] = curr_df[DATE_COL_KEY].apply(
            lambda d: (
                datetime.strptime(d, "%Y-%m-%d %H:%M:%S+00:00").isoformat()
                if str(d) != "nan"
                else datetime.fromtimestamp(0).isoformat()
            )
        )

    # remove non-PL-related posts
    season_teams_dict = {
        season: set(
            pd.read_csv(
                os.path.join(get_transfermarkt_season_dir(season), TRANSFERMARKT_TEAMS_PER_SEASON_CSV_FILE_NAME)
            )[TM_TEAMS_PER_SEASON_DATA_NAME_COL_KEY]
        )
        for season in SEASON_LIST
    }

    pl_index = pd.Series(True, index=curr_df.index)
    for i, row in curr_df.iterrows():
        season = row.season
        if not (row.team_home in season_teams_dict[season] or row.team_away in season_teams_dict[season]):
            pl_index[i] = False
    curr_df = curr_df.loc[pl_index]

    # remove duplicates
    curr_df = curr_df.drop_duplicates()

    # sort and set index
    if dataset == TWITTER:
        curr_df = curr_df.sort_values(by=[ID_COL_KEY, COMPETITION_COL_KEY])
        curr_df = curr_df.set_index(ID_COL_KEY)
    else:
        curr_df = curr_df.sort_values(by=[DATE_COL_KEY, AUTHOR_COL_KEY])
        curr_df = curr_df.reset_index()
        curr_df.index = curr_df.index.rename(ID_COL_KEY)

    curr_df = curr_df[BASE_COLS]
    for col in [HOME_TEAM_COL_KEY, AWAY_TEAM_COL_KEY]:
        # clean out potential NAN values
        curr_df[col] = curr_df[col].apply(lambda x: str(x).strip())
        curr_df[col] = curr_df[col].apply(lambda x: re.sub(r"^\s*$", "", x))
        curr_df = curr_df.loc[curr_df[col].astype(bool)]
        # clean up club names
        curr_df[col] = curr_df[col].apply(lambda x: preprocess_club(x))

    curr_df = curr_df.astype(dtype=BASE_COLS_DTYPE_DICT)
    print("Save resulting dataframe")
    curr_df.to_csv(result_file_path, index=True, quoting=csv.QUOTE_NONNUMERIC)


# ----------------------------------------------------------------------------------------------------------------------
# STEP 1: NAMED ENTITY RECOGNITION
# ----------------------------------------------------------------------------------------------------------------------


def get_nouns_and_entities(comment: str):
    """
    A function that gets a person's name mentioned in comments using spacy.
    """
    comment = preprocess_comment(comment)
    comment_processed = NLP_MODULE(comment)
    entities = []
    nouns = []
    for entity in comment_processed.ents:
        ent = entity.text
        if ent not in entities:
            entities.append(ent)
    for token in comment_processed:
        if token.pos_ in ["NOUN", "PROPN"]:
            noun = token.text
            if noun not in nouns:
                nouns.append(noun)
        elif token.text.startswith("@") and len(token.text) > 1 and token.text not in entities:
            entities.append(token.text)
    return nouns, entities


def noun_and_named_entity_recognition(dataset: DATASET, n_jobs: int, overwrite: bool = False):

    result_file_path = get_processing_file_path(dataset, step=1)
    if os.path.isfile(result_file_path) and not overwrite:
        return

    curr_df = pd.read_csv(get_processing_file_path(dataset, step=0), index_col=0, dtype=BASE_COLS_DTYPE_DICT)

    print("Find named entities in each post/comment")
    pool = mp.Pool(processes=n_jobs)
    noun_entity_tuples = pool.map(
        get_nouns_and_entities, [str(row[COMMENT_COL_KEY]) for _, row in curr_df.iterrows()]
    )
    nouns, named_entities = zip(*noun_entity_tuples)

    curr_df[NAMED_ENTITIES_COLUMN_KEY] = [";".join(ents) for ents in named_entities]
    curr_df[NAMED_ENTITIES_COLUMN_KEY] = curr_df[NAMED_ENTITIES_COLUMN_KEY].astype(
        NER_DATA_COLS_DTYPE_DICT[NAMED_ENTITIES_COLUMN_KEY]
    )
    curr_df[NOUNS_COLUMN_KEY] = [";".join(noun_list) for noun_list in nouns]
    curr_df[NOUNS_COLUMN_KEY] = curr_df[NOUNS_COLUMN_KEY].astype(NER_DATA_COLS_DTYPE_DICT[NOUNS_COLUMN_KEY])
    curr_df = curr_df.loc[(curr_df[NAMED_ENTITIES_COLUMN_KEY] != "") | (curr_df[NOUNS_COLUMN_KEY] != "")]
    curr_df.to_csv(result_file_path, index=True, quoting=csv.QUOTE_NONNUMERIC)


# ----------------------------------------------------------------------------------------------------------------------
# STEP 2: MATCH PLAYER NAMES
# ----------------------------------------------------------------------------------------------------------------------


def get_player_pool(club1, club2, season, date) -> pd.DataFrame:
    season_data_path = get_transfermarkt_season_dir(season)
    pl_teams = list(
        pd.read_csv(os.path.join(season_data_path, TRANSFERMARKT_TEAMS_PER_SEASON_CSV_FILE_NAME))[
            TM_TEAMS_PER_SEASON_DATA_NAME_COL_KEY
        ]
    )
    teams = [c for c in [club1, club2] if c in pl_teams]
    team_files = [get_tm_team_csv_file_name(club) for club in teams]
    if len(teams) == 2:
        df1 = pd.read_csv(
            os.path.join(season_data_path, team_files[0]), index_col=0, dtype=TM_PLAYER_DATA_COLS_DTYPE_DICT
        )
        df1[TM_PLAYER_DATA_DATE_JOINED_COL_KEY] = df1[TM_PLAYER_DATA_DATE_JOINED_COL_KEY].fillna("")
        df2 = pd.read_csv(
            os.path.join(season_data_path, team_files[1]), index_col=0, dtype=TM_PLAYER_DATA_COLS_DTYPE_DICT
        )
        df2[TM_PLAYER_DATA_DATE_JOINED_COL_KEY] = df2[TM_PLAYER_DATA_DATE_JOINED_COL_KEY].fillna("")
        overlap = set.intersection(set(df1.index), set(df2.index))
        if len(overlap) > 0:
            for player_index in overlap:
                player1 = df1.loc[player_index]
                player2 = df2.loc[player_index]
                join_dates = [
                    d
                    for d in [
                        player1[TM_PLAYER_DATA_DATE_JOINED_COL_KEY],
                        player2[TM_PLAYER_DATA_DATE_JOINED_COL_KEY],
                    ]
                    if d < date
                ]
                joined = max(join_dates)
                if player1[TM_PLAYER_DATA_DATE_JOINED_COL_KEY] == joined:
                    df2 = df2.loc[df2.index != player_index]
                else:
                    df1 = df1.loc[df1.index != player_index]
        res_df = pd.concat([df1, df2])
        return res_df.loc[res_df[TM_PLAYER_DATA_MARKET_VALUE_COL_KEY] > 0]
    elif len(teams) == 1:
        res_df = pd.read_csv(os.path.join(season_data_path, team_files[0]), index_col=0)
        return res_df.loc[res_df[TM_PLAYER_DATA_MARKET_VALUE_COL_KEY] > 0]
    else:
        return pd.DataFrame(data=[], columns=TM_PLAYER_DATA_COLUMNS)


def preprocess_entities(entities_input) -> List[str]:
    if pd.isna(entities_input):
        return []
    entities_str = re.sub("[&+<>/]", ";", str(entities_input))
    entities_str = re.sub(r"[^\'\"\w\s;-@]", "", entities_str)
    entities_str = entities_str.replace(" and ", ";").replace(" or ", ";").replace(" vs ", ";")
    entities = entities_str.split(";")
    return [e.strip() for e in entities if len(e) > 0 and not e.isnumeric()]


def get_name_parts(long_name) -> Tuple[str, str]:
    name_parts = long_name.split(" ")
    short_name = " ".join(name_parts[1:]) if len(name_parts) > 1 else long_name
    initials = ""
    for part in name_parts:
        if "-" in part:
            sub_parts = part.split("-")
            initials += "".join(p[0] for p in sub_parts)
        else:
            initials += part[0]
    return short_name, initials


def match_twitter_handle(handle, player_pool) -> Tuple[str, str]:
    handle = handle[1:].lower()
    first_name_matches = []
    last_name_matches = []
    match_ids = []

    for i, p in player_pool.iterrows():
        long_name = remove_accents(p[TM_PLAYER_DATA_NAME_COL_KEY])
        name_parts = long_name.split(" ")
        first_name = name_parts[0]
        last_name = " ".join(name_parts[1:]) if len(name_parts) > 1 else first_name

        # if last name is very short, we would get many false positives
        if len(last_name) < 4:
            last_name = long_name

        first_name = first_name.lower().replace(" ", "_").replace("-", "_")
        last_name = last_name.lower().replace(" ", "_").replace("-", "_")

        if last_name in handle:
            last_name_matches.append(long_name)
            match_ids.append(i)
        else:
            last_name = last_name.replace("_", "")
            if last_name in handle:
                last_name_matches.append(long_name)
                match_ids.append(i)

        if first_name in handle:
            first_name_matches.append(long_name)
        else:
            first_name = first_name.replace("_", "")
            if first_name in handle:
                first_name_matches.append(long_name)

    # first name matches tend to include too many false positives, so only consider last name matches,
    # and if this yields many options, opt for full name matches if possible
    if len(last_name_matches) > 1:
        full_matches = [(m, i) for (m, i) in zip(last_name_matches, match_ids) if m in first_name_matches]
        if len(full_matches) == 1:
            return full_matches[0][0], str(full_matches[0][1])

    return MULTIPLE_MATCHES_SEP.join(last_name_matches), MULTIPLE_MATCHES_SEP.join([str(i) for i in match_ids])


def match_noun_or_entity(candidate, entities, player_pool) -> Tuple[str, str]:
    matched_names = []
    match_ids = []
    for i, p in player_pool.iterrows():
        long_name = remove_accents(p[TM_PLAYER_DATA_NAME_COL_KEY])
        short_name, initials = get_name_parts(long_name)
        if (
            fuzz.token_set_ratio(candidate.title(), short_name.title()) > 90
            or (
                len(candidate) > 5
                and len(short_name) > 5
                and fuzz.token_set_ratio(candidate.title(), short_name.title()) > 80
            )
            or fuzz.token_set_ratio(candidate.title(), long_name.title()) > 80
            or (len(candidate) > 3 and candidate in entities and short_name.lower().startswith(candidate.lower()))
        ):
            matched_names.append(long_name)
            match_ids.append(i)
        elif len(initials) > 2 and initials.lower() == candidate.lower():
            matched_names.append(long_name)
            match_ids.append(i)

    # if there are multiple potential matches, but only one has perfect similarity, we consider this perfect match
    if len(matched_names) > 1:
        true_matches = [
            (i, name)
            for i, name in zip(match_ids, matched_names)
            if fuzz.token_set_ratio(candidate.title(), name.title()) == 100
        ]
        if len(true_matches) == 1:
            return true_matches[0][1], true_matches[0][0]

    return MULTIPLE_MATCHES_SEP.join(matched_names), MULTIPLE_MATCHES_SEP.join([str(i) for i in match_ids])


def match_player_names(row) -> Tuple[str, str, str, str, str]:

    entities = preprocess_entities(row[NAMED_ENTITIES_COLUMN_KEY])
    nouns_str = row[NOUNS_COLUMN_KEY]
    nouns = nouns_str.split(";") if not pd.isna(nouns_str) else ""

    nouns_list = []
    for n in nouns:
        if not any([fuzz.token_set_ratio(n, e) == 100 for e in entities]):
            nouns_list.append(n)

    season, club_1, club_2, date = (
        row[SEASON_COL_KEY],
        row[HOME_TEAM_COL_KEY],
        row[AWAY_TEAM_COL_KEY],
        row[DATE_COL_KEY],
    )

    player_pool = get_player_pool(club_1, club_2, season=season, date=row[DATE_COL_KEY])

    candidates = list(set(entities + nouns_list))
    matched_player_names = []
    matched_player_ids = []
    matched_candidates = []

    twitter_acc_ct = len([c for c in candidates if c.startswith("@")])

    for candidate in candidates:

        # often times, nouns/entities just correspond to club names,
        # and colloquial use of Jesus may lead to false positives
        if not (
            fuzz.token_set_ratio(candidate.title(), club_1) >= 75
            or fuzz.token_set_ratio(candidate.title(), club_2) >= 75
            or candidate.title() in ["Jesus Christ", "Christ"]
        ):

            # twitter account handles should be matched differently from regular strings
            # if more than three such handles are present in a tweet, we skip analyzing those,
            # since these tweets are unlikely to refer to players and just produce false positives by chance
            if candidate.startswith("@") and twitter_acc_ct < 4:
                matched_player_str, matched_id_str = match_twitter_handle(candidate, player_pool)
            else:
                matched_player_str, matched_id_str = match_noun_or_entity(candidate, entities, player_pool)
        else:
            matched_player_str, matched_id_str = "", ""
        if len(matched_player_str) > 0:
            matched_player_names.append(matched_player_str)
            matched_player_ids.append(matched_id_str)
            matched_candidates.append(candidate)

    club_ids = []
    for id_str in matched_player_ids:
        player_ids = str(id_str).split("/")
        club_ids.append(
            "/".join([str(player_pool.loc[int(tm_id), TM_PLAYER_DATA_CLUB_ID_COL_KEY]) for tm_id in player_ids])
        )

    return (
        MATCHING_CANDIDATES_SEP.join(candidates),
        MATCHING_CANDIDATES_SEP.join(matched_candidates),
        MATCHING_CANDIDATES_SEP.join(matched_player_names),
        MATCHING_CANDIDATES_SEP.join([str(i) for i in matched_player_ids]),
        MATCHING_CANDIDATES_SEP.join(club_ids),
    )


def get_unique_ids(id_str) -> str:
    ids = id_str.split(";")
    unique_ids = list(set(ids))
    return ";".join(unique_ids)


def get_player_information_from_tm_data(player_id, team, season) -> List:
    team_file = get_tm_team_csv_file_name(team)
    season_data_dir = get_transfermarkt_season_dir(season)
    player_df = pd.read_csv(os.path.join(season_data_dir, team_file), index_col=0)
    return [player_id] + list(player_df.loc[player_id])


def run_player_name_matching(dataset: DATASET, n_jobs: int, overwrite: bool = False):

    matching_results_file_path = os.path.join(
        get_processing_dir_path(dataset, step=2), MATCHING_FULL_RESULTS_FILE_NAME
    )
    if not overwrite and os.path.isfile(matching_results_file_path):
        return

    print("Read POS/NER data")
    curr_df = pd.read_csv(get_processing_file_path(dataset, step=1), index_col=0)

    # perform player name matching
    print("Match player names with nouns and entities")
    pool = mp.Pool(processes=n_jobs)
    matches = pool.map(match_player_names, [row for _, row in curr_df.iterrows()])

    # build dataframe of full matching results and save it to csv
    print("Save full matching results to CSV")
    matches_df = pd.DataFrame(data=matches, columns=MATCHING_RESULTS_DATA_COLUMNS, index=curr_df.index)
    matches_df = curr_df.join(matches_df)
    matches_df.to_csv(
        matching_results_file_path,
        index=True,
        quoting=csv.QUOTE_NONNUMERIC,
    )

    print("Reduce data to only those instances that have been matched")
    # remove data with no matches
    res_df = matches_df.loc[
        (matches_df[MATCHED_PLAYER_IDS_COLUMN_KEY] != "")
        & (~matches_df[MATCHED_PLAYER_IDS_COLUMN_KEY].str.contains("/"))
    ].copy()

    # remove duplicate player/club IDs from results
    res_df[TM_PLAYER_DATA_ID_COL_KEY] = [
        get_unique_ids(id_str) for id_str in res_df.loc[:, MATCHED_PLAYER_IDS_COLUMN_KEY]
    ]
    res_df[TM_PLAYER_DATA_CLUB_ID_COL_KEY] = [
        get_unique_ids(id_str) for id_str in res_df.loc[:, MATCHED_PLAYERS_CLUB_IDS_COLUMN_KEY]
    ]

    print("Save resulting data to CSV")
    # save intermediate results with multiple players
    res_df.to_csv(
        os.path.join(get_processing_dir_path(dataset, step=2), MATCHING_REDUCED_RESULTS_FILE_NAME),
        index=True,
        quoting=csv.QUOTE_NONNUMERIC,
    )


# build data for later analysis, in which only one player is mentioned in a post
def build_analysis_data_from_matching_results(dataset: DATASET, n_jobs: int, overwrite: bool = False):

    analysis_data_file_path = get_processing_file_path(dataset, step=2)
    if not overwrite and os.path.isfile(analysis_data_file_path):
        return

    res_df = pd.read_csv(
        os.path.join(get_processing_dir_path(dataset, step=2), MATCHING_REDUCED_RESULTS_FILE_NAME),
        index_col=0,
        dtype=MATCHING_RESULTS_DATA_COLS_DTYPE_DICT,
    )

    # reduce to comments in which only one player has been mentioned
    print("Reduce data to comments in which only one player was matched")
    res_df = res_df.loc[~res_df[TM_PLAYER_DATA_ID_COL_KEY].str.contains(";")]

    df_teams = pd.read_csv(os.path.join(TRANSFERMARKT_DATA_PATH, TRANSFERMARKT_TEAM_INDEX_CSV_FILE_NAME), index_col=0)
    team_id_dict = {i: str(row.iloc[0]) for i, row in df_teams.iterrows()}

    print("Merge with player data")
    pool = mp.Pool(processes=n_jobs)
    player_data = pool.starmap(
        get_player_information_from_tm_data,
        [
            (
                int(row[TM_PLAYER_DATA_ID_COL_KEY]),
                team_id_dict[int(row[TM_PLAYER_DATA_CLUB_ID_COL_KEY])],
                row[SEASON_COL_KEY],
            )
            for _, row in res_df.iterrows()
        ],
    )

    print("Save resulting data to CSV")
    player_df = pd.DataFrame(data=player_data, index=res_df.index, columns=TM_PLAYER_DATA_COLUMNS)
    res_df = pd.merge(res_df[BASE_COLS], player_df, left_index=True, right_index=True)
    res_df = res_df.astype(dtype=MATCHED_PLAYER_DATA_COLS_DTYPE_DICT)

    res_df.to_csv(analysis_data_file_path, index=True, quoting=csv.QUOTE_NONNUMERIC)


# ----------------------------------------------------------------------------------------------------------------------
# STEP 3: ASSIGN INITIAL SUPERSENSES
# ----------------------------------------------------------------------------------------------------------------------


def assign_supersenses(dataset: DATASET, overwrite: bool = False):
    matching_results_file_path = os.path.join(
        get_processing_dir_path(dataset, step=3), SUPERSENSE_MATCHING_INITIAL_RESULTS_FILE_NAME
    )
    if not overwrite and os.path.isfile(matching_results_file_path):
        return

    supersense_df = pd.read_csv(os.path.join(SUPERSENSES_PATH, SUPERSENSE_CSV_FILE_NAME))
    supersense_terms = supersense_df[SUPERSENSE_DATA_WORD_COLUMN_KEY].values

    amb_terms_df = pd.read_csv(os.path.join(SUPERSENSES_PATH, AMBIGUOUS_TERMS_CSV_FILE_NAME))
    amb_terms = amb_terms_df[AMBIGUOUS_TERMS_WORD_COLUMN_KEY].values

    res_df = pd.read_csv(get_processing_file_path(dataset, step=2), index_col=0)
    res_df[MATCHED_SUPERSENSE_TERMS_COL_KEY] = ""
    res_df[MATCHED_AMBIGUOUS_TERMS_COL_KEY] = ""

    for index, row in res_df.iterrows():  # Iterate over the rows of the dataframe
        comment = preprocess_comment(str(row[COMMENT_COL_KEY]))
        comment = NLP_MODULE(str(comment))
        candidate_terms = [token.text.lower() for token in comment]
        matched_terms = []
        ambiguous_terms = []
        for t in candidate_terms:
            if t in supersense_terms:
                matched_terms.append(t)
                if t in amb_terms:
                    ambiguous_terms.append(t)

        res_df.loc[index, MATCHED_SUPERSENSE_TERMS_COL_KEY] = ";".join(matched_terms)
        res_df.loc[index, MATCHED_AMBIGUOUS_TERMS_COL_KEY] = ";".join(ambiguous_terms)

    res_df.to_csv(matching_results_file_path, index=True, quoting=csv.QUOTE_NONNUMERIC)


# ----------------------------------------------------------------------------------------------------------------------
# STEP 4: ADD SENTIMENT SCORES
# ----------------------------------------------------------------------------------------------------------------------


def get_sentiment(comment, analyzer):
    """
    Identifies sentiment of a comment using VADER.

    """
    sentiment_dict = analyzer.polarity_scores(comment)

    return sentiment_dict["compound"]


def assign_sentiment(dataset: DATASET, overwrite: bool = False):

    comments_df = pd.read_csv(get_processing_file_path(dataset, step=3), index_col=0)

    sentiment_results_file_path = os.path.join(
        get_processing_dir_path(dataset, step=4), SENTIMENT_ANNOTATED_CSV_FILE_NAME
    )
    if os.path.isfile(sentiment_results_file_path) and not overwrite:
        return

    print("Assign sentiment scores to comments")
    analyzer = SentimentIntensityAnalyzer()
    sentiments = [
        (
            i,
            row[COMMENT_COL_KEY],
            get_sentiment(preprocess_comment(str(row[COMMENT_COL_KEY])), analyzer),
        )
        for i, row in comments_df.iterrows()
    ]
    res_df = pd.DataFrame(sentiments, columns=[ID_COL_KEY, COMMENT_COL_KEY, SENTIMENT_SCORE_COL_KEY]).set_index(
        ID_COL_KEY
    )

    res_df.to_csv(sentiment_results_file_path, index=True, quoting=csv.QUOTE_NONNUMERIC)


if __name__ == "__main__":
    args = parse_args()
    dataset_name = args.dataset
    b_overwrite = args.overwrite
    if 0 in args.steps:
        preprocess_data(dataset=dataset_name, overwrite=b_overwrite)
    if 1 in args.steps:
        noun_and_named_entity_recognition(dataset=dataset_name, n_jobs=args.n_jobs, overwrite=b_overwrite)
    if 2 in args.steps:
        run_player_name_matching(dataset=dataset_name, n_jobs=args.n_jobs, overwrite=b_overwrite)
        build_analysis_data_from_matching_results(dataset=dataset_name, n_jobs=args.n_jobs, overwrite=b_overwrite)
    if 3 in args.steps:
        assign_supersenses(dataset=dataset_name, overwrite=b_overwrite)
    if 4 in args.steps:
        assign_sentiment(dataset=dataset_name, overwrite=b_overwrite)
