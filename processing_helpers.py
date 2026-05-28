# general imports
import re

import unidecode

from config import *


# STRING PREPROCESSING FUNCTIONS FOR COMMENTS, PLAYERS, CLUBS


def remove_accents(accented_string: str) -> str:
    """
    A function that transliterates any unicode string into the closest possible representation in ascii text
    """
    unidecode.unidecode(accented_string)
    return unidecode.unidecode(accented_string)


def preprocess_comment(comment: str) -> str:
    """
    A function that preprocesses string comments by  transliterating unicode string into ascii text, removing redundant
    whitespaces, removing urls, and replacing semicolons with commas.
    """
    comment = remove_accents(comment)
    comment = re.sub(r"http\S+", "", comment)
    comment = re.sub(r"[^\x00-\x7F]+", " ", comment)
    comment = comment.replace(";", ",")
    return comment.strip()


def preprocess_club(name: str) -> str:
    """
    Preprocess the club's name.

    """

    # remove non-characters, redundant whitespaces
    name = str(name)
    name = remove_accents(name)
    name = re.sub(r"[^\w\s]", "", name)
    name = " ".join(name.split())

    # remove reddit header artifacts
    name = name.replace("Pre", "")  # .replace('-','').replace('•','').replace('\xa0','').replace('(','')
    # name = name.replace(')','').replace('—','')
    name = (
        name.replace("Matchday 1", "")
        .replace("Matchday 2", "")
        .replace("Matchday 4", "")
        .replace("Quarter finals", "")
        .replace("Semifinals", "")
    )
    name = name.replace("Round of 16", "").replace("1st Leg", "").replace("2nd Leg", "").replace("second Leg", "")
    name = name.replace("Ro16", "").replace("22", "")
    name = name.replace("Post", "")
    name = name.replace("Semifinal", "")
    name = name.replace("Second Leg", "").strip()

    if name.isupper():
        name = name.title()

    # remove abbreviations
    name = name.replace("AFC", "")
    name = name.replace("FC", "")
    name = name.replace("FK", "")
    name = name.replace("AS", "")
    name = name.replace("RB", "")
    name = name.replace("CF", "")
    name = name.replace("TSG", "")
    name = name.replace("PSV", "")
    name = name.replace("iconclockbig", "")

    name = " ".join([part for part in name.split(" ") if not part.isnumeric()])

    # fix club names

    # British lower tier clubs
    if "Birmingham" in name:
        name = "Birmingham City"
    if "Blackburn" in name:
        name = "Blackburn Rovers"
    if "Bolton" in name:
        name = "Bolton Wanderers"
    if "Cheltenham" in name:
        name = "Cheltenham Town"
    if "Coventry" in name:
        name = "Coventry City"
    if "Crawley" in name:
        name = "Crawley Town"
    if "Derby" in name:
        name = "Derby County"
    if "Doncaster" in name:
        name = "Doncaster Rovers"
    if "Exeter" in name:
        name = "Exeter City"
    if "Fleetwood" in name:
        name = "Fleetwood Town"
    if "Grimsby" in name:
        name = "Grimsby Town"
    if "Hull" in name:
        name = "Hull City"
    if "Ipswich" in name:
        name = "Ipswich Town"
    if "Luton" in name:
        name = "Luton Town"
    if "Dons" in name:
        name = "Milton Keynes Dons"
    if "Newport" in name:
        name = "Newport County"
    if "Oldham" in name:
        name = "Oldham Athletic"
    if name == "Oxford":
        name = "Oxford United"
    if "Peterborough" in name:
        name = "Peterborough United"
    if "Plymouth" in name:
        name = "Plymouth Argyle"
    if "North End" in name or name == "ston":
        name = "Preston North End"
    if "Notts" in name:
        name = "Notts County"
    if "Rotherham" in name:
        name = "Rotherham United"
    if "Shewsbury" in name or "Shrewsbury" in name:
        name = "Shrewsbury Town"
    if "Tranmere" in name:
        name = "Tranmere Rovers"
    if "United of Manchester" in name:
        name = "FC United of Manchester"
    if "Wycombe" in name:
        name = "Wycombe Wanderers"
    if "Yeovil" in name:
        name = "Yeovil Town"

    # CL clubs
    if "Ajax" in name:
        name = "Ajax Amsterdam"
    if "Apoel" in name:
        name = "APOEL Nicosia"
    if "Bayern" in name:
        name = "Bayern Munich"
    if "Crvena" in name:
        name = "Red Star Belgrade"
    if "Dortmund" in name:
        name = "Borussia Dortmund"
    if "Feyenoord" in name:
        name = "Feyenoord"
    if "Genk" in name:
        name = "Genk"
    if "Inter" in name:
        name = "Inter Milan"
    if "Leipzig" in name or "Leizpig" in name:
        name = "Leipzig"
    if "Lyon" in name:
        name = "Olympique Lyon"
    if "Marseille" in name:
        name = "Olympique Marseille"
    if "Monchengladbach" in name or "MGladbach" in name:
        name = "Borussia Monchengladbach"
    if "Olympiacos" in name:
        name = "Olympiakos"
    if "germain" in name.lower():
        name = "Paris Saint Germain"
    if "Rennes" in name:
        name = "Stade Rennais"
    if "Salzburg" in name:
        name = "Salzburg"
    if "Young Boys" in name:
        name = "Young Boys"

    # PL clubs
    if "Bournemouth" in name:
        name = "Bournemouth"
    if "Brighton" in name:
        name = "Brighton & Hove Albion"
    if "Cardiff" in name:
        name = "Cardiff City"
    if "Chelsea" in name:
        name = "Chelsea"
    if "Huddersfield" in name:
        name = "Huddersfield Town"
    if "Leeds" in name:
        name = "Leeds United"
    if "Leicester" in name:
        name = "Leicester City"
    if "Liverpool" in name:
        name = "Liverpool"
    if "Norwish" in name or "Norwich" in name:
        name = "Norwich City"
    if "Newcastle" in name:
        name = "Newcastle United"
    if name.lower() == "qpr":
        name = "Queens Park Rangers"
    if "Stoke" in name:
        name = "Stoke City"
    if "Swansea" in name:
        name = "Swansea City"
    if "Hotspur" in name or "Tottenham" in name:
        name = "Tottenham Hotspur"
    if "Westham" in name or "West Ham" in name:
        name = "West Ham United"
    if "Wigan" in name:
        name = "Wigan Athletic"
    if "Wolves" in name:
        name = "Wolverhampton Wanderers"

    return name.strip()


# DATA LOADERS


def get_comments_data(dataset: DATASET, competition: COMPETITION):
    competition_str = competition.replace("English ", "").lower().replace(" ", "_")
    data_dir = os.path.join(DATA_PATH_DICT[dataset][COLLECTED_DATA_DIR_NAME], competition_str)
    csv_list = os.listdir(data_dir)
    if len(csv_list) == 1:
        return pd.read_csv(os.path.join(data_dir, csv_list[0]), low_memory=False, lineterminator="\n")
    else:
        dataframes = [pd.read_csv(os.path.join(data_dir, f), low_memory=False, lineterminator="\n") for f in csv_list]

    return pd.concat(dataframes, ignore_index=True)


def get_transfermarkt_season_dir(season: SEASON) -> str:
    if not os.path.isdir(TRANSFERMARKT_DATA_PATH):
        os.mkdir(TRANSFERMARKT_DATA_PATH)
    season_dir = os.path.join(TRANSFERMARKT_DATA_PATH, season.replace("/", "_"))

    if not os.path.isdir(season_dir):
        os.mkdir(season_dir)
    return season_dir


def get_tm_teams_per_season_csv_path(season: SEASON) -> str:
    return os.path.join(get_transfermarkt_season_dir(season), TRANSFERMARKT_TEAMS_PER_SEASON_CSV_FILE_NAME)


def get_tm_team_csv_file_name(team) -> str:
    return f"{team.lower().replace('& ', '').replace(' ', '_')}.csv"


def get_processing_dir_path(dataset: DATASET, step: int) -> str:
    processed_data_dir = DATA_PATH_DICT[dataset][PROCESSED_DATA_DIR_NAME]
    if not os.path.isdir(processed_data_dir):
        os.mkdir(processed_data_dir)
    res_dir = os.path.join(processed_data_dir, PROCESSING_DIR_DICT[step])
    if not os.path.isdir(res_dir):
        os.mkdir(res_dir)
    return res_dir


def get_processing_file_path(dataset: DATASET, step: int) -> str:
    res_dir = get_processing_dir_path(dataset, step)
    return os.path.join(res_dir, CSV_FILE_NAME)
