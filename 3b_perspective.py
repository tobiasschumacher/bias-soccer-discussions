import argparse
import csv
import os.path
import time
from typing import List

import numpy as np
from googleapiclient import discovery
from googleapiclient.errors import HttpError

from config import *
from processing_helpers import get_processing_dir_path, get_processing_file_path, preprocess_comment


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--dataset", choices=DATASET_LIST, required=True, help="Dataset to process.")
    parser.add_argument("--api_key_path", required=True, help="Path to CSV file containing Perspective API key.")
    parser.add_argument("--overwrite", action="store_true", help="Whether to overwrite existing data.")
    return parser.parse_args()


def get_requested_attributes() -> Dict[str, Dict]:
    return {attribute: {} for attribute in PERSPECTIVE_SCORES_COLS}


def get_api_key(api_key_file_path: str) -> str:
    if not os.path.isfile(api_key_file_path):
        raise FileNotFoundError(
            f"Perspective API key file not found at {api_key_file_path}. "
            f"Expected one API key in first row of CSV."
        )
    return str(pd.read_csv(api_key_file_path, header=None).iloc[0, 0]).strip()


def get_service(api_key: str):
    return discovery.build(
        "commentanalyzer",
        "v1alpha1",
        discoveryServiceUrl="https://commentanalyzer.googleapis.com/$discovery/rest?version=v1alpha1",
        static_discovery=False,
        developerKey=api_key,
    )


def parse_summary_scores(response) -> Dict[str, float]:
    scores = response["attributeScores"]
    return {score_name: float(scores[score_name]["summaryScore"]["value"]) for score_name in scores}


def get_default_scores(value) -> Dict[str, float]:
    return {attribute: value for attribute in PERSPECTIVE_SCORES_COLS}


def get_toxicity_score(
    comment: str,
    service,
    requested_attributes: Dict[str, Dict],
    languages: List[str],
    max_retries: int = 3,
    retry_sleep_sec: int = 60,
):
    analyze_request = {
        "comment": {"text": comment},
        "languages": languages,
        "requestedAttributes": requested_attributes,
    }

    retries = 0
    while retries < max_retries:
        try:
            response = service.comments().analyze(body=analyze_request).execute()
            return parse_summary_scores(response)
        except HttpError as e:
            status = getattr(e.resp, "status", None)
            if status == 400:
                return get_default_scores(-1.0)
            retries += 1
            if retries >= max_retries:
                return get_default_scores(np.nan)
            time.sleep(retry_sleep_sec)
        except Exception:
            retries += 1
            if retries >= max_retries:
                return get_default_scores(np.nan)
            time.sleep(retry_sleep_sec)

    return get_default_scores(np.nan)


def assign_toxicity(dataset: DATASET, api_key_path: str, overwrite: bool = False):
    comments_df = pd.read_csv(get_processing_file_path(dataset, step=3), index_col=0)
    toxicity_results_file_path = os.path.join(
        get_processing_dir_path(dataset, step=4), TOXICITY_ANNOTATED_CSV_FILE_NAME
    )
    if os.path.isfile(toxicity_results_file_path) and not overwrite:
        return

    print("Assign Perspective toxicity scores to comments")
    api_key = get_api_key(api_key_path)
    service = get_service(api_key)
    requested_attributes = get_requested_attributes()
    languages = ["en"]

    score_list = []
    num_comments = len(comments_df)
    for idx, (_, row) in enumerate(comments_df.iterrows(), start=1):
        if idx % 500 == 0 or idx == num_comments:
            print(f"Processed {idx}/{num_comments} comments")
        comment = preprocess_comment(str(row[COMMENT_COL_KEY]))
        score_dict = get_toxicity_score(
            comment=comment,
            service=service,
            requested_attributes=requested_attributes,
            languages=languages,
        )
        score_list.append(score_dict)
        time.sleep(1)

    scores_df = pd.DataFrame(score_list, index=comments_df.index).reindex(columns=PERSPECTIVE_SCORES_COLS)
    res_df = comments_df.join(scores_df)
    res_df.to_csv(toxicity_results_file_path, index=True, quoting=csv.QUOTE_NONNUMERIC)


if __name__ == "__main__":
    args = parse_args()
    assign_toxicity(dataset=args.dataset, api_key_path=args.api_key_path, overwrite=args.overwrite)
