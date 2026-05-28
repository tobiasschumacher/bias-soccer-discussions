## Racial Biases in Social Media Discussions About Soccer Players

This is the companion repository to our [ICWSM paper](https://ojs.aaai.org/index.php/ICWSM/article/view/42736), which contains the code used in our experiment to collect and process our datasets and analyze the corresponding results. 
In case you use this repository or our results for your research, we would appreciate if you cited our work:
```
@inproceedings{schumacher_racial_2026,
  title = {Racial Biases in Social Media Discussions About Soccer Players},
  booktitle = {Proceedings of the 20th International {AAAI} Conference on Web and Social Media},
  author = {Schumacher, Tobias and Sen, Indira and Doda, Esi and Wagner, Claudia},
  year = 2026,
  month = may,
  pages = {2022--2044},
  address = {Los Angeles, CA, United States},
  issn = {2334-0770},
  doi = {10.1609/icwsm.v20i1.42736},
  copyright = {Copyright (c) 2026 Association for the Advancement of Artificial Intelligence},
  langid = {english}
}
```
In the following, we briefly describe the repository structure and and the corresponding workflow used to produce our results.

### 1 Config, helper and environment files

* ```config.py``` contains numerous global variables regarding directory and file names, as well as column identifiers and other related variable names for the main datasets under study. We used this central approach to make sure that all data was processed in a standardized way, even if data was collected from multiple sources.
* ```processing_helpers.py``` contains several functions that are used in several of the data processing scripts and notebooks.
* Finally, ```environment.yml``` can be used to create a Python environment in which all packages necessary to reproduce our experiments are installed.

### 2 Data Files

All data files are stored in subdirectories of the ```data``` directory.

* Reddit and Twitter Data is stored in corresponding subdirectories  ```data/reddit/```and ```data/twitter/```. In our workflow, the scraped data wass saved into subdirectories called ```data/{DATASET}/collected/```, and then all data created in the processing stages are saved into subdirectories of ```data/{DATASET}/processed/```. Corresponding directory names are also specified in ```config.py```. **NOTE:** This data is NOT included in the repository, but you can find samples of the full datasets under ```data/{DATASET}/sample.csv```. The full data is currently being archived, we will provide more information about it soon.

* All player metadata is stored in ```data/player_metadata/```. For each of the platforms that we collected data from, i.e., Transfermarkt.com, Soccer Wiki, and WhoScored, we saved the collected data into corresponding subdirectories. Merged player data, which we later use for the regression, is stored into ```data/player_metadata/merged/```.

* ```data/misc``` contains additional datasets used for data processing, such as our dictionary of terms relating to physical, mental or technical abilities/attributes of players, helper files for data scraping, or dictonaries mapping countries to continents.

### 3 Processing and Analysis

All remaining files are notebooks and scripts used for processing and analysis of our data. The main scripts/notebooks are numbered, indicating the order at which they should be run to reproduce our experiments. We briefly provide more information on these notebooks and scripts in order of the corresponding numeration.

1. ```1a_social_media_data_collect_reddit.ipynb``` and ```1b_social_media_data_collect_twitter.ipynb``` contain the code that was used to collect the social media comment data. **NOTE:** These datasets were collected over three years ago, when both platforms still provided open APIs for that purpose, and the code will **NOT** work anymore. We only chose to inclde these notebooks for transparency reasons.

2. These notebooks regard the metadata collection. Data has been collected in early 2025, and the scraping mechanics, which heavily rely on identifying specific html selectors in the web sourcecodes, only work as long as the corresponding platforms do not change their design. 

3. ```3_process_comments_data.py``` is the main script to preprocess and clean the collected social media data, perform noun and named entity recognition, match player names in comments, and match terms relating to physical, technical and mental attributes of players. It is designed as a Python script rather than a notebook so that it is easier to be run on compute servers, as some of the preprocessing steps are computationally expensive. It can be run via  
``` python -m 3_process_comments_data -d {DATASET} ```

4. In ```4a_player_data_processing_triangulate_perceived_race.ipynb```, we perform the triangulation of the perceived race of players. This script requires that repository and models from the FairFace paper are pulled/downloaded, we provide the corresponding instruction in the notebook. In ``` 4b_player_data_processing_build_full_metadata.ipynb```, we finally merge all player metadata from different sources, including the triangulated race attribute, into ```data/player_metadata/merged/merged_player_data_full.csv```.

5. ```5_build_regression_data.ipynb``` merges player and social media, and conducts additional processing steps to prepare the data for our regression analyses.

6. Notebook ```6a_regression_analysis.ipynb``` reproduces the regression analyses used in our paper, whereas notebook ```6b_matching_analysis.ipynb``` illustrates our matching analysis.






