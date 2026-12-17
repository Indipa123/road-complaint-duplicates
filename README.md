# Multilingual duplicate detection and spatial priority ranking for citizen road infrastructure complaints

Final-year computing research · NIBM / Coventry University

This command-line prototype identifies reports that may describe the same road fault. It compares nearby complaints in Sinhala, Tamil and English, then lists groups with the most reports first. Report count measures how often a problem was reported. It cannot establish how dangerous the fault is.

## Run the sample

Use Python 3.12 from the repository root. The first run downloads the [LaBSE model](https://huggingface.co/sentence-transformers/LaBSE) (about 1.8 GB).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python detect_duplicates2.py --csv demo.csv --device cpu
```

On Windows, use `.venv\Scripts\activate` to activate the environment. To compare two sentences interactively, run `python try_similarity.py compare --device cpu`. The separate `test_codemix.py` pilot explores mixed-language wording.

## What to look for

[demo.csv](demo.csv) contains six synthetic reports. The first four describe a pothole near a school. Report 5 repeats the English wording farther away. Report 6 repeats it a month later.

The CPU run reduced 15 possible comparisons to six. With the default similarity threshold of 0.80, it produced these links.

| Report IDs | Languages | Cosine similarity |
| --- | --- | ---: |
| 1 and 2 | English and English | 1.000 |
| 3 and 4 | Sinhala and Tamil | 0.955 |

The prototype split the four nearby reports into two groups. This illustrates a missed cross-language connection. These examples are a functional check and cannot establish accuracy.

Each run writes three files under `results/` in the working directory.

- `duplicate_pairs.csv` lists matches, text, similarity, distance and elapsed days.
- `problem_groups.csv` lists connected reports by descending group size.
- `run_stats.json` records comparison counts, matches and timings.

## Method and limits

1. Find reports in the same or adjacent 0.001° grid cells, within the same category group and seven days of each other.
2. Encode complaint text and any supplied address with LaBSE. Compare normalized vectors using cosine similarity.
3. Join qualifying pairs into connected groups. Review the pair explanations before treating a group as one fault.

This early research version uses a grid approximation. Chains of matches can span a wide area, and category filtering can miss reports with different labels. A strict spatial width limit, officer review workflow and final evaluation remain open research tasks.

## Data and attribution

The public example uses synthetic complaints. Research datasets, participant records, consent forms and dissertation drafts are excluded. Keep private inputs and generated results outside version control.

Claude assisted with the original scripts. ChatGPT assisted with packaging, the sample, documentation, testing and handling missing addresses.
