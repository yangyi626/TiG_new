# OpenDota TiG-style Data v1

## Goal

This dataset is a fast public-data substitute for reproducing the TiG-style macro decision pipeline before scaling to larger data or adding OPD.

## Frozen OpenDota Matches

Source:

```text
OpenDota API /api/proMatches
OpenDota API /api/matches/{match_id}
```

Frozen directory:

```text
/j02054/workspace/yangyi/TiG_new/data_opendota/opendota_pro_200
```

Files:

```text
candidate_matches.jsonl
manifest.jsonl
failed.jsonl
summary.json
raw_matches/*.json
splits/train.jsonl
splits/test.jsonl
```

Split:

```text
train: 160 matches
test:   40 matches
```

## TiG-style Samples

Output directory:

```text
/j02054/workspace/yangyi/TiG_new/data_tig/opendota_pro_200_tig_v1
```

Files:

```text
sft_train.jsonl
sft_test.jsonl
build_summary.json
```

Sample rule:

```text
perspective: Radiant and Dire are both used
decision interval: every 60 seconds
start time: 300 seconds
future window for label: 120 seconds
history window in prompt: 180 seconds
```

Actions:

```text
Team Fight
Push Tower
Defend Tower
Roshan
Farm
```

Label priority:

```text
1. Roshan in the future window -> Roshan
2. Enemy building destroyed -> Push Tower
3. Own building lost -> Defend Tower
4. Teamfight with at least 2 deaths -> Team Fight
5. Otherwise -> Farm
```

Prompt leakage guard:

```text
The prompt uses only current and historical state.
future_summary and label_evidence are stored outside the prompt for analysis/OPD.
```

## Current Counts

```text
total samples: 10982
train samples: 8818
test samples: 2164
```

Total action counts:

```text
Defend Tower: 2159
Farm:         2954
Push Tower:   2881
Roshan:        826
Team Fight:   2162
```
