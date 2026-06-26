# OpenDota TiG-style Data v2

## Goal

This dataset is a richer public-data approximation of the TiG macro-decision dataset. Compared with v1, it follows the original TiG data recipe more closely:

- a larger interpretable macro-action space,
- event-to-label backward filling,
- priority-based conflict resolution,
- primary plus optional secondary actions,
- richer game-state JSON,
- auditable label evidence stored outside the prompt.

The dataset remains fully derived from frozen OpenDota match JSON files.

## Source

Frozen OpenDota directory:

```text
/j02054/workspace/yangyi/TiG_new/data_opendota/opendota_pro_200
```

Source APIs:

```text
OpenDota API /api/proMatches
OpenDota API /api/matches/{match_id}
```

The same train/test match split from v1 is reused.

## Output

```text
/j02054/workspace/yangyi/TiG_new/data_tig/opendota_pro_200_tig_v2
```

Files:

```text
sft_train.jsonl
sft_test.jsonl
build_summary.json
```

Build command:

```bash
python scripts/04_build_tig_style_samples_v2.py \
  --dataset_dir data_opendota/opendota_pro_200 \
  --output_dir data_tig/opendota_pro_200_tig_v2 \
  --action_space configs/action_space_opendota_v2.yaml \
  --splits train,test \
  --sample_interval 30 \
  --future_window 120 \
  --history_window 180 \
  --delta_window 180 \
  --start_time 300 \
  --min_teamfight_deaths 2 \
  --max_secondary_actions 1
```

## Sampling

```text
perspective: Radiant and Dire are both used
start time: 300 seconds
decision interval: every 30 seconds
history window in prompt: previous 180 seconds
future event window for labels: 120 seconds
recent delta window for gold/xp/last-hit features: 180 seconds
```

Only current and historical state are included in the prompt. Future events are used for automatic label construction and are stored only in audit fields such as `future_summary`, `label_evidence`, and `all_label_candidates`.

## Action Space

```text
Roshan
Push Top Tower
Push Mid Tower
Push Bot Tower
Push Barracks
Push Ancient
Defend Top Tower
Defend Mid Tower
Defend Bot Tower
Defend Barracks
Defend Ancient
Team Fight
Pickoff
Vision
Rune
Farm
```

This action space expands v1's 5 labels into 16 macro actions. It uses only event types that can be reliably recovered from OpenDota parsed match data.

## Label Construction

### 1. Event Extraction

The script extracts candidate macro events from each match:

```text
objectives:
  Roshan kill
  tower kill by lane
  barracks kill
  Ancient kill

teamfights:
  fights with at least 2 total deaths

kills_log:
  isolated hero kills outside large teamfights -> Pickoff

obs_log / sen_log:
  observer and sentry placement -> Vision

obs_left_log / sen_left_log:
  ward removal / deward events -> Vision

runes_log:
  rune pickups -> Rune
```

### 2. Backward Filling

Each future event is propagated backward to cover the decision setup window, similar to TiG's relabeling idea.

```text
Roshan:              120 seconds
Push/Defend Barracks:120 seconds
Push/Defend Ancient: 120 seconds
Push/Defend Tower:    90 seconds
Team Fight:           75 seconds
Pickoff:              45 seconds
Vision:               30 seconds
Rune:                 30 seconds
```

For example, if Roshan is killed at `t=2588`, then sampled states from `t=2468` to `t=2588` can receive a Roshan candidate.

### 3. Priority Resolution

When multiple candidates cover the same sample time, the highest-priority action becomes `primary_action`.

```text
Defend Ancient: 100
Push Ancient:    98
Defend Barracks: 92
Push Barracks:   90
Roshan:          84
Team Fight:      78
Defend Mid Tower:72
Defend Top Tower:70
Defend Bot Tower:70
Push Mid Tower:  66
Push Top Tower:  64
Push Bot Tower:  64
Pickoff:         54
Vision:          42
Rune:            34
Farm:            10
```

The next distinct action, if present, is stored as an optional `secondary_actions` entry.

`Farm` is emitted only when no higher-priority event candidate covers the sample time.

### 4. Audit Fields

Each sample includes:

```text
primary_action
secondary_actions
gt_action
gt_actions
label_confidence
label_evidence
all_label_candidates
future_summary
```

`label_evidence`, `all_label_candidates`, and `future_summary` are for analysis/debugging and are not included in the prompt.

## Game State

The prompt-side `state` includes:

```text
match/time/phase
perspective team and enemy team
team and enemy hero ids
team gold/xp advantage
team/enemy hero snapshots
  hero id
  lane and lane role
  gold/xp/last hits
  recent gold/xp/last-hit deltas
  recent critical item pickups
  kills so far
  buybacks so far
building loss counts
team-relative building pressure
recent objectives
recent teamfights
recent team kills and enemy kills
recent vision events
recent rune events
```

This is richer than v1, whose state focused mainly on team advantage, objectives, and teamfights.

## Current Counts

```text
total samples: 21758
train samples: 17466
test samples:   4292
```

Primary action counts:

```text
Defend Ancient:       2
Defend Barracks:    855
Defend Bot Tower:   821
Defend Mid Tower:  1035
Defend Top Tower:   821
Farm:              1943
Pickoff:           2344
Push Ancient:         2
Push Barracks:      819
Push Bot Tower:     614
Push Mid Tower:     811
Push Top Tower:     610
Roshan:             765
Rune:               684
Team Fight:        5901
Vision:            3731
```

Secondary action counts:

```text
Defend Barracks:      1
Defend Bot Tower:   622
Defend Mid Tower:   752
Defend Top Tower:   571
Pickoff:           1905
Push Barracks:       37
Push Bot Tower:     671
Push Mid Tower:     814
Push Top Tower:     639
Roshan:              67
Rune:              1819
Team Fight:        1030
Vision:            4979
```

## Known Limitations

- Labels are still weak labels derived from future parsed events, not expert human annotations.
- OpenDota parsed data does not provide full real-time unit positions or complete fog-of-war state, so this remains less faithful than the original HoK TiG dataset.
- `Vision`, `Rune`, and `Pickoff` are lower-confidence macro labels because they are local events and can be support actions rather than the team's dominant plan.
- `Push Ancient` and `Defend Ancient` are rare because they occur only near game-ending moments.
