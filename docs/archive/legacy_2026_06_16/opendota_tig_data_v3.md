# OpenDota TiG-style Data v3

## Goal

v3 is the quality-aware version of the OpenDota TiG-style dataset. It keeps the richer v2 state/action construction and adds:

- match-level quality filtering,
- perspective-team win/loss labels,
- local action success labels,
- sample-level quality labels,
- sample weights,
- high/medium-quality positive subsets.

This version is intended as the main training candidate. v2 remains useful for analysis and ablation.

## Output

```text
/j02054/workspace/yangyi/TiG_new/data_tig/opendota_pro_200_tig_v3_filtered
```

Files:

```text
sft_train.jsonl
sft_test.jsonl
sft_train_positive.jsonl
sft_test_positive.jsonl
build_summary.json
```

Build command:

```bash
python scripts/05_build_tig_style_samples_v3.py \
  --dataset_dir data_opendota/opendota_pro_200 \
  --output_dir data_tig/opendota_pro_200_tig_v3_filtered \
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

## Match Filter

The default filter removes clearly low-quality matches:

```text
duration >= 1200 seconds
duration <= 3600 seconds
num_teamfights >= 4
num_objectives >= 10
score_stomp_ratio < 0.60 when total score >= 20
```

`score_stomp_ratio` is:

```text
abs(radiant_score - dire_score) / max(1, radiant_score + dire_score)
```

With the default filter:

```text
input matches: 200
kept matches:  188
dropped:        12
```

Dropped train matches:

```text
8842432544
8844603596
8842282255
8844771611
8841940457
8842288903
8845297529
8842301295
```

Dropped test matches:

```text
8842291771
8842427685
8846407327
8842282849
```

## Added Fields

Each sample keeps the v2 fields and adds:

```text
team_won
team_result
match_quality
match_quality_details
action_success
label_quality
sample_weight
quality_reasons
```

These fields are stored outside the prompt. The prompt still contains only current and historical game state.

## TiG-style Input/Output Format

v3 follows the original TiG-style message format more closely.

The prompt-side `<game_state>` uses `semantic_state`: a compact semantic summary built from the raw numeric OpenDota fields. Hero IDs, economy gaps, farm, fight trades, ward locations, and rune IDs are converted into hero names, status buckets, item names, map-area descriptions, and event summaries. The original numeric `state` is still kept in each JSON row for audit and feature debugging, but it is not directly inserted into the model prompt.

The model input is `messages[0].content`:

```text
Given the real-time Dota 2 game state, act as the macro-strategy assistant for the perspective team and provide a decision suggestion.

# Game State
<game_state>
{
  "match": {
    "match_id": 8842283685,
    "time": "41.5 minutes",
    "phase": "late",
    "perspective_team": "Radiant",
    "enemy_team": "Dire"
  },
  "overall_situation": {
    "gold_status": "large lead",
    "xp_status": "overwhelming deficit",
    "building_notes": [
      "tower losses are even",
      "no barracks have fallen yet"
    ],
    "roshan_history": "Roshan has not been secured yet"
  },
  "team_profile": {
    "heroes": [
      "Ring Master",
      "Tidehunter",
      "Phantom Lancer",
      "Techies",
      "Arc Warden"
    ],
    "strongest_gold_heroes": [
      {
        "hero": "Arc Warden",
        "development": "very high",
        "lane": "mid",
        "role": "mid role",
        "key_items": [
          "Force Staff",
          "Hurricane Pike",
          "Aghanim's Shard"
        ]
      }
    ],
    "recent_growth": {
      "gold": "large lead",
      "xp": "overwhelming lead",
      "farm": "very high"
    }
  },
  "recent_map_events": {
    "recent_fight": {
      "summary": "last recent fight was favorable",
      "casualty_trade": "slightly favorable casualty trade",
      "gold_trade": "roughly even"
    },
    "vision_activity": {
      "summary": "many recent ward or deward events",
      "latest_events": [
        {
          "event": "observer ward placed",
          "hero": "Ring Master",
          "area": "north-west jungle or top-side area"
        }
      ]
    }
  }
}
</game_state>

# Thinking Aspects
Analyze map state, hero development, economy, tower status, objective timing, vision, recent fights, team composition, risk-reward balance, and special scenarios such as advantage, disadvantage, Roshan contest, high-ground defense, and base race.

# Decision Selection
After reasoning, choose the closest 1-2 non-mutually-exclusive actions from the candidate actions.
Put reasoning inside <think></think>.
Put action suggestions separated by "," inside <answer></answer>.

<action_candidates>
Roshan, Push Top Tower, Push Mid Tower, Push Bot Tower, Push Barracks, Push Ancient, Defend Top Tower, Defend Mid Tower, Defend Bot Tower, Defend Barracks, Defend Ancient, Team Fight, Pickoff, Vision, Rune, Farm
</action_candidates>
```

The model output is `messages[1].content`:

```text
<think>...</think>
<answer>Primary Action</answer>
```

or, when a secondary action exists:

```text
<think>...</think>
<answer>Primary Action, Secondary Action</answer>
```

There is no `<secondary>` tag in the training target. The structured fields `primary_action` and `secondary_actions` remain in the JSON for analysis and evaluation.

Each row contains both:

```text
semantic_state: prompt-facing semantic state
state: raw numeric/structured state for audit
```

Only `match_id` remains as a numeric identifier inside the prompt-side semantic state. Strategy-relevant quantities are expressed as semantic buckets or names.

## Local Action Success

`action_success` is a local outcome label:

```text
Roshan:
  success if the perspective team secured Roshan

Push*:
  success if the perspective team destroyed enemy structure

Defend*:
  under_pressure if the enemy destroyed the perspective team's structure
  This is useful defensive data, but not treated as proven success.

Team Fight:
  success if enemy deaths are higher or team gold delta is clearly better
  neutral if fight outcome is approximately even
  failed otherwise

Pickoff:
  success if the perspective team made the isolated kill

Vision / Rune:
  support_success if the perspective team performed the support action

Farm:
  weak_success if recent gold/xp/last-hit growth is meaningful
  neutral or unknown otherwise
```

## Label Quality

`label_quality` is derived from match quality, local action success, team result, and label confidence.

```text
high:
  successful local action with adequate confidence,
  especially from winning teams or objective conversion

medium:
  useful but weaker labels:
  defensive pressure,
  support actions,
  neutral fights,
  weak farm success,
  successful local actions from losing teams

low:
  failed local outcome,
  low label confidence,
  or low-quality match
```

`sample_weight`:

```text
high:   1.0
medium: 0.4-0.8
low:    0.1
```

## Current Counts

Full filtered dataset:

```text
total samples: 20958
train samples: 16902
test samples:   4056
```

Positive subset, meaning `label_quality in {high, medium}`:

```text
total positive samples: 15810
train positive samples: 12730
test positive samples:   3080
```

Full filtered label quality:

```text
high:    6407
medium:  9403
low:     5148
```

Positive subset label quality:

```text
high:    6407
medium:  9403
low:        0
```

Full filtered team result counts:

```text
win:  10479
loss: 10479
```

Positive subset team result counts:

```text
win:  7935
loss: 7875
```

Full filtered primary action counts:

```text
Defend Ancient:       2
Defend Barracks:    824
Defend Bot Tower:   788
Defend Mid Tower:   998
Defend Top Tower:   784
Farm:              1868
Pickoff:           2249
Push Ancient:         2
Push Barracks:      788
Push Bot Tower:     586
Push Mid Tower:     777
Push Top Tower:     578
Roshan:             757
Rune:               669
Team Fight:        5659
Vision:            3629
```

Positive subset primary action counts:

```text
Defend Ancient:       2
Defend Barracks:    824
Defend Bot Tower:   788
Defend Mid Tower:   998
Defend Top Tower:   784
Farm:              1868
Pickoff:           2249
Push Ancient:         2
Push Barracks:      788
Push Bot Tower:     586
Push Mid Tower:     777
Push Top Tower:     578
Roshan:             757
Rune:               175
Team Fight:        2926
Vision:            1708
```

## Recommended Usage

For first SFT experiments:

```text
Use sft_train_positive.jsonl for training.
Use sft_test_positive.jsonl for validation/evaluation.
```

For weighted training:

```text
Use sft_train.jsonl and multiply loss by sample_weight.
Optionally downsample low-quality Team Fight / Vision / Rune examples.
```

For ablation:

```text
Compare v2_all vs v3_filtered vs v3_positive.
```

## Verification

Checks performed:

```text
python -m py_compile scripts/05_build_tig_style_samples_v3.py
prompt leakage check: passed
assistant format check: passed
positive subset low-quality check: passed
TiG-style <action_candidates> prompt check: passed
legacy <secondary> tag absence check: passed
semantic_state presence check: passed
prompt raw numeric-key check: passed
prompt unexpected numeric-field check: passed
```

The prompt does not include:

```text
future_summary
label_evidence
all_label_candidates
team_won
team_result
match_quality
action_success
label_quality
sample_weight
quality_reasons
future_*
```

Those fields are available only for training control, filtering, weighting, and audit.
