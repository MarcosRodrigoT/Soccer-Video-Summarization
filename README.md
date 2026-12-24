<h1 align="center">Goal-Centered Soccer Highlights from Full-Length Broadcasts</h1>

<p align="center">
  <a href="#citation"><img src="https://img.shields.io/badge/Multimedia%20Systems-accepted-1f6feb" alt="Accepted in Multimedia Systems"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2ea44f" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/python-3.12-3776ab" alt="Python 3.12">
</p>

<p align="center">
  <img src="docs/assets/demo.webp" width="640" alt="The pipeline running on a full broadcast: player detections, live-play decision, goal detected from the scoreboard and the 10-second clip cut from the play">
</p>
<p align="center"><sub>Villarreal 4–4 Real Madrid (LaLiga 2023/24): people detected in every frame, live play told apart from close-ups, the goal announced when the scoreboard changes, and the 10-s clip taken from the play that built it.</sub></p>

Code, ground truth and results of the paper *"Broadcast-State-Guided Generation of Goal-Centered Soccer Highlights from Full-Length Match Videos"* (M. Rodrigo, C. Cuevas, N. García; Universidad Politécnica de Madrid).

> **Accepted in *Multimedia Systems* (Springer Nature), 2026.** The DOI and the final reference will be added here once the article is published. See [Citation](#citation).

Given a full-length broadcast, the pipeline returns one short clip per goal: the final seconds of the live play that leads to it. It needs no event-level training data. Goals are located by reading the on-screen scoreboard, and the clip is taken from the wide-angle play shot that precedes the score update.

| End-to-end F1 (25 LaLiga matches, 2013/14–2023/24) | Goals clipped correctly | Premier League and Serie A | Speed |
|:---:|:---:|:---:|:---:|
| **0.97** | **134 / 139** | **16 / 16** goals, same parameters | **~9×** real time, one GPU |

## Pipeline

<p align="center"><img src="docs/assets/system_architecture.png" width="460" alt="System architecture: visual branch (shot boundaries, player detection, play/no-play) and scoreboard branch (localization, goal events) meeting at highlight assembly"></p>

Two branches run on the input video and meet at the highlight assembly stage.

**Visual branch**
1. **Shot boundary detection** (`shot_segmentation.py`). Histogram differencing between consecutive frames, with separate detectors for abrupt cuts and gradual transitions (dissolves, wipes). It needs no training data and runs on the CPU.
2. **Player detection** (`object_detection.py`). A YOLOv5l6u detector with four classes (ball, goalkeeper, player, referee) runs on every 5th frame (5 fps). The three person classes are counted as visible people.
3. **Shot characterization** (`highlight_assembler.py`). Each shot is described by its mean people count over its sampled frames. A shot is a *play long shot* when it lasts at least 4 s and its mean count is at least 5. Wide-angle live play shows many people; replays, close-ups and crowd shots show few.

**Scoreboard branch** (`ocr_scoreboard.py`)

4. **Scoreboard localization**. A per-pixel interquartile-range map over 200 frames finds the static overlays. EasyOCR then picks the overlay that reads as a score. No template or position prior is used.
5. **Score tracking**. The scoreboard crop is read every 3 s, and a cascade of filters removes OCR errors and stat overlays (temporal median, monotonic scores, persistence, maximum jump). Each accepted score change is a goal event with its time and scoring team.

**Highlight assembly** (`highlight_assembler.py`)

6. For each goal, the anchor is the play long shot whose end is closest to the score update among those ending between 30 s before and 5 s after it. Consecutive play long shots separated by at most 2 s (two camera angles of the same move) are joined. The clip is the last 10 s of the anchor.

### How it works, on a real match

<table>
<tr>
<td width="33%"><img src="docs/assets/shot_boundaries.jpg" alt="Shot boundary detection"></td>
<td width="33%"><img src="docs/assets/scoreboard_localization.jpg" alt="Scoreboard localization"></td>
<td width="33%"><img src="docs/assets/score_tracking.jpg" alt="Score tracking"></td>
</tr>
<tr>
<td valign="top"><b>Camera cuts.</b> The difference between the grey-level histograms of consecutive frames spikes at a hard cut; a dissolve shows up as a slow hump in the smoothed signal, found with a local threshold.</td>
<td valign="top"><b>Where is the scoreboard?</b> Over 200 frames of the match, overlay pixels never change (interquartile range ≈ 0) while the pitch and the stands do. OCR then scores each static region: the scoreboard wins, the league logo loses.</td>
<td valign="top"><b>Reading the score.</b> OCR readings are grouped by position on the scoreboard (the static "4" of the logo is discarded), missed thin "1" digits are inferred, and the filtering cascade turns the readings into one score change per goal.</td>
</tr>
</table>

All parameters are in `config/default_hr_10s.yaml` and are the same for every match, season and league.

## Detector weights

The detector is the YOLOv5l6u model released by the open-source [Football Analysis](https://github.com/abdullahtarek/football_analysis) project ("Trained Yolo v5" link in its README). It was trained for 100 epochs on the Roboflow [football-players-detection](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc) dataset and is used here without further training. Place it at `data/models/best.pt` in the repository root (or set `object_detection.model_path` in the config). Its validation metrics, read from the checkpoint, are in `results_hr/detector_validation.json` (precision 0.96, recall 0.74, mAP@50 0.83).

## Data

The broadcasts are not redistributed. [`dataset/`](dataset/README.md) contains the ground truth and the YouTube identifier of each broadcast:

- 27 broadcasts: 25 LaLiga matches (seasons 2013/14 to 2023/24, 139 goals) and two matches from other leagues (Premier League and Serie A, 16 goals);
- frame-level goal annotations (`dataset/goals/`);
- shot-level annotations of a 5-min window of each broadcast: every cut and gradual transition, and a play / no-play label per shot (`dataset/shots/`).

`config/matches_hr.yaml` and `config/matches_other_leagues.yaml` give the expected location of each video under `data_dir`, which defaults to `data/videos` (a folder or a symbolic link; change it in `config/*.yaml` if needed). Run the scripts from the repository root. Videos are decoded at 25 fps.

## Installation

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

A CUDA GPU is recommended for the detector and EasyOCR. `requirements.txt` pins the versions used for the paper; `docs/env/` records the full environment.

The shot boundary baselines need `transnetv2-pytorch`, `scenedetect` and `sportsbd` 0.1.2 (`pip install --no-deps sportsbd==0.1.2`, since it pins an older NumPy; its released weights go to `data/models/sportsbd_best.pt`, or set `SPORTSBD_WEIGHTS`).

## Reproducing the paper

```bash
# Full pipeline on the 25 LaLiga matches (writes results_hr_10s/per_match/)
python scripts/run_all_matches.py --config config/default_hr_10s.yaml \
    --matches-yaml config/matches_hr.yaml --skip-video-export

# End-to-end numbers, per-match table and bootstrap CIs
python scripts/summarize_end_to_end.py

# Scoreboard-update delay and clip-length sensitivity
python scripts/analyze_scoreboard_delay.py
python scripts/run_tail_sweep.py

# Component-level evaluation on the annotated windows
python scripts/run_sbd_baseline.py --method transnetv2      # also: pyscenedetect, sportsbd
python scripts/annotations/evaluate_sbd_annotations.py
python scripts/run_sbd_end_to_end.py --methods ours transnetv2 pyscenedetect sportsbd

# Premier League and Serie A matches
python scripts/run_other_leagues.py --matches PL1 SA1
python scripts/evaluate_other_leagues.py --matches PL1 SA1

# Runtime on Match 1
python scripts/run_runtime_analysis.py --match-id Match1 --config config/default_hr.yaml
```

`scripts/run_single_match.py --match-id MatchN --config config/default_hr_10s.yaml` processes a single match. Intermediate results are cached, so re-running a match skips completed stages. `scripts/generate_match_dashboard.py` draws a per-match diagnostic dashboard from the cached results.

## Results

End-to-end, 25 LaLiga matches (`results_hr_10s/aggregate/end_to_end_summary.json`). A goal is correct when the predicted time is within 30 s of the annotated goal and the clip overlaps the annotated clip with IoU ≥ 0.5.

| Metric | Value |
|---|---|
| Goals found by the scoreboard branch | 138 of 139 (1 false positive) |
| End-to-end TP / FP / FN | 134 / 5 / 5 |
| End-to-end F1 (mean over matches) | 0.97 (95% bootstrap CI 0.93–0.99) |
| Matches with F1 = 1 | 21 of 25 |
| Mean clip IoU | 0.98 |
| Compression | > 99% |

Component level, 25 annotated 5-min windows of the LaLiga corpus (`annotations_v2/results_sbd_play_laliga.json`; 707 transitions, 731 shots):

| Shot boundary detector | P (all) | R (all) | F1 (all) | F1 (cuts) | F1 (gradual) |
|---|---|---|---|---|---|
| Ours | 0.94 | 0.98 | 0.96 | 0.99 | 0.88 |
| TransNetV2 | 1.00 | 0.80 | 0.89 | 0.99 | 0.56 |
| SportSBD* | 0.98 | 0.91 | 0.94 | 0.98 | 0.85 |
| PySceneDetect | 0.74 | 0.85 | 0.79 | 0.79 | 0.81 |

*SportSBD reports its boundaries on a 4-frame grid, 0–3 frames before the cut, so it is matched within ±3 frames; the other detectors within ±2 frames. The windows of the two extra matches (PL1, SA1) are evaluated separately (`results_sbd_play_other_leagues.json`), and all 27 together in `results_sbd_play.json`.

The play / no-play decision reaches a precision of 0.93 and a recall of 1.00 over the annotated shots of the LaLiga windows. On the Premier League and Serie A matches, run with the same parameters, all 16 goals are found (`results_other_leagues/evaluation_summary.json`). The Bundesliga and Ligue 1 broadcasts in `results_other_leagues/` were processed but have no ground truth.

## Repository layout

```
soccer_summarization/    pipeline package (one module per stage, evaluation, metrics)
scripts/                 entry points, evaluation and figure scripts
config/                  pipeline parameters and match lists
dataset/                 public ground truth
annotations_v2/          raw annotation sessions and their evaluation
tools/annotator/         web tool used for the shot and goal annotations
results_hr_10s/          per-match evaluation and aggregate results reported in the paper
results_hr/              cached intermediate outputs, full-shot variant, runtime analysis
results_sbd/             TransNetV2, SportSBD and PySceneDetect outputs and their end-to-end results
results_other_leagues/   cross-league runs and evaluation
docs/                    figures (paper and README) and package versions
```

## Citation

If you find our work useful in your research, please cite:

```bibtex
@article{rodrigo2026soccer,
  title   = {Broadcast-State-Guided Generation of Goal-Centered Soccer Highlights from Full-Length Match Videos},
  author  = {Marcos Rodrigo and Carlos Cuevas and Narciso García},
  journal = {Multimedia Systems},
  year    = {2026},
  note    = {Accepted for publication}
}
```

Volume, pages and DOI will be added once the article is published.

## License

The code is released under the [MIT license](LICENSE). The broadcasts are not redistributed; the frames shown in the figures and the animation come from LaLiga broadcasts and are used for research illustration. The detector weights are those of the [Football Analysis](https://github.com/abdullahtarek/football_analysis) project, under its own terms.

## Acknowledgements

This work was supported in part by MCIU/AEI/10.13039/501100011033 of the Spanish Government under project PID2023-148922OA-I00 (EEVOCATIONS) and by Comunidad de Madrid under project TEC-2024/COM-322 (IDEALCV-CM). Developed at the [Grupo de Tratamiento de Imágenes (GTI)](https://www.gti.ssr.upm.es/), Universidad Politécnica de Madrid.
