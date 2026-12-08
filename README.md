<p align="center">
  <a href="https://www.youtube.com/watch?v=q-SLtIFFvyM">
    <img src="https://img.youtube.com/vi/q-SLtIFFvyM/maxresdefault.jpg" alt="Watch our project video on YouTube" width="720">
  </a>
  <br>
  <a href="https://www.youtube.com/watch?v=q-SLtIFFvyM"><b>▶ Watch our project video on YouTube</b></a>
</p>

# CS 117: Project in Computer Vision

**Team 5**

**Group members:** Ing Lap-itti, Alayna Lay, Mark Phouiphiphath

**Fall 2026 · Instructor: Judy Hoffman**

## Question: Can YOLO find game characters?

*Testing YOLO's adaptability in detecting humanoid game characters as people.*

How does pretrained YOLO11n person recall differ between real people and game characters (Valorant, Roblox,
Wuthering Waves), and how much does fine-tuning on a few dozen game screenshots raise it?

- **Metric:** recall = labeled people found / all labeled people. A person counts as found when one of YOLO's person
  boxes overlaps our label with IoU >= 0.5, at confidence 0.25.
- **Prediction:** game characters would score below real people; a game matching real people with no training would
  surprise us.
- **Why it matters:** a detector that finds game characters could power game-development and e-sports spectating tools.

## Summary

We ran the pretrained YOLO11n person detector on screenshots we collected and labeled from three games, and compared
its recall with real people from the WiderPerson dataset. We then fine-tuned YOLO11n on each game's training
screenshots and scored both models on the same held-out test screenshots. Pretrained YOLO11n finds **41.8%** of real
people, and **42.9%** (Valorant), **55.2%** (Roblox) and **36.9%** (Wuthering Waves) of game characters. Fine-tuning
raised recall on every game, to **50.0%**, **89.7%** and **46.2%**.

## Code map

```
CS117_Team5_Project/
├── README.md               this file
├── CONTRIBUTIONS.md        who did what
├── requirements.txt        pinned package versions
├── src/                    our code (table below)
├── data/                   every dataset we use (see Data below)
├── results/                saved outputs behind every reported result
│   ├── <Dataset>/          recall summaries (.json) and per-person results (_boxes.csv) for each dataset
│   ├── training/           Ultralytics training runs: arguments, logs, curves and weights
│   ├── checkpoints/        fine-tuned weights behind our Valorant and Roblox results
│   ├── factors/            example images for each factor
│   └── *.png               result charts
└── third_party/
    └── ultralytics/        the Ultralytics repository we forked, unchanged
```

### Code (`src/`)

| Stage | File | What it does |
|---|---|---|
| Data | `prepare_widerperson.py` | Converts the WiderPerson validation split (parquet) to images and YOLO labels; pedestrians, riders and partly visible people count as people, crowd boxes are dropped |
| Data | `personal-prepare-widerperson.py` | Same conversion, but reads the official unzipped WiderPerson folder |
| Data | `count_persons.py` | Counts labeled people in each split of the Wuthering Waves data |
| Evaluation | `evaluation_recall.py` | Runs a YOLO model on a folder of images, matches its person boxes to our labels (greedy one-to-one, IoU >= 0.5), and saves recall, precision and false detections (`.json`) plus one row per labeled person (`_boxes.csv`) |
| Evaluation | `val_all_sets.py` | Scores the pretrained and the merged fine-tuned model on the merged test split with Ultralytics `yolo val` |
| Training | `finetune_valorant.py` | Splits the 64 Valorant screenshots 70/15/15 in contiguous blocks per clip, then fine-tunes YOLO11n; `--no-train` only makes the split |
| Training | `finetune.py` | Fine-tunes YOLO11n on Roblox, Wuthering Waves, or all three merged, with the settings of our original runs |
| Figures | `plot_recall.py` | Main result chart (recall before and after fine-tuning) and recall by person size |
| Figures | `plot_analysis.py` | Precision and false detections, recall by size before and after fine-tuning, and training curves |
| Figures | `plot_factors.py` | One example test image per factor, with found, missed and false boxes drawn |
| Figures | `plot_allset_recall.py` | Merged-model chart (`plot_three.py` is an identical copy) |
| Figures | `plot_widerperson_models.py` | Each fine-tuned model scored on real people |
| Figures | `draw_boxes.py` | Draws found, missed and false boxes on every Wuthering Waves test image |

### Data

| Dataset | Source | Images | Labeled people | Split (train / val / test) | Folder |
|---|---|---|---|---|---|
| WiderPerson (real people) | Public validation split | 1,000 | 27,353 | test only | `data/widerperson/validation/` |
| Valorant | Our screenshots of 2 streams | 64 | 56 | 44 / 10 / 10 | `data/valorant/` |
| Roblox (Brookhaven) | Our screenshots of 1 stream | 111 | 197 | 77 / 17 / 17 | `data/roblox/` |
| Wuthering Waves | Our screenshots of a 2-hour stream | 94 | 341 | 66 / 14 / 14 | `data/wuthering_waves/` |
| All three merged | The three games combined | 269 | 594 | 188 / 41 / 40 | `data/all_sets/` |

We labeled every game character with a person box in CVAT. Images and labels use the YOLO layout
(`images/<split>/`, `labels/<split>/`). The Valorant split is made by `src/finetune_valorant.py` in
`data/valorant/split/`. `data/valorant_data_split/` holds an earlier Valorant split (labels only), and
`data/valorant/collection/` holds the raw frames we picked the Valorant screenshots from.

## Borrowed code, models, and data

| What | Link | How we used it |
|---|---|---|
| Ultralytics (code) | [github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics), forked at commit [`3422389`](https://github.com/ultralytics/ultralytics/commit/3422389c662d9c9748692fbdba4d9c63479bbd8a) (v8.4.215) | Our repository started as a fork. The fork is in `third_party/ultralytics/` with its own README and AGPL-3.0 license, and we did not modify any of its files. Our code calls the `ultralytics` pip package (8.4.194, pinned in `requirements.txt`) for prediction, training and `yolo val` |
| YOLO11n pretrained weights | [yolo11n.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) | The detector we test, unchanged, and the starting point for every fine-tune. Ultralytics downloads it on first use |
| WiderPerson dataset | [Official site](http://www.cbsr.ia.ac.cn/users/sfzhang/WiderPerson/); converted from the [finedet/widerperson](https://huggingface.co/datasets/finedet/widerperson) mirror | Real-person baseline: the 1,000 validation images (27,353 people) in `data/widerperson/validation/` |
| Valorant streams | [video 1](https://www.youtube.com/watch?v=dWa49uIzd_U), [video 2](https://www.youtube.com/watch?v=GMFLB3pEgZs) | Source of our Valorant screenshots (frames taken at set intervals) |
| Roblox Brookhaven stream | [video](https://www.youtube.com/watch?v=NvGUWTH2U5Q) | Source of our Roblox screenshots |
| Wuthering Waves stream | [video](https://www.youtube.com/watch?v=cRJ-oEymuNI) | Source of our Wuthering Waves screenshots |
| CVAT | [cvat.ai](https://www.cvat.ai) | Tool we used to draw every person box in our game screenshots |

**AI tools.** We used Claude Code, Gemini and ChatGPT to help write many of the functions in `src/`.

- `src/evaluation_recall.py`: Mark wrote the `match()` function (greedy one-to-one IoU matching); the rest of the file
  was written with Claude Code.
- `src/val_all_sets.py` and `src/plot_widerperson_models.py`: Alayna ran the merged-model test and the WiderPerson
  tests of the fine-tuned models, and made the original chart. These two scripts, written with Claude Code, rerun her
  commands and redraw her chart.
- `src/prepare_widerperson.py`, `src/finetune_valorant.py`, `src/finetune.py`, `src/plot_recall.py`,
  `src/plot_analysis.py` and `src/plot_factors.py` were written mostly with Claude Code.

## Setup and experiments

### Setup

Tested with Python 3.13 on Windows 11, CPU only. Every dataset, label and fine-tuned weight file is in the repo, so
nothing needs to be downloaded except `yolo11n.pt`, which Ultralytics fetches on first use. Run every command from
the repo root.

```bash
git clone https://github.com/alllayna/CS117_Team5_Project.git
cd CS117_Team5_Project
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/finetune_valorant.py --no-train      # makes the Valorant train/val/test split in data/valorant/split/
```

Every evaluation uses the same settings: confidence 0.25, image size 640, person class only, IoU >= 0.5 to count a
labeled person as found. Scoring a game's test split takes seconds; scoring all of WiderPerson takes a few minutes on
a CPU.

<details>
<summary>Optional: rebuild <code>data/widerperson/validation/</code> from the original download</summary>

On Windows PowerShell, type `curl.exe`, not `curl`.

```bash
curl -L --create-dirs -o data/widerperson/raw/validation.parquet https://huggingface.co/datasets/finedet/widerperson/resolve/main/data/validation-00000-of-00001.parquet
python src/prepare_widerperson.py --parquet data/widerperson/raw/validation.parquet --out data/widerperson/validation
```
</details>

### Experiment 1: Real-person baseline (WiderPerson)

```bash
python src/evaluation_recall.py --name widerperson_validation --images data/widerperson/validation/images --labels data/widerperson/validation/labels --out results/WiderPerson
```

### Experiment 2: Pretrained and fine-tuned recall on each game's test split

```bash
python src/evaluation_recall.py --name valorant_test_pretrained --images data/valorant/split/images/test --labels data/valorant/split/labels/test --out results/Valorant
python src/evaluation_recall.py --name valorant_test_finetuned --images data/valorant/split/images/test --labels data/valorant/split/labels/test --model results/checkpoints/valorant_finetuned.pt --out results/Valorant

python src/evaluation_recall.py --name roblox_test_pretrained --images data/roblox/images/test --labels data/roblox/labels/test --out results/Roblox
python src/evaluation_recall.py --name roblox_test_finetuned --images data/roblox/images/test --labels data/roblox/labels/test --model results/checkpoints/roblox_finetuned.pt --out results/Roblox

python src/evaluation_recall.py --name wuwa_test_pretrained --images data/wuthering_waves/images/test --labels data/wuthering_waves/labels/test --out results/Wuthering_Waves
python src/evaluation_recall.py --name wuwa_test_finetuned --images data/wuthering_waves/images/test --labels data/wuthering_waves/labels/test --model results/training/wuthering_waves/mlruns/1/5d1c0c2a6f30416e9136eba9fde79ae0/artifacts/weights/best.pt --out results/Wuthering_Waves

python src/plot_recall.py
python src/plot_analysis.py
python src/plot_factors.py
```

`plot_recall.py` reads `results/recall_numbers.csv`, whose rows are copied from the test JSON files above.

### Experiment 3: Fine-tuning (optional: the weights it makes are already saved)

Experiment 2 uses saved weights, so it reproduces our numbers exactly. To retrain (YOLO11n, 50 epochs, image size 640,
batch 16, seed 0), run the commands below. Each takes about 5 to 10 minutes on a CPU (the merged set takes longer);
add `--epochs 3` for a quick check. A retrained model can score a little differently from our saved one, since training
is not bit-for-bit repeatable across machines.

```bash
python src/finetune_valorant.py           # -> data/valorant/split/runs/finetune/weights/best.pt
python src/finetune.py roblox             # -> results/training/roblox/rerun/weights/best.pt
python src/finetune.py wuthering_waves    # -> results/training/wuthering_waves/rerun/weights/best.pt
python src/finetune.py all_sets           # -> results/training/all_sets/rerun/weights/best.pt
```

To score a retrained model, pass its `best.pt` as `--model` in Experiment 2. Our Roblox checkpoint was trained on a
local copy of the split with 75 training images; the repo's split has 2 more training images and the same 17 test
images.

### Experiment 4: One model fine-tuned on all three games merged

```bash
python src/val_all_sets.py
python src/plot_allset_recall.py
```

### Experiment 5: Fine-tuned models on real people

```bash
python src/evaluation_recall.py --name widerperson_roblox --images data/widerperson/validation/images --labels data/widerperson/validation/labels --model results/training/roblox/runs/detect/train/weights/best.pt --out results/WiderPerson_finetuned
python src/evaluation_recall.py --name widerperson_wuthering_waves --images data/widerperson/validation/images --labels data/widerperson/validation/labels --model results/training/wuthering_waves/runs/detect/train/weights/best.pt --out results/WiderPerson_finetuned
python src/evaluation_recall.py --name widerperson_all_three --images data/widerperson/validation/images --labels data/widerperson/validation/labels --model results/training/all_sets/runs/detect/train/weights/best.pt --out results/WiderPerson_finetuned
python src/evaluation_recall.py --name widerperson_valorant --images data/widerperson/validation/images --labels data/widerperson/validation/labels --model data/valorant_data_split/runs/detect/train/weights/best.pt --out results/WiderPerson_finetuned
python src/plot_widerperson_models.py
```

The saved results (and our slides) were scored on Alayna's Mac. Rerunning these commands from a fresh clone on
Windows gives close but not identical numbers: Roblox 4.8% (saved 4.6%), Wuthering Waves 16.6% (saved 16.2%), and the
merged model 19.2% (5,241 vs 5,244 people). The conclusion is the same: every fine-tuned model finds far fewer real
people than the pretrained model. The Valorant line needs `data/valorant_data_split/runs/detect/train/weights/best.pt`,
which is not in the repo yet.

## Results

### Main result: fine-tuning raised recall on every game

| Dataset | Test images | Labeled people | Pretrained recall | Fine-tuned recall | Change |
|---|---:|---:|---:|---:|---:|
| WiderPerson (real people) | 1,000 | 27,353 | **41.8%** (11,425) | not fine-tuned | |
| Valorant | 10 | 14 | 42.9% (6) | **50.0%** (7) | +7.1 points |
| Roblox | 17 | 29 | 55.2% (16) | **89.7%** (26) | +34.5 points |
| Wuthering Waves | 14 | 65 | 36.9% (24) | **46.2%** (30) | +9.3 points |
| All three merged, one model* | 40 | 107 | 42.1% | **58.9%** | +16.8 points |

\* Recall from Ultralytics `yolo val` (`src/val_all_sets.py`); every other row uses our `src/evaluation_recall.py`.

![Recall before and after fine-tuning](results/recall_results.png)

Before fine-tuning, game characters were not uniformly harder than real people. Valorant scored about the same as
real people, Roblox scored higher, and only Wuthering Waves scored lower, as we predicted. Fine-tuning on 44 to 77
training screenshots per game raised recall on every game. Roblox gained the most (+34.5 points), likely because its
blocky avatars all look alike, so a few dozen examples cover them well. The test sets are small (14 to 65 people), so one character moves
Valorant's recall by 7 points.

### Factors that decide whether YOLO finds a character

Green = found, red = missed, orange = false detection (a box on something we did not label as a character).

| Factor | Example | What happens |
|---|---|---|
| **Size: small characters** | ![Small Valorant characters missed](results/factors/size_small_missed.jpg) | Pretrained YOLO misses both far-away Valorant agents (about 10% of the image height). |
| **Size: after fine-tuning** | ![Small characters found after fine-tuning](results/factors/size_small_found_after_finetuning.jpg) | The fine-tuned model finds both of the same small agents. |
| **Size: large characters** | ![Large character found](results/factors/size_large_found.jpg) | A close, large agent is found even without fine-tuning. |
| **Crowds of tiny characters** | ![Crowd of tiny characters](results/factors/size_crowd_of_tiny_characters.jpg) | In a Wuthering Waves crowd, pretrained YOLO finds 3 of 17 characters; most are under 10% of the image height. |
| **Occlusion and crowding** | ![Occluded character missed](results/factors/occlusion_crowding.jpg) | Even after fine-tuning, a Roblox character standing right next to a found one is missed. |
| **Visibility: cut off by the frame** | ![Character cut off by the frame](results/factors/visibility_cut_off_by_frame.jpg) | Only an arm and shoulder show, so the character is missed; a second, smaller box on a found character counts as a false detection. |
| **Pose and camera angle** | ![Back view missed](results/factors/pose_and_camera_angle.jpg) | A Wuthering Waves character seen from behind, filling the frame, is missed even after fine-tuning. Our training screenshots show mostly standing, front-facing characters. |
| **False detections** | ![False detection on a teammate outline](results/factors/false_detection_teammate_outline.jpg) | YOLO boxes a teammate's outline shown through a wall, an on-screen marker we did not label. |

### Size matters most, and fine-tuning helps at every size

![Recall by size before and after fine-tuning](results/recall_by_size_finetuning.png)

Pooling the three games' test sets (108 characters), recall rises steeply with character size. Pretrained YOLO finds
only 1 of 26 small characters (under 10% of the image height), but 34 of 51 large ones. Fine-tuning raised recall in
every size bin (small 4% -> 15%, medium 35% -> 52%, large 67% -> 84%), yet small characters remain the main failure.

### Fine-tuning found more characters without adding false boxes

![Precision and false detections before and after fine-tuning](results/precision_false_detections.png)

| Game | Precision before -> after | False detections per image before -> after |
|---|---|---|
| Valorant | 66.7% -> 87.5% | 0.30 -> 0.10 |
| Roblox | 84.2% -> 86.7% | 0.18 -> 0.24 |
| Wuthering Waves | 55.8% -> 62.5% | 1.36 -> 1.29 |

Precision went up on every game, so the higher recall is not from boxing everything. Wuthering Waves keeps the most
false detections (about 1.3 per image), often on humanoid monsters that we did not label as characters.

### Training

![Validation recall during fine-tuning](results/training_curves.png)

Validation recall is noisy in the first 20 epochs, then levels off. Roblox ends highest (89%) and Wuthering Waves
lowest (68%). The Valorant curve jumps in large steps because its validation split has only 9 characters.

### Experimental result: one model for all three games

![Merged model before and after fine-tuning](results/all_three_recall.png)

One model fine-tuned on all three games merged raised recall on the merged test set from 42.1% to 58.9% (107
characters), so a single shared model also helps.

### Fine-tuned models forget real people

![Fine-tuned models on real people](results/recall_widerperson_models.png)

Scored on the 1,000 WiderPerson images, every fine-tuned model finds far fewer real people than the pretrained
model's 41.8%: Valorant 1.2%, Roblox 4.6%, Wuthering Waves 16.2%, and the merged model 19.2%. Fine-tuning on a few
dozen game screenshots trades away the original real-person ability.

### Where each result comes from

| Result | Produced by | Saved output |
|---|---|---|
| Real-person baseline 41.8% | Experiment 1 | `results/WiderPerson/widerperson_validation.json`, `..._boxes.csv` |
| Valorant 42.9% -> 50.0% | Experiment 2 | `results/Valorant/valorant_test_pretrained.json`, `results/Valorant/valorant_test_finetuned.json` |
| Roblox 55.2% -> 89.7% | Experiment 2 | `results/Roblox/roblox_test_pretrained.json`, `results/Roblox/roblox_test_finetuned.json` |
| Wuthering Waves 36.9% -> 46.2% | Experiment 2 | `results/Wuthering_Waves/wuwa_test_pretrained.json`, `results/Wuthering_Waves/wuwa_test_finetuned.json` |
| Main result chart | Experiment 2, `src/plot_recall.py` | `results/recall_results.png`, `results/recall_numbers.csv` |
| Factor examples | Experiment 2, `src/plot_factors.py` | `results/factors/*.jpg` |
| Recall by size, precision and false detections, training curves | Experiment 2, `src/plot_analysis.py` | `results/recall_by_size_finetuning.png`, `results/precision_false_detections.png`, `results/training_curves.png` |
| Training logs | Experiment 3 | `results/Valorant/finetune_training_log.csv`, `results/Roblox/finetune_training_log.csv`, `results/training/wuthering_waves/mlruns/1/5d1c0c2a6f30416e9136eba9fde79ae0/artifacts/results.csv`, `results/training/all_sets/runs/detect/train/results.csv` |
| Merged model 42.1% -> 58.9% | Experiment 4 | `results/all_sets/all_sets_test_yolo_val.json`, `results/all_three_recall.png` |
| Fine-tuned models on real people | Experiment 5 | `results/WiderPerson_finetuned/*.json`, `results/recall_widerperson_models.png` |
| Wuthering Waves failure images (slides) | `src/draw_boxes.py` | `results/Wuthering_Waves/misses_finetune/` |

*Our presented slides show Valorant at 33.9% -> 77.8%; that 77.8% came from weights never pushed to the repo, so we
redid the Valorant fine-tune with `src/finetune_valorant.py`, and the numbers above come from that rerun.*

## Conclusion

**Can YOLO find game characters? Partly, and fine-tuning helps a lot.** A detector trained only on real people already
finds game characters about as well as it finds real people: 42.9% on Valorant and 55.2% on Roblox against 41.8% on
WiderPerson. Only Wuthering Waves, with its fantasy outfits, weapons and monsters, scored lower (36.9%), as we
predicted. Character size matters more than which game a character comes from: pretrained YOLO finds 67% of large
characters but only 4% of small ones. Fine-tuning on a few dozen labeled screenshots per game raised recall on every
game (Roblox reached 89.7%) while also raising precision. The cost is that each fine-tuned model largely stops finding
real people, so a game-specific detector should stay separate from a general one, or be trained on both kinds of data.

**What this means for e-sports spectating.** A broadcast tool could run a fine-tuned detector on every player's screen:
when it spots enemies on someone's screen, a fight is likely, so the spectator feed can cut to that player. The same
detections could mark highlight moments automatically and track players across a match. Our results show what such a
tool would need first: competitive shooters like Valorant are full of small, far-away characters, which are exactly
where YOLO fails most, so it needs more training data of small characters and per-game fine-tuning. The same applies to
game development, where a detector could check that characters stay visible to players or test scenes automatically.

**Limitations and next steps.** Our test sets are small (14 to 65 characters per game), so one character moves
Valorant's recall by 7 points, and we split the screenshots by time rather than at random. Next, we would collect more
and more varied screenshots, fine-tune on game characters and real people together so the model keeps both, and try a
larger YOLO model on live broadcast footage.
