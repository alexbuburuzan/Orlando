# The readout: reading signs with the generator

A video passes once through the frozen generator, and a small decoder on its features writes the signs with their start and end frames.
The decoder reads British Sign Language, 81 frames at a time, and knows 1,131 words.

## The setup

| Part | What it is |
|---|---|
| **Input** | a clip of 81 frames at 512 × 512: 41 consecutive BOBSL frames (1.6 s at 25 fps), interpolated to 50 fps. The test clips hold 1 to 5 labelled signs |
| **Segmentation** | the signer is cut out with Sapiens2-1B and placed on a flat colour. Other people, found with RF-DETR, are removed. Every row of Tab. 4 gets the same cut-out clips |
| **Output** | the signs of the clip in order, each with its first frame, last frame and gloss. The clip is not cut into signs beforehand: the decoder finds how many there are and when |
| **Test set** | 3,200 clips from 274 BOBSL episodes. The generator, the adapter and the decoder saw none of these episodes in training |
| **Labels** | automatic dictionary spottings with a score of at least 0.65. They miss many signs, so F1 is a lower bound |

[Preprocessing](preprocessing.md) explains the cut-out step by step.

## Which checkpoint

The readout has its own checkpoint, separate from the one that generates videos. It was trained on BSL only:

| | Readout | Generation (Orlando v1.0) |
|---|---|---|
| Folder in the weights | `readout/generator/` | `generation/` |
| Training | 25,000 steps | continues from the readout checkpoint for 33,846 steps |
| Data | **BSL only**, about 189,000 clips | BSL and ASL, about 300,000 clips |

**Why a separate checkpoint?** The generation checkpoint was trained on much more data, including videos from the readout's test set. The readout
therefore uses the checkpoint from before that data was added. None of its training clips are in the readout's data, and none of its training videos are
in the test set. The method is the same for both. The adapter and the decoder were trained with the readout checkpoint, so use them only with it.

## How it uses LTX-2.5

The readout runs the full (`dev`) transformer, not the distilled one that generates videos. It makes one forward pass on the clean video, with no
noise, no denoising steps and a caption that names no sign. It reads 24 of the 48 blocks and stops after the last of them.

## Reproducing the paper's numbers on BOBSL

The rest of this guide covers continuous sign language recognition (Tab. 4) and sign classification (Appendix E). Every step is one command of
`scripts/understanding.sh`, run from the repository root.

| Level | Steps | Hardware | Time |
|---|---|---|---|
| 1. Rescore our saved outputs | `rescore` | CPU | 10 minutes |
| 2. Released decoder on BOBSL | `cutouts`, `features`, `score` | 48 GB GPU, 450 GB disk | about 20 + 2 + 1 GPU hours |
| 3. Train the decoder | also `cutouts glossing_train_val`, `features-train`, `train` | 48 GB GPUs, 4 TB disk, 200 GB RAM | about 140 + 13 + 8 GPU hours |

Times are for an RTX A6000.

## Downloads

```bash
# weights: the readout's checkpoint, its adapter and Orlando's decoder (3.6 GB); "readout/*" adds the baselines' decoders (6.3 GB)
hf download alexbuburuzan/orlando --revision v1.0 --local-dir checkpoints/orlando \
  --include "readout/generator/*" --include "readout/cleandift/pruned/*" --include "readout/decoders/orlando/*" --include "vocab/*"
```

Levels 2 and 3 also need:

- **LTX-2.5**, as in the main [README](../README.md#setup) but with
  `--include "diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors"`.
- **BOBSL**, from its [authors](https://www.robots.ox.ac.uk/~vgg/data/bobsl/). Put or link the 444 × 444 signer crops at 25 fps
  as `data/BOBSL/spatial_crop_videos-25fps-18crf/<episode>.mp4`. Frame numbers in the clip lists refer to these files.

### Clip lists and labels

Every level also reads the paper's clip lists and sign labels. They come from BOBSL and SignMatch and are not part of this release. With these
files in place, the steps run as is:

| File | Content |
|---|---|
| `data/subsets/glossing_v1/{train,val,test}.jsonl` | one clip per line: `path`, `video` (the episode), `w0` and `w1` (first and last frame), and `signs`, a list of `start, end, label, token, score`. In `test`, `gloss200` marks the 3,200 clips of Tab. 4 |
| `data/subsets/gloss200_{seen,unseen}/` | the clips of the sign classification, each with its gloss |
| `data/subsets/readout_windows/*.csv` | the same clips, as input for `cutouts` |
| `data/BOBSL/derived/merge_review/merged_groups_2026-10-24_final.json` | `gloss_groups`: lists of labels that count as the same sign |
| `data/BOBSL/identities/episode2signer_verified.txt` | `<episode>:<signer number>` |
| `data/bsl_dictionaries/derived/signmatch/pairs_csvonly_ge0.8.csv` | pairs of dictionary entries that show nearly the same sign |
| `outputs/readout/{native,probes}/` | our saved outputs, which level 1 scores and level 2 compares with |

## Level 1: rescore our saved outputs

```bash
bash scripts/understanding.sh rescore
```

This prints the scores of Tab. 4, of the decoders on all 48 blocks (Appendix E), and of every classification probe:

| Folder in `outputs/readout/native/` | Row | mAP | F1 at IoU 0.5 | hit rate |
|---|---|---|---|---|
| `vae` | LTX-2.5 VAE | 1.7 | 1.0 | 1.7 |
| `vjepa21` | V-JEPA 2.1 | 52.1 | 33.4 | 46.6 |
| `shubert` | SHuBERT | 59.7 | 40.5 | 56.2 |
| `cdprune` | **Orlando** | 60.3 | 42.1 | 56.2 |

In the printout, mAP is `spotting_map`, F1 is `F1` and the hit rate is `target_named_logits`. The test labels are
automatic spottings and cover only part of the signs, so F1 is a lower bound.

## Level 2: the released decoder on BOBSL

### Cut-out models

The clips must be cut out like the ones the decoder was trained on. Install the three public models once, as in
[Preprocessing](preprocessing.md#cut-out-models).

### Run

```bash
bash scripts/understanding.sh cutouts               # 3,200 clips, about 22 s each
bash scripts/understanding.sh features orlando      # about 2 s per clip, 440 GB
bash scripts/understanding.sh score orlando
```

`score` prints the same fields as `rescore` and writes to `outputs/readout/native/cdprune_rerun/`, so our saved outputs are
not overwritten. To split a GPU step over `n` machines, set `SHARD=i NSHARDS=n` with `i` from 0 to `n - 1`. Finished work is skipped, so a
stopped step resumes.

**What to expect.** From our stored cut-outs, this repository and the released weights gave mAP 60.17, F1 42.01 and hit rate
56.09, against 60.28, 42.05 and 56.19 in the paper: the features depend slightly on the GPU. From the BOBSL
videos, starting with new cut-outs, 400 random test clips gave mAP 69.2, F1 43.4 and hit rate 57.4, against 69.6, 43.1 and 56.4 for
the paper's outputs on the same clips, and 357 of the 400 transcripts were the same word for word. (Scores on 400 clips are higher
than on all 3,200, because fewer glosses compete.) The new cut-outs were nearly identical to ours (median PSNR 69 dB). In 2 of the 400,
a few frames kept a second person or a piece of background that ours had removed.

`cutouts` runs `signfuse/readout_v1/`, the pipeline as it was when the paper's readout clips were made. Do not use the
current pipeline in `signfuse/src` for this: it also crops to the signer, and the decoder was not trained on such clips.

### Other rows

| Row | Command | Also needs |
|---|---|---|
| V-JEPA 2.1 | `features vjepa21`, `score vjepa21` | its repository in `checkpoints/vjepa2/vjepa2_repo`, weights in `checkpoints/vjepa2/torch_home` |
| LTX-2.5 VAE | `features vae`, `score vae` | |
| all 48 blocks | `features full48`, `score full48` | 900 GB of disk |
| all 48 blocks, before fine-tuning | `features base`, `score base` | 900 GB of disk |
| SHuBERT | `scripts/shubert_glossing.sh`, then `score shubert` | its repository in `third_party/SHuBERT`, weights in `checkpoints/shubert`, its own environment |

Each needs our decoder for those features, from `readout/decoders/` in the weights. The models themselves come from their authors.

## Level 3: train the decoder

```bash
bash scripts/understanding.sh cutouts glossing_train_val          # 23,039 clips
bash scripts/understanding.sh features-train orlando              # 3.6 TB, with our PCA
ARGS="--heads decoder --epochs 8 --batch-size 16 --dec-accum 4 --workers 8" bash scripts/understanding.sh train orlando
RUN_DIR=outputs/readout/native/cdprune_retrained bash scripts/understanding.sh score orlando
```

The training clips do not overlap the generator's training clips, and the test episodes were seen by neither. In the paper
the decoder was trained next to a pose head that reads the same features, whose labels are not released, so
`--heads decoder` will not give identical weights.

The readout adapter was trained with `scripts/cleandift_athena.sh`, on 4,000 other clips.

## Sign classification (Appendix E)

A probe names the one sign in each clip, from 200 glosses the generator was trained on (`seen`) or 200 it never saw
(`unseen`). Top-1 / top-3 over gloss groups, mean of four probe seeds, chance 0.5 / 1.6:

| Features | seen | unseen |
|---|---|---|
| V-JEPA 2.1 | 55.9 / 71.2 | 54.5 / 72.4 |
| LTX-2.5 before fine-tuning | 58.1 / 74.3 | 57.0 / 75.1 |
| **Orlando** | 67.8 / 81.2 | 65.4 / 81.3 |

`rescore` prints these from our saved predictions. We release the probes' code, not their weights. To train them (about 5 GPU hours, 160 GB of RAM):

```bash
bash scripts/understanding.sh cutouts gloss200                    # 13,200 clips, both sets
bash scripts/understanding.sh probe seen
bash scripts/understanding.sh probe unseen
.venv/bin/python readout_eval/score_seeds.py outputs/readout/probes   # prints them next to ours, as *_rerun
```

The other rows of Appendix E use `scripts/gloss200_blocks.sh`, whose header lists the options.
`readout_eval/README.md` maps each table to its scorer.

## Troubleshooting

- **`clips have no cut-out`:** `cutouts` has not finished, or some clips failed (listed in `data/cutouts/summary_*.json`).
  Run it again: it only cuts what is missing.
- **Out of GPU memory in `score`:** lower `--batch-size` for `glossing_map.py` in the script.
- **A row prints nothing in `rescore`:** its folder is missing from `outputs/readout/native/`.
