# Release check: does this repository render the paper's videos?

We rendered clips of each paper setting with this repository and compared them, frame by frame (`compare.py`: decoded
RGB, max / mean absolute difference, PSNR), with the videos the paper's numbers were computed from and with the same
clips rendered by the internal code at the paper's commit. Same checkpoint (step 33,846), same specs, seeds
and reference images, int8 weights, 8-bit text encoder, same GPU model as the paper's render.

| Setting (`inference/orlando.py`) | Clips | GPU | This repository vs the paper's video |
|---|---|---|---|
| `reference_image` (Tab. 2) | 3 | A40 | identical, every frame |
| `caption_only` (Tab. 2) | 3 BSL, 3 ASL | RTX A6000 (BSL), A40 (ASL) | identical, every frame |
| `long_form` (Tab. 1) | 1 (113 frames) | RTX A6000 | identical to the internal code at the paper's commit; the paper's own render ran on a B200, which other GPUs do not reproduce bit for bit |
| `in_context` (Tab. 3a) | 314 | RTX A6000 | identical to the internal code at the paper's commit; close to, not identical with, the paper's renders (median PSNR 41 dB over the 53 videos compared), which were made from an earlier uncommitted state of that code |

For `in_context` we re-rendered all 314 videos of the Tab. 3a signs and scored them with the paper's SignMatch
345-way protocol: top-1 / top-3 **41.4 / 67.5** with this repository against **42.0 / 67.5** in the paper (2 of 345
videos change their top-1; the 31 never-seen signs are the paper's renders).

**The project page's videos.** All 47 specs in the weights' `website/` give the prompt, timing, seed and image placement of the
page (one checked by eye only). At 1024 the model is compiled, and two runs of one command differ slightly. On one GPU, three clips from
this repository differ from the page's own command by 43 to 49 dB (PSNR), and two runs of the page's command from each other by 47 to
51 dB. The page's videos were rendered on another GPU model, and our three clips differ from them by 27 to 30 dB: the same signs at the
same times, but other details. For the clip where we also measured the page's own command on our GPU, it is just as far (26.6 dB both).

`--meshes` leaves the video unchanged: both `reference_image` examples give the same file with and without it.
`inference/render_meshes.py` draws the same frames as the paper's figure code (checked on one clip, up to video compression).

A fresh environment from `uv.lock` (`uv sync --frozen --all-packages --all-extras`) passes the unit tests (trainer
78 passed, 2 skipped; signfuse 25 passed) and imports every package module, except the four NVFP4 quantisation modules
that need the optional `ltx-kernels` (not used: the paper ran int8).

## Understanding

We followed `docs/understanding.md` in a fresh environment, with only this repository, the released weights, our clip lists
and labels, the BOBSL videos and the public third-party models.

| Step | Checked on | Result |
|---|---|---|
| `rescore` | all of Tab. 4 and Appendix E's classification table | every number as in the paper |
| `features` + `score`, from the paper's cut-outs | 3,200 test clips | mAP / F1 / hit rate 60.17 / 42.01 / 56.09 (paper 60.28 / 42.05 / 56.19) |
| `cutouts` from the BOBSL videos | 400 test clips | same background colours; median PSNR 69 dB against the paper's cut-outs, 2 clips below 40 dB |
| `features` + `score` on those cut-outs | the same 400 clips | mAP 69.2, F1 43.4 and hit rate 57.4 (paper's outputs on these clips: 69.6, 43.1 and 56.4); 357 transcripts identical |
| `features-train`, `train`, `probe`, `features vae`, `features vjepa21` | 16 clips each | run to the end; no scores compared |

The four settings of `inference/orlando.py` also ran on the specs in `examples/`.

## Preprocessing

We ran the commands of `docs/preprocessing.md` on five videos with one labelled sign each: two BOBSL episodes and three widescreen YouTube videos
at 25, 30 and 60 fps, the last without interpolation. Each gave an 81-frame clip that shows only the signer. The first four were also encoded for training.

## English to glosses

We ran `docs/english_to_gloss.md` with our own label files, which are not released.

| Step | Checked on | Result |
|---|---|---|
| `tables` | all label files, BSL and ASL | every table identical to the paper's |
| Glosses to timed signs, from the paper's Gemma outputs | 4,376 BSL rows, 2,183 ASL sentences | same signs, order and mouthing in all; the length of one sign differs in 17 BSL rows (a gloss with a slash, such as "up/to") |
| In-context clips | 1,181 BSL and 1,954 ASL words | the same spotting for every word that has one in the paper |
| Specs | 4,248 BSL and 2,196 ASL videos | same signs, clips and seeds, except 4 long BSL subtitles in which the paper's script moved repeated signs next to each other |
| Gemma again, on another GPU | 150 translations, 1,313 choices of a sign | 122 and 1,265 identical; with the paper's library versions 130 of the 150 translations are |
| Everything, from the label files to videos | 6 new sentences per language | 12 videos on 48 GB GPUs, with `--prompt-chunk 2` |

83 of the paper's 2,118 first ASL videos were made before two fixes in these scripts: numbers written as words, and dictionary clips for 48
sentences whose word had none.
