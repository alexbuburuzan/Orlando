# signfuse

The *data pipeline* of Orlando: gloss selection, windowing, signer cutouts, slow motion, conditioning frames, prompts. The latent encoder and the trainer (`packages/ltx-trainer`) import `signfuse.data`. This page documents the code. For the steps in plain words and the commands for your own videos, start with [docs/preprocessing.md](../docs/preprocessing.md).

`readout_v1/` is the earlier version of the cut-out pipeline, kept for the readout clips (see its README).

## Layout

```
signfuse/
├── configs/                              # OmegaConf YAML (no Hydra); data configs only
│   └── data/
│       ├── _bobsl_base.yaml              # shared BOBSL fields
│       ├── bobsl.yaml
│       ├── own_videos.yaml               # your own videos with timed sign labels (docs/preprocessing.md)
│       ├── youtube_asl.yaml              # YouTube-ASL spottings (track crops of the source videos)
│       ├── youtube_bsl.yaml              # YouTube-BSL spottings
│       ├── bsldict.yaml                  # BSL isolated sign demonstrations
│       ├── asldict.yaml                  # ASL isolated sign demonstrations
│       ├── bobsl_bsldict.yaml            # mixture: BOBSL + bsldict
│       ├── bsl1007_mix.yaml              # mixture: the bsl1007 selection (BOBSL + YouTube-BSL + bsldict)
│       ├── bsl1000_mix.yaml              # mixture: the bsl1000 (1000 merged groups) selection
│       ├── bsl_mix_icl.yaml              # bsl1007_mix + reference captions + the in-context reference store
│       └── bsl1000_mix_icl.yaml          # the same for bsl1000
├── src/
│   └── signfuse/
│       ├── data/
│       │   ├── schema.py                 # SignClip
│       │   ├── registry.py               # name -> builder
│       │   ├── video.py                  # clip decode (decord)
│       │   ├── clip_store.py             # pre-extracted window clips (export_clip_cache.py) as a source
│       │   ├── cond_frame.py             # conditioning-frame selection
│       │   ├── prompts.py                # windowed-clip prompt construction
│       │   ├── window_select.py          # minimum-cover window selection (interval stabbing)
│       │   ├── references.py             # in-context reference clips per gloss (dictionary + top spottings)
│       │   ├── slowmo/                   # BiT frame interpolation, a stage of the cutout pipeline
│       │   └── datasets/
│       │       ├── clip_dataset.py       # generic SignClip-list dataset
│       │       ├── common.py             # shared config blocks; the only ClipDataset construction
│       │       ├── spottings.py          # family: corpora annotated by a spottings CSV
│       │       ├── dictionary.py         # family: one mp4 per gloss id, span inferred from motion
│       │       ├── bobsl.py              # SpottingSource
│       │       ├── youtube.py            # SpottingSource × {asl, bsl}
│       │       ├── bsldict.py            # DictionarySource
│       │       ├── asldict.py            # DictionarySource
│       │       └── mixture.py            # concatenate components into one ClipDataset
│       ├── preprocessing/                # signer cutout
│       │   ├── segment.py                # MattingWorker (resident sapiens2 1B) + rf-detr instances
│       │   ├── matting_batch.py          # runs in sapiens2's env; batched fp16 matting, --serve
│       │   ├── pipeline.py               # the cutout pipeline, shared by the script and the loader
│       │   ├── cache.py                  # cutout cache: path, load/save, signer presence
│       │   ├── faces.py                  # InsightFace pre-pass faces, linked to rf-detr instances for the signer pick
│       │   ├── background.py             # is the source backdrop clean enough to keep its colour?
│       │   ├── colours.py                # the five background colours
│       │   ├── arrays.py                 # zstd .npy — the archival cutout format
│       │   └── rfdetr_compat.py          # let rf-detr import against transformers 4.x
│       ├── viz/
│       │   └── tensor_video.py           # mp4 writer (cutout previews, LTX debug decodes)
│       └── utils/
│           ├── config.py                 # includes / _from / dotlists
│           ├── paths.py                  # repo-root resolution for every config path
│           └── logging.py
├── tests/
│   └── test_signer_track.py              # CPU checks of the signer rules (LTX venv: pytest tests/)
├── scripts/                              # thin bash wrappers
│   ├── start.sh                          # env + PYTHONPATH + conda
│   ├── preview_preprocessing.py          # prefill the signer-cutout cache
│   ├── face_prepass.py                   # InsightFace faces per window before the cut-out (insightface venv)
│   ├── face_prepass.slurm                # the same as an array, several processes per GPU
│   ├── prefill_bsl1000.slurm             # the bsl1000 cutout prefill, one GPU per array task
│   ├── select_glosses.py                 # frequency-stratified gloss selection -> glosses + targets
│   ├── select_windows.py                 # minimum-cover windows for the targets -> windows CSV
│   ├── preview_dictionary_spans.py       # mp4 per gloss with the inferred sign span marked
│   ├── index_segment_frames.py           # segment frame counts: the YouTube time-map divisor
│   ├── index_source_dims.py              # source frame size: the pixel space crop boxes live in
│   ├── dedup_spottings.py                # merge overlapping spottings of one gloss name
│   ├── export_clip_cache.py              # lossless per-window clips -> tar shards -> remote
│   ├── export_clip_cache.slurm           # the bsl1000 export to another cluster, as a 3-task CPU array
│   ├── check_segment_overlaps.py         # do track segments overlap, and duplicate a sign?
│   └── download_youtube_sl.py            # re-fetch the source videos at up to 720p (resumable)
├── preprocessing/                        # -> external checkouts (sapiens2, rf-detr)
│   └── requirements.txt                  # add-ons for running them in LTX-2.5's venv
├── data/                                 # symlinks only (gitignored targets)
│   ├── BOBSL/                            # -> scratch
│   ├── YouTube-ASL/                      # -> /work (spottings + asl_dict)
│   ├── YouTube-BSL/                      # -> /work
│   ├── YouTube-SL/                       # -> /work (source videos both corpora crop from)
│   ├── bsl_dictionaries/                 # -> /work
│   └── cutouts/                          # -> scratch (signer cutouts, sharded by dataset)
├── slow_motion/                          # -> external checkouts (BiT + its checkpoint)
├── checkpoints/                          # -> scratch (matting / detector weights, envs)
└── README.md
```

## Usage

Run the commands from `signfuse/`, in the repository's environment: `source ../.venv/bin/activate; export PYTHONPATH=src`.

### Preprocessing (signer cutout)

`read → rf-detr on the full frames, signer's track → crop to the signer → scale the long side to 512 → pad square →
BiT ×2 → sapiens2 1B matting → bystander filter → re-matte → signer component → composite`, cached as one **lossless
`<dataset>/<video_id>/<clip>__<colour>.npy.zst`** (~12 MiB) per clip under `cutout.dir`, which is
`data/cutouts` for every corpus. That cache **is** the video source: `ClipDataset` loads it instead
of decoding, and a miss raises unless `cutout.fill_on_miss` (which `encode_signfuse.py` sets).
~22 s/clip on an A6000. The background is one of five palette colours, picked per clip by contrast with
the signer's outline. Needs LTX-2.5's venv
(`preprocessing/requirements.txt`); matting runs in sapiens2's own env via a resident worker.

```bash
python scripts/preview_preprocessing.py \
    --config configs/data/bsl1000_mix.yaml --num-clips 1000 --no-signmatch
```

The colour (`preprocessing/colours.py`) is part of the filename; `summary.json` carries the per-clip alpha stats. Re-runs skip cached clips.
Scoring the clips with SignMatch needs its code and weights, which are not released: pass `--no-signmatch`.

### Datasets

Six corpora, two families — a new one is a small source declaration plus a YAML, never a new
pipeline. `datasets/spottings.py` serves everything annotated by the 14-column spottings CSV, and
`datasets/dictionary.py` everything shaped as one mp4 per gloss id.

| config | family | clips | language |
|---|---|---|---|
| `bobsl.yaml` | spottings | 432956 | BSL |
| `youtube_asl.yaml` | spottings | 245331 (top200) | ASL |
| `youtube_bsl.yaml` | spottings | 9417 (top200) | BSL |
| `bsldict.yaml` | dictionary | 35429 (31873 + 3556 supplement) | BSL |
| `asldict.yaml` | dictionary | 48776 | ASL |
| `bobsl_bsldict.yaml` | mixture | 468385 | — |
| `bsl1007_mix.yaml` | mixture | 95055 (bsl1007 windows) | — |
| `bsl1000_mix.yaml` | mixture | 186549 (bsl1000 windows, 1000 merged groups) | — |

The YouTube corpora are annotated against per-track segment mp4s and **frame numbers restart in
each segment**, so `video_seg_id` stays the windowing unit. The pixels come from the source video
in `data/YouTube-SL/youtube-sl-videos/`: `csv_segments_v2/<video_id>.csv` gives each segment's crop
box and track time span, and the clip is that crop at its native size. Neither corpus has a split
file, so `build` serves `train` only. A video can carry several tracks signing at once — one person
each, so a track is a separate unit, never a second signer in one frame.

A segment's declared 25 fps is nominal: its true grid is the track span divided by its frame count,
so mapping a spotting back to a source frame needs that count. Build the index once per corpus:

```bash
python scripts/index_source_dims.py --video-dir data/YouTube-SL/youtube-sl-videos \
    --out data/YouTube-ASL/derived/source_dims.json \
    --spottings-csv data/YouTube-ASL/final_youtubeasl_spottings.csv

# Overlapping spottings of one gloss name are one sign: keep the best-scoring row.
python scripts/dedup_spottings.py --csv data/YouTube-ASL/final_youtubeasl_spottings.csv \
    --out data/YouTube-ASL/derived/final_youtubeasl_spottings_dedup.csv

# Segments share ~1s of source video; this reports how often that duplicates a sign.
python scripts/check_segment_overlaps.py --corpus asl

python scripts/index_segment_frames.py --segment-dir data/YouTube-ASL/video_segments_asl \
    --out data/YouTube-ASL/derived/segment_frames.json \
    --spottings-csv data/YouTube-ASL/final_youtubeasl_top200_spottings.csv
```

The shipped source videos are 360p, so the track crop is a median 260x323 — enough to *frame* a clip
but not to train at 512. `scripts/download_youtube_sl.py` re-fetches them at higher resolution —
the tallest format up to `--max-height` (default 720) — skipping ids that offer nothing taller than
what is already on disk. **The pass that was run is partial**: 16130 of the 16995 ids the spottings
reference, the other 865 still only at 360p, and nothing above 720p (the `height` in the state file
is the tallest format *offered*, not the one fetched).

```bash
python scripts/download_youtube_sl.py --out-dir data/YouTube-SL/youtube-sl-720p \
    --state data/YouTube-SL/download_state.json --cookies cookies.txt \
    --from-csv data/YouTube-ASL/final_youtubeasl_top200_spottings.csv \
    --from-csv data/YouTube-BSL/final_youtubebsl_top200_spottings.csv
python scripts/download_youtube_sl.py ... --recheck  # re-test ids recorded gone
```

Cookies are effectively required — YouTube bot-checks unauthenticated bulk requests. A JS runtime is
too: without one yt-dlp reports an incomplete format list, so the skip rule would discard videos
that really do have a taller copy, and the script refuses to start rather than skip on bad data. Re-runs only
touch unfinished ids, and an id is recorded `gone` only after a second sequential pass confirms it
in a run where other downloads succeeded.

### Sign-dictionary demonstrations

31873 BSL (`data/bsl_dictionaries/bsldict_cropped/`) and 48776 ASL (`data/YouTube-ASL/asl_dict/`)
isolated-sign videos, one flat mp4 per coded gloss id — the same id scheme the spottings use. A
single signer, plain backdrop, signed slowly, so **no slow motion is applied**. Clip ids are
namespaced (`bsldict-<gloss>`, `asldict-<gloss>`): the two share 61 gloss ids.

`bsldict.yaml` also declares a `supplement:` tree — signbank's 3556 bare-named entries, which are
`bsldict-<gloss>` and tagged `bsldict` like the rest: the supplement has no separate identity, so a
trainer cannot weight or hold it out apart. It keeps its own frame index, and ids are deduped
exactly: the coded and bare schemes are disjoint, so all 3556 survive. One caption difference:
signbank demonstrators do not mouth, so `supplement.mouthing: false` gives those clips
`[SPEECH]: None.` and a `[VISUAL]` that does not claim mouthing (v3 only).

Every entry opens and closes on a static rest pose, so the gloss span is **inferred** by frame
differencing (96² thumbnails, mean |Δ| between consecutive frames) and the window is centred on that
span — a long entry drops rest frames rather than signing. Unlike the spottings corpora, which read
their interval from the CSV, this is a heuristic rather than annotation and is the most likely part
of the dictionary path to need improving; the rule and its constants are in `data/datasets/dictionary.py`.
29% of BSL entries sign the gloss more than once; the span runs from the first motion burst to the
last, so an entry longer than the window is cropped across repetitions (17% of BSL entries, 29% of
ASL). The caption states that span ("Between frames 5 and 75, ..."), window-relative and inclusive,
in frames exactly as the spottings corpora do. Sources are already square and uniformly 25 fps.

Preview what the rule picked, one mp4 per gloss with the span marked over the whole entry:

```bash
python scripts/preview_dictionary_spans.py --out outputs/spans --gloss a_010_005_001_April
python scripts/preview_dictionary_spans.py --config configs/data/asldict.yaml --out outputs/spans_asl
```

`<root>/derived/<video_dir>_frames.json` caches `gloss -> [frames, h, w, fps, lit_start, lit_end,
span_start, span_end]`. The scan decodes every entry and is NFS-bound, so it costs 25 min once for
BSL and 49 min for ASL; later builds take seconds. It is versioned by `dictionary.SPAN_RULE` — bump
that whenever the span rule changes or the cache will silently serve the old spans.

### Gloss selection and windowing

The dataset for an encode is built in two deterministic steps (fixed seeds; identical bytes on
every rerun). `select_glosses.py` groups gloss ids by base name case-insensitively (`book` and
`b_008_000_013_Book` are one word; only the id with the most deduplicated spottings survives, so a
name is one sign), drops the non-lexical `pt:`/`g:` annotations, buckets the survivors by spotting
count (≥200 / 100–199 / 50–99 / 25–49 / 12–24) and draws the same number of glosses from every
bucket; top-bucket glosses keep only their 200 highest-scoring spottings. `select_windows.py` then
covers those targets with the **fewest** fixed-length windows per unit (exact interval-stabbing
minimum, placed to avoid slicing other signs at the boundary) and writes them to a CSV the loader
replays verbatim via `window.source: csv`:

```bash
python scripts/select_glosses.py \
    --data-config configs/data/bsl1007_mix.yaml:bobsl \
    --data-config configs/data/bsl1007_mix.yaml:youtube_bsl \
    --dict-config configs/data/bsldict.yaml --out-dir outputs/selections/bsl1007
python scripts/select_windows.py --data-config configs/data/bsl1007_mix.yaml:bobsl \
    --targets-csv outputs/selections/bsl1007/targets.csv \
    --out outputs/selections/bsl1007/windows_bobsl.csv     # and again for :youtube_bsl
# bsl1000: 1000 merged groups (select_groups.py targets), windows shifted to also hold other signs of any group
# (--extras all, the default with --groups-json; vocab = the 1000 groups only)
python scripts/select_windows.py --data-config configs/data/bsl1000_mix.yaml:bobsl \
    --targets-csv outputs/selections/bsl1000/targets.csv \
    --groups-json data/BOBSL/derived/merge_review/merged_groups_2026-09-07_amb66.json --all-units \
    --out outputs/selections/bsl1000/windows_bobsl.csv \
    --override spottings_csv=final_bobsl_spottings.csv filter.min_score=0.6
```

A CSV window's clip id is `{unit}_{w0}_{w1}` — also the cutout array's and the latent's name, and
several signs in one window share that single clip. `glosses.txt` is the whitelist for the
dictionary component; the windows CSV already encodes the spottings selection, so `filter.*` is
ignored when it is active.

### Exporting clips to another cluster

`scripts/export_clip_cache.py` ships a windows CSV's source frames as lossless mp4s (YUV is never
re-converted, and the source's colour tags are kept, so a decord decode of the clip is byte-identical
to one of the source — `--selfcheck-per-shard` asserts it). Clips are packed into tar shards, each
carrying a `manifest.json` (`base` + `idxs_rel` resolve a segment-timed clip's source frames), and
uploaded as they finish — local staging never exceeds ~3 shards. Re-running skips shards already on
the remote. `sbatch scripts/export_clip_cache.slurm` runs the bsl1000 export (BOBSL + YouTube-BSL
windows, plus both bsldict trees verbatim) to `$REMOTE_BASE`; it needs passwordless ssh from the
compute nodes to that host.

On the receiving cluster, untar the shards in place and point the dataset's `clip_store:` at the
directory (`bsl1007_mix.yaml` and `bsl1000_mix.yaml` already do). The store is consulted only where the directory exists, so
the same config decodes source videos here and store clips there; `eligible_units` counts a store
clip as available, so the source videos need not be present at all. The cutout prefill and the
encoder's fill-on-miss both read through it; in a mixture each clip carries its component's store
(`extra["clip_store"]`). `source_dims.json` can be rebuilt from the store itself — the exporter
never rescales, so a store clip's frame size is the source video's.

### Multi-gloss windows (legacy per-spotting path)

Without a windows CSV there is one clip per spotting; `window.pack.max_spots` only decides *where*
that clip's window sits. Left at `1` (the default) the window is placed around its own sign alone.
Above `1` it is placed where it also covers the most neighbouring whitelisted spottings, and
captions each of them as its own clause — which needs `prompt.version: v3`, since the `v1`/`v2`
templates hold a single span and raise on a packed window. Every clip records its signs the same
way, as `extra["spots"]`, a dictionary entry simply being a list of one.

```bash
python -m signfuse.<module> --config configs/data/youtube_asl.yaml \
    window.pack.max_spots=3 prompt.version=v3
```

The win is corpus-shaped: BOBSL is sparse (2.9 spottings/min) so ~10% of windows gain a second
gloss, against 72% on YouTube-ASL. Duplicate annotations of one production are dropped at caption
time (same base name — case-insensitive — and any overlap, or any pair at IoU ≥ 0.5) — but
*placement* still counts raw rows, so feed it a CSV already deduped by `scripts/dedup_spottings.py`.

### Slow-motion (frame interpolation)

Spotting clips are temporally up-sampled to fill the 81-frame window: the `slowmo:` block
(`playback_speed: 2` in the spottings configs) makes the window 41 real frames, and BiT
interpolates them to 81 **inside the cutout pipeline, before the matte** — there is no
load-time slow motion, the cached cutout already is the slow-motion clip. Needs the cloned repo +
checkpoint under `slow_motion/BiT` (GPU-only). Dictionary entries are already slow and reject
`playback_speed > 1`.

## Config composition

`includes:` pulls full files in (merged in listed order, then current file's keys win).
`_from: <path>` pulls another config in place; sibling keys override the loaded values.

```yaml
data:
  _from: data/bobsl.yaml
  build:
    min_score: 0.8
```

## Data flow

1. Source files live under `data/<dataset>/` (symlinks into scratch).
2. The dataset's `build(cfg, split)` reads source files (BOBSL: CSV + splits JSON; bsldict: the frame index), applies `cfg.filter.*` in-memory, builds a list of `SignClip`, and returns a `ClipDataset`.
3. `ClipDataset` loads the clip's cached signer cutout (`cutout.dir`), which already carries the per-clip crop, the slow motion, the matte and the held closing pose; a miss runs the cutout pipeline only under `cutout.fill_on_miss`. There are no subclasses: framing, slow-motion speed and prompts all travel per clip in `extra`.
4. Latents are encoded by LTX-2.5's `encode_signfuse.py`, which imports `ClipDataset` and writes its own `<video_id>/<clip_id>.pt` tree — nothing in this repo reads latents.

Everything under `data/*/derived/` is gitignored.

## Adding a dataset

1. `signfuse/data/datasets/<name>.py` — `@register_dataset("<name>")` returning a `ClipDataset` (filter + load source records inside `build`). Never subclass `ClipDataset`: put per-clip framing in `SignClip.extra` (`crop`, `slowmo_speed`, `spots`, `cond_seed`).
2. `configs/data/<name>.yaml` (`name: <name>`, source paths, `filter:` knobs, `clip:` shape).

To train on several datasets at once, add them to the `components:` mapping of a `name: mixture`
config — see `configs/data/bobsl_bsldict.yaml`. The mixture concatenates the components' clips into
one `ClipDataset` so the whole mix encodes into a single LTX latent store (the trainer reads one
root). Components must agree on `clip.num_frames`/`resolution`, and their own `load:` blocks are
ignored; override a component with its full path, e.g.
`components.bobsl.dataset.filter.min_score=0.7`. `components:` is a mapping rather than a list
precisely so those dotlist overrides resolve.
