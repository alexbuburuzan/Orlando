# From English to glosses

`scripts/english_to_gloss.sh` turns English sentences into a spec for the generator, as in Appendix A: Gemma 4 translates a
sentence into glosses, each gloss becomes a sign of the vocabulary or an in-context clip, and each sign gets its typical length.

It needs label files that are not released, since they come from BOBSL, CSLR2 and SignMatch. With those files in place
([below](#label-files)), it runs as is.

## Run

```bash
hf download google/gemma-4-12B-it --local-dir checkpoints/gemma4/gemma-4-12b-it
hf download Qwen/Qwen3-Embedding-0.6B --local-dir checkpoints/qwen/Qwen3-Embedding-0.6B
python -m nltk.downloader wordnet omw-1.4

bash scripts/english_to_gloss.sh bsl tables                             # once per language, CPU, about 5 minutes
bash scripts/english_to_gloss.sh bsl sentences.txt outputs/from_english  # one English sentence per line
python inference/orlando.py long_form --spec outputs/from_english/spec.json \
  --ref-root outputs/from_english/clips --out outputs/from_english/videos -- --prompt-chunk 2
```

Use `asl` for American Sign Language, and `test` instead of a text file for the test sentences of Tab. 1. In-context clips
also need the [cut-out models](preprocessing.md#cut-out-models). Set `IMAGES="a.png b.png"` to choose the reference images.

| Step | BSL | ASL | Appendix |
|---|---|---|---|
| English to glosses | `t2g_finetune.py`, 20 similar examples | `asl_translate.py`, no examples | A.2 |
| Substitute signs | `t2g_semantic.py` | none | A.3 |
| Gloss to sign | `t2g_match.py`, `t2g_pick.py` | `asl_match.py`, `asl_choose.py` | A.3 |
| Timing | `t2g_schedule.py` | `asl_choose.py` | A.4 |
| In-context clips | `t2g_clips.py`, `t2g_encode_clips.py` | `asl_clips.py`, `t2g_encode_clips.py` | A.3 |
| Spec, with long sentences shortened or split | `t2g_specs.py` | `t2g_specs.py` | A.4 |

## Label files

They go in `data/t2g/bsl/` and `data/t2g/asl/`; links work. `scripts/t2g/t2g_paths.py` holds every path.

**BSL**

| File | Content |
|---|---|
| `groups.json` | gloss groups: `{id: {"caption": a word of vocab/bsl.json in lower case, "members": [SignMatch labels], "name_source"}}` |
| `spottings.csv` | SignMatch spottings on BOBSL: `video_file, label, score, start_frame, end_frame, start_time, end_time` |
| `windows.csv` | the generator's BOBSL training clips: `unit, fps, spots` (JSON list of `label, start, end, group`) |
| `subtitles.pkl` | sign-aligned BOBSL subtitles: lists `episode_name, start, end, subtitle` |
| `cslr2/` | the CSLR2 annotations: `cslr/`, `splits/`, `syns/`, `vocab/` |
| `dictionary.csv` | BSLDict and SignBank entries: `id_gloss, video_name, first_active, last_active, keywords` |
| `dictionary_videos/` | the BSLDict videos, `<video_name>.mp4`, for words without a spotting |
| `videos/` | the BOBSL videos, `<episode>.mp4`, 444 × 444 at 25 fps |

**ASL**

| File | Content |
|---|---|
| `groups.json`, `windows.csv`, `dictionary.csv`, `dictionary_videos/` | as for BSL, from YouTube-ASL and an ASL dictionary |
| `spottings.csv` | SignMatch spottings on YouTube-ASL, also with `id, segment_number, track_id, video_seg_id, fps` |
| `spottings_dedup.csv` | the same without repeats, from `signfuse/scripts/dedup_spottings.py` |
| `captions/` | one tab-separated file per video: `id, segment_number, track_id, text`, crop box, start and end time |
| `dictionary_spans.json` | where the signing starts and ends in each dictionary video, written by `signfuse` for `configs/data/asldict.yaml` |
| `videos/`, `index/` | the YouTube-ASL videos, and their sizes and frame rates from `signfuse/scripts/index_*.py` and `measure_content_fps.py` |
| `how2sign_test.json` | only for `test`: `[{"id": ..., "text": ...}]` |

## The paper's test sentences

Given the same Gemma outputs, these scripts give the glosses, timing, mouthing and clips of the paper's videos; the exceptions are listed in the
[release check](../tests/release/README.md#english-to-glosses). Gemma itself is not fully repeatable: on another GPU some translations
change by a word or two.

`test` goes one step beyond the appendix for BSL, as we did for Tab. 1. The steps above leave 66 of the 4,274 test subtitles without a sign,
mostly names, "yeah" and "oh". So that more of them have a video, `t2g_specs.py --every-subtitle` signs YES for "yeah", or uses clips of the
dropped words or of the English words. This adds 39 subtitles and leaves 27 without a video. Your own sentences never use it.

The evaluations of Appendix A are `t2g_eval.py` and `t2g_judge.py` (Tab. A1), `t2g_silver.py` with `t2g_pick.py --mode silver` (choice of
sign) and `t2g_durations.py` (timing).
