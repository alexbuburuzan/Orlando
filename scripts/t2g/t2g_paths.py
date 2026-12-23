"""Where the English-to-gloss scripts find their labels and keep their tables; docs/english_to_gloss.md describes each file."""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("T2G_DATA", REPO / "data/t2g"))
GEMMA = os.environ.get("T2G_GEMMA", str(REPO / "checkpoints/gemma4/gemma-4-12b-it"))
EMB = os.environ.get("T2G_EMB", str(REPO / "checkpoints/qwen/Qwen3-Embedding-0.6B"))
JUDGE = os.environ.get("T2G_JUDGE", str(REPO / "checkpoints/qwen/Qwen3.5-9B"))

# BSL labels
BSL = ROOT / "bsl"
GROUPS = BSL / "groups.json"
SUBTITLES = BSL / "subtitles.pkl"
SPOTTINGS = BSL / "spottings.csv"
WINDOWS = BSL / "windows.csv"
CSLR2 = BSL / "cslr2"
MANUAL = CSLR2 / "cslr/manual_glosses_extended_boundaries_fix_alignment/0"
SPLITS = CSLR2 / "splits/subset2episode.json"
DICTIONARY = BSL / "dictionary.csv"
DICTIONARY_VIDEOS = BSL / "dictionary_videos"
# BSL tables: t2g_tables.py, t2g_subcooc.py, t2g_usage.py, t2g_semantic.py, t2g_silver.py
LABEL_COUNTS = BSL / "tables/label_counts.json"
GROUP_MEDIAN = BSL / "tables/signmatch_group_median.json"
WORD_MEDIAN = BSL / "tables/signmatch_word_median.json"
SUBCOOC = BSL / "tables/subcooc.json"
USAGE = BSL / "tables/group_usage.json"
SEMANTIC = BSL / "tables/semantic_table.json"
SILVER = BSL / "tables/silver.json"

# ASL labels
ASL = ROOT / "asl"
ASL_GROUPS = ASL / "groups.json"
ASL_CAPTIONS = ASL / "captions"
ASL_SPOTTINGS = ASL / "spottings.csv"
ASL_SPOTTINGS_DEDUP = ASL / "spottings_dedup.csv"
ASL_WINDOWS = ASL / "windows.csv"
ASL_DICTIONARY = ASL / "dictionary.csv"
ASL_DICTIONARY_SPANS = ASL / "dictionary_spans.json"
ASL_DICTIONARY_VIDEOS = ASL / "dictionary_videos"
ASL_SEGMENT_FRAMES = ASL / "index/segment_frames.json"
ASL_TABLES = ASL / "tables"  # asl_tables.py
