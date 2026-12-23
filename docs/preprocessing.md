# Preprocessing: from a video to a clip

We never train on raw footage. Every training clip, every in-context clip and every clip of the readout is first turned into the same kind of
video: **the signer alone on a flat colour, 512 × 512, at half speed**. Training and readout clips have 81 frames; an in-context clip is as long as
its sign.

## The steps

| Step | Model | What happens |
|---|---|---|
| 1. Choose the clip | | 41 consecutive frames of a 25 fps video (1.6 s), placed around one or more labelled signs |
| 2. Find the signer | [RF-DETR](https://github.com/roboflow/rf-detr) Seg Large | outlines every person in the full frame and follows them through the clip. The signer is the person who is there from the first frame and covers the largest area. The clip is dropped if they are not in every frame, as at a cut |
| 3. Crop | | to the signer, with a 10% margin at the top and sides, then scaled to 512 pixels and padded to a square |
| 4. Raise the frame rate to 50–60 fps | [BiT](https://github.com/zzh-tech/BiT) | doubles it: 25 fps becomes 50, so 41 frames become 81. Motion blur is removed. Played at 25 fps this is half speed. Videos of 40 fps or more are not interpolated: 81 of their own frames make the clip |
| 5. **Segment the signer** | [Sapiens2](https://github.com/facebookresearch/sapiens2) 1B, matting | gives each frame a soft mask of the person. The other people that RF-DETR found are taken out of the mask, those frames are segmented again, and only what is connected to the signer stays |
| 6. Flat background | | the signer is placed on one of a few flat colours, chosen per clip to stand out from their hair and clothes |

So two models share the segmentation: Sapiens2 draws the mask, and RF-DETR decides whose mask it is. Appendix C.5 of the paper shows examples and
measures what steps 4 and 5 add.

For the paper we also scored every sign again on the finished clip with SignMatch, and removed labels below 0.45, in case the cut-out had damaged
a hand. SignMatch is not part of this release; `--no-signmatch` below leaves this check out.

## Two versions

| Version | Made | Code |
|---|---|---|
| Final | the training clips of the generation checkpoint, the in-context clips | `signfuse/src/` |
| August 2026 | the clips of the [readout](understanding.md) | `signfuse/readout_v1/` |

The August version has the same models and the same steps 4 to 6. It starts from BOBSL's own 444 × 444 signer crops, so it does not crop, it looks for
other people after the segmentation, and it picks its colours at random from a slightly different set. The readout was trained on such clips, so its numbers need this version.

## Cut-out models

All three models are public. Install them once, from the repository root:

```bash
mkdir -p data checkpoints/RF-DETR signfuse/slow_motion
ln -s ../data signfuse/data; ln -s ../checkpoints signfuse/checkpoints
uv pip install -r signfuse/preprocessing/requirements.txt

# BiT, frame interpolation: put its checkpoint folder bit++_rbi_adobe240_pretrain (link in its README) in BiT/checkpoints/
git clone https://github.com/zzh-tech/BiT signfuse/slow_motion/BiT
# RF-DETR, person detection: save the weights rf-detr-seg-large.pt in checkpoints/RF-DETR/
git clone https://github.com/roboflow/rf-detr signfuse/preprocessing/rf-detr
# Sapiens2, matting: runs in its own environment, whose python must be checkpoints/envs/sapiens/bin/python
git clone https://github.com/facebookresearch/sapiens2 signfuse/preprocessing/sapiens2
hf download facebook/sapiens2-matting-1b --local-dir signfuse/preprocessing/sapiens2/sapiens_models/sapiens2-matting-1b
```

## Your own videos

You need videos and the times of their signs. Put the videos in `data/own/videos/` and the signs in `data/own/labels.csv`, with the first and last
frame of each sign:

```text
video_file,track_id,fps,start_frame,end_frame,label,score
interview.mp4,0,25,3792,3804,rainforest,1
```

`label` is the gloss that the caption will use. `track_id` can stay 0, and `score` can stay 1 for signs labelled by hand. Then:

```bash
C=signfuse/configs/data/own_videos.yaml

# step 1: as few clips as possible that hold all the signs
python signfuse/scripts/select_windows.py --data-config $C --all-units --out data/own/windows.csv
# steps 2 to 6: about 20 s per clip. Writes each clip to data/own/cutouts, with an mp4 to look at
python signfuse/scripts/preview_preprocessing.py --config $C --num-clips 1000000 --no-signmatch
```

For American Sign Language, set `language: asl` in the config. For videos of 40 fps or more, set `slowmo.playback_speed: 1`, which turns the
interpolation off.

**To train on these clips**, encode them and their captions with LTX-2.5, then set `data.preprocessed_data_root` in a [training config](training.md)
to the folder that the command prints:

```bash
L=checkpoints/LTX-2.5
python packages/ltx-trainer/scripts/encode_signfuse.py --data-config $C --signfuse-src signfuse/src --output-dir data/own/latents \
  --model-path $L/diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors --video-vae-path $L/vae/ltx-2.5-video-vae-conv-bf16.safetensors \
  --text-encoder-path $L/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors --load-text-encoder-8bit --skip-audio-conditions
```

**One sign as an in-context clip:** `inference/encode_incontext_clip.py` runs the same steps on one sign of one video
([guide](generation.md#a-sign-outside-the-vocabulary)).

**A photo as reference image:** if the background is busy, cut the person out first. This writes the photo on a flat colour to `outputs/reference`:

```bash
python signfuse/scripts/cutout_keyframes.py photo.jpg --out outputs/reference
```

[signfuse/README.md](../signfuse/README.md) documents the code itself, and how the paper's signs and clips were selected from BOBSL and YouTube-SL-25.
