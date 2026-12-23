# Generating videos

Every option of `inference/orlando.py`. Run the commands from the repository root, after the [setup](../README.md#setup).

## Settings and specs

```bash
python inference/orlando.py reference_image --spec examples/reference_image.json --out outputs/reference_image
```

A spec is a JSON list of videos in one language. This is enough for one:

```json
[{"name": "hello_welcome", "language": "bsl", "glosses": ["hello", "welcome"], "cond_image": "examples/signers/signer_1.jpeg"}]
```

- **Glosses** come from `checkpoints/orlando/vocab/bsl.json` or `asl.json`, 1,000 per language, written in capitals. A
  spec can use capitals or not. An unknown gloss stops with the closest matches.
- **The reference image** shows one person from the waist up, facing the camera, on a plain background, with room for
  the hands. If the background is busy, [cut the person out](preprocessing.md#your-own-videos) first.
- **Videos** are 512 × 512, with 50 frames per second of signing. They are written at 25 fps, so they play at half speed.

| Setting | What it does | Example | Paper |
|---|---|---|---|
| `reference_image` | the person in the image signs the glosses | `examples/reference_image.json` | Tab. 2 |
| `caption_only` | no image, the model invents the signer | `examples/caption_only.json` | Tab. 2 |
| `long_form` | a longer sentence, in one pass | `examples/long_form.json` | Tab. 1 |
| `in_context` | a sign outside the vocabulary, shown by a short clip | `examples/in_context.json` | Tab. 3a |

Each setting is one file in `configs/inference/`, with the script and flags that made the paper's videos.

Optional spec fields:

| Field | Meaning | Default |
|---|---|---|
| `spans` | first and last frame of each sign, e.g. `[[4, 44], [45, 76]]` | typical length of each sign |
| `seed` | sampling seed; try a few | 0 |
| `mouth` | `"span"` mouths each gloss during its sign, `null` leaves mouthing out | `"span"` |
| `mouthings` | the word to mouth for each sign, when it differs from the gloss | the glosses |

On a 48 GB GPU, a spec with several long sentences runs out of memory at the second one. Add `-- --prompt-chunk 2`, which encodes the captions in
smaller batches and changes only small details of the videos. Finished videos are skipped when you run a command again.

## How we use LTX-2.5

Orlando is an adapter on LTX-2.5. We do not redistribute the LTX-2.5 weights; the [setup](../README.md#setup) downloads them from Lightricks. Every
video of the paper was generated like this:

| | What we do |
|---|---|
| Transformer | the **distilled** one, with our adapter on top. We trained the adapter on the full (`dev`) transformer, which generation does not need |
| Steps | always **8**, on the distilled model's own schedule, with its ancestral Euler sampler and no guidance |
| Upsampler | **none**. The LTX pipeline can enlarge its video in a second stage. We stop after the first, so the video is generated at its final size |
| Prompt | our code writes the caption from the glosses and their times. LTX's prompt enhancement is off |
| Audio | **off**. The mouthed words are in the caption and only shape the mouth |
| Precision | int8 transformer and 8-bit text encoder, to fit on 48 GB |
| Frame rate | 50 frames per second of signing, twice the rate of BOBSL, saved at 25 fps |

The [readout](understanding.md#how-it-uses-ltx-25) uses LTX-2.5 differently.

## At 1024 × 1024

Our evaluation setting is 512 × 512 (paper v1), the size the model was trained at. Thanks to the pre-training of LTX-2.5, it also
generalises to 1024 × 1024, as in most videos on the project page. Add `--res 1024`, here to a painting:

```bash
python inference/orlando.py long_form --spec examples/painting.json --out outputs/painting --res 1024
```

Faces and hands have sharper detail, but generation is several times slower and the signs are slightly less accurate than at 512.
Give a reference image of at least 1024 × 1024. `--res 1024` also lowers the adapter strength to 0.75, which works best at this
size. An 81-frame clip fits on a 48 GB GPU (peak 42 GB). The painting has 177 frames and needs 51 GB, or 42 GB without `--res 1024`.

## The videos on the project page

The weights come with the reference images and one spec per group of videos on [our project page](https://alexbubu.com/orlando), in
`website/` (41 MB): 12 signers at 2048 × 2048, who are not real people, and 6 paintings.

```bash
hf download alexbuburuzan/orlando --revision v1.0 --local-dir checkpoints/orlando --include "website/*"
W=checkpoints/orlando/website
python inference/orlando.py reference_image --spec $W/signs_bsl.json      --out outputs/website/signs_bsl      --res 1024
python inference/orlando.py reference_image --spec $W/signs_asl.json      --out outputs/website/signs_asl      --res 1024
python inference/orlando.py reference_image --spec $W/meshes.json         --out outputs/website/meshes         --res 1024 --meshes
python inference/orlando.py long_form       --spec $W/sentences_bsl.json  --out outputs/website/sentences_bsl  --res 1024
python inference/orlando.py long_form       --spec $W/sentences_asl.json  --out outputs/website/sentences_asl  --res 1024
python inference/orlando.py long_form       --spec $W/paintings.json      --out outputs/website/paintings      --res 1024
python inference/orlando.py caption_only    --spec $W/caption_only_bsl.json --out outputs/website/caption_only_bsl
python inference/orlando.py caption_only    --spec $W/caption_only_asl.json --out outputs/website/caption_only_asl
```

Add `--only hello_welcome_P02` to render one video. The prompts, timings and seeds are those of the page. We rendered it on A100
GPUs with 80 GB; on another GPU the same signs come at the same times, but details of the face and hands differ. The single signs fit
on 48 GB, the sentences and paintings need up to 65 GB. The page shows the videos at 512 × 512 and at full speed. Its in-context
example is not included, because its clip comes from BOBSL.

## A sign outside the vocabulary

Show the sign with a short clip of another person signing it. The clip should come from continuous signing, such as a conversation, cut
to the moment of that one sign. Every in-context clip of the final training stage was made this way. Ideally do not use a dictionary video, where
someone shows a sign on its own: it also runs, but works less well.

Encode the clip, then name it in the spec's `refs` and give its `spans`:

```bash
python inference/encode_incontext_clip.py conversation.mp4 --name flow --out outputs/incontext \
  --start 3120 --end 3141 --cutout --slowmo
python inference/orlando.py in_context --spec examples/in_context.json --ref-root outputs/incontext --out outputs/in_context
```

`--start` and `--end` are the first and last frame of the sign in the video. The training clips show the signer on a flat colour and at
half speed. `--cutout` and `--slowmo` do the same to your clip, with the [cut-out models](preprocessing.md#cut-out-models). Leave out `--cutout` when
the background is already plain, and `--slowmo` for a video of 40 or more frames per second.

## Body and hand meshes

The features of the last denoising step also hold the signer's pose. With `--meshes`, one generation gives the video and
its body and hand meshes, with no extra pass and no pose estimator (Appendix G.3).

**Once, before the first run:** get two body models, which we cannot redistribute. Register on each site, accept the
licence, and download

- `mano_v1_2.zip` from [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de) (Models & Code)
- `models_smplx_v1_1.zip` from [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de) (SMPL-X v1.1, NPZ+PKL)

```bash
mkdir -p checkpoints/models/mano checkpoints/models/smplx
unzip -j mano_v1_2.zip "*MANO_RIGHT.pkl" -d checkpoints/models/mano
unzip -j models_smplx_v1_1.zip "*SMPLX_NEUTRAL.npz" -d checkpoints/models/smplx
hf download alexbuburuzan/orlando --revision v1.0 --local-dir checkpoints/orlando --include "readout/pose_laststep/*"
uv pip install pyrender
```

Then:

```bash
python inference/orlando.py reference_image --spec examples/reference_image.json --out outputs/reference_image --meshes
```

Next to each video this writes `<name>_mesh.mp4` (video, body mesh, enlarged hands) and `<name>.pose.pt`, with the SMPL-X
body and MANO hand rotations, body shape and 2D joints of every frame. It works in every setting except `caption_only`. The
decoder was trained at 512 × 512, but also works with `--res 1024`.

## From English

[`scripts/english_to_gloss.sh`](english_to_gloss.md) turns English sentences into a spec (Appendix A): Gemma 4 writes the glosses, and
each gloss becomes a sign with a time, or an in-context clip. It needs label files that are not released; its guide lists them.
