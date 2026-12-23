<p align="center">
<img src="docs/images/title.svg" width="560" alt="Orlando">
</p>

<h3 align="center"><i>One Video Generator for Sign Language<br>Production and Understanding</i></h3>

<p align="center">
Alexandru Buburuzan<sup>1</sup>, Ryan Wong<sup>1</sup>,
Puneet K. Dokania<sup>2</sup>, Andrew Zisserman<sup>1</sup><br>
<sub><sup>1</sup>VGG, University of Oxford &emsp; <sup>2</sup>TVG, University of Oxford</sub>
</p>

<p align="center">
<a href="https://arxiv.org/abs/2612.31740"><img src="docs/images/paper.svg" height="30" alt="Paper"></a> <a href="https://alexbubu.com/orlando"><img src="docs/images/page.svg" height="30" alt="Project page"></a> <a href="https://huggingface.co/alexbuburuzan/orlando"><img src="docs/images/weights.svg" height="30" alt="Weights"></a> <a href="#citation"><img src="docs/images/bibtex.svg" height="30" alt="BibTeX"></a>
</p>

<p align="center">
<img src="docs/images/paintings.webp" width="838" alt="The Mona Lisa, Raphael's Castiglione and a Rembrandt self-portrait sign the same British Sign Language sentence"><br>
<sub>Paintings as reference images, signing “Well, just keep your head still and breathe” in British Sign Language, at half speed.</sub>
</p>

Orlando is one video generator for sign language production and understanding, in British and American Sign Language.

- **Production.** It generates a video of a person signing directly from a reference image and a list of glosses with their precise
  timings. A gloss is a word that names a sign.
- **Understanding.** A real video passes once through the frozen generator, and a next-token decoder predicts its timed glosses from
  the generator's features.

## Setup

You need Linux, [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU with 48 GB of memory.

```bash
git clone https://github.com/alexbuburuzan/Orlando && cd Orlando
uv sync --python 3.13 --frozen --all-packages --all-extras
source .venv/bin/activate
```

Accept the terms of [LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5), the model we build on, log in with `hf auth login`, and
download both sets of weights. `v1.0` is Orlando's initial release:

```bash
hf download Lightricks/LTX-2.5 --local-dir checkpoints/LTX-2.5 --include "vae/*" \
  --include "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors" \
  --include "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors"
hf download alexbuburuzan/orlando --revision v1.0 --local-dir checkpoints/orlando \
  --include "generation/*" --include "vocab/*"
```

Generation always uses the 8-step distilled model, in one stage and without an upsampler. [How we use LTX-2.5](docs/generation.md#how-we-use-ltx-25)
has the details.

## Generation

<table>
<tr>
<td align="center" valign="top" width="40%"><img src="docs/images/reference_image.webp" alt="A reference image of a person, an arrow, and the generated video of that person signing HELLO WELCOME"><br><code>reference_image</code><br><sub>the person in the reference image signs in the video</sub></td>
<td align="center" valign="top" width="20%"><img src="docs/images/caption_only.webp" alt="A signer invented by the model signs BUTTERFLY"><br><code>caption_only</code><br><sub>an invented signer</sub></td>
<td align="center" valign="top" width="20%"><img src="docs/images/long_form.webp" alt="A generated signer signs a sentence of six signs"><br><code>long_form</code><br><sub>a longer sentence</sub></td>
<td align="center" valign="top" width="20%"><img src="docs/images/in_context.webp" alt="A generated signer signs LIE DOWN, shown to the model by a clip"><br><code>in_context</code><br><sub>a new sign, from a clip</sub></td>
</tr>
</table>

```bash
python inference/orlando.py reference_image \
  --spec examples/reference_image.json --out outputs/reference_image
```

`caption_only` and `long_form` work the same way, each with its own file in `examples/`. `in_context` first needs
[a clip of the sign](docs/generation.md#a-sign-outside-the-vocabulary), cut from a real conversation, ideally not from a dictionary. A spec
lists the videos to make:

```json
[{"name": "hello_welcome", "language": "bsl", "glosses": ["hello", "welcome"],
  "cond_image": "examples/signers/signer_1.jpeg"}]
```

There are 1,000 glosses per language, in `checkpoints/orlando/vocab/`. Videos are saved at half speed.

### 1024 × 1024

Our evaluation setting is 512 × 512 (paper v1), the size Orlando was trained at. Thanks to the pre-training of LTX-2.5, it also
generalises to 1024 × 1024. Faces and hands have sharper detail, but generation is several times slower and the signs are slightly less
accurate. Most videos on the project page use this size, with `--res 1024`:

```bash
python inference/orlando.py long_form \
  --spec examples/painting.json --out outputs/painting --res 1024
```

This example is the Mona Lisa and needs 51 GB. A clip of two or three signs fits on 48 GB.

### Body and hand meshes

Add `--meshes` to get the signer's body and hands in 3D from the same generation, with no pose estimator.

<p align="center">
<img src="docs/images/meshes.webp" width="720" alt="A generated video next to its body mesh and enlarged hand meshes">
</p>

This needs the MANO and SMPL-X body models, which we cannot redistribute.
[Download them once](docs/generation.md#body-and-hand-meshes) from their websites.

**More in [docs/generation.md](docs/generation.md):** timings, mouthing and seeds, your own clips of new signs, and the commands that
reproduce the videos on the project page.

**[docs/english_to_gloss.md](docs/english_to_gloss.md)** goes from English sentences to timed glosses. It needs sign labels, which
are not part of this release.

## Understanding

Recognising timed glosses on 3,200 BOBSL test clips (Tab. 4, %):

| Features | mAP | F1 at IoU 0.5 | Hit rate |
|:---|:---:|:---:|:---:|
| LTX-2.5 VAE | 1.7 | 1.0 | 1.7 |
| V-JEPA 2.1 | 52.1 | 33.4 | 46.6 |
| SHuBERT | 59.7 | 40.5 | 56.2 |
| **Orlando** | **60.3** | **42.1** | **56.2** |

**[docs/understanding.md](docs/understanding.md)** is the guide to the readout: its setup and how to reproduce this table.
That needs the BOBSL videos and sign labels, which are not part of this release.

## Preprocessing

Orlando is trained on videos of the signer alone: RF-DETR finds the signer, BiT raises the frame rate to 50–60 fps, and Sapiens2 segments
the signer, who is then placed on a flat colour. The readout and the in-context clips use the same steps.

**[docs/preprocessing.md](docs/preprocessing.md)** explains each step and runs them on your own videos.

## Training

```bash
accelerate launch --num_processes 4 packages/ltx-trainer/scripts/train.py \
  packages/ltx-trainer/configs/<config>.yaml
```

**[docs/training.md](docs/training.md)** lists the configs of the paper's runs. We cannot
redistribute the training clips, which come from BOBSL and YouTube-SL-25.

## Files

```text
Orlando/
├── inference/              generate videos and meshes
├── configs/inference/      the paper's settings
├── examples/               a spec for each setting, reference images
├── docs/                   guides to generation, understanding, preprocessing and training
├── scripts/                every step of the understanding results, English to glosses
├── readout_eval/           scorers
├── signfuse/               training data: choose signs, cut out the signer, raise the frame rate
├── packages/
│   ├── ltx-trainer/        training and decoders
│   └── ltx-core, ltx-pipelines, ltx-kernels        LTX-2.5 by Lightricks
└── tests/release/          checks that this code renders the paper's videos
```

## To do

- [x] Generation: code and weights
- [x] Understanding: code and weights
- [x] Training and preprocessing code
- [ ] Training at higher resolution

## Licence

Orlando is built on LTX-2.5 and inherits its licence, the [LTX-2.x Community License](LICENSE.md). In addition, Orlando is for
**non-commercial research only**, because it was trained on BOBSL, which the BBC provides for non-commercial research.

The videos are machine-generated and can contain mistakes. Label them as generated, and do not depict real people without their consent.

## Citation

```bibtex
@article{buburuzan2026orlando,
  title   = {Orlando: One Video Generator for Sign Language Production and Understanding},
  author  = {Buburuzan, Alexandru and Wong, Ryan and Dokania, Puneet K. and Zisserman, Andrew},
  journal = {arXiv preprint arXiv:2612.31740},
  year    = {2026}
}
```
