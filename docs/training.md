# Training the generator

The generation checkpoint (**Orlando**) continues from the readout checkpoint, in two runs:

| Checkpoint | Data | Config in `packages/ltx-trainer/configs/` |
|---|---|---|
| Readout, 25,000 steps | BSL only | `ltx25_bsl1000_icl_r256_ffn_muon_eb64_4xb200.yaml` |
| Generation, to step 25,846 | BSL and ASL | `ltx25_bslasl_f81_phase1_r256_ffn_muon_eb64_4xb200.yaml` |
| Generation, to step 33,846, with learning rate decay | BSL and ASL | `ltx25_bslasl_f81_anneal8k_r256_ffn_muon_eb64_4xa100.yaml` |

The paper's appendix calls the first row stage 1 and the other two stage 2.

```bash
accelerate launch --num_processes 4 packages/ltx-trainer/scripts/train.py packages/ltx-trainer/configs/<config>.yaml
```

Training starts from the base model's `dev` transformer, so download
`diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors` from Lightricks/LTX-2.5 too. The settings the generation runs actually used
are in `configs/resolved/`.

We cannot redistribute the training clips, which come from BOBSL and YouTube-SL-25. The code that makes them is here, except
SignMatch, the model that found the signs:

1. `signfuse/` selects signs and windows, cuts out the signer and raises the frame rate to 50–60 fps. [Preprocessing](preprocessing.md) explains each
   step.
2. `packages/ltx-trainer/scripts/encode_signfuse.py` encodes the clips and captions.
3. `packages/ltx-trainer/scripts/counterfactual_refs/` picks the in-context clips.

The generation checkpoint was trained on 81-frame clips. The configs named `f161` cut 161-frame windows, from which `first81` and `f81offset`
take the 81-frame clips. To train on your own videos, follow [these commands](preprocessing.md#your-own-videos).
