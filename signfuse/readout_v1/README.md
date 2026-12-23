# The cut-out pipeline as it was for the readout clips

The clips of Tab. 4 and Appendix E were cut out in August 2026, for the readout checkpoint. The pipeline in
`signfuse/src` is the later version, which cut the generation checkpoint's training clips: it also crops to the signer
and picks other background colours, so its clips are not the ones the readouts were trained and tested on. This folder
is the August version, reduced to the files that step needs, with paths made relative. `scripts/understanding.sh
cutouts` runs it.
