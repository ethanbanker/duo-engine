# The Glimmer drafter, from its file

Drafter: dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf (1.47 GiB on disk, 81 tensors, 5 layers)
  dominant weight type: q4_0; own lm head: no (shares the big model head); reduced-vocab d2t map: no
  q4_0     49 tensors, 1.45 GiB
  f32      32 tensors, 0.00 GiB
  layers: 1.28 GiB
  feature ingest (fc): 0.12 GiB
  selector: 0.06 GiB
  other: 0.00 GiB
  selector_hidden.weight: q4_0 [6656, 256, 1, 1] (0.00 GiB)
  selector_predecessor.weight: q4_0 [256, 202048, 1, 1] (0.03 GiB)
  selector_successor.weight: q4_0 [256, 202048, 1, 1] (0.03 GiB)
  smaller copies draft-tune would try: Q3_K_M, Q2_K

Next: `./install.sh draft-tune` measures smaller copies, placement and draft-vocab on full turns.
