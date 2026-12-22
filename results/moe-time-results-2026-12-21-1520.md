# Where one written token's time goes: Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf

Date: 2026-12-21 15:20. Vulkan0,CUDA0, context 32K, no drafter, layers shared by --fit, 8 of 256 experts per token. Which card holds which layers: worked out from each card's model buffer (matched to within 562 MiB).

**Writing speed: 55.2 tok/s, 18.12 ms per token.** Each token has to read 3.10 GB of weights. At each card's full memory speed that takes 5.47 ms, a ceiling of 183 tok/s without a drafter.

## What each card reads per token

| Device | Layers | Attention and router | Experts (only the ones chosen) | Output layer | Floor at full memory speed |
|---|---|---|---|---|---|
| CUDA0 | 16 | 0.79 GB | 0.29 GB | 0.00 GB | 2.24 ms |
| Vulkan0 | 24 | 1.23 GB | 0.37 GB | 0.42 GB | 3.23 ms |

## One token, in ms

| Part | Measured | Floor | Above the floor |
|---|---|---|---|
| CPU computing (its kernels and the gaps between them) | 0.08 | 0.00 | 0.08 |
| CUDA0 computing (its kernels and the gaps between them) | 7.66 | 2.24 | 5.42 |
| Vulkan0 computing (its kernels and the gaps between them) | 8.88 | 3.23 | 5.65 |
| hand-offs between the cards (4.0 per token) | 0.74 | 0.00 | 0.74 |
| scheduler between the cards' parts | 0.00 | 0.00 | 0.00 |
| outside the model (sampling, the server, building the step) | 0.76 | 0.00 | 0.76 |
| **total** | **18.12** | **5.47** | **12.64** |

The timed run syncs after each card's part, which costs a little: its own total was 17.36 ms per token.

## The Radeon's kernels, per token

1021 kernels per token, 9.39 ms of kernel time inside the Radeon's 8.88 ms. The other -0.51 ms is the Radeon waiting between kernels: launching them, the barriers between them, and handing the work to the driver. (The kernel timer adds a little to each kernel.)

| Kind | Kernels | ms | GB/s read | Floor ms |
|---|---|---|---|---|
| attention and router mat-vecs | 328.0 | 4.429 | 298 | 2.112 |
| small ops (norms, rope, adds, copies) | 533.0 | 2.692 | - | - |
| expert mat-vecs | 76.0 | 1.406 | 283 | 0.638 |
| linear-attention layers (DeltaNet) | 41.0 | 0.382 | - | - |
| expert choice (softmax, top-k) | 37.0 | 0.271 | - | - |
| attention over the cache | 6.0 | 0.209 | - | - |

Slowest kernels of each kind:

- attention and router mat-vecs: MUL_MAT+[CONCAT,x] MUL_MAT_VEC q8_0 m=12288 n=1 k=2048 1.153 ms (20.0x); MUL_MAT_VEC q8_0 m=2048 n=1 k=4096 0.65 ms (26.0x); MUL_MAT_VEC q8_0 m=8192 n=1 k=256 0.588 ms (52.0x); MUL_MAT+SCALE+[SILU,x] MUL_MAT_VEC q8_0 m=260 n=1 k=8192 0.537 ms (52.0x)
- small ops (norms, rope, adds, copies): RMS_NORM+MUL RMS_NORM 0.513 ms (80.0x); DSV4_HC_PRE 0.302 ms (52.0x); CPY 0.234 ms (41.0x); GLU 0.184 ms (50.0x)
- expert mat-vecs: MUL_MAT_ID_VEC q4_K m=512 n=8 k=2048 n_expert=256 0.688 ms (48.0x); MUL_MAT_ID+MUL MUL_MAT_ID_VEC q5_K m=2048 n=8 k=512 n_expert=256 0.42 ms (16.0x); MUL_MAT_ID+MUL MUL_MAT_ID_VEC q6_K m=2048 n=8 k=512 n_expert=256 0.183 ms (9.0x); MUL_MAT_ID+SWIGLU MUL_MAT_ID_VEC q5_K m=512 n=8 k=2048 n_expert=256 0.082 ms (1.0x)
- linear-attention layers (DeltaNet): GATED_DELTA_NET 0.301 ms (20.0x); SSM_CONV+SILU SSM_CONV 0.077 ms (20.0x); CONV_2D_DW 0.004 ms (1.0x)
- expert choice (softmax, top-k): TOPK_MOE_EARLY_SOFTMAX_NORM SOFT_MAX 0.205 ms (25.0x); TOP_K_MASK 0.045 ms (6.0x); TOP_K K=64 0.014 ms (4.2x); TOP_K K=128 0.007 ms (1.8x)
- attention over the cache: FLASH_ATTN_EXT dst  q  k  v  m 0.209 ms (6.0x)

## CUDA graphs on the 1080 Ti (patch 0013)

llama.cpp turns CUDA graphs off on cards older than Volta, so the 1080 Ti launches every kernel of a token on its own. DUO_CUDA_GRAPHS_OLD=1 keeps them on.

| Run | Writes tok/s | 1080 Ti ms per token |
|---|---|---|
| llama.cpp's own | 55.2 | 7.66 |
| CUDA graphs on | 63.0 | 7.4 |
| llama.cpp's own, again | 60.7 | 7.42 |

The engine log doesn't show graphs turned on: is the build up to date (./install.sh rebuild)?
