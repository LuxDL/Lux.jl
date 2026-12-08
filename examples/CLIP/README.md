# Contrastive Language-Image Pre-Training (CLIP)

[Lux.jl](https://github.com/LuxDL/Lux.jl) implementation of Contrastive Language-Image
Pre-Training ([arXiv:2103.00020](https://arxiv.org/abs/2103.00020)) compiled with
[Reactant.jl](https://github.com/EnzymeAD/Reactant.jl), following the
[OpenAI CLIP / MLX-Examples](https://github.com/ml-explore/mlx-examples/tree/main/clip)
and HuggingFace Transformers `CLIPModel` architectures.

## Architecture

- **Vision Encoder (`ClipVisionModel`)**: Patch embedding via `Conv`
  (`cross_correlation=true`), prepended `[CLS]` token, learned positional embeddings,
  Pre-LN transformer encoder (`MultiHeadAttention` with biases on all projections and
  `QuickGELU` MLP), and `[CLS]` pooling with `post_layernorm`.
- **Text Encoder (`ClipTextModel`)**: Token + positional embeddings, causal Pre-LN
  transformer encoder (`is_causal=true`), `final_layer_norm`, and Reactant-safe EOT token
  pooling (`argmax` + 1-hot mask + `NNlib.batched_mul`).
- **Dual-Tower Contrastive Head (`CLIPModel`)**: Bias-free linear projections
  (`visual_projection`, `text_projection`), L2 normalization, learnable `logit_scale`, and
  symmetric `CrossEntropyLoss` (`clip_contrastive_loss`).
- **Pretrained Weights**: `load_hf_clip_weights` supports loading HuggingFace
  `openai/clip-vit-base-patch32` SafeTensors checkpoints.

## Usage

Instantiate `examples/CLIP` and run the compiled forward + training demo:

```bash
julia --startup-file=no \
    --project=examples/CLIP \
    -e 'using Pkg; Pkg.instantiate()'
```

Run with the small configuration:

```bash
julia --startup-file=no \
    --project=examples/CLIP \
    examples/CLIP/main.jl \
    --config small \
    --batch-size 4 \
    --steps 3
```

Run `ViT-B/32` (with small batch size for ~2 GiB free VRAM):

```bash
XLA_REACTANT_GPU_PREALLOCATE=false julia --startup-file=no \
    --project=examples/CLIP \
    examples/CLIP/main.jl \
    --config vit-b32 \
    --batch-size 4 \
    --steps 1
```

## CLI Options

- `--config <small|vit-b32>`: Model configuration preset (default: `small`).
- `--batch-size <Int>`: Batch size for synthetic forward & training steps (default: `4`).
- `--steps <Int>`: Number of `AdamW` + `AutoReactant()` training steps (default: `3`).
- `--lr <Float32>`: `AdamW` learning rate (default: `1.0f-4`).
- `--seed <Int>`: Random seed (default: `0`).
- `--weights <Path>`: Optional HuggingFace `.safetensors` checkpoint path.

## Development & Parity Testing

The PyTorch reference exporter (`verify_pytorch.py`) and Julia/Reactant parity suite
(`test_parity.jl`) verify forward embeddings/logits/loss (`PrecisionConfig.HIGHEST`) and
`AutoReactant()` reverse-mode AD gradients against PyTorch, as well as `ViT-B/32` CUDA
compilation and config/weight validation:

```bash
export XLA_REACTANT_GPU_PREALLOCATE=false
julia --startup-file=no --project=examples/CLIP examples/CLIP/test_parity.jl
```

### Local `Reactant.jl` / Bazel `libReactantExtra.so` Notes

- **Shared/Constrained GPU Memory**: Set `XLA_REACTANT_GPU_PREALLOCATE=false` so XLA does
  not preallocate 75% of GPU memory upfront.
- **Local `Reactant.jl` Checkout**: When running against a workspace `Project.toml` that
  points to a local `Reactant.jl` checkout alongside `examples/CLIP` (for `SafeTensors`),
  include both environments in `JULIA_LOAD_PATH`:
  ```bash
  export JULIA_LOAD_PATH="/path/to/workspace:/path/to/Lux.jl/examples/CLIP:@stdlib"
  ```
- **Locally Built `libReactantExtra.so` (`Conv` / cuDNN)**: When using a locally compiled
  Bazel `libReactantExtra.so`, prepend Bazel's `cuda_cudnn/lib` directory (containing
  `libcudnn.so.9` and `libcudnn_engines_tensor_ir.so`) to `LD_LIBRARY_PATH` so cuDNN
  convolution sublibraries load properly:
  ```bash
  CUDNN_LIB_DIR="$(dirname "$(readlink -f /path/to/Reactant.jl/deps/ReactantExtra/bazel-bin/external/enzyme_ad/src/enzyme_ad/jax/ReactantExtra/libReactantExtra.so.runfiles/__main__/_solib_local/_U_A_Acuda_Ucudnn_S_S_Ccudnn_Umain___Ulib/libcudnn.so.9)")"
  export LD_LIBRARY_PATH="${CUDNN_LIB_DIR}:${LD_LIBRARY_PATH:-}"
  ```
