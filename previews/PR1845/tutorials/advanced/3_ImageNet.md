---
url: /previews/PR1845/tutorials/advanced/3_ImageNet.md
---

::: danger Not Run on CI

This tutorial is not run on CI to reduce the computational burden. If you encounter any issues, please open an issue on the [Lux.jl](https://github.com/LuxDL/Lux.jl) repository.

:::

# ImageNet Classification using Distributed Data Parallel Training {#ImageNet-Classification-using-Distributed-Data-Parallel-Training}

This implements training of popular model architectures, such as ResNet, AlexNet, and VGG on the ImageNet dataset.

For distributed data-parallel training we need to launch this script using `mpiexecjl`

Setup [MPI.jl](https://juliaparallel.org/MPI.jl/). If your system has functional NCCL we will use it for all CUDA communications. Otherwise, we will use MPI for all communications.

```bash
mpiexecjl -np 4 julia --startup=no --project=examples/ImageNet -t auto\
  examples/ImageNet/main.jl \
  --model-name="ViT" \
  --model-kind="tiny" \
  --train-batchsize=256 \
  --val-batchsize=256 \
  --optimizer-kind="sgd" \
  --learning-rate=0.01 \
  --base-path="/home/avik-pal/data/ImageNet/"
```

For single-node training, we can simply launch the script using `julia`

```bash
julia --startup=no --project=examples/ImageNet -t auto examples/ImageNet/main.jl \
  --model-name="ViT" \
  --model-kind="tiny" \
  --train-batchsize=256 \
  --val-batchsize=256 \
  --optimizer-kind="sgd" \
  --learning-rate=0.01 \
  --base-path="/home/avik-pal/data/ImageNet/"
```

## Package Imports {#Package-Imports}

## Setup Distributed Training {#Setup-Distributed-Training}

We will use NCCL for NVIDIA GPUs and MPI for anything else

## Data Loading for ImageNet {#Data-Loading-for-ImageNet}

## Model Construction {#Model-Construction}

## Optimizer Configuration {#Optimizer-Configuration}

## Utility Functions {#Utility-Functions}

## Training and Validation Loops {#Training-and-Validation-Loops}

## Entry Point {#Entry-Point}

***

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*
