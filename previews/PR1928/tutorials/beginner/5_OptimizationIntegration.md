---
url: /previews/PR1928/tutorials/beginner/5_OptimizationIntegration.md
---

# Fitting with Optimization.jl {#Optimization-Lux-Tutorial}

Lux's native [`Training.TrainState`](/api/Lux/utilities#Lux.Training.TrainState) is a great API for gradient-based learning of neural networks, however, it is geared towards using `Optimisers.jl` as the backend. However, often times we want to train the neural networks with other optimization methods like BFGS, LBFGS, etc. In this tutorial, we will show how to train Lux models with Optimization.jl that provides a simple unified interface to various optimization methods.

We will base our tutorial on the minibatching tutorial from the official [Optimization.jl](https://docs.sciml.ai/Optimization/stable/tutorials/minibatch/) docs.

::: tip Neural ODE

This tutorial uses a Neural ODE, however, we won't discuss that part in this tutorial. Please refer to the Neural ODE tutorial for more information.

:::

## Imports packages {#Imports-packages}

```
┌ Warning: No functional GPU backend found! Defaulting to CPU.
│ 
│ 1. If no GPU is available, nothing needs to be done. Set `MLDATADEVICES_SILENCE_WARN_NO_GPU=1` to silence this warning.
│ 2. If GPU is available, load the corresponding trigger package.
│     a. `CUDA.jl` and `cuDNN.jl` (or just `LuxCUDA.jl`) for  NVIDIA CUDA Support.
│     b. `AMDGPU.jl` for AMD GPU ROCM Support.
│     c. `Metal.jl` for Apple Metal GPU Support. (Experimental)
│     d. `oneAPI.jl` for Intel oneAPI GPU Support. (Experimental)
│     e. `OpenCL.jl` for OpenCL support. (Experimental)
└ @ MLDataDevices.Internal ~/work/Lux.jl/Lux.jl/lib/MLDataDevices/src/internal.jl:114

```

## Generate some training data {#Generate-some-training-data}

## Define the DataLoader {#Define-the-DataLoader}

We will define the DataLoader to batch over the data, additionally we will pipe it through the `gdev` device to move the data to the GPU on each iteration.

By default `gdev` will move all objects to the GPU. But we don't want to move the time vector to the GPU. So we will wrap it in a struct and mark it as a leaf using MLDataDevices.isleaf

## Training the model {#Training-the-model}

Here we are using different optimization methods for demonstration purposes. This problem is trivial enough to not require this.

Optimization.jl requires an abstract array as the parameters, hence we will construct a `ComponentArray` to store the parameters.

::: tip Parameter Estimation vs State Estimation

Optimization.jl performs state estimation, which effectively means for a function `f(u, p)`, it is trying to compute the optimal `u` for a given `p`. This terminology might be confusing to ML practitioners, since in the ML world, we usually do parameter estimation. This effectively means that the `u` in Optimization.jl corresponds to our model parameters that is being optimized.

:::

```
Iteration:     1, Loss: 1.009453e-01
Iteration:    25, Loss: 2.007463e-02
Iteration:    50, Loss: 4.244637e-02
Iteration:    75, Loss: 9.152828e-02
Iteration:   100, Loss: 2.065279e-01
Iteration:   100, Loss: 2.007463e-02
Iteration:     1, Loss: 1.898257e+00
Iteration:    25, Loss: 5.274042e-02
Iteration:     1, Loss: 5.218092e-02
Iteration:    25, Loss: 6.054410e-02
Iteration:    50, Loss: 4.786814e-02
Iteration:    75, Loss: 4.236232e-02
Iteration:   100, Loss: 3.870170e-02
Iteration:   125, Loss: 3.592342e-02
Iteration:   150, Loss: 3.363927e-02
Iteration:   175, Loss: 3.161202e-02
Iteration:   200, Loss: 5.259240e-02
Iteration:   225, Loss: 4.402643e-02
Iteration:   250, Loss: 3.379090e-02
Iteration:   275, Loss: 3.149543e-02
Iteration:   300, Loss: 3.010549e-02
Iteration:   325, Loss: 2.884636e-02
Iteration:   350, Loss: 2.766735e-02
Iteration:   375, Loss: 2.650487e-02
Iteration:   400, Loss: 2.529455e-02
Iteration:   425, Loss: 9.212457e-02
Iteration:   450, Loss: 3.704112e-02
Iteration:   475, Loss: 3.129349e-02
Iteration:   500, Loss: 2.957567e-02
Iteration:   500, Loss: 2.500893e-02

```

## Plotting the results {#Plotting-the-results}

## Appendix {#Appendix}

```
Julia Version 1.13.6
Commit e9123f2d814 (2026-12-28 16:20 UTC)
Build Info:
  Official https://julialang.org release
Platform Info:
  OS: Linux (x86_64-linux-gnu)
  CPU: 4 × Intel(R) Xeon(R) 6973P-C
  WORD_SIZE: 64
  LLVM: libLLVM-20.1.8 (ORCJIT, graniterapids)
  GC: Built with stock GC
Threads: 4 default, 1 interactive, 4 GC (on 4 virtual cores)
Environment:
  JULIA_DEBUG = Literate
  LD_LIBRARY_PATH = 
  JULIA_NUM_THREADS = 4
  JULIA_CPU_HARD_MEMORY_LIMIT = 100%
  JULIA_PKG_PRECOMPILE_AUTO = 0

```

***

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*
