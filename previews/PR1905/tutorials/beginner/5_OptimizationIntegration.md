---
url: /previews/PR1905/tutorials/beginner/5_OptimizationIntegration.md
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
Iteration:     1, Loss: 1.049268e-01
Iteration:    25, Loss: 5.263682e-02
Iteration:    50, Loss: 1.669218e-02
Iteration:    75, Loss: 8.593925e-02
Iteration:   100, Loss: 2.064831e-01
Iteration:   100, Loss: 1.576573e-02
Iteration:     1, Loss: 7.399008e-01
Iteration:    25, Loss: 3.065264e-02
Iteration:     1, Loss: 3.032858e-02
Iteration:    25, Loss: 3.970541e-02
Iteration:    50, Loss: 2.736942e-02
Iteration:    75, Loss: 2.461066e-02
Iteration:   100, Loss: 2.266641e-02
Iteration:   125, Loss: 2.079492e-02
Iteration:   150, Loss: 1.893464e-02
Iteration:   175, Loss: 1.698373e-02
Iteration:   200, Loss: 1.453342e-02
Iteration:   225, Loss: 1.412875e-02
Iteration:   250, Loss: 1.223586e-02
Iteration:   275, Loss: 2.054068e-02
Iteration:   300, Loss: 1.140517e-02
Iteration:   325, Loss: 1.030782e-02
Iteration:   350, Loss: 2.131552e-02
Iteration:   375, Loss: 1.227864e-02
Iteration:   400, Loss: 9.474488e-03
Iteration:   425, Loss: 8.332081e-03
Iteration:   450, Loss: 7.869246e-03
Iteration:   475, Loss: 2.457976e-02
Iteration:   500, Loss: 9.607157e-03
Iteration:   500, Loss: 7.512199e-03

```

## Plotting the results {#Plotting-the-results}

## Appendix {#Appendix}

```
Julia Version 1.13.5
Commit f7631d18750 (2026-12-10 07:42 UTC)
Build Info:
  Official https://julialang.org release
Platform Info:
  OS: Linux (x86_64-linux-gnu)
  CPU: 4 × Intel(R) Xeon(R) 6975P-C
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
