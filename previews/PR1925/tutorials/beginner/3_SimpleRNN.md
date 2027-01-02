---
url: /previews/PR1925/tutorials/beginner/3_SimpleRNN.md
---

# Training a Simple LSTM {#Training-a-Simple-LSTM}

In this tutorial we will go over using a recurrent neural network to classify clockwise and anticlockwise spirals. By the end of this tutorial you will be able to:

1. Create custom Lux models.

2. Become familiar with the Lux recurrent neural network API.

3. Training using Optimisers.jl and Zygote.jl.

## Package Imports {#Package-Imports}

Note: If you wish to use `AutoZygote()` for automatic differentiation, add Zygote to your project dependencies and include `using Zygote`.

## Dataset {#Dataset}

We will use MLUtils to generate 500 (noisy) clockwise and 500 (noisy) anticlockwise spirals. Using this data we will create a `MLUtils.DataLoader`. Our dataloader will give us sequences of size 2 × seq_len × batch_size and we need to predict a binary value whether the sequence is clockwise or anticlockwise.

## Creating a Classifier {#Creating-a-Classifier}

We will be extending the `Lux.AbstractLuxContainerLayer` type for our custom model since it will contain a LSTM block and a classifier head.

We pass the field names `lstm_cell` and `classifier` to the type to ensure that the parameters and states are automatically populated and we don't have to define `Lux.initialparameters` and `Lux.initialstates`.

To understand more about container layers, please look at [Container Layer](/manual/interface#Container-Layer).

We won't define the model from scratch but rather use the [`Lux.LSTMCell`](/api/Lux/layers#Lux.LSTMCell) and [`Lux.Dense`](/api/Lux/layers#Lux.Dense).

We can use default Lux blocks – `Recurrence(LSTMCell(in_dims => hidden_dims)` – instead of defining the following. But let's still do it for the sake of it.

Now we need to define the behavior of the Classifier when it is invoked.

## Using the `@compact` API {#Using-the-@compact-API}

We can also define the model using the [`Lux.@compact`](/api/Lux/utilities#Lux.@compact) API, which is a more concise way of defining models. This macro automatically handles the boilerplate code for you and as such we recommend this way of defining custom layers

## Defining Accuracy, Loss and Optimiser {#Defining-Accuracy,-Loss-and-Optimiser}

Now let's define the binary cross-entropy loss. Typically it is recommended to use `logitbinarycrossentropy` since it is more numerically stable, but for the sake of simplicity we will use `binarycrossentropy`.

## Training the Model {#Training-the-Model}

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.54075
Validation:	Loss 0.42234	Accuracy 1.00000
Epoch [  2]: Loss 0.35412
Validation:	Loss 0.27270	Accuracy 1.00000
Epoch [  3]: Loss 0.22266
Validation:	Loss 0.16607	Accuracy 1.00000
Epoch [  4]: Loss 0.13554
Validation:	Loss 0.10454	Accuracy 1.00000
Epoch [  5]: Loss 0.08785
Validation:	Loss 0.07100	Accuracy 1.00000
Epoch [  6]: Loss 0.06091
Validation:	Loss 0.05115	Accuracy 1.00000
Epoch [  7]: Loss 0.04454
Validation:	Loss 0.03856	Accuracy 1.00000
Epoch [  8]: Loss 0.03405
Validation:	Loss 0.02998	Accuracy 1.00000
Epoch [  9]: Loss 0.02666
Validation:	Loss 0.02371	Accuracy 1.00000
Epoch [ 10]: Loss 0.02132
Validation:	Loss 0.01917	Accuracy 1.00000
Epoch [ 11]: Loss 0.01750
Validation:	Loss 0.01598	Accuracy 1.00000
Epoch [ 12]: Loss 0.01474
Validation:	Loss 0.01373	Accuracy 1.00000
Epoch [ 13]: Loss 0.01276
Validation:	Loss 0.01202	Accuracy 1.00000
Epoch [ 14]: Loss 0.01122
Validation:	Loss 0.01067	Accuracy 1.00000
Epoch [ 15]: Loss 0.01004
Validation:	Loss 0.00956	Accuracy 1.00000
Epoch [ 16]: Loss 0.00901
Validation:	Loss 0.00863	Accuracy 1.00000
Epoch [ 17]: Loss 0.00815
Validation:	Loss 0.00784	Accuracy 1.00000
Epoch [ 18]: Loss 0.00742
Validation:	Loss 0.00716	Accuracy 1.00000
Epoch [ 19]: Loss 0.00679
Validation:	Loss 0.00656	Accuracy 1.00000
Epoch [ 20]: Loss 0.00624
Validation:	Loss 0.00603	Accuracy 1.00000
Epoch [ 21]: Loss 0.00575
Validation:	Loss 0.00556	Accuracy 1.00000
Epoch [ 22]: Loss 0.00532
Validation:	Loss 0.00515	Accuracy 1.00000
Epoch [ 23]: Loss 0.00493
Validation:	Loss 0.00478	Accuracy 1.00000
Epoch [ 24]: Loss 0.00459
Validation:	Loss 0.00446	Accuracy 1.00000
Epoch [ 25]: Loss 0.00429
Validation:	Loss 0.00417	Accuracy 1.00000

```

We can also train the compact model with the exact same code!

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.61843
Validation:	Loss 0.50767	Accuracy 1.00000
Epoch [  2]: Loss 0.44452
Validation:	Loss 0.36632	Accuracy 1.00000
Epoch [  3]: Loss 0.31977
Validation:	Loss 0.26952	Accuracy 1.00000
Epoch [  4]: Loss 0.23334
Validation:	Loss 0.19720	Accuracy 1.00000
Epoch [  5]: Loss 0.16762
Validation:	Loss 0.13868	Accuracy 1.00000
Epoch [  6]: Loss 0.11758
Validation:	Loss 0.09545	Accuracy 1.00000
Epoch [  7]: Loss 0.08235
Validation:	Loss 0.06729	Accuracy 1.00000
Epoch [  8]: Loss 0.05960
Validation:	Loss 0.04974	Accuracy 1.00000
Epoch [  9]: Loss 0.04529
Validation:	Loss 0.03874	Accuracy 1.00000
Epoch [ 10]: Loss 0.03617
Validation:	Loss 0.03155	Accuracy 1.00000
Epoch [ 11]: Loss 0.02997
Validation:	Loss 0.02659	Accuracy 1.00000
Epoch [ 12]: Loss 0.02555
Validation:	Loss 0.02299	Accuracy 1.00000
Epoch [ 13]: Loss 0.02219
Validation:	Loss 0.02028	Accuracy 1.00000
Epoch [ 14]: Loss 0.01977
Validation:	Loss 0.01815	Accuracy 1.00000
Epoch [ 15]: Loss 0.01773
Validation:	Loss 0.01643	Accuracy 1.00000
Epoch [ 16]: Loss 0.01609
Validation:	Loss 0.01501	Accuracy 1.00000
Epoch [ 17]: Loss 0.01476
Validation:	Loss 0.01381	Accuracy 1.00000
Epoch [ 18]: Loss 0.01356
Validation:	Loss 0.01277	Accuracy 1.00000
Epoch [ 19]: Loss 0.01258
Validation:	Loss 0.01187	Accuracy 1.00000
Epoch [ 20]: Loss 0.01170
Validation:	Loss 0.01108	Accuracy 1.00000
Epoch [ 21]: Loss 0.01095
Validation:	Loss 0.01038	Accuracy 1.00000
Epoch [ 22]: Loss 0.01027
Validation:	Loss 0.00976	Accuracy 1.00000
Epoch [ 23]: Loss 0.00965
Validation:	Loss 0.00919	Accuracy 1.00000
Epoch [ 24]: Loss 0.00911
Validation:	Loss 0.00868	Accuracy 1.00000
Epoch [ 25]: Loss 0.00858
Validation:	Loss 0.00822	Accuracy 1.00000

```

## Saving the Model {#Saving-the-Model}

We can save the model using JLD2 (and any other serialization library of your choice) Note that we transfer the model to CPU before saving. Additionally, we recommend that you don't save the model struct and only save the parameters and states.

Let's try loading the model

```
2-element Vector{Symbol}:
 :ps_trained
 :st_trained
```

## Appendix {#Appendix}

```
Julia Version 1.13.5
Commit f7631d18750 (2026-12-10 07:42 UTC)
Build Info:
  Official https://julialang.org release
Platform Info:
  OS: Linux (x86_64-linux-gnu)
  CPU: 4 × AMD EPYC 7763 64-Core Processor
  WORD_SIZE: 64
  LLVM: libLLVM-20.1.8 (ORCJIT, znver3)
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
