---
url: /previews/PR1848/tutorials/beginner/3_SimpleRNN.md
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
Epoch [  1]: Loss 0.62707
Validation:	Loss 0.50341	Accuracy 1.00000
Epoch [  2]: Loss 0.43743
Validation:	Loss 0.36247	Accuracy 1.00000
Epoch [  3]: Loss 0.31101
Validation:	Loss 0.25320	Accuracy 1.00000
Epoch [  4]: Loss 0.21069
Validation:	Loss 0.16292	Accuracy 1.00000
Epoch [  5]: Loss 0.13249
Validation:	Loss 0.10071	Accuracy 1.00000
Epoch [  6]: Loss 0.08251
Validation:	Loss 0.06391	Accuracy 1.00000
Epoch [  7]: Loss 0.05376
Validation:	Loss 0.04282	Accuracy 1.00000
Epoch [  8]: Loss 0.03722
Validation:	Loss 0.03076	Accuracy 1.00000
Epoch [  9]: Loss 0.02751
Validation:	Loss 0.02355	Accuracy 1.00000
Epoch [ 10]: Loss 0.02152
Validation:	Loss 0.01893	Accuracy 1.00000
Epoch [ 11]: Loss 0.01759
Validation:	Loss 0.01578	Accuracy 1.00000
Epoch [ 12]: Loss 0.01484
Validation:	Loss 0.01352	Accuracy 1.00000
Epoch [ 13]: Loss 0.01283
Validation:	Loss 0.01182	Accuracy 1.00000
Epoch [ 14]: Loss 0.01130
Validation:	Loss 0.01051	Accuracy 1.00000
Epoch [ 15]: Loss 0.01011
Validation:	Loss 0.00946	Accuracy 1.00000
Epoch [ 16]: Loss 0.00913
Validation:	Loss 0.00859	Accuracy 1.00000
Epoch [ 17]: Loss 0.00833
Validation:	Loss 0.00786	Accuracy 1.00000
Epoch [ 18]: Loss 0.00764
Validation:	Loss 0.00723	Accuracy 1.00000
Epoch [ 19]: Loss 0.00705
Validation:	Loss 0.00669	Accuracy 1.00000
Epoch [ 20]: Loss 0.00653
Validation:	Loss 0.00622	Accuracy 1.00000
Epoch [ 21]: Loss 0.00608
Validation:	Loss 0.00580	Accuracy 1.00000
Epoch [ 22]: Loss 0.00569
Validation:	Loss 0.00543	Accuracy 1.00000
Epoch [ 23]: Loss 0.00532
Validation:	Loss 0.00510	Accuracy 1.00000
Epoch [ 24]: Loss 0.00501
Validation:	Loss 0.00480	Accuracy 1.00000
Epoch [ 25]: Loss 0.00471
Validation:	Loss 0.00452	Accuracy 1.00000

```

We can also train the compact model with the exact same code!

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.59511
Validation:	Loss 0.46785	Accuracy 1.00000
Epoch [  2]: Loss 0.41732
Validation:	Loss 0.34381	Accuracy 1.00000
Epoch [  3]: Loss 0.30430
Validation:	Loss 0.26310	Accuracy 1.00000
Epoch [  4]: Loss 0.23311
Validation:	Loss 0.20590	Accuracy 1.00000
Epoch [  5]: Loss 0.17950
Validation:	Loss 0.15898	Accuracy 1.00000
Epoch [  6]: Loss 0.13829
Validation:	Loss 0.12064	Accuracy 1.00000
Epoch [  7]: Loss 0.10425
Validation:	Loss 0.09064	Accuracy 1.00000
Epoch [  8]: Loss 0.07862
Validation:	Loss 0.06791	Accuracy 1.00000
Epoch [  9]: Loss 0.05913
Validation:	Loss 0.05203	Accuracy 1.00000
Epoch [ 10]: Loss 0.04582
Validation:	Loss 0.04131	Accuracy 1.00000
Epoch [ 11]: Loss 0.03681
Validation:	Loss 0.03400	Accuracy 1.00000
Epoch [ 12]: Loss 0.03066
Validation:	Loss 0.02882	Accuracy 1.00000
Epoch [ 13]: Loss 0.02615
Validation:	Loss 0.02499	Accuracy 1.00000
Epoch [ 14]: Loss 0.02285
Validation:	Loss 0.02203	Accuracy 1.00000
Epoch [ 15]: Loss 0.02021
Validation:	Loss 0.01967	Accuracy 1.00000
Epoch [ 16]: Loss 0.01806
Validation:	Loss 0.01772	Accuracy 1.00000
Epoch [ 17]: Loss 0.01634
Validation:	Loss 0.01608	Accuracy 1.00000
Epoch [ 18]: Loss 0.01483
Validation:	Loss 0.01469	Accuracy 1.00000
Epoch [ 19]: Loss 0.01360
Validation:	Loss 0.01350	Accuracy 1.00000
Epoch [ 20]: Loss 0.01256
Validation:	Loss 0.01247	Accuracy 1.00000
Epoch [ 21]: Loss 0.01161
Validation:	Loss 0.01157	Accuracy 1.00000
Epoch [ 22]: Loss 0.01081
Validation:	Loss 0.01078	Accuracy 1.00000
Epoch [ 23]: Loss 0.01006
Validation:	Loss 0.01007	Accuracy 1.00000
Epoch [ 24]: Loss 0.00946
Validation:	Loss 0.00945	Accuracy 1.00000
Epoch [ 25]: Loss 0.00887
Validation:	Loss 0.00889	Accuracy 1.00000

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
Julia Version 1.13.4
Commit c1ac32ab733 (2026-11-13 17:30 UTC)
Build Info:
  Official https://julialang.org release
Platform Info:
  OS: Linux (x86_64-linux-gnu)
  CPU: 4 × AMD EPYC 9V74 80-Core Processor
  WORD_SIZE: 64
  LLVM: libLLVM-20.1.8 (ORCJIT, znver4)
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
