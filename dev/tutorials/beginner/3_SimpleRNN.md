---
url: /dev/tutorials/beginner/3_SimpleRNN.md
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
Epoch [  1]: Loss 0.52366
Validation:	Loss 0.40328	Accuracy 1.00000
Epoch [  2]: Loss 0.33626
Validation:	Loss 0.26720	Accuracy 1.00000
Epoch [  3]: Loss 0.22478
Validation:	Loss 0.17658	Accuracy 1.00000
Epoch [  4]: Loss 0.14803
Validation:	Loss 0.11259	Accuracy 1.00000
Epoch [  5]: Loss 0.09335
Validation:	Loss 0.06954	Accuracy 1.00000
Epoch [  6]: Loss 0.05813
Validation:	Loss 0.04497	Accuracy 1.00000
Epoch [  7]: Loss 0.03892
Validation:	Loss 0.03172	Accuracy 1.00000
Epoch [  8]: Loss 0.02835
Validation:	Loss 0.02405	Accuracy 1.00000
Epoch [  9]: Loss 0.02200
Validation:	Loss 0.01925	Accuracy 1.00000
Epoch [ 10]: Loss 0.01791
Validation:	Loss 0.01605	Accuracy 1.00000
Epoch [ 11]: Loss 0.01512
Validation:	Loss 0.01380	Accuracy 1.00000
Epoch [ 12]: Loss 0.01311
Validation:	Loss 0.01213	Accuracy 1.00000
Epoch [ 13]: Loss 0.01160
Validation:	Loss 0.01084	Accuracy 1.00000
Epoch [ 14]: Loss 0.01041
Validation:	Loss 0.00980	Accuracy 1.00000
Epoch [ 15]: Loss 0.00945
Validation:	Loss 0.00894	Accuracy 1.00000
Epoch [ 16]: Loss 0.00863
Validation:	Loss 0.00821	Accuracy 1.00000
Epoch [ 17]: Loss 0.00795
Validation:	Loss 0.00758	Accuracy 1.00000
Epoch [ 18]: Loss 0.00735
Validation:	Loss 0.00703	Accuracy 1.00000
Epoch [ 19]: Loss 0.00683
Validation:	Loss 0.00654	Accuracy 1.00000
Epoch [ 20]: Loss 0.00636
Validation:	Loss 0.00611	Accuracy 1.00000
Epoch [ 21]: Loss 0.00595
Validation:	Loss 0.00573	Accuracy 1.00000
Epoch [ 22]: Loss 0.00558
Validation:	Loss 0.00538	Accuracy 1.00000
Epoch [ 23]: Loss 0.00525
Validation:	Loss 0.00507	Accuracy 1.00000
Epoch [ 24]: Loss 0.00495
Validation:	Loss 0.00478	Accuracy 1.00000
Epoch [ 25]: Loss 0.00467
Validation:	Loss 0.00453	Accuracy 1.00000

```

We can also train the compact model with the exact same code!

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.43097
Validation:	Loss 0.34428	Accuracy 1.00000
Epoch [  2]: Loss 0.29756
Validation:	Loss 0.24725	Accuracy 1.00000
Epoch [  3]: Loss 0.21476
Validation:	Loss 0.18175	Accuracy 1.00000
Epoch [  4]: Loss 0.15545
Validation:	Loss 0.13127	Accuracy 1.00000
Epoch [  5]: Loss 0.11096
Validation:	Loss 0.09187	Accuracy 1.00000
Epoch [  6]: Loss 0.07733
Validation:	Loss 0.06321	Accuracy 1.00000
Epoch [  7]: Loss 0.05387
Validation:	Loss 0.04407	Accuracy 1.00000
Epoch [  8]: Loss 0.03795
Validation:	Loss 0.03216	Accuracy 1.00000
Epoch [  9]: Loss 0.02844
Validation:	Loss 0.02458	Accuracy 1.00000
Epoch [ 10]: Loss 0.02211
Validation:	Loss 0.01955	Accuracy 1.00000
Epoch [ 11]: Loss 0.01785
Validation:	Loss 0.01603	Accuracy 1.00000
Epoch [ 12]: Loss 0.01480
Validation:	Loss 0.01344	Accuracy 1.00000
Epoch [ 13]: Loss 0.01255
Validation:	Loss 0.01156	Accuracy 1.00000
Epoch [ 14]: Loss 0.01087
Validation:	Loss 0.01010	Accuracy 1.00000
Epoch [ 15]: Loss 0.00955
Validation:	Loss 0.00893	Accuracy 1.00000
Epoch [ 16]: Loss 0.00849
Validation:	Loss 0.00800	Accuracy 1.00000
Epoch [ 17]: Loss 0.00764
Validation:	Loss 0.00722	Accuracy 1.00000
Epoch [ 18]: Loss 0.00692
Validation:	Loss 0.00657	Accuracy 1.00000
Epoch [ 19]: Loss 0.00632
Validation:	Loss 0.00601	Accuracy 1.00000
Epoch [ 20]: Loss 0.00579
Validation:	Loss 0.00553	Accuracy 1.00000
Epoch [ 21]: Loss 0.00534
Validation:	Loss 0.00511	Accuracy 1.00000
Epoch [ 22]: Loss 0.00494
Validation:	Loss 0.00474	Accuracy 1.00000
Epoch [ 23]: Loss 0.00459
Validation:	Loss 0.00441	Accuracy 1.00000
Epoch [ 24]: Loss 0.00428
Validation:	Loss 0.00411	Accuracy 1.00000
Epoch [ 25]: Loss 0.00400
Validation:	Loss 0.00384	Accuracy 1.00000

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
  CPU: 4 × AMD EPYC 9V45 96-Core Processor
  WORD_SIZE: 64
  LLVM: libLLVM-20.1.8 (ORCJIT, znver5)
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
