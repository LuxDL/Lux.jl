---
url: /previews/PR1845/tutorials/beginner/3_SimpleRNN.md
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
Epoch [  1]: Loss 0.54519
Validation:	Loss 0.43433	Accuracy 1.00000
Epoch [  2]: Loss 0.37399
Validation:	Loss 0.29880	Accuracy 1.00000
Epoch [  3]: Loss 0.25555
Validation:	Loss 0.20338	Accuracy 1.00000
Epoch [  4]: Loss 0.17477
Validation:	Loss 0.13898	Accuracy 1.00000
Epoch [  5]: Loss 0.11932
Validation:	Loss 0.09524	Accuracy 1.00000
Epoch [  6]: Loss 0.08223
Validation:	Loss 0.06605	Accuracy 1.00000
Epoch [  7]: Loss 0.05751
Validation:	Loss 0.04696	Accuracy 1.00000
Epoch [  8]: Loss 0.04143
Validation:	Loss 0.03466	Accuracy 1.00000
Epoch [  9]: Loss 0.03108
Validation:	Loss 0.02671	Accuracy 1.00000
Epoch [ 10]: Loss 0.02443
Validation:	Loss 0.02144	Accuracy 1.00000
Epoch [ 11]: Loss 0.01984
Validation:	Loss 0.01790	Accuracy 1.00000
Epoch [ 12]: Loss 0.01683
Validation:	Loss 0.01545	Accuracy 1.00000
Epoch [ 13]: Loss 0.01466
Validation:	Loss 0.01366	Accuracy 1.00000
Epoch [ 14]: Loss 0.01306
Validation:	Loss 0.01228	Accuracy 1.00000
Epoch [ 15]: Loss 0.01183
Validation:	Loss 0.01118	Accuracy 1.00000
Epoch [ 16]: Loss 0.01078
Validation:	Loss 0.01027	Accuracy 1.00000
Epoch [ 17]: Loss 0.00996
Validation:	Loss 0.00950	Accuracy 1.00000
Epoch [ 18]: Loss 0.00919
Validation:	Loss 0.00884	Accuracy 1.00000
Epoch [ 19]: Loss 0.00858
Validation:	Loss 0.00826	Accuracy 1.00000
Epoch [ 20]: Loss 0.00805
Validation:	Loss 0.00775	Accuracy 1.00000
Epoch [ 21]: Loss 0.00758
Validation:	Loss 0.00730	Accuracy 1.00000
Epoch [ 22]: Loss 0.00709
Validation:	Loss 0.00688	Accuracy 1.00000
Epoch [ 23]: Loss 0.00676
Validation:	Loss 0.00651	Accuracy 1.00000
Epoch [ 24]: Loss 0.00637
Validation:	Loss 0.00618	Accuracy 1.00000
Epoch [ 25]: Loss 0.00602
Validation:	Loss 0.00587	Accuracy 1.00000

```

We can also train the compact model with the exact same code!

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.69050
Validation:	Loss 0.60082	Accuracy 0.46875
Epoch [  2]: Loss 0.53671
Validation:	Loss 0.47042	Accuracy 1.00000
Epoch [  3]: Loss 0.41948
Validation:	Loss 0.36481	Accuracy 1.00000
Epoch [  4]: Loss 0.32157
Validation:	Loss 0.27527	Accuracy 1.00000
Epoch [  5]: Loss 0.23878
Validation:	Loss 0.19828	Accuracy 1.00000
Epoch [  6]: Loss 0.16925
Validation:	Loss 0.13752	Accuracy 1.00000
Epoch [  7]: Loss 0.11734
Validation:	Loss 0.09582	Accuracy 1.00000
Epoch [  8]: Loss 0.08248
Validation:	Loss 0.06777	Accuracy 1.00000
Epoch [  9]: Loss 0.05914
Validation:	Loss 0.04943	Accuracy 1.00000
Epoch [ 10]: Loss 0.04382
Validation:	Loss 0.03748	Accuracy 1.00000
Epoch [ 11]: Loss 0.03374
Validation:	Loss 0.02955	Accuracy 1.00000
Epoch [ 12]: Loss 0.02701
Validation:	Loss 0.02415	Accuracy 1.00000
Epoch [ 13]: Loss 0.02232
Validation:	Loss 0.02038	Accuracy 1.00000
Epoch [ 14]: Loss 0.01904
Validation:	Loss 0.01766	Accuracy 1.00000
Epoch [ 15]: Loss 0.01665
Validation:	Loss 0.01561	Accuracy 1.00000
Epoch [ 16]: Loss 0.01481
Validation:	Loss 0.01402	Accuracy 1.00000
Epoch [ 17]: Loss 0.01339
Validation:	Loss 0.01274	Accuracy 1.00000
Epoch [ 18]: Loss 0.01221
Validation:	Loss 0.01167	Accuracy 1.00000
Epoch [ 19]: Loss 0.01122
Validation:	Loss 0.01078	Accuracy 1.00000
Epoch [ 20]: Loss 0.01038
Validation:	Loss 0.01001	Accuracy 1.00000
Epoch [ 21]: Loss 0.00967
Validation:	Loss 0.00934	Accuracy 1.00000
Epoch [ 22]: Loss 0.00904
Validation:	Loss 0.00875	Accuracy 1.00000
Epoch [ 23]: Loss 0.00847
Validation:	Loss 0.00823	Accuracy 1.00000
Epoch [ 24]: Loss 0.00798
Validation:	Loss 0.00776	Accuracy 1.00000
Epoch [ 25]: Loss 0.00752
Validation:	Loss 0.00733	Accuracy 1.00000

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
