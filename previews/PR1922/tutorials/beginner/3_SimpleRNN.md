---
url: /previews/PR1922/tutorials/beginner/3_SimpleRNN.md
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
Epoch [  1]: Loss 0.63107
Validation:	Loss 0.54517	Accuracy 1.00000
Epoch [  2]: Loss 0.49311
Validation:	Loss 0.42162	Accuracy 1.00000
Epoch [  3]: Loss 0.37905
Validation:	Loss 0.31837	Accuracy 1.00000
Epoch [  4]: Loss 0.28176
Validation:	Loss 0.23053	Accuracy 1.00000
Epoch [  5]: Loss 0.20120
Validation:	Loss 0.16130	Accuracy 1.00000
Epoch [  6]: Loss 0.14129
Validation:	Loss 0.11347	Accuracy 1.00000
Epoch [  7]: Loss 0.10053
Validation:	Loss 0.08315	Accuracy 1.00000
Epoch [  8]: Loss 0.07570
Validation:	Loss 0.06419	Accuracy 1.00000
Epoch [  9]: Loss 0.05942
Validation:	Loss 0.05179	Accuracy 1.00000
Epoch [ 10]: Loss 0.04844
Validation:	Loss 0.04329	Accuracy 1.00000
Epoch [ 11]: Loss 0.04142
Validation:	Loss 0.03710	Accuracy 1.00000
Epoch [ 12]: Loss 0.03543
Validation:	Loss 0.03243	Accuracy 1.00000
Epoch [ 13]: Loss 0.03131
Validation:	Loss 0.02875	Accuracy 1.00000
Epoch [ 14]: Loss 0.02787
Validation:	Loss 0.02580	Accuracy 1.00000
Epoch [ 15]: Loss 0.02517
Validation:	Loss 0.02337	Accuracy 1.00000
Epoch [ 16]: Loss 0.02276
Validation:	Loss 0.02134	Accuracy 1.00000
Epoch [ 17]: Loss 0.02093
Validation:	Loss 0.01960	Accuracy 1.00000
Epoch [ 18]: Loss 0.01937
Validation:	Loss 0.01809	Accuracy 1.00000
Epoch [ 19]: Loss 0.01796
Validation:	Loss 0.01677	Accuracy 1.00000
Epoch [ 20]: Loss 0.01653
Validation:	Loss 0.01561	Accuracy 1.00000
Epoch [ 21]: Loss 0.01537
Validation:	Loss 0.01458	Accuracy 1.00000
Epoch [ 22]: Loss 0.01448
Validation:	Loss 0.01364	Accuracy 1.00000
Epoch [ 23]: Loss 0.01348
Validation:	Loss 0.01280	Accuracy 1.00000
Epoch [ 24]: Loss 0.01266
Validation:	Loss 0.01202	Accuracy 1.00000
Epoch [ 25]: Loss 0.01194
Validation:	Loss 0.01129	Accuracy 1.00000

```

We can also train the compact model with the exact same code!

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.61878
Validation:	Loss 0.47687	Accuracy 1.00000
Epoch [  2]: Loss 0.41777
Validation:	Loss 0.34045	Accuracy 1.00000
Epoch [  3]: Loss 0.30929
Validation:	Loss 0.25431	Accuracy 1.00000
Epoch [  4]: Loss 0.23101
Validation:	Loss 0.18701	Accuracy 1.00000
Epoch [  5]: Loss 0.16788
Validation:	Loss 0.13371	Accuracy 1.00000
Epoch [  6]: Loss 0.11854
Validation:	Loss 0.09406	Accuracy 1.00000
Epoch [  7]: Loss 0.08344
Validation:	Loss 0.06667	Accuracy 1.00000
Epoch [  8]: Loss 0.05949
Validation:	Loss 0.04877	Accuracy 1.00000
Epoch [  9]: Loss 0.04401
Validation:	Loss 0.03713	Accuracy 1.00000
Epoch [ 10]: Loss 0.03395
Validation:	Loss 0.02940	Accuracy 1.00000
Epoch [ 11]: Loss 0.02719
Validation:	Loss 0.02412	Accuracy 1.00000
Epoch [ 12]: Loss 0.02258
Validation:	Loss 0.02037	Accuracy 1.00000
Epoch [ 13]: Loss 0.01925
Validation:	Loss 0.01761	Accuracy 1.00000
Epoch [ 14]: Loss 0.01677
Validation:	Loss 0.01550	Accuracy 1.00000
Epoch [ 15]: Loss 0.01487
Validation:	Loss 0.01384	Accuracy 1.00000
Epoch [ 16]: Loss 0.01333
Validation:	Loss 0.01249	Accuracy 1.00000
Epoch [ 17]: Loss 0.01209
Validation:	Loss 0.01138	Accuracy 1.00000
Epoch [ 18]: Loss 0.01105
Validation:	Loss 0.01045	Accuracy 1.00000
Epoch [ 19]: Loss 0.01017
Validation:	Loss 0.00965	Accuracy 1.00000
Epoch [ 20]: Loss 0.00941
Validation:	Loss 0.00895	Accuracy 1.00000
Epoch [ 21]: Loss 0.00875
Validation:	Loss 0.00835	Accuracy 1.00000
Epoch [ 22]: Loss 0.00817
Validation:	Loss 0.00781	Accuracy 1.00000
Epoch [ 23]: Loss 0.00766
Validation:	Loss 0.00733	Accuracy 1.00000
Epoch [ 24]: Loss 0.00721
Validation:	Loss 0.00690	Accuracy 1.00000
Epoch [ 25]: Loss 0.00678
Validation:	Loss 0.00651	Accuracy 1.00000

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
