---
url: /previews/PR1928/tutorials/beginner/3_SimpleRNN.md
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
Epoch [  1]: Loss 0.68275
Validation:	Loss 0.56262	Accuracy 1.00000
Epoch [  2]: Loss 0.49189
Validation:	Loss 0.40680	Accuracy 1.00000
Epoch [  3]: Loss 0.36478
Validation:	Loss 0.30563	Accuracy 1.00000
Epoch [  4]: Loss 0.27292
Validation:	Loss 0.22548	Accuracy 1.00000
Epoch [  5]: Loss 0.19824
Validation:	Loss 0.16277	Accuracy 1.00000
Epoch [  6]: Loss 0.14211
Validation:	Loss 0.11608	Accuracy 1.00000
Epoch [  7]: Loss 0.10143
Validation:	Loss 0.08308	Accuracy 1.00000
Epoch [  8]: Loss 0.07324
Validation:	Loss 0.06075	Accuracy 1.00000
Epoch [  9]: Loss 0.05398
Validation:	Loss 0.04539	Accuracy 1.00000
Epoch [ 10]: Loss 0.04059
Validation:	Loss 0.03469	Accuracy 1.00000
Epoch [ 11]: Loss 0.03129
Validation:	Loss 0.02725	Accuracy 1.00000
Epoch [ 12]: Loss 0.02479
Validation:	Loss 0.02201	Accuracy 1.00000
Epoch [ 13]: Loss 0.02025
Validation:	Loss 0.01827	Accuracy 1.00000
Epoch [ 14]: Loss 0.01701
Validation:	Loss 0.01554	Accuracy 1.00000
Epoch [ 15]: Loss 0.01463
Validation:	Loss 0.01350	Accuracy 1.00000
Epoch [ 16]: Loss 0.01283
Validation:	Loss 0.01192	Accuracy 1.00000
Epoch [ 17]: Loss 0.01144
Validation:	Loss 0.01067	Accuracy 1.00000
Epoch [ 18]: Loss 0.01030
Validation:	Loss 0.00964	Accuracy 1.00000
Epoch [ 19]: Loss 0.00938
Validation:	Loss 0.00879	Accuracy 1.00000
Epoch [ 20]: Loss 0.00862
Validation:	Loss 0.00807	Accuracy 1.00000
Epoch [ 21]: Loss 0.00795
Validation:	Loss 0.00747	Accuracy 1.00000
Epoch [ 22]: Loss 0.00738
Validation:	Loss 0.00694	Accuracy 1.00000
Epoch [ 23]: Loss 0.00689
Validation:	Loss 0.00649	Accuracy 1.00000
Epoch [ 24]: Loss 0.00647
Validation:	Loss 0.00609	Accuracy 1.00000
Epoch [ 25]: Loss 0.00610
Validation:	Loss 0.00574	Accuracy 1.00000

```

We can also train the compact model with the exact same code!

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.56784
Validation:	Loss 0.40846	Accuracy 1.00000
Epoch [  2]: Loss 0.32256
Validation:	Loss 0.23162	Accuracy 1.00000
Epoch [  3]: Loss 0.19437
Validation:	Loss 0.14899	Accuracy 1.00000
Epoch [  4]: Loss 0.13045
Validation:	Loss 0.10236	Accuracy 1.00000
Epoch [  5]: Loss 0.09039
Validation:	Loss 0.07197	Accuracy 1.00000
Epoch [  6]: Loss 0.06358
Validation:	Loss 0.05188	Accuracy 1.00000
Epoch [  7]: Loss 0.04599
Validation:	Loss 0.03890	Accuracy 1.00000
Epoch [  8]: Loss 0.03485
Validation:	Loss 0.03052	Accuracy 1.00000
Epoch [  9]: Loss 0.02757
Validation:	Loss 0.02480	Accuracy 1.00000
Epoch [ 10]: Loss 0.02252
Validation:	Loss 0.02071	Accuracy 1.00000
Epoch [ 11]: Loss 0.01894
Validation:	Loss 0.01767	Accuracy 1.00000
Epoch [ 12]: Loss 0.01633
Validation:	Loss 0.01534	Accuracy 1.00000
Epoch [ 13]: Loss 0.01428
Validation:	Loss 0.01349	Accuracy 1.00000
Epoch [ 14]: Loss 0.01259
Validation:	Loss 0.01201	Accuracy 1.00000
Epoch [ 15]: Loss 0.01127
Validation:	Loss 0.01078	Accuracy 1.00000
Epoch [ 16]: Loss 0.01016
Validation:	Loss 0.00974	Accuracy 1.00000
Epoch [ 17]: Loss 0.00920
Validation:	Loss 0.00886	Accuracy 1.00000
Epoch [ 18]: Loss 0.00841
Validation:	Loss 0.00811	Accuracy 1.00000
Epoch [ 19]: Loss 0.00768
Validation:	Loss 0.00745	Accuracy 1.00000
Epoch [ 20]: Loss 0.00707
Validation:	Loss 0.00689	Accuracy 1.00000
Epoch [ 21]: Loss 0.00655
Validation:	Loss 0.00639	Accuracy 1.00000
Epoch [ 22]: Loss 0.00610
Validation:	Loss 0.00596	Accuracy 1.00000
Epoch [ 23]: Loss 0.00567
Validation:	Loss 0.00557	Accuracy 1.00000
Epoch [ 24]: Loss 0.00531
Validation:	Loss 0.00523	Accuracy 1.00000
Epoch [ 25]: Loss 0.00499
Validation:	Loss 0.00492	Accuracy 1.00000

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
Julia Version 1.13.6
Commit e9123f2d814 (2026-12-28 16:20 UTC)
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
