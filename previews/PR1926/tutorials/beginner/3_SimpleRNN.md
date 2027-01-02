---
url: /previews/PR1926/tutorials/beginner/3_SimpleRNN.md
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
Epoch [  1]: Loss 0.46414
Validation:	Loss 0.34367	Accuracy 1.00000
Epoch [  2]: Loss 0.28330
Validation:	Loss 0.21337	Accuracy 1.00000
Epoch [  3]: Loss 0.18063
Validation:	Loss 0.13977	Accuracy 1.00000
Epoch [  4]: Loss 0.11892
Validation:	Loss 0.09117	Accuracy 1.00000
Epoch [  5]: Loss 0.07699
Validation:	Loss 0.05891	Accuracy 1.00000
Epoch [  6]: Loss 0.05018
Validation:	Loss 0.03989	Accuracy 1.00000
Epoch [  7]: Loss 0.03486
Validation:	Loss 0.02898	Accuracy 1.00000
Epoch [  8]: Loss 0.02595
Validation:	Loss 0.02235	Accuracy 1.00000
Epoch [  9]: Loss 0.02042
Validation:	Loss 0.01807	Accuracy 1.00000
Epoch [ 10]: Loss 0.01677
Validation:	Loss 0.01514	Accuracy 1.00000
Epoch [ 11]: Loss 0.01421
Validation:	Loss 0.01299	Accuracy 1.00000
Epoch [ 12]: Loss 0.01228
Validation:	Loss 0.01133	Accuracy 1.00000
Epoch [ 13]: Loss 0.01083
Validation:	Loss 0.01013	Accuracy 1.00000
Epoch [ 14]: Loss 0.00974
Validation:	Loss 0.00915	Accuracy 1.00000
Epoch [ 15]: Loss 0.00882
Validation:	Loss 0.00830	Accuracy 1.00000
Epoch [ 16]: Loss 0.00801
Validation:	Loss 0.00760	Accuracy 1.00000
Epoch [ 17]: Loss 0.00735
Validation:	Loss 0.00699	Accuracy 1.00000
Epoch [ 18]: Loss 0.00677
Validation:	Loss 0.00645	Accuracy 1.00000
Epoch [ 19]: Loss 0.00626
Validation:	Loss 0.00598	Accuracy 1.00000
Epoch [ 20]: Loss 0.00581
Validation:	Loss 0.00556	Accuracy 1.00000
Epoch [ 21]: Loss 0.00541
Validation:	Loss 0.00519	Accuracy 1.00000
Epoch [ 22]: Loss 0.00505
Validation:	Loss 0.00485	Accuracy 1.00000
Epoch [ 23]: Loss 0.00473
Validation:	Loss 0.00455	Accuracy 1.00000
Epoch [ 24]: Loss 0.00444
Validation:	Loss 0.00428	Accuracy 1.00000
Epoch [ 25]: Loss 0.00418
Validation:	Loss 0.00403	Accuracy 1.00000

```

We can also train the compact model with the exact same code!

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.60581
Validation:	Loss 0.50796	Accuracy 1.00000
Epoch [  2]: Loss 0.44429
Validation:	Loss 0.38705	Accuracy 1.00000
Epoch [  3]: Loss 0.33250
Validation:	Loss 0.29144	Accuracy 1.00000
Epoch [  4]: Loss 0.24840
Validation:	Loss 0.21342	Accuracy 1.00000
Epoch [  5]: Loss 0.18126
Validation:	Loss 0.15052	Accuracy 1.00000
Epoch [  6]: Loss 0.12910
Validation:	Loss 0.10649	Accuracy 1.00000
Epoch [  7]: Loss 0.09377
Validation:	Loss 0.07743	Accuracy 1.00000
Epoch [  8]: Loss 0.07017
Validation:	Loss 0.05842	Accuracy 1.00000
Epoch [  9]: Loss 0.05431
Validation:	Loss 0.04557	Accuracy 1.00000
Epoch [ 10]: Loss 0.04334
Validation:	Loss 0.03661	Accuracy 1.00000
Epoch [ 11]: Loss 0.03533
Validation:	Loss 0.03015	Accuracy 1.00000
Epoch [ 12]: Loss 0.02944
Validation:	Loss 0.02532	Accuracy 1.00000
Epoch [ 13]: Loss 0.02500
Validation:	Loss 0.02163	Accuracy 1.00000
Epoch [ 14]: Loss 0.02151
Validation:	Loss 0.01877	Accuracy 1.00000
Epoch [ 15]: Loss 0.01881
Validation:	Loss 0.01653	Accuracy 1.00000
Epoch [ 16]: Loss 0.01660
Validation:	Loss 0.01473	Accuracy 1.00000
Epoch [ 17]: Loss 0.01480
Validation:	Loss 0.01326	Accuracy 1.00000
Epoch [ 18]: Loss 0.01343
Validation:	Loss 0.01205	Accuracy 1.00000
Epoch [ 19]: Loss 0.01225
Validation:	Loss 0.01103	Accuracy 1.00000
Epoch [ 20]: Loss 0.01123
Validation:	Loss 0.01016	Accuracy 1.00000
Epoch [ 21]: Loss 0.01037
Validation:	Loss 0.00940	Accuracy 1.00000
Epoch [ 22]: Loss 0.00962
Validation:	Loss 0.00875	Accuracy 1.00000
Epoch [ 23]: Loss 0.00898
Validation:	Loss 0.00817	Accuracy 1.00000
Epoch [ 24]: Loss 0.00836
Validation:	Loss 0.00765	Accuracy 1.00000
Epoch [ 25]: Loss 0.00786
Validation:	Loss 0.00719	Accuracy 1.00000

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
  CPU: 4 × INTEL(R) XEON(R) PLATINUM 8573C
  WORD_SIZE: 64
  LLVM: libLLVM-20.1.8 (ORCJIT, emeraldrapids)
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
