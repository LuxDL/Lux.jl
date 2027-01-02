---
url: /previews/PR1905/tutorials/beginner/3_SimpleRNN.md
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
Epoch [  1]: Loss 0.58080
Validation:	Loss 0.45642	Accuracy 1.00000
Epoch [  2]: Loss 0.38582
Validation:	Loss 0.29969	Accuracy 1.00000
Epoch [  3]: Loss 0.25500
Validation:	Loss 0.20206	Accuracy 1.00000
Epoch [  4]: Loss 0.17331
Validation:	Loss 0.13938	Accuracy 1.00000
Epoch [  5]: Loss 0.12059
Validation:	Loss 0.09749	Accuracy 1.00000
Epoch [  6]: Loss 0.08494
Validation:	Loss 0.06959	Accuracy 1.00000
Epoch [  7]: Loss 0.06128
Validation:	Loss 0.05117	Accuracy 1.00000
Epoch [  8]: Loss 0.04569
Validation:	Loss 0.03892	Accuracy 1.00000
Epoch [  9]: Loss 0.03527
Validation:	Loss 0.03071	Accuracy 1.00000
Epoch [ 10]: Loss 0.02822
Validation:	Loss 0.02510	Accuracy 1.00000
Epoch [ 11]: Loss 0.02337
Validation:	Loss 0.02114	Accuracy 1.00000
Epoch [ 12]: Loss 0.01988
Validation:	Loss 0.01822	Accuracy 1.00000
Epoch [ 13]: Loss 0.01724
Validation:	Loss 0.01599	Accuracy 1.00000
Epoch [ 14]: Loss 0.01524
Validation:	Loss 0.01422	Accuracy 1.00000
Epoch [ 15]: Loss 0.01361
Validation:	Loss 0.01279	Accuracy 1.00000
Epoch [ 16]: Loss 0.01229
Validation:	Loss 0.01160	Accuracy 1.00000
Epoch [ 17]: Loss 0.01117
Validation:	Loss 0.01059	Accuracy 1.00000
Epoch [ 18]: Loss 0.01022
Validation:	Loss 0.00973	Accuracy 1.00000
Epoch [ 19]: Loss 0.00941
Validation:	Loss 0.00897	Accuracy 1.00000
Epoch [ 20]: Loss 0.00871
Validation:	Loss 0.00832	Accuracy 1.00000
Epoch [ 21]: Loss 0.00808
Validation:	Loss 0.00774	Accuracy 1.00000
Epoch [ 22]: Loss 0.00754
Validation:	Loss 0.00723	Accuracy 1.00000
Epoch [ 23]: Loss 0.00703
Validation:	Loss 0.00677	Accuracy 1.00000
Epoch [ 24]: Loss 0.00660
Validation:	Loss 0.00636	Accuracy 1.00000
Epoch [ 25]: Loss 0.00621
Validation:	Loss 0.00599	Accuracy 1.00000

```

We can also train the compact model with the exact same code!

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.70419
Validation:	Loss 0.60759	Accuracy 1.00000
Epoch [  2]: Loss 0.53935
Validation:	Loss 0.44525	Accuracy 1.00000
Epoch [  3]: Loss 0.39489
Validation:	Loss 0.31628	Accuracy 1.00000
Epoch [  4]: Loss 0.28115
Validation:	Loss 0.22338	Accuracy 1.00000
Epoch [  5]: Loss 0.19592
Validation:	Loss 0.15485	Accuracy 1.00000
Epoch [  6]: Loss 0.13481
Validation:	Loss 0.10949	Accuracy 1.00000
Epoch [  7]: Loss 0.09597
Validation:	Loss 0.07940	Accuracy 1.00000
Epoch [  8]: Loss 0.07005
Validation:	Loss 0.05892	Accuracy 1.00000
Epoch [  9]: Loss 0.05263
Validation:	Loss 0.04503	Accuracy 1.00000
Epoch [ 10]: Loss 0.04087
Validation:	Loss 0.03565	Accuracy 1.00000
Epoch [ 11]: Loss 0.03290
Validation:	Loss 0.02924	Accuracy 1.00000
Epoch [ 12]: Loss 0.02735
Validation:	Loss 0.02468	Accuracy 1.00000
Epoch [ 13]: Loss 0.02337
Validation:	Loss 0.02134	Accuracy 1.00000
Epoch [ 14]: Loss 0.02037
Validation:	Loss 0.01879	Accuracy 1.00000
Epoch [ 15]: Loss 0.01805
Validation:	Loss 0.01678	Accuracy 1.00000
Epoch [ 16]: Loss 0.01620
Validation:	Loss 0.01515	Accuracy 1.00000
Epoch [ 17]: Loss 0.01468
Validation:	Loss 0.01380	Accuracy 1.00000
Epoch [ 18]: Loss 0.01342
Validation:	Loss 0.01266	Accuracy 1.00000
Epoch [ 19]: Loss 0.01232
Validation:	Loss 0.01168	Accuracy 1.00000
Epoch [ 20]: Loss 0.01141
Validation:	Loss 0.01083	Accuracy 1.00000
Epoch [ 21]: Loss 0.01060
Validation:	Loss 0.01009	Accuracy 1.00000
Epoch [ 22]: Loss 0.00987
Validation:	Loss 0.00943	Accuracy 1.00000
Epoch [ 23]: Loss 0.00925
Validation:	Loss 0.00884	Accuracy 1.00000
Epoch [ 24]: Loss 0.00868
Validation:	Loss 0.00831	Accuracy 1.00000
Epoch [ 25]: Loss 0.00817
Validation:	Loss 0.00783	Accuracy 1.00000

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
