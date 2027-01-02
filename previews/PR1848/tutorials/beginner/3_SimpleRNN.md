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
Epoch [  1]: Loss 0.50477
Validation:	Loss 0.41661	Accuracy 1.00000
Epoch [  2]: Loss 0.36664
Validation:	Loss 0.30457	Accuracy 1.00000
Epoch [  3]: Loss 0.26985
Validation:	Loss 0.22462	Accuracy 1.00000
Epoch [  4]: Loss 0.19813
Validation:	Loss 0.16404	Accuracy 1.00000
Epoch [  5]: Loss 0.14500
Validation:	Loss 0.12037	Accuracy 1.00000
Epoch [  6]: Loss 0.10695
Validation:	Loss 0.09013	Accuracy 1.00000
Epoch [  7]: Loss 0.08106
Validation:	Loss 0.06952	Accuracy 1.00000
Epoch [  8]: Loss 0.06316
Validation:	Loss 0.05506	Accuracy 1.00000
Epoch [  9]: Loss 0.05042
Validation:	Loss 0.04441	Accuracy 1.00000
Epoch [ 10]: Loss 0.04086
Validation:	Loss 0.03622	Accuracy 1.00000
Epoch [ 11]: Loss 0.03346
Validation:	Loss 0.02983	Accuracy 1.00000
Epoch [ 12]: Loss 0.02771
Validation:	Loss 0.02490	Accuracy 1.00000
Epoch [ 13]: Loss 0.02330
Validation:	Loss 0.02115	Accuracy 1.00000
Epoch [ 14]: Loss 0.01991
Validation:	Loss 0.01826	Accuracy 1.00000
Epoch [ 15]: Loss 0.01732
Validation:	Loss 0.01601	Accuracy 1.00000
Epoch [ 16]: Loss 0.01529
Validation:	Loss 0.01421	Accuracy 1.00000
Epoch [ 17]: Loss 0.01361
Validation:	Loss 0.01276	Accuracy 1.00000
Epoch [ 18]: Loss 0.01232
Validation:	Loss 0.01158	Accuracy 1.00000
Epoch [ 19]: Loss 0.01117
Validation:	Loss 0.01059	Accuracy 1.00000
Epoch [ 20]: Loss 0.01028
Validation:	Loss 0.00974	Accuracy 1.00000
Epoch [ 21]: Loss 0.00947
Validation:	Loss 0.00900	Accuracy 1.00000
Epoch [ 22]: Loss 0.00876
Validation:	Loss 0.00834	Accuracy 1.00000
Epoch [ 23]: Loss 0.00813
Validation:	Loss 0.00773	Accuracy 1.00000
Epoch [ 24]: Loss 0.00752
Validation:	Loss 0.00717	Accuracy 1.00000
Epoch [ 25]: Loss 0.00697
Validation:	Loss 0.00664	Accuracy 1.00000

```

We can also train the compact model with the exact same code!

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.82832
Validation:	Loss 0.66545	Accuracy 0.55469
Epoch [  2]: Loss 0.59290
Validation:	Loss 0.48160	Accuracy 1.00000
Epoch [  3]: Loss 0.44286
Validation:	Loss 0.36887	Accuracy 1.00000
Epoch [  4]: Loss 0.34350
Validation:	Loss 0.28345	Accuracy 1.00000
Epoch [  5]: Loss 0.25996
Validation:	Loss 0.20786	Accuracy 1.00000
Epoch [  6]: Loss 0.18570
Validation:	Loss 0.14769	Accuracy 1.00000
Epoch [  7]: Loss 0.12862
Validation:	Loss 0.10400	Accuracy 1.00000
Epoch [  8]: Loss 0.09173
Validation:	Loss 0.07902	Accuracy 1.00000
Epoch [  9]: Loss 0.07067
Validation:	Loss 0.06269	Accuracy 1.00000
Epoch [ 10]: Loss 0.05677
Validation:	Loss 0.05150	Accuracy 1.00000
Epoch [ 11]: Loss 0.04720
Validation:	Loss 0.04333	Accuracy 1.00000
Epoch [ 12]: Loss 0.03998
Validation:	Loss 0.03709	Accuracy 1.00000
Epoch [ 13]: Loss 0.03439
Validation:	Loss 0.03219	Accuracy 1.00000
Epoch [ 14]: Loss 0.03003
Validation:	Loss 0.02827	Accuracy 1.00000
Epoch [ 15]: Loss 0.02653
Validation:	Loss 0.02509	Accuracy 1.00000
Epoch [ 16]: Loss 0.02367
Validation:	Loss 0.02248	Accuracy 1.00000
Epoch [ 17]: Loss 0.02129
Validation:	Loss 0.02032	Accuracy 1.00000
Epoch [ 18]: Loss 0.01933
Validation:	Loss 0.01850	Accuracy 1.00000
Epoch [ 19]: Loss 0.01764
Validation:	Loss 0.01694	Accuracy 1.00000
Epoch [ 20]: Loss 0.01620
Validation:	Loss 0.01560	Accuracy 1.00000
Epoch [ 21]: Loss 0.01497
Validation:	Loss 0.01443	Accuracy 1.00000
Epoch [ 22]: Loss 0.01386
Validation:	Loss 0.01340	Accuracy 1.00000
Epoch [ 23]: Loss 0.01289
Validation:	Loss 0.01248	Accuracy 1.00000
Epoch [ 24]: Loss 0.01204
Validation:	Loss 0.01166	Accuracy 1.00000
Epoch [ 25]: Loss 0.01126
Validation:	Loss 0.01092	Accuracy 1.00000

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
