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
Epoch [  1]: Loss 0.46971
Validation:	Loss 0.35430	Accuracy 1.00000
Epoch [  2]: Loss 0.29204
Validation:	Loss 0.23463	Accuracy 1.00000
Epoch [  3]: Loss 0.19243
Validation:	Loss 0.16034	Accuracy 1.00000
Epoch [  4]: Loss 0.13014
Validation:	Loss 0.10821	Accuracy 1.00000
Epoch [  5]: Loss 0.08752
Validation:	Loss 0.07182	Accuracy 1.00000
Epoch [  6]: Loss 0.05870
Validation:	Loss 0.04835	Accuracy 1.00000
Epoch [  7]: Loss 0.04092
Validation:	Loss 0.03411	Accuracy 1.00000
Epoch [  8]: Loss 0.03003
Validation:	Loss 0.02576	Accuracy 1.00000
Epoch [  9]: Loss 0.02338
Validation:	Loss 0.02055	Accuracy 1.00000
Epoch [ 10]: Loss 0.01900
Validation:	Loss 0.01703	Accuracy 1.00000
Epoch [ 11]: Loss 0.01594
Validation:	Loss 0.01452	Accuracy 1.00000
Epoch [ 12]: Loss 0.01371
Validation:	Loss 0.01264	Accuracy 1.00000
Epoch [ 13]: Loss 0.01201
Validation:	Loss 0.01117	Accuracy 1.00000
Epoch [ 14]: Loss 0.01067
Validation:	Loss 0.01000	Accuracy 1.00000
Epoch [ 15]: Loss 0.00958
Validation:	Loss 0.00903	Accuracy 1.00000
Epoch [ 16]: Loss 0.00869
Validation:	Loss 0.00821	Accuracy 1.00000
Epoch [ 17]: Loss 0.00793
Validation:	Loss 0.00751	Accuracy 1.00000
Epoch [ 18]: Loss 0.00727
Validation:	Loss 0.00691	Accuracy 1.00000
Epoch [ 19]: Loss 0.00671
Validation:	Loss 0.00637	Accuracy 1.00000
Epoch [ 20]: Loss 0.00621
Validation:	Loss 0.00591	Accuracy 1.00000
Epoch [ 21]: Loss 0.00577
Validation:	Loss 0.00549	Accuracy 1.00000
Epoch [ 22]: Loss 0.00538
Validation:	Loss 0.00512	Accuracy 1.00000
Epoch [ 23]: Loss 0.00503
Validation:	Loss 0.00479	Accuracy 1.00000
Epoch [ 24]: Loss 0.00471
Validation:	Loss 0.00450	Accuracy 1.00000
Epoch [ 25]: Loss 0.00443
Validation:	Loss 0.00423	Accuracy 1.00000

```

We can also train the compact model with the exact same code!

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.53620
Validation:	Loss 0.39682	Accuracy 1.00000
Epoch [  2]: Loss 0.33320
Validation:	Loss 0.26124	Accuracy 1.00000
Epoch [  3]: Loss 0.22309
Validation:	Loss 0.17746	Accuracy 1.00000
Epoch [  4]: Loss 0.15255
Validation:	Loss 0.12230	Accuracy 1.00000
Epoch [  5]: Loss 0.10615
Validation:	Loss 0.08652	Accuracy 1.00000
Epoch [  6]: Loss 0.07668
Validation:	Loss 0.06397	Accuracy 1.00000
Epoch [  7]: Loss 0.05777
Validation:	Loss 0.04942	Accuracy 1.00000
Epoch [  8]: Loss 0.04554
Validation:	Loss 0.03962	Accuracy 1.00000
Epoch [  9]: Loss 0.03692
Validation:	Loss 0.03271	Accuracy 1.00000
Epoch [ 10]: Loss 0.03102
Validation:	Loss 0.02767	Accuracy 1.00000
Epoch [ 11]: Loss 0.02637
Validation:	Loss 0.02387	Accuracy 1.00000
Epoch [ 12]: Loss 0.02290
Validation:	Loss 0.02091	Accuracy 1.00000
Epoch [ 13]: Loss 0.02015
Validation:	Loss 0.01856	Accuracy 1.00000
Epoch [ 14]: Loss 0.01798
Validation:	Loss 0.01664	Accuracy 1.00000
Epoch [ 15]: Loss 0.01623
Validation:	Loss 0.01505	Accuracy 1.00000
Epoch [ 16]: Loss 0.01469
Validation:	Loss 0.01372	Accuracy 1.00000
Epoch [ 17]: Loss 0.01342
Validation:	Loss 0.01257	Accuracy 1.00000
Epoch [ 18]: Loss 0.01236
Validation:	Loss 0.01159	Accuracy 1.00000
Epoch [ 19]: Loss 0.01142
Validation:	Loss 0.01073	Accuracy 1.00000
Epoch [ 20]: Loss 0.01055
Validation:	Loss 0.00997	Accuracy 1.00000
Epoch [ 21]: Loss 0.00988
Validation:	Loss 0.00931	Accuracy 1.00000
Epoch [ 22]: Loss 0.00917
Validation:	Loss 0.00871	Accuracy 1.00000
Epoch [ 23]: Loss 0.00861
Validation:	Loss 0.00818	Accuracy 1.00000
Epoch [ 24]: Loss 0.00811
Validation:	Loss 0.00770	Accuracy 1.00000
Epoch [ 25]: Loss 0.00765
Validation:	Loss 0.00726	Accuracy 1.00000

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
