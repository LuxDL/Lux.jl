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
Epoch [  1]: Loss 0.53417
Validation:	Loss 0.41527	Accuracy 1.00000
Epoch [  2]: Loss 0.35337
Validation:	Loss 0.27298	Accuracy 1.00000
Epoch [  3]: Loss 0.23013
Validation:	Loss 0.17757	Accuracy 1.00000
Epoch [  4]: Loss 0.14798
Validation:	Loss 0.11411	Accuracy 1.00000
Epoch [  5]: Loss 0.09501
Validation:	Loss 0.07422	Accuracy 1.00000
Epoch [  6]: Loss 0.06254
Validation:	Loss 0.05010	Accuracy 1.00000
Epoch [  7]: Loss 0.04303
Validation:	Loss 0.03539	Accuracy 1.00000
Epoch [  8]: Loss 0.03109
Validation:	Loss 0.02636	Accuracy 1.00000
Epoch [  9]: Loss 0.02369
Validation:	Loss 0.02071	Accuracy 1.00000
Epoch [ 10]: Loss 0.01898
Validation:	Loss 0.01703	Accuracy 1.00000
Epoch [ 11]: Loss 0.01583
Validation:	Loss 0.01448	Accuracy 1.00000
Epoch [ 12]: Loss 0.01360
Validation:	Loss 0.01261	Accuracy 1.00000
Epoch [ 13]: Loss 0.01191
Validation:	Loss 0.01117	Accuracy 1.00000
Epoch [ 14]: Loss 0.01061
Validation:	Loss 0.01003	Accuracy 1.00000
Epoch [ 15]: Loss 0.00956
Validation:	Loss 0.00909	Accuracy 1.00000
Epoch [ 16]: Loss 0.00870
Validation:	Loss 0.00831	Accuracy 1.00000
Epoch [ 17]: Loss 0.00797
Validation:	Loss 0.00764	Accuracy 1.00000
Epoch [ 18]: Loss 0.00735
Validation:	Loss 0.00706	Accuracy 1.00000
Epoch [ 19]: Loss 0.00680
Validation:	Loss 0.00656	Accuracy 1.00000
Epoch [ 20]: Loss 0.00633
Validation:	Loss 0.00612	Accuracy 1.00000
Epoch [ 21]: Loss 0.00591
Validation:	Loss 0.00572	Accuracy 1.00000
Epoch [ 22]: Loss 0.00554
Validation:	Loss 0.00537	Accuracy 1.00000
Epoch [ 23]: Loss 0.00521
Validation:	Loss 0.00505	Accuracy 1.00000
Epoch [ 24]: Loss 0.00490
Validation:	Loss 0.00476	Accuracy 1.00000
Epoch [ 25]: Loss 0.00463
Validation:	Loss 0.00450	Accuracy 1.00000

```

We can also train the compact model with the exact same code!

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.63799
Validation:	Loss 0.51169	Accuracy 1.00000
Epoch [  2]: Loss 0.45333
Validation:	Loss 0.38774	Accuracy 1.00000
Epoch [  3]: Loss 0.34331
Validation:	Loss 0.29103	Accuracy 1.00000
Epoch [  4]: Loss 0.25250
Validation:	Loss 0.20545	Accuracy 1.00000
Epoch [  5]: Loss 0.17531
Validation:	Loss 0.13981	Accuracy 1.00000
Epoch [  6]: Loss 0.12032
Validation:	Loss 0.09738	Accuracy 1.00000
Epoch [  7]: Loss 0.08524
Validation:	Loss 0.07040	Accuracy 1.00000
Epoch [  8]: Loss 0.06246
Validation:	Loss 0.05278	Accuracy 1.00000
Epoch [  9]: Loss 0.04748
Validation:	Loss 0.04102	Accuracy 1.00000
Epoch [ 10]: Loss 0.03739
Validation:	Loss 0.03291	Accuracy 1.00000
Epoch [ 11]: Loss 0.03035
Validation:	Loss 0.02715	Accuracy 1.00000
Epoch [ 12]: Loss 0.02531
Validation:	Loss 0.02295	Accuracy 1.00000
Epoch [ 13]: Loss 0.02158
Validation:	Loss 0.01978	Accuracy 1.00000
Epoch [ 14]: Loss 0.01875
Validation:	Loss 0.01733	Accuracy 1.00000
Epoch [ 15]: Loss 0.01651
Validation:	Loss 0.01538	Accuracy 1.00000
Epoch [ 16]: Loss 0.01472
Validation:	Loss 0.01379	Accuracy 1.00000
Epoch [ 17]: Loss 0.01325
Validation:	Loss 0.01246	Accuracy 1.00000
Epoch [ 18]: Loss 0.01203
Validation:	Loss 0.01132	Accuracy 1.00000
Epoch [ 19]: Loss 0.01095
Validation:	Loss 0.01034	Accuracy 1.00000
Epoch [ 20]: Loss 0.01000
Validation:	Loss 0.00947	Accuracy 1.00000
Epoch [ 21]: Loss 0.00919
Validation:	Loss 0.00871	Accuracy 1.00000
Epoch [ 22]: Loss 0.00846
Validation:	Loss 0.00803	Accuracy 1.00000
Epoch [ 23]: Loss 0.00781
Validation:	Loss 0.00742	Accuracy 1.00000
Epoch [ 24]: Loss 0.00722
Validation:	Loss 0.00688	Accuracy 1.00000
Epoch [ 25]: Loss 0.00673
Validation:	Loss 0.00640	Accuracy 1.00000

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
