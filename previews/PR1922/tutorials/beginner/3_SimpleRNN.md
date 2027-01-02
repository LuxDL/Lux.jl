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
Epoch [  1]: Loss 0.42288
Validation:	Loss 0.31679	Accuracy 1.00000
Epoch [  2]: Loss 0.26751
Validation:	Loss 0.20674	Accuracy 1.00000
Epoch [  3]: Loss 0.18019
Validation:	Loss 0.14248	Accuracy 1.00000
Epoch [  4]: Loss 0.12429
Validation:	Loss 0.09812	Accuracy 1.00000
Epoch [  5]: Loss 0.08582
Validation:	Loss 0.06778	Accuracy 1.00000
Epoch [  6]: Loss 0.05956
Validation:	Loss 0.04767	Accuracy 1.00000
Epoch [  7]: Loss 0.04228
Validation:	Loss 0.03469	Accuracy 1.00000
Epoch [  8]: Loss 0.03120
Validation:	Loss 0.02635	Accuracy 1.00000
Epoch [  9]: Loss 0.02411
Validation:	Loss 0.02086	Accuracy 1.00000
Epoch [ 10]: Loss 0.01935
Validation:	Loss 0.01714	Accuracy 1.00000
Epoch [ 11]: Loss 0.01606
Validation:	Loss 0.01449	Accuracy 1.00000
Epoch [ 12]: Loss 0.01370
Validation:	Loss 0.01252	Accuracy 1.00000
Epoch [ 13]: Loss 0.01191
Validation:	Loss 0.01101	Accuracy 1.00000
Epoch [ 14]: Loss 0.01055
Validation:	Loss 0.00981	Accuracy 1.00000
Epoch [ 15]: Loss 0.00944
Validation:	Loss 0.00883	Accuracy 1.00000
Epoch [ 16]: Loss 0.00853
Validation:	Loss 0.00802	Accuracy 1.00000
Epoch [ 17]: Loss 0.00777
Validation:	Loss 0.00733	Accuracy 1.00000
Epoch [ 18]: Loss 0.00712
Validation:	Loss 0.00675	Accuracy 1.00000
Epoch [ 19]: Loss 0.00656
Validation:	Loss 0.00623	Accuracy 1.00000
Epoch [ 20]: Loss 0.00607
Validation:	Loss 0.00579	Accuracy 1.00000
Epoch [ 21]: Loss 0.00565
Validation:	Loss 0.00539	Accuracy 1.00000
Epoch [ 22]: Loss 0.00527
Validation:	Loss 0.00504	Accuracy 1.00000
Epoch [ 23]: Loss 0.00492
Validation:	Loss 0.00472	Accuracy 1.00000
Epoch [ 24]: Loss 0.00462
Validation:	Loss 0.00443	Accuracy 1.00000
Epoch [ 25]: Loss 0.00434
Validation:	Loss 0.00418	Accuracy 1.00000

```

We can also train the compact model with the exact same code!

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.60680
Validation:	Loss 0.49407	Accuracy 1.00000
Epoch [  2]: Loss 0.42329
Validation:	Loss 0.34061	Accuracy 1.00000
Epoch [  3]: Loss 0.28952
Validation:	Loss 0.22563	Accuracy 1.00000
Epoch [  4]: Loss 0.19165
Validation:	Loss 0.14689	Accuracy 1.00000
Epoch [  5]: Loss 0.12621
Validation:	Loss 0.09820	Accuracy 1.00000
Epoch [  6]: Loss 0.08572
Validation:	Loss 0.06850	Accuracy 1.00000
Epoch [  7]: Loss 0.06073
Validation:	Loss 0.05035	Accuracy 1.00000
Epoch [  8]: Loss 0.04533
Validation:	Loss 0.03878	Accuracy 1.00000
Epoch [  9]: Loss 0.03544
Validation:	Loss 0.03111	Accuracy 1.00000
Epoch [ 10]: Loss 0.02879
Validation:	Loss 0.02574	Accuracy 1.00000
Epoch [ 11]: Loss 0.02406
Validation:	Loss 0.02180	Accuracy 1.00000
Epoch [ 12]: Loss 0.02056
Validation:	Loss 0.01878	Accuracy 1.00000
Epoch [ 13]: Loss 0.01784
Validation:	Loss 0.01639	Accuracy 1.00000
Epoch [ 14]: Loss 0.01563
Validation:	Loss 0.01439	Accuracy 1.00000
Epoch [ 15]: Loss 0.01377
Validation:	Loss 0.01269	Accuracy 1.00000
Epoch [ 16]: Loss 0.01212
Validation:	Loss 0.01120	Accuracy 1.00000
Epoch [ 17]: Loss 0.01081
Validation:	Loss 0.00998	Accuracy 1.00000
Epoch [ 18]: Loss 0.00969
Validation:	Loss 0.00896	Accuracy 1.00000
Epoch [ 19]: Loss 0.00881
Validation:	Loss 0.00821	Accuracy 1.00000
Epoch [ 20]: Loss 0.00809
Validation:	Loss 0.00759	Accuracy 1.00000
Epoch [ 21]: Loss 0.00749
Validation:	Loss 0.00705	Accuracy 1.00000
Epoch [ 22]: Loss 0.00698
Validation:	Loss 0.00660	Accuracy 1.00000
Epoch [ 23]: Loss 0.00655
Validation:	Loss 0.00621	Accuracy 1.00000
Epoch [ 24]: Loss 0.00617
Validation:	Loss 0.00586	Accuracy 1.00000
Epoch [ 25]: Loss 0.00582
Validation:	Loss 0.00554	Accuracy 1.00000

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
