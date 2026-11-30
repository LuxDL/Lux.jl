---
url: /previews/PR1882/tutorials/beginner/3_SimpleRNN.md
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
Epoch [  1]: Loss 0.74972
Validation:	Loss 0.67839	Accuracy 0.41406
Epoch [  2]: Loss 0.60929
Validation:	Loss 0.56066	Accuracy 1.00000
Epoch [  3]: Loss 0.50961
Validation:	Loss 0.47428	Accuracy 1.00000
Epoch [  4]: Loss 0.42768
Validation:	Loss 0.38171	Accuracy 1.00000
Epoch [  5]: Loss 0.33582
Validation:	Loss 0.28198	Accuracy 1.00000
Epoch [  6]: Loss 0.24700
Validation:	Loss 0.19946	Accuracy 1.00000
Epoch [  7]: Loss 0.17740
Validation:	Loss 0.14139	Accuracy 1.00000
Epoch [  8]: Loss 0.12853
Validation:	Loss 0.10356	Accuracy 1.00000
Epoch [  9]: Loss 0.09533
Validation:	Loss 0.07806	Accuracy 1.00000
Epoch [ 10]: Loss 0.07150
Validation:	Loss 0.06009	Accuracy 1.00000
Epoch [ 11]: Loss 0.05478
Validation:	Loss 0.04754	Accuracy 1.00000
Epoch [ 12]: Loss 0.04298
Validation:	Loss 0.03856	Accuracy 1.00000
Epoch [ 13]: Loss 0.03468
Validation:	Loss 0.03208	Accuracy 1.00000
Epoch [ 14]: Loss 0.02877
Validation:	Loss 0.02734	Accuracy 1.00000
Epoch [ 15]: Loss 0.02451
Validation:	Loss 0.02381	Accuracy 1.00000
Epoch [ 16]: Loss 0.02129
Validation:	Loss 0.02107	Accuracy 1.00000
Epoch [ 17]: Loss 0.01880
Validation:	Loss 0.01888	Accuracy 1.00000
Epoch [ 18]: Loss 0.01686
Validation:	Loss 0.01708	Accuracy 1.00000
Epoch [ 19]: Loss 0.01525
Validation:	Loss 0.01556	Accuracy 1.00000
Epoch [ 20]: Loss 0.01392
Validation:	Loss 0.01427	Accuracy 1.00000
Epoch [ 21]: Loss 0.01277
Validation:	Loss 0.01315	Accuracy 1.00000
Epoch [ 22]: Loss 0.01176
Validation:	Loss 0.01217	Accuracy 1.00000
Epoch [ 23]: Loss 0.01092
Validation:	Loss 0.01133	Accuracy 1.00000
Epoch [ 24]: Loss 0.01012
Validation:	Loss 0.01057	Accuracy 1.00000
Epoch [ 25]: Loss 0.00950
Validation:	Loss 0.00990	Accuracy 1.00000

```

We can also train the compact model with the exact same code!

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.65844
Validation:	Loss 0.57282	Accuracy 1.00000
Epoch [  2]: Loss 0.50576
Validation:	Loss 0.43884	Accuracy 1.00000
Epoch [  3]: Loss 0.38705
Validation:	Loss 0.33240	Accuracy 1.00000
Epoch [  4]: Loss 0.29066
Validation:	Loss 0.24650	Accuracy 1.00000
Epoch [  5]: Loss 0.21105
Validation:	Loss 0.17429	Accuracy 1.00000
Epoch [  6]: Loss 0.14727
Validation:	Loss 0.12252	Accuracy 1.00000
Epoch [  7]: Loss 0.10319
Validation:	Loss 0.08592	Accuracy 1.00000
Epoch [  8]: Loss 0.07291
Validation:	Loss 0.06196	Accuracy 1.00000
Epoch [  9]: Loss 0.05379
Validation:	Loss 0.04680	Accuracy 1.00000
Epoch [ 10]: Loss 0.04147
Validation:	Loss 0.03709	Accuracy 1.00000
Epoch [ 11]: Loss 0.03349
Validation:	Loss 0.03059	Accuracy 1.00000
Epoch [ 12]: Loss 0.02798
Validation:	Loss 0.02596	Accuracy 1.00000
Epoch [ 13]: Loss 0.02405
Validation:	Loss 0.02250	Accuracy 1.00000
Epoch [ 14]: Loss 0.02099
Validation:	Loss 0.01981	Accuracy 1.00000
Epoch [ 15]: Loss 0.01864
Validation:	Loss 0.01765	Accuracy 1.00000
Epoch [ 16]: Loss 0.01670
Validation:	Loss 0.01590	Accuracy 1.00000
Epoch [ 17]: Loss 0.01511
Validation:	Loss 0.01446	Accuracy 1.00000
Epoch [ 18]: Loss 0.01381
Validation:	Loss 0.01326	Accuracy 1.00000
Epoch [ 19]: Loss 0.01271
Validation:	Loss 0.01225	Accuracy 1.00000
Epoch [ 20]: Loss 0.01177
Validation:	Loss 0.01138	Accuracy 1.00000
Epoch [ 21]: Loss 0.01095
Validation:	Loss 0.01062	Accuracy 1.00000
Epoch [ 22]: Loss 0.01022
Validation:	Loss 0.00994	Accuracy 1.00000
Epoch [ 23]: Loss 0.00959
Validation:	Loss 0.00934	Accuracy 1.00000
Epoch [ 24]: Loss 0.00902
Validation:	Loss 0.00880	Accuracy 1.00000
Epoch [ 25]: Loss 0.00851
Validation:	Loss 0.00831	Accuracy 1.00000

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
