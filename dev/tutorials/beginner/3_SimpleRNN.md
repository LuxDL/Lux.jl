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
Epoch [  1]: Loss 0.58253
Validation:	Loss 0.42793	Accuracy 1.00000
Epoch [  2]: Loss 0.34933
Validation:	Loss 0.26123	Accuracy 1.00000
Epoch [  3]: Loss 0.21957
Validation:	Loss 0.17002	Accuracy 1.00000
Epoch [  4]: Loss 0.14357
Validation:	Loss 0.11182	Accuracy 1.00000
Epoch [  5]: Loss 0.09526
Validation:	Loss 0.07534	Accuracy 1.00000
Epoch [  6]: Loss 0.06514
Validation:	Loss 0.05290	Accuracy 1.00000
Epoch [  7]: Loss 0.04653
Validation:	Loss 0.03882	Accuracy 1.00000
Epoch [  8]: Loss 0.03473
Validation:	Loss 0.02974	Accuracy 1.00000
Epoch [  9]: Loss 0.02705
Validation:	Loss 0.02370	Accuracy 1.00000
Epoch [ 10]: Loss 0.02186
Validation:	Loss 0.01953	Accuracy 1.00000
Epoch [ 11]: Loss 0.01821
Validation:	Loss 0.01653	Accuracy 1.00000
Epoch [ 12]: Loss 0.01556
Validation:	Loss 0.01430	Accuracy 1.00000
Epoch [ 13]: Loss 0.01356
Validation:	Loss 0.01259	Accuracy 1.00000
Epoch [ 14]: Loss 0.01199
Validation:	Loss 0.01122	Accuracy 1.00000
Epoch [ 15]: Loss 0.01074
Validation:	Loss 0.01011	Accuracy 1.00000
Epoch [ 16]: Loss 0.00970
Validation:	Loss 0.00919	Accuracy 1.00000
Epoch [ 17]: Loss 0.00884
Validation:	Loss 0.00840	Accuracy 1.00000
Epoch [ 18]: Loss 0.00811
Validation:	Loss 0.00773	Accuracy 1.00000
Epoch [ 19]: Loss 0.00747
Validation:	Loss 0.00715	Accuracy 1.00000
Epoch [ 20]: Loss 0.00692
Validation:	Loss 0.00662	Accuracy 1.00000
Epoch [ 21]: Loss 0.00641
Validation:	Loss 0.00614	Accuracy 1.00000
Epoch [ 22]: Loss 0.00596
Validation:	Loss 0.00575	Accuracy 1.00000
Epoch [ 23]: Loss 0.00559
Validation:	Loss 0.00539	Accuracy 1.00000
Epoch [ 24]: Loss 0.00524
Validation:	Loss 0.00507	Accuracy 1.00000
Epoch [ 25]: Loss 0.00494
Validation:	Loss 0.00478	Accuracy 1.00000

```

We can also train the compact model with the exact same code!

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.54183
Validation:	Loss 0.41781	Accuracy 1.00000
Epoch [  2]: Loss 0.34294
Validation:	Loss 0.26583	Accuracy 1.00000
Epoch [  3]: Loss 0.22614
Validation:	Loss 0.17698	Accuracy 1.00000
Epoch [  4]: Loss 0.15572
Validation:	Loss 0.12299	Accuracy 1.00000
Epoch [  5]: Loss 0.10989
Validation:	Loss 0.08640	Accuracy 1.00000
Epoch [  6]: Loss 0.07750
Validation:	Loss 0.06076	Accuracy 1.00000
Epoch [  7]: Loss 0.05420
Validation:	Loss 0.04314	Accuracy 1.00000
Epoch [  8]: Loss 0.03904
Validation:	Loss 0.03141	Accuracy 1.00000
Epoch [  9]: Loss 0.02881
Validation:	Loss 0.02394	Accuracy 1.00000
Epoch [ 10]: Loss 0.02245
Validation:	Loss 0.01917	Accuracy 1.00000
Epoch [ 11]: Loss 0.01827
Validation:	Loss 0.01597	Accuracy 1.00000
Epoch [ 12]: Loss 0.01535
Validation:	Loss 0.01370	Accuracy 1.00000
Epoch [ 13]: Loss 0.01330
Validation:	Loss 0.01203	Accuracy 1.00000
Epoch [ 14]: Loss 0.01180
Validation:	Loss 0.01073	Accuracy 1.00000
Epoch [ 15]: Loss 0.01054
Validation:	Loss 0.00969	Accuracy 1.00000
Epoch [ 16]: Loss 0.00957
Validation:	Loss 0.00884	Accuracy 1.00000
Epoch [ 17]: Loss 0.00878
Validation:	Loss 0.00812	Accuracy 1.00000
Epoch [ 18]: Loss 0.00809
Validation:	Loss 0.00751	Accuracy 1.00000
Epoch [ 19]: Loss 0.00748
Validation:	Loss 0.00697	Accuracy 1.00000
Epoch [ 20]: Loss 0.00700
Validation:	Loss 0.00650	Accuracy 1.00000
Epoch [ 21]: Loss 0.00653
Validation:	Loss 0.00609	Accuracy 1.00000
Epoch [ 22]: Loss 0.00612
Validation:	Loss 0.00572	Accuracy 1.00000
Epoch [ 23]: Loss 0.00574
Validation:	Loss 0.00538	Accuracy 1.00000
Epoch [ 24]: Loss 0.00543
Validation:	Loss 0.00508	Accuracy 1.00000
Epoch [ 25]: Loss 0.00513
Validation:	Loss 0.00481	Accuracy 1.00000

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
