---
url: /previews/PR1923/tutorials/beginner/3_SimpleRNN.md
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
Epoch [  1]: Loss 0.63258
Validation:	Loss 0.49015	Accuracy 1.00000
Epoch [  2]: Loss 0.42417
Validation:	Loss 0.34435	Accuracy 1.00000
Epoch [  3]: Loss 0.30417
Validation:	Loss 0.25110	Accuracy 1.00000
Epoch [  4]: Loss 0.22268
Validation:	Loss 0.18284	Accuracy 1.00000
Epoch [  5]: Loss 0.16048
Validation:	Loss 0.12980	Accuracy 1.00000
Epoch [  6]: Loss 0.11310
Validation:	Loss 0.08994	Accuracy 1.00000
Epoch [  7]: Loss 0.07852
Validation:	Loss 0.06249	Accuracy 1.00000
Epoch [  8]: Loss 0.05509
Validation:	Loss 0.04519	Accuracy 1.00000
Epoch [  9]: Loss 0.04065
Validation:	Loss 0.03436	Accuracy 1.00000
Epoch [ 10]: Loss 0.03159
Validation:	Loss 0.02727	Accuracy 1.00000
Epoch [ 11]: Loss 0.02529
Validation:	Loss 0.02241	Accuracy 1.00000
Epoch [ 12]: Loss 0.02103
Validation:	Loss 0.01893	Accuracy 1.00000
Epoch [ 13]: Loss 0.01799
Validation:	Loss 0.01636	Accuracy 1.00000
Epoch [ 14]: Loss 0.01569
Validation:	Loss 0.01442	Accuracy 1.00000
Epoch [ 15]: Loss 0.01384
Validation:	Loss 0.01291	Accuracy 1.00000
Epoch [ 16]: Loss 0.01251
Validation:	Loss 0.01171	Accuracy 1.00000
Epoch [ 17]: Loss 0.01143
Validation:	Loss 0.01074	Accuracy 1.00000
Epoch [ 18]: Loss 0.01050
Validation:	Loss 0.00992	Accuracy 1.00000
Epoch [ 19]: Loss 0.00974
Validation:	Loss 0.00922	Accuracy 1.00000
Epoch [ 20]: Loss 0.00906
Validation:	Loss 0.00862	Accuracy 1.00000
Epoch [ 21]: Loss 0.00848
Validation:	Loss 0.00809	Accuracy 1.00000
Epoch [ 22]: Loss 0.00797
Validation:	Loss 0.00761	Accuracy 1.00000
Epoch [ 23]: Loss 0.00753
Validation:	Loss 0.00719	Accuracy 1.00000
Epoch [ 24]: Loss 0.00712
Validation:	Loss 0.00681	Accuracy 1.00000
Epoch [ 25]: Loss 0.00673
Validation:	Loss 0.00646	Accuracy 1.00000

```

We can also train the compact model with the exact same code!

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.52436
Validation:	Loss 0.43767	Accuracy 1.00000
Epoch [  2]: Loss 0.36405
Validation:	Loss 0.30596	Accuracy 1.00000
Epoch [  3]: Loss 0.24616
Validation:	Loss 0.20705	Accuracy 1.00000
Epoch [  4]: Loss 0.16831
Validation:	Loss 0.14383	Accuracy 1.00000
Epoch [  5]: Loss 0.11857
Validation:	Loss 0.10368	Accuracy 1.00000
Epoch [  6]: Loss 0.08686
Validation:	Loss 0.07651	Accuracy 1.00000
Epoch [  7]: Loss 0.06501
Validation:	Loss 0.05767	Accuracy 1.00000
Epoch [  8]: Loss 0.04931
Validation:	Loss 0.04357	Accuracy 1.00000
Epoch [  9]: Loss 0.03749
Validation:	Loss 0.03288	Accuracy 1.00000
Epoch [ 10]: Loss 0.02867
Validation:	Loss 0.02492	Accuracy 1.00000
Epoch [ 11]: Loss 0.02225
Validation:	Loss 0.01949	Accuracy 1.00000
Epoch [ 12]: Loss 0.01792
Validation:	Loss 0.01585	Accuracy 1.00000
Epoch [ 13]: Loss 0.01493
Validation:	Loss 0.01334	Accuracy 1.00000
Epoch [ 14]: Loss 0.01279
Validation:	Loss 0.01150	Accuracy 1.00000
Epoch [ 15]: Loss 0.01120
Validation:	Loss 0.01010	Accuracy 1.00000
Epoch [ 16]: Loss 0.00992
Validation:	Loss 0.00899	Accuracy 1.00000
Epoch [ 17]: Loss 0.00892
Validation:	Loss 0.00808	Accuracy 1.00000
Epoch [ 18]: Loss 0.00807
Validation:	Loss 0.00732	Accuracy 1.00000
Epoch [ 19]: Loss 0.00734
Validation:	Loss 0.00668	Accuracy 1.00000
Epoch [ 20]: Loss 0.00673
Validation:	Loss 0.00614	Accuracy 1.00000
Epoch [ 21]: Loss 0.00622
Validation:	Loss 0.00567	Accuracy 1.00000
Epoch [ 22]: Loss 0.00575
Validation:	Loss 0.00527	Accuracy 1.00000
Epoch [ 23]: Loss 0.00537
Validation:	Loss 0.00491	Accuracy 1.00000
Epoch [ 24]: Loss 0.00503
Validation:	Loss 0.00460	Accuracy 1.00000
Epoch [ 25]: Loss 0.00468
Validation:	Loss 0.00432	Accuracy 1.00000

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
