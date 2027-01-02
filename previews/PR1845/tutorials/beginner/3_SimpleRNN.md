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
Epoch [  1]: Loss 0.69917
Validation:	Loss 0.61909	Accuracy 0.46875
Epoch [  2]: Loss 0.55204
Validation:	Loss 0.49369	Accuracy 1.00000
Epoch [  3]: Loss 0.43757
Validation:	Loss 0.39296	Accuracy 1.00000
Epoch [  4]: Loss 0.35059
Validation:	Loss 0.31907	Accuracy 1.00000
Epoch [  5]: Loss 0.28803
Validation:	Loss 0.26227	Accuracy 1.00000
Epoch [  6]: Loss 0.23329
Validation:	Loss 0.20748	Accuracy 1.00000
Epoch [  7]: Loss 0.17903
Validation:	Loss 0.14655	Accuracy 1.00000
Epoch [  8]: Loss 0.12038
Validation:	Loss 0.08983	Accuracy 1.00000
Epoch [  9]: Loss 0.07873
Validation:	Loss 0.06316	Accuracy 1.00000
Epoch [ 10]: Loss 0.05834
Validation:	Loss 0.04895	Accuracy 1.00000
Epoch [ 11]: Loss 0.04684
Validation:	Loss 0.04010	Accuracy 1.00000
Epoch [ 12]: Loss 0.03893
Validation:	Loss 0.03389	Accuracy 1.00000
Epoch [ 13]: Loss 0.03306
Validation:	Loss 0.02933	Accuracy 1.00000
Epoch [ 14]: Loss 0.02906
Validation:	Loss 0.02588	Accuracy 1.00000
Epoch [ 15]: Loss 0.02584
Validation:	Loss 0.02317	Accuracy 1.00000
Epoch [ 16]: Loss 0.02320
Validation:	Loss 0.02097	Accuracy 1.00000
Epoch [ 17]: Loss 0.02111
Validation:	Loss 0.01915	Accuracy 1.00000
Epoch [ 18]: Loss 0.01929
Validation:	Loss 0.01761	Accuracy 1.00000
Epoch [ 19]: Loss 0.01787
Validation:	Loss 0.01629	Accuracy 1.00000
Epoch [ 20]: Loss 0.01655
Validation:	Loss 0.01514	Accuracy 1.00000
Epoch [ 21]: Loss 0.01541
Validation:	Loss 0.01413	Accuracy 1.00000
Epoch [ 22]: Loss 0.01442
Validation:	Loss 0.01322	Accuracy 1.00000
Epoch [ 23]: Loss 0.01357
Validation:	Loss 0.01242	Accuracy 1.00000
Epoch [ 24]: Loss 0.01261
Validation:	Loss 0.01169	Accuracy 1.00000
Epoch [ 25]: Loss 0.01187
Validation:	Loss 0.01104	Accuracy 1.00000

```

We can also train the compact model with the exact same code!

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.53752
Validation:	Loss 0.45295	Accuracy 1.00000
Epoch [  2]: Loss 0.40845
Validation:	Loss 0.34292	Accuracy 1.00000
Epoch [  3]: Loss 0.30276
Validation:	Loss 0.25443	Accuracy 1.00000
Epoch [  4]: Loss 0.21893
Validation:	Loss 0.18491	Accuracy 1.00000
Epoch [  5]: Loss 0.15555
Validation:	Loss 0.13246	Accuracy 1.00000
Epoch [  6]: Loss 0.10920
Validation:	Loss 0.09241	Accuracy 1.00000
Epoch [  7]: Loss 0.07581
Validation:	Loss 0.06353	Accuracy 1.00000
Epoch [  8]: Loss 0.05417
Validation:	Loss 0.04602	Accuracy 1.00000
Epoch [  9]: Loss 0.04061
Validation:	Loss 0.03545	Accuracy 1.00000
Epoch [ 10]: Loss 0.03200
Validation:	Loss 0.02848	Accuracy 1.00000
Epoch [ 11]: Loss 0.02604
Validation:	Loss 0.02361	Accuracy 1.00000
Epoch [ 12]: Loss 0.02170
Validation:	Loss 0.02004	Accuracy 1.00000
Epoch [ 13]: Loss 0.01849
Validation:	Loss 0.01738	Accuracy 1.00000
Epoch [ 14]: Loss 0.01606
Validation:	Loss 0.01535	Accuracy 1.00000
Epoch [ 15]: Loss 0.01424
Validation:	Loss 0.01377	Accuracy 1.00000
Epoch [ 16]: Loss 0.01279
Validation:	Loss 0.01248	Accuracy 1.00000
Epoch [ 17]: Loss 0.01161
Validation:	Loss 0.01141	Accuracy 1.00000
Epoch [ 18]: Loss 0.01064
Validation:	Loss 0.01049	Accuracy 1.00000
Epoch [ 19]: Loss 0.00979
Validation:	Loss 0.00971	Accuracy 1.00000
Epoch [ 20]: Loss 0.00910
Validation:	Loss 0.00902	Accuracy 1.00000
Epoch [ 21]: Loss 0.00847
Validation:	Loss 0.00841	Accuracy 1.00000
Epoch [ 22]: Loss 0.00791
Validation:	Loss 0.00788	Accuracy 1.00000
Epoch [ 23]: Loss 0.00741
Validation:	Loss 0.00740	Accuracy 1.00000
Epoch [ 24]: Loss 0.00696
Validation:	Loss 0.00697	Accuracy 1.00000
Epoch [ 25]: Loss 0.00658
Validation:	Loss 0.00658	Accuracy 1.00000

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
