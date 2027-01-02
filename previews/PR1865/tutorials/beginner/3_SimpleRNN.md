---
url: /previews/PR1865/tutorials/beginner/3_SimpleRNN.md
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
Epoch [  1]: Loss 0.64824
Validation:	Loss 0.55230	Accuracy 1.00000
Epoch [  2]: Loss 0.49297
Validation:	Loss 0.41778	Accuracy 1.00000
Epoch [  3]: Loss 0.37050
Validation:	Loss 0.30933	Accuracy 1.00000
Epoch [  4]: Loss 0.26972
Validation:	Loss 0.22000	Accuracy 1.00000
Epoch [  5]: Loss 0.19034
Validation:	Loss 0.15372	Accuracy 1.00000
Epoch [  6]: Loss 0.13322
Validation:	Loss 0.10815	Accuracy 1.00000
Epoch [  7]: Loss 0.09459
Validation:	Loss 0.07782	Accuracy 1.00000
Epoch [  8]: Loss 0.06886
Validation:	Loss 0.05769	Accuracy 1.00000
Epoch [  9]: Loss 0.05169
Validation:	Loss 0.04407	Accuracy 1.00000
Epoch [ 10]: Loss 0.03995
Validation:	Loss 0.03487	Accuracy 1.00000
Epoch [ 11]: Loss 0.03207
Validation:	Loss 0.02853	Accuracy 1.00000
Epoch [ 12]: Loss 0.02657
Validation:	Loss 0.02396	Accuracy 1.00000
Epoch [ 13]: Loss 0.02258
Validation:	Loss 0.02062	Accuracy 1.00000
Epoch [ 14]: Loss 0.01957
Validation:	Loss 0.01805	Accuracy 1.00000
Epoch [ 15]: Loss 0.01726
Validation:	Loss 0.01603	Accuracy 1.00000
Epoch [ 16]: Loss 0.01540
Validation:	Loss 0.01439	Accuracy 1.00000
Epoch [ 17]: Loss 0.01388
Validation:	Loss 0.01304	Accuracy 1.00000
Epoch [ 18]: Loss 0.01264
Validation:	Loss 0.01191	Accuracy 1.00000
Epoch [ 19]: Loss 0.01155
Validation:	Loss 0.01094	Accuracy 1.00000
Epoch [ 20]: Loss 0.01064
Validation:	Loss 0.01011	Accuracy 1.00000
Epoch [ 21]: Loss 0.00985
Validation:	Loss 0.00939	Accuracy 1.00000
Epoch [ 22]: Loss 0.00918
Validation:	Loss 0.00876	Accuracy 1.00000
Epoch [ 23]: Loss 0.00857
Validation:	Loss 0.00820	Accuracy 1.00000
Epoch [ 24]: Loss 0.00804
Validation:	Loss 0.00770	Accuracy 1.00000
Epoch [ 25]: Loss 0.00754
Validation:	Loss 0.00725	Accuracy 1.00000

```

We can also train the compact model with the exact same code!

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.47571
Validation:	Loss 0.35171	Accuracy 1.00000
Epoch [  2]: Loss 0.28663
Validation:	Loss 0.21254	Accuracy 1.00000
Epoch [  3]: Loss 0.17910
Validation:	Loss 0.13984	Accuracy 1.00000
Epoch [  4]: Loss 0.11996
Validation:	Loss 0.09588	Accuracy 1.00000
Epoch [  5]: Loss 0.08273
Validation:	Loss 0.06754	Accuracy 1.00000
Epoch [  6]: Loss 0.05886
Validation:	Loss 0.04882	Accuracy 1.00000
Epoch [  7]: Loss 0.04317
Validation:	Loss 0.03638	Accuracy 1.00000
Epoch [  8]: Loss 0.03258
Validation:	Loss 0.02804	Accuracy 1.00000
Epoch [  9]: Loss 0.02545
Validation:	Loss 0.02232	Accuracy 1.00000
Epoch [ 10]: Loss 0.02052
Validation:	Loss 0.01830	Accuracy 1.00000
Epoch [ 11]: Loss 0.01701
Validation:	Loss 0.01539	Accuracy 1.00000
Epoch [ 12]: Loss 0.01442
Validation:	Loss 0.01321	Accuracy 1.00000
Epoch [ 13]: Loss 0.01246
Validation:	Loss 0.01151	Accuracy 1.00000
Epoch [ 14]: Loss 0.01091
Validation:	Loss 0.01015	Accuracy 1.00000
Epoch [ 15]: Loss 0.00966
Validation:	Loss 0.00905	Accuracy 1.00000
Epoch [ 16]: Loss 0.00865
Validation:	Loss 0.00816	Accuracy 1.00000
Epoch [ 17]: Loss 0.00784
Validation:	Loss 0.00744	Accuracy 1.00000
Epoch [ 18]: Loss 0.00717
Validation:	Loss 0.00684	Accuracy 1.00000
Epoch [ 19]: Loss 0.00660
Validation:	Loss 0.00633	Accuracy 1.00000
Epoch [ 20]: Loss 0.00613
Validation:	Loss 0.00589	Accuracy 1.00000
Epoch [ 21]: Loss 0.00571
Validation:	Loss 0.00550	Accuracy 1.00000
Epoch [ 22]: Loss 0.00535
Validation:	Loss 0.00516	Accuracy 1.00000
Epoch [ 23]: Loss 0.00502
Validation:	Loss 0.00486	Accuracy 1.00000
Epoch [ 24]: Loss 0.00473
Validation:	Loss 0.00458	Accuracy 1.00000
Epoch [ 25]: Loss 0.00446
Validation:	Loss 0.00434	Accuracy 1.00000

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
