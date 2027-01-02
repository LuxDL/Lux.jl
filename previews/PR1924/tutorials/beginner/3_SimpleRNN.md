---
url: /previews/PR1924/tutorials/beginner/3_SimpleRNN.md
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
Epoch [  1]: Loss 0.52468
Validation:	Loss 0.42361	Accuracy 1.00000
Epoch [  2]: Loss 0.36569
Validation:	Loss 0.29228	Accuracy 1.00000
Epoch [  3]: Loss 0.25084
Validation:	Loss 0.19902	Accuracy 1.00000
Epoch [  4]: Loss 0.16789
Validation:	Loss 0.13290	Accuracy 1.00000
Epoch [  5]: Loss 0.11171
Validation:	Loss 0.08987	Accuracy 1.00000
Epoch [  6]: Loss 0.07633
Validation:	Loss 0.06291	Accuracy 1.00000
Epoch [  7]: Loss 0.05431
Validation:	Loss 0.04575	Accuracy 1.00000
Epoch [  8]: Loss 0.04027
Validation:	Loss 0.03479	Accuracy 1.00000
Epoch [  9]: Loss 0.03117
Validation:	Loss 0.02758	Accuracy 1.00000
Epoch [ 10]: Loss 0.02516
Validation:	Loss 0.02262	Accuracy 1.00000
Epoch [ 11]: Loss 0.02093
Validation:	Loss 0.01907	Accuracy 1.00000
Epoch [ 12]: Loss 0.01785
Validation:	Loss 0.01641	Accuracy 1.00000
Epoch [ 13]: Loss 0.01549
Validation:	Loss 0.01435	Accuracy 1.00000
Epoch [ 14]: Loss 0.01364
Validation:	Loss 0.01272	Accuracy 1.00000
Epoch [ 15]: Loss 0.01216
Validation:	Loss 0.01140	Accuracy 1.00000
Epoch [ 16]: Loss 0.01096
Validation:	Loss 0.01032	Accuracy 1.00000
Epoch [ 17]: Loss 0.00996
Validation:	Loss 0.00942	Accuracy 1.00000
Epoch [ 18]: Loss 0.00912
Validation:	Loss 0.00865	Accuracy 1.00000
Epoch [ 19]: Loss 0.00840
Validation:	Loss 0.00799	Accuracy 1.00000
Epoch [ 20]: Loss 0.00777
Validation:	Loss 0.00742	Accuracy 1.00000
Epoch [ 21]: Loss 0.00723
Validation:	Loss 0.00691	Accuracy 1.00000
Epoch [ 22]: Loss 0.00675
Validation:	Loss 0.00646	Accuracy 1.00000
Epoch [ 23]: Loss 0.00631
Validation:	Loss 0.00606	Accuracy 1.00000
Epoch [ 24]: Loss 0.00593
Validation:	Loss 0.00570	Accuracy 1.00000
Epoch [ 25]: Loss 0.00558
Validation:	Loss 0.00537	Accuracy 1.00000

```

We can also train the compact model with the exact same code!

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.60039
Validation:	Loss 0.50642	Accuracy 1.00000
Epoch [  2]: Loss 0.45168
Validation:	Loss 0.37372	Accuracy 1.00000
Epoch [  3]: Loss 0.33544
Validation:	Loss 0.27803	Accuracy 1.00000
Epoch [  4]: Loss 0.25076
Validation:	Loss 0.20862	Accuracy 1.00000
Epoch [  5]: Loss 0.18959
Validation:	Loss 0.15710	Accuracy 1.00000
Epoch [  6]: Loss 0.14262
Validation:	Loss 0.11854	Accuracy 1.00000
Epoch [  7]: Loss 0.10835
Validation:	Loss 0.08910	Accuracy 1.00000
Epoch [  8]: Loss 0.08108
Validation:	Loss 0.06654	Accuracy 1.00000
Epoch [  9]: Loss 0.06045
Validation:	Loss 0.04980	Accuracy 1.00000
Epoch [ 10]: Loss 0.04528
Validation:	Loss 0.03787	Accuracy 1.00000
Epoch [ 11]: Loss 0.03501
Validation:	Loss 0.02960	Accuracy 1.00000
Epoch [ 12]: Loss 0.02752
Validation:	Loss 0.02383	Accuracy 1.00000
Epoch [ 13]: Loss 0.02226
Validation:	Loss 0.01971	Accuracy 1.00000
Epoch [ 14]: Loss 0.01860
Validation:	Loss 0.01671	Accuracy 1.00000
Epoch [ 15]: Loss 0.01585
Validation:	Loss 0.01447	Accuracy 1.00000
Epoch [ 16]: Loss 0.01382
Validation:	Loss 0.01276	Accuracy 1.00000
Epoch [ 17]: Loss 0.01235
Validation:	Loss 0.01141	Accuracy 1.00000
Epoch [ 18]: Loss 0.01106
Validation:	Loss 0.01032	Accuracy 1.00000
Epoch [ 19]: Loss 0.01006
Validation:	Loss 0.00943	Accuracy 1.00000
Epoch [ 20]: Loss 0.00922
Validation:	Loss 0.00868	Accuracy 1.00000
Epoch [ 21]: Loss 0.00852
Validation:	Loss 0.00803	Accuracy 1.00000
Epoch [ 22]: Loss 0.00789
Validation:	Loss 0.00748	Accuracy 1.00000
Epoch [ 23]: Loss 0.00733
Validation:	Loss 0.00698	Accuracy 1.00000
Epoch [ 24]: Loss 0.00687
Validation:	Loss 0.00655	Accuracy 1.00000
Epoch [ 25]: Loss 0.00644
Validation:	Loss 0.00616	Accuracy 1.00000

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
  CPU: 4 × Intel(R) Xeon(R) 6975P-C
  WORD_SIZE: 64
  LLVM: libLLVM-20.1.8 (ORCJIT, graniterapids)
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
