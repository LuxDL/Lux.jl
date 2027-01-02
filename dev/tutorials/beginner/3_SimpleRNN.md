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
Epoch [  1]: Loss 0.60573
Validation:	Loss 0.50114	Accuracy 1.00000
Epoch [  2]: Loss 0.43067
Validation:	Loss 0.34558	Accuracy 1.00000
Epoch [  3]: Loss 0.29418
Validation:	Loss 0.23365	Accuracy 1.00000
Epoch [  4]: Loss 0.19878
Validation:	Loss 0.16025	Accuracy 1.00000
Epoch [  5]: Loss 0.13802
Validation:	Loss 0.11184	Accuracy 1.00000
Epoch [  6]: Loss 0.09726
Validation:	Loss 0.07948	Accuracy 1.00000
Epoch [  7]: Loss 0.06984
Validation:	Loss 0.05739	Accuracy 1.00000
Epoch [  8]: Loss 0.05089
Validation:	Loss 0.04223	Accuracy 1.00000
Epoch [  9]: Loss 0.03768
Validation:	Loss 0.03205	Accuracy 1.00000
Epoch [ 10]: Loss 0.02906
Validation:	Loss 0.02529	Accuracy 1.00000
Epoch [ 11]: Loss 0.02342
Validation:	Loss 0.02074	Accuracy 1.00000
Epoch [ 12]: Loss 0.01938
Validation:	Loss 0.01757	Accuracy 1.00000
Epoch [ 13]: Loss 0.01658
Validation:	Loss 0.01527	Accuracy 1.00000
Epoch [ 14]: Loss 0.01456
Validation:	Loss 0.01351	Accuracy 1.00000
Epoch [ 15]: Loss 0.01296
Validation:	Loss 0.01213	Accuracy 1.00000
Epoch [ 16]: Loss 0.01169
Validation:	Loss 0.01101	Accuracy 1.00000
Epoch [ 17]: Loss 0.01062
Validation:	Loss 0.01007	Accuracy 1.00000
Epoch [ 18]: Loss 0.00977
Validation:	Loss 0.00928	Accuracy 1.00000
Epoch [ 19]: Loss 0.00902
Validation:	Loss 0.00860	Accuracy 1.00000
Epoch [ 20]: Loss 0.00838
Validation:	Loss 0.00800	Accuracy 1.00000
Epoch [ 21]: Loss 0.00780
Validation:	Loss 0.00747	Accuracy 1.00000
Epoch [ 22]: Loss 0.00731
Validation:	Loss 0.00699	Accuracy 1.00000
Epoch [ 23]: Loss 0.00683
Validation:	Loss 0.00657	Accuracy 1.00000
Epoch [ 24]: Loss 0.00640
Validation:	Loss 0.00618	Accuracy 1.00000
Epoch [ 25]: Loss 0.00603
Validation:	Loss 0.00582	Accuracy 1.00000

```

We can also train the compact model with the exact same code!

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.55085
Validation:	Loss 0.41481	Accuracy 1.00000
Epoch [  2]: Loss 0.34711
Validation:	Loss 0.27976	Accuracy 1.00000
Epoch [  3]: Loss 0.23798
Validation:	Loss 0.19719	Accuracy 1.00000
Epoch [  4]: Loss 0.16623
Validation:	Loss 0.13758	Accuracy 1.00000
Epoch [  5]: Loss 0.11559
Validation:	Loss 0.09395	Accuracy 1.00000
Epoch [  6]: Loss 0.07957
Validation:	Loss 0.06371	Accuracy 1.00000
Epoch [  7]: Loss 0.05503
Validation:	Loss 0.04508	Accuracy 1.00000
Epoch [  8]: Loss 0.03993
Validation:	Loss 0.03347	Accuracy 1.00000
Epoch [  9]: Loss 0.03003
Validation:	Loss 0.02563	Accuracy 1.00000
Epoch [ 10]: Loss 0.02330
Validation:	Loss 0.02031	Accuracy 1.00000
Epoch [ 11]: Loss 0.01871
Validation:	Loss 0.01664	Accuracy 1.00000
Epoch [ 12]: Loss 0.01551
Validation:	Loss 0.01402	Accuracy 1.00000
Epoch [ 13]: Loss 0.01320
Validation:	Loss 0.01208	Accuracy 1.00000
Epoch [ 14]: Loss 0.01147
Validation:	Loss 0.01060	Accuracy 1.00000
Epoch [ 15]: Loss 0.01014
Validation:	Loss 0.00945	Accuracy 1.00000
Epoch [ 16]: Loss 0.00910
Validation:	Loss 0.00852	Accuracy 1.00000
Epoch [ 17]: Loss 0.00823
Validation:	Loss 0.00776	Accuracy 1.00000
Epoch [ 18]: Loss 0.00753
Validation:	Loss 0.00713	Accuracy 1.00000
Epoch [ 19]: Loss 0.00694
Validation:	Loss 0.00658	Accuracy 1.00000
Epoch [ 20]: Loss 0.00642
Validation:	Loss 0.00611	Accuracy 1.00000
Epoch [ 21]: Loss 0.00598
Validation:	Loss 0.00570	Accuracy 1.00000
Epoch [ 22]: Loss 0.00557
Validation:	Loss 0.00533	Accuracy 1.00000
Epoch [ 23]: Loss 0.00523
Validation:	Loss 0.00500	Accuracy 1.00000
Epoch [ 24]: Loss 0.00491
Validation:	Loss 0.00471	Accuracy 1.00000
Epoch [ 25]: Loss 0.00463
Validation:	Loss 0.00445	Accuracy 1.00000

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
