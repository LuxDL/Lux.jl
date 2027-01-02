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
Epoch [  1]: Loss 0.61438
Validation:	Loss 0.48638	Accuracy 1.00000
Epoch [  2]: Loss 0.43690
Validation:	Loss 0.33712	Accuracy 1.00000
Epoch [  3]: Loss 0.29692
Validation:	Loss 0.22638	Accuracy 1.00000
Epoch [  4]: Loss 0.20169
Validation:	Loss 0.15662	Accuracy 1.00000
Epoch [  5]: Loss 0.14256
Validation:	Loss 0.11262	Accuracy 1.00000
Epoch [  6]: Loss 0.10414
Validation:	Loss 0.08363	Accuracy 1.00000
Epoch [  7]: Loss 0.07808
Validation:	Loss 0.06345	Accuracy 1.00000
Epoch [  8]: Loss 0.05972
Validation:	Loss 0.04891	Accuracy 1.00000
Epoch [  9]: Loss 0.04643
Validation:	Loss 0.03830	Accuracy 1.00000
Epoch [ 10]: Loss 0.03665
Validation:	Loss 0.03056	Accuracy 1.00000
Epoch [ 11]: Loss 0.02955
Validation:	Loss 0.02492	Accuracy 1.00000
Epoch [ 12]: Loss 0.02426
Validation:	Loss 0.02078	Accuracy 1.00000
Epoch [ 13]: Loss 0.02027
Validation:	Loss 0.01766	Accuracy 1.00000
Epoch [ 14]: Loss 0.01737
Validation:	Loss 0.01522	Accuracy 1.00000
Epoch [ 15]: Loss 0.01501
Validation:	Loss 0.01326	Accuracy 1.00000
Epoch [ 16]: Loss 0.01315
Validation:	Loss 0.01165	Accuracy 1.00000
Epoch [ 17]: Loss 0.01153
Validation:	Loss 0.01030	Accuracy 1.00000
Epoch [ 18]: Loss 0.01026
Validation:	Loss 0.00917	Accuracy 1.00000
Epoch [ 19]: Loss 0.00915
Validation:	Loss 0.00823	Accuracy 1.00000
Epoch [ 20]: Loss 0.00826
Validation:	Loss 0.00744	Accuracy 1.00000
Epoch [ 21]: Loss 0.00748
Validation:	Loss 0.00677	Accuracy 1.00000
Epoch [ 22]: Loss 0.00683
Validation:	Loss 0.00621	Accuracy 1.00000
Epoch [ 23]: Loss 0.00628
Validation:	Loss 0.00572	Accuracy 1.00000
Epoch [ 24]: Loss 0.00578
Validation:	Loss 0.00530	Accuracy 1.00000
Epoch [ 25]: Loss 0.00537
Validation:	Loss 0.00494	Accuracy 1.00000

```

We can also train the compact model with the exact same code!

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.43223
Validation:	Loss 0.33674	Accuracy 1.00000
Epoch [  2]: Loss 0.27536
Validation:	Loss 0.21606	Accuracy 1.00000
Epoch [  3]: Loss 0.17668
Validation:	Loss 0.14307	Accuracy 1.00000
Epoch [  4]: Loss 0.11706
Validation:	Loss 0.09514	Accuracy 1.00000
Epoch [  5]: Loss 0.07778
Validation:	Loss 0.06430	Accuracy 1.00000
Epoch [  6]: Loss 0.05369
Validation:	Loss 0.04476	Accuracy 1.00000
Epoch [  7]: Loss 0.03805
Validation:	Loss 0.03245	Accuracy 1.00000
Epoch [  8]: Loss 0.02809
Validation:	Loss 0.02444	Accuracy 1.00000
Epoch [  9]: Loss 0.02169
Validation:	Loss 0.01900	Accuracy 1.00000
Epoch [ 10]: Loss 0.01716
Validation:	Loss 0.01534	Accuracy 1.00000
Epoch [ 11]: Loss 0.01405
Validation:	Loss 0.01275	Accuracy 1.00000
Epoch [ 12]: Loss 0.01180
Validation:	Loss 0.01081	Accuracy 1.00000
Epoch [ 13]: Loss 0.01008
Validation:	Loss 0.00935	Accuracy 1.00000
Epoch [ 14]: Loss 0.00879
Validation:	Loss 0.00819	Accuracy 1.00000
Epoch [ 15]: Loss 0.00777
Validation:	Loss 0.00728	Accuracy 1.00000
Epoch [ 16]: Loss 0.00694
Validation:	Loss 0.00654	Accuracy 1.00000
Epoch [ 17]: Loss 0.00626
Validation:	Loss 0.00592	Accuracy 1.00000
Epoch [ 18]: Loss 0.00569
Validation:	Loss 0.00540	Accuracy 1.00000
Epoch [ 19]: Loss 0.00520
Validation:	Loss 0.00495	Accuracy 1.00000
Epoch [ 20]: Loss 0.00478
Validation:	Loss 0.00456	Accuracy 1.00000
Epoch [ 21]: Loss 0.00441
Validation:	Loss 0.00421	Accuracy 1.00000
Epoch [ 22]: Loss 0.00409
Validation:	Loss 0.00391	Accuracy 1.00000
Epoch [ 23]: Loss 0.00380
Validation:	Loss 0.00364	Accuracy 1.00000
Epoch [ 24]: Loss 0.00355
Validation:	Loss 0.00341	Accuracy 1.00000
Epoch [ 25]: Loss 0.00333
Validation:	Loss 0.00320	Accuracy 1.00000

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
