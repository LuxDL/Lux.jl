---
url: /previews/PR1926/tutorials/beginner/3_SimpleRNN.md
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
Epoch [  1]: Loss 0.61289
Validation:	Loss 0.47920	Accuracy 1.00000
Epoch [  2]: Loss 0.40587
Validation:	Loss 0.32927	Accuracy 1.00000
Epoch [  3]: Loss 0.27783
Validation:	Loss 0.22379	Accuracy 1.00000
Epoch [  4]: Loss 0.19044
Validation:	Loss 0.15569	Accuracy 1.00000
Epoch [  5]: Loss 0.13456
Validation:	Loss 0.10978	Accuracy 1.00000
Epoch [  6]: Loss 0.09568
Validation:	Loss 0.07711	Accuracy 1.00000
Epoch [  7]: Loss 0.06807
Validation:	Loss 0.05496	Accuracy 1.00000
Epoch [  8]: Loss 0.04973
Validation:	Loss 0.04000	Accuracy 1.00000
Epoch [  9]: Loss 0.03686
Validation:	Loss 0.02997	Accuracy 1.00000
Epoch [ 10]: Loss 0.02830
Validation:	Loss 0.02361	Accuracy 1.00000
Epoch [ 11]: Loss 0.02280
Validation:	Loss 0.01933	Accuracy 1.00000
Epoch [ 12]: Loss 0.01891
Validation:	Loss 0.01628	Accuracy 1.00000
Epoch [ 13]: Loss 0.01609
Validation:	Loss 0.01399	Accuracy 1.00000
Epoch [ 14]: Loss 0.01389
Validation:	Loss 0.01222	Accuracy 1.00000
Epoch [ 15]: Loss 0.01228
Validation:	Loss 0.01081	Accuracy 1.00000
Epoch [ 16]: Loss 0.01083
Validation:	Loss 0.00968	Accuracy 1.00000
Epoch [ 17]: Loss 0.00974
Validation:	Loss 0.00874	Accuracy 1.00000
Epoch [ 18]: Loss 0.00880
Validation:	Loss 0.00795	Accuracy 1.00000
Epoch [ 19]: Loss 0.00798
Validation:	Loss 0.00729	Accuracy 1.00000
Epoch [ 20]: Loss 0.00734
Validation:	Loss 0.00673	Accuracy 1.00000
Epoch [ 21]: Loss 0.00676
Validation:	Loss 0.00625	Accuracy 1.00000
Epoch [ 22]: Loss 0.00629
Validation:	Loss 0.00583	Accuracy 1.00000
Epoch [ 23]: Loss 0.00586
Validation:	Loss 0.00546	Accuracy 1.00000
Epoch [ 24]: Loss 0.00549
Validation:	Loss 0.00513	Accuracy 1.00000
Epoch [ 25]: Loss 0.00517
Validation:	Loss 0.00484	Accuracy 1.00000

```

We can also train the compact model with the exact same code!

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.57107
Validation:	Loss 0.48152	Accuracy 1.00000
Epoch [  2]: Loss 0.42325
Validation:	Loss 0.35673	Accuracy 1.00000
Epoch [  3]: Loss 0.31166
Validation:	Loss 0.25916	Accuracy 1.00000
Epoch [  4]: Loss 0.22430
Validation:	Loss 0.18407	Accuracy 1.00000
Epoch [  5]: Loss 0.15814
Validation:	Loss 0.12787	Accuracy 1.00000
Epoch [  6]: Loss 0.10910
Validation:	Loss 0.08778	Accuracy 1.00000
Epoch [  7]: Loss 0.07525
Validation:	Loss 0.06178	Accuracy 1.00000
Epoch [  8]: Loss 0.05380
Validation:	Loss 0.04547	Accuracy 1.00000
Epoch [  9]: Loss 0.04023
Validation:	Loss 0.03511	Accuracy 1.00000
Epoch [ 10]: Loss 0.03150
Validation:	Loss 0.02824	Accuracy 1.00000
Epoch [ 11]: Loss 0.02569
Validation:	Loss 0.02338	Accuracy 1.00000
Epoch [ 12]: Loss 0.02143
Validation:	Loss 0.01981	Accuracy 1.00000
Epoch [ 13]: Loss 0.01830
Validation:	Loss 0.01711	Accuracy 1.00000
Epoch [ 14]: Loss 0.01595
Validation:	Loss 0.01502	Accuracy 1.00000
Epoch [ 15]: Loss 0.01411
Validation:	Loss 0.01338	Accuracy 1.00000
Epoch [ 16]: Loss 0.01264
Validation:	Loss 0.01206	Accuracy 1.00000
Epoch [ 17]: Loss 0.01141
Validation:	Loss 0.01097	Accuracy 1.00000
Epoch [ 18]: Loss 0.01039
Validation:	Loss 0.01001	Accuracy 1.00000
Epoch [ 19]: Loss 0.00944
Validation:	Loss 0.00907	Accuracy 1.00000
Epoch [ 20]: Loss 0.00867
Validation:	Loss 0.00838	Accuracy 1.00000
Epoch [ 21]: Loss 0.00800
Validation:	Loss 0.00781	Accuracy 1.00000
Epoch [ 22]: Loss 0.00745
Validation:	Loss 0.00728	Accuracy 1.00000
Epoch [ 23]: Loss 0.00695
Validation:	Loss 0.00680	Accuracy 1.00000
Epoch [ 24]: Loss 0.00652
Validation:	Loss 0.00638	Accuracy 1.00000
Epoch [ 25]: Loss 0.00613
Validation:	Loss 0.00601	Accuracy 1.00000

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
