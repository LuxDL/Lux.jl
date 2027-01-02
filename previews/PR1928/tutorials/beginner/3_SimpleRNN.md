---
url: /previews/PR1928/tutorials/beginner/3_SimpleRNN.md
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
Epoch [  1]: Loss 0.43912
Validation:	Loss 0.31863	Accuracy 1.00000
Epoch [  2]: Loss 0.26232
Validation:	Loss 0.19240	Accuracy 1.00000
Epoch [  3]: Loss 0.15962
Validation:	Loss 0.12046	Accuracy 1.00000
Epoch [  4]: Loss 0.10171
Validation:	Loss 0.07855	Accuracy 1.00000
Epoch [  5]: Loss 0.06745
Validation:	Loss 0.05367	Accuracy 1.00000
Epoch [  6]: Loss 0.04687
Validation:	Loss 0.03856	Accuracy 1.00000
Epoch [  7]: Loss 0.03442
Validation:	Loss 0.02912	Accuracy 1.00000
Epoch [  8]: Loss 0.02649
Validation:	Loss 0.02304	Accuracy 1.00000
Epoch [  9]: Loss 0.02130
Validation:	Loss 0.01894	Accuracy 1.00000
Epoch [ 10]: Loss 0.01774
Validation:	Loss 0.01605	Accuracy 1.00000
Epoch [ 11]: Loss 0.01522
Validation:	Loss 0.01393	Accuracy 1.00000
Epoch [ 12]: Loss 0.01330
Validation:	Loss 0.01230	Accuracy 1.00000
Epoch [ 13]: Loss 0.01183
Validation:	Loss 0.01101	Accuracy 1.00000
Epoch [ 14]: Loss 0.01060
Validation:	Loss 0.00996	Accuracy 1.00000
Epoch [ 15]: Loss 0.00963
Validation:	Loss 0.00908	Accuracy 1.00000
Epoch [ 16]: Loss 0.00880
Validation:	Loss 0.00833	Accuracy 1.00000
Epoch [ 17]: Loss 0.00811
Validation:	Loss 0.00769	Accuracy 1.00000
Epoch [ 18]: Loss 0.00749
Validation:	Loss 0.00713	Accuracy 1.00000
Epoch [ 19]: Loss 0.00695
Validation:	Loss 0.00664	Accuracy 1.00000
Epoch [ 20]: Loss 0.00648
Validation:	Loss 0.00620	Accuracy 1.00000
Epoch [ 21]: Loss 0.00606
Validation:	Loss 0.00580	Accuracy 1.00000
Epoch [ 22]: Loss 0.00568
Validation:	Loss 0.00545	Accuracy 1.00000
Epoch [ 23]: Loss 0.00534
Validation:	Loss 0.00513	Accuracy 1.00000
Epoch [ 24]: Loss 0.00504
Validation:	Loss 0.00484	Accuracy 1.00000
Epoch [ 25]: Loss 0.00476
Validation:	Loss 0.00458	Accuracy 1.00000

```

We can also train the compact model with the exact same code!

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.63290
Validation:	Loss 0.50119	Accuracy 0.49219
Epoch [  2]: Loss 0.43136
Validation:	Loss 0.36113	Accuracy 1.00000
Epoch [  3]: Loss 0.31304
Validation:	Loss 0.26239	Accuracy 1.00000
Epoch [  4]: Loss 0.22285
Validation:	Loss 0.17849	Accuracy 1.00000
Epoch [  5]: Loss 0.14785
Validation:	Loss 0.11588	Accuracy 1.00000
Epoch [  6]: Loss 0.09663
Validation:	Loss 0.07588	Accuracy 1.00000
Epoch [  7]: Loss 0.06459
Validation:	Loss 0.05240	Accuracy 1.00000
Epoch [  8]: Loss 0.04583
Validation:	Loss 0.03837	Accuracy 1.00000
Epoch [  9]: Loss 0.03433
Validation:	Loss 0.02964	Accuracy 1.00000
Epoch [ 10]: Loss 0.02708
Validation:	Loss 0.02397	Accuracy 1.00000
Epoch [ 11]: Loss 0.02224
Validation:	Loss 0.02011	Accuracy 1.00000
Epoch [ 12]: Loss 0.01890
Validation:	Loss 0.01736	Accuracy 1.00000
Epoch [ 13]: Loss 0.01648
Validation:	Loss 0.01530	Accuracy 1.00000
Epoch [ 14]: Loss 0.01461
Validation:	Loss 0.01370	Accuracy 1.00000
Epoch [ 15]: Loss 0.01315
Validation:	Loss 0.01240	Accuracy 1.00000
Epoch [ 16]: Loss 0.01193
Validation:	Loss 0.01133	Accuracy 1.00000
Epoch [ 17]: Loss 0.01095
Validation:	Loss 0.01042	Accuracy 1.00000
Epoch [ 18]: Loss 0.01009
Validation:	Loss 0.00964	Accuracy 1.00000
Epoch [ 19]: Loss 0.00935
Validation:	Loss 0.00896	Accuracy 1.00000
Epoch [ 20]: Loss 0.00871
Validation:	Loss 0.00836	Accuracy 1.00000
Epoch [ 21]: Loss 0.00814
Validation:	Loss 0.00783	Accuracy 1.00000
Epoch [ 22]: Loss 0.00764
Validation:	Loss 0.00736	Accuracy 1.00000
Epoch [ 23]: Loss 0.00718
Validation:	Loss 0.00693	Accuracy 1.00000
Epoch [ 24]: Loss 0.00677
Validation:	Loss 0.00655	Accuracy 1.00000
Epoch [ 25]: Loss 0.00640
Validation:	Loss 0.00620	Accuracy 1.00000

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
