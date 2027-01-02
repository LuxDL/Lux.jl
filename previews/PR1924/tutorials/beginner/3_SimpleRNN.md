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
Epoch [  1]: Loss 0.47534
Validation:	Loss 0.34523	Accuracy 1.00000
Epoch [  2]: Loss 0.29517
Validation:	Loss 0.23531	Accuracy 1.00000
Epoch [  3]: Loss 0.20360
Validation:	Loss 0.16652	Accuracy 1.00000
Epoch [  4]: Loss 0.14273
Validation:	Loss 0.11587	Accuracy 1.00000
Epoch [  5]: Loss 0.09958
Validation:	Loss 0.08124	Accuracy 1.00000
Epoch [  6]: Loss 0.07067
Validation:	Loss 0.05843	Accuracy 1.00000
Epoch [  7]: Loss 0.05157
Validation:	Loss 0.04324	Accuracy 1.00000
Epoch [  8]: Loss 0.03867
Validation:	Loss 0.03296	Accuracy 1.00000
Epoch [  9]: Loss 0.02978
Validation:	Loss 0.02585	Accuracy 1.00000
Epoch [ 10]: Loss 0.02353
Validation:	Loss 0.02086	Accuracy 1.00000
Epoch [ 11]: Loss 0.01921
Validation:	Loss 0.01743	Accuracy 1.00000
Epoch [ 12]: Loss 0.01622
Validation:	Loss 0.01500	Accuracy 1.00000
Epoch [ 13]: Loss 0.01402
Validation:	Loss 0.01319	Accuracy 1.00000
Epoch [ 14]: Loss 0.01242
Validation:	Loss 0.01179	Accuracy 1.00000
Epoch [ 15]: Loss 0.01116
Validation:	Loss 0.01065	Accuracy 1.00000
Epoch [ 16]: Loss 0.01011
Validation:	Loss 0.00971	Accuracy 1.00000
Epoch [ 17]: Loss 0.00925
Validation:	Loss 0.00892	Accuracy 1.00000
Epoch [ 18]: Loss 0.00854
Validation:	Loss 0.00824	Accuracy 1.00000
Epoch [ 19]: Loss 0.00790
Validation:	Loss 0.00765	Accuracy 1.00000
Epoch [ 20]: Loss 0.00735
Validation:	Loss 0.00713	Accuracy 1.00000
Epoch [ 21]: Loss 0.00686
Validation:	Loss 0.00666	Accuracy 1.00000
Epoch [ 22]: Loss 0.00641
Validation:	Loss 0.00624	Accuracy 1.00000
Epoch [ 23]: Loss 0.00602
Validation:	Loss 0.00587	Accuracy 1.00000
Epoch [ 24]: Loss 0.00567
Validation:	Loss 0.00553	Accuracy 1.00000
Epoch [ 25]: Loss 0.00534
Validation:	Loss 0.00522	Accuracy 1.00000

```

We can also train the compact model with the exact same code!

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.55726
Validation:	Loss 0.44797	Accuracy 1.00000
Epoch [  2]: Loss 0.38749
Validation:	Loss 0.31068	Accuracy 1.00000
Epoch [  3]: Loss 0.26907
Validation:	Loss 0.21489	Accuracy 1.00000
Epoch [  4]: Loss 0.18738
Validation:	Loss 0.14973	Accuracy 1.00000
Epoch [  5]: Loss 0.13098
Validation:	Loss 0.10634	Accuracy 1.00000
Epoch [  6]: Loss 0.09391
Validation:	Loss 0.07713	Accuracy 1.00000
Epoch [  7]: Loss 0.06847
Validation:	Loss 0.05714	Accuracy 1.00000
Epoch [  8]: Loss 0.05105
Validation:	Loss 0.04301	Accuracy 1.00000
Epoch [  9]: Loss 0.03857
Validation:	Loss 0.03291	Accuracy 1.00000
Epoch [ 10]: Loss 0.02958
Validation:	Loss 0.02547	Accuracy 1.00000
Epoch [ 11]: Loss 0.02308
Validation:	Loss 0.02026	Accuracy 1.00000
Epoch [ 12]: Loss 0.01861
Validation:	Loss 0.01660	Accuracy 1.00000
Epoch [ 13]: Loss 0.01535
Validation:	Loss 0.01387	Accuracy 1.00000
Epoch [ 14]: Loss 0.01292
Validation:	Loss 0.01184	Accuracy 1.00000
Epoch [ 15]: Loss 0.01112
Validation:	Loss 0.01030	Accuracy 1.00000
Epoch [ 16]: Loss 0.00975
Validation:	Loss 0.00912	Accuracy 1.00000
Epoch [ 17]: Loss 0.00867
Validation:	Loss 0.00816	Accuracy 1.00000
Epoch [ 18]: Loss 0.00779
Validation:	Loss 0.00739	Accuracy 1.00000
Epoch [ 19]: Loss 0.00707
Validation:	Loss 0.00674	Accuracy 1.00000
Epoch [ 20]: Loss 0.00646
Validation:	Loss 0.00619	Accuracy 1.00000
Epoch [ 21]: Loss 0.00595
Validation:	Loss 0.00571	Accuracy 1.00000
Epoch [ 22]: Loss 0.00551
Validation:	Loss 0.00530	Accuracy 1.00000
Epoch [ 23]: Loss 0.00512
Validation:	Loss 0.00494	Accuracy 1.00000
Epoch [ 24]: Loss 0.00477
Validation:	Loss 0.00462	Accuracy 1.00000
Epoch [ 25]: Loss 0.00447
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
  CPU: 4 × Intel(R) Xeon(R) 6973P-C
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
