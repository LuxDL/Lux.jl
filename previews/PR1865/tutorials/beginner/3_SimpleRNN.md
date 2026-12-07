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
Epoch [  1]: Loss 0.61984
Validation:	Loss 0.49736	Accuracy 1.00000
Epoch [  2]: Loss 0.43034
Validation:	Loss 0.34262	Accuracy 1.00000
Epoch [  3]: Loss 0.29078
Validation:	Loss 0.22764	Accuracy 1.00000
Epoch [  4]: Loss 0.19291
Validation:	Loss 0.14963	Accuracy 1.00000
Epoch [  5]: Loss 0.12476
Validation:	Loss 0.09514	Accuracy 1.00000
Epoch [  6]: Loss 0.08000
Validation:	Loss 0.06323	Accuracy 1.00000
Epoch [  7]: Loss 0.05470
Validation:	Loss 0.04553	Accuracy 1.00000
Epoch [  8]: Loss 0.04059
Validation:	Loss 0.03485	Accuracy 1.00000
Epoch [  9]: Loss 0.03161
Validation:	Loss 0.02801	Accuracy 1.00000
Epoch [ 10]: Loss 0.02581
Validation:	Loss 0.02337	Accuracy 1.00000
Epoch [ 11]: Loss 0.02182
Validation:	Loss 0.02003	Accuracy 1.00000
Epoch [ 12]: Loss 0.01888
Validation:	Loss 0.01751	Accuracy 1.00000
Epoch [ 13]: Loss 0.01662
Validation:	Loss 0.01552	Accuracy 1.00000
Epoch [ 14]: Loss 0.01479
Validation:	Loss 0.01391	Accuracy 1.00000
Epoch [ 15]: Loss 0.01329
Validation:	Loss 0.01258	Accuracy 1.00000
Epoch [ 16]: Loss 0.01206
Validation:	Loss 0.01145	Accuracy 1.00000
Epoch [ 17]: Loss 0.01102
Validation:	Loss 0.01049	Accuracy 1.00000
Epoch [ 18]: Loss 0.01012
Validation:	Loss 0.00967	Accuracy 1.00000
Epoch [ 19]: Loss 0.00934
Validation:	Loss 0.00895	Accuracy 1.00000
Epoch [ 20]: Loss 0.00866
Validation:	Loss 0.00831	Accuracy 1.00000
Epoch [ 21]: Loss 0.00807
Validation:	Loss 0.00775	Accuracy 1.00000
Epoch [ 22]: Loss 0.00753
Validation:	Loss 0.00725	Accuracy 1.00000
Epoch [ 23]: Loss 0.00705
Validation:	Loss 0.00680	Accuracy 1.00000
Epoch [ 24]: Loss 0.00662
Validation:	Loss 0.00639	Accuracy 1.00000
Epoch [ 25]: Loss 0.00622
Validation:	Loss 0.00601	Accuracy 1.00000

```

We can also train the compact model with the exact same code!

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.66614
Validation:	Loss 0.56836	Accuracy 1.00000
Epoch [  2]: Loss 0.48425
Validation:	Loss 0.39937	Accuracy 1.00000
Epoch [  3]: Loss 0.33700
Validation:	Loss 0.26860	Accuracy 1.00000
Epoch [  4]: Loss 0.21864
Validation:	Loss 0.17033	Accuracy 1.00000
Epoch [  5]: Loss 0.13658
Validation:	Loss 0.10992	Accuracy 1.00000
Epoch [  6]: Loss 0.08822
Validation:	Loss 0.07511	Accuracy 1.00000
Epoch [  7]: Loss 0.06170
Validation:	Loss 0.05431	Accuracy 1.00000
Epoch [  8]: Loss 0.04518
Validation:	Loss 0.04157	Accuracy 1.00000
Epoch [  9]: Loss 0.03535
Validation:	Loss 0.03334	Accuracy 1.00000
Epoch [ 10]: Loss 0.02866
Validation:	Loss 0.02769	Accuracy 1.00000
Epoch [ 11]: Loss 0.02404
Validation:	Loss 0.02356	Accuracy 1.00000
Epoch [ 12]: Loss 0.02066
Validation:	Loss 0.02041	Accuracy 1.00000
Epoch [ 13]: Loss 0.01802
Validation:	Loss 0.01790	Accuracy 1.00000
Epoch [ 14]: Loss 0.01586
Validation:	Loss 0.01584	Accuracy 1.00000
Epoch [ 15]: Loss 0.01411
Validation:	Loss 0.01413	Accuracy 1.00000
Epoch [ 16]: Loss 0.01258
Validation:	Loss 0.01265	Accuracy 1.00000
Epoch [ 17]: Loss 0.01129
Validation:	Loss 0.01138	Accuracy 1.00000
Epoch [ 18]: Loss 0.01028
Validation:	Loss 0.01028	Accuracy 1.00000
Epoch [ 19]: Loss 0.00934
Validation:	Loss 0.00933	Accuracy 1.00000
Epoch [ 20]: Loss 0.00848
Validation:	Loss 0.00851	Accuracy 1.00000
Epoch [ 21]: Loss 0.00781
Validation:	Loss 0.00779	Accuracy 1.00000
Epoch [ 22]: Loss 0.00718
Validation:	Loss 0.00717	Accuracy 1.00000
Epoch [ 23]: Loss 0.00665
Validation:	Loss 0.00664	Accuracy 1.00000
Epoch [ 24]: Loss 0.00618
Validation:	Loss 0.00617	Accuracy 1.00000
Epoch [ 25]: Loss 0.00577
Validation:	Loss 0.00575	Accuracy 1.00000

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
