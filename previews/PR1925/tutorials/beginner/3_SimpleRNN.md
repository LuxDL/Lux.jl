---
url: /previews/PR1925/tutorials/beginner/3_SimpleRNN.md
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
Epoch [  1]: Loss 0.65620
Validation:	Loss 0.54076	Accuracy 1.00000
Epoch [  2]: Loss 0.48848
Validation:	Loss 0.40288	Accuracy 1.00000
Epoch [  3]: Loss 0.37341
Validation:	Loss 0.30574	Accuracy 1.00000
Epoch [  4]: Loss 0.28690
Validation:	Loss 0.23430	Accuracy 1.00000
Epoch [  5]: Loss 0.21741
Validation:	Loss 0.17773	Accuracy 1.00000
Epoch [  6]: Loss 0.16486
Validation:	Loss 0.13326	Accuracy 1.00000
Epoch [  7]: Loss 0.12455
Validation:	Loss 0.09900	Accuracy 1.00000
Epoch [  8]: Loss 0.09264
Validation:	Loss 0.07393	Accuracy 1.00000
Epoch [  9]: Loss 0.06904
Validation:	Loss 0.05605	Accuracy 1.00000
Epoch [ 10]: Loss 0.05269
Validation:	Loss 0.04348	Accuracy 1.00000
Epoch [ 11]: Loss 0.04158
Validation:	Loss 0.03468	Accuracy 1.00000
Epoch [ 12]: Loss 0.03334
Validation:	Loss 0.02856	Accuracy 1.00000
Epoch [ 13]: Loss 0.02757
Validation:	Loss 0.02412	Accuracy 1.00000
Epoch [ 14]: Loss 0.02340
Validation:	Loss 0.02071	Accuracy 1.00000
Epoch [ 15]: Loss 0.02021
Validation:	Loss 0.01796	Accuracy 1.00000
Epoch [ 16]: Loss 0.01754
Validation:	Loss 0.01567	Accuracy 1.00000
Epoch [ 17]: Loss 0.01530
Validation:	Loss 0.01374	Accuracy 1.00000
Epoch [ 18]: Loss 0.01350
Validation:	Loss 0.01213	Accuracy 1.00000
Epoch [ 19]: Loss 0.01188
Validation:	Loss 0.01079	Accuracy 1.00000
Epoch [ 20]: Loss 0.01058
Validation:	Loss 0.00967	Accuracy 1.00000
Epoch [ 21]: Loss 0.00951
Validation:	Loss 0.00875	Accuracy 1.00000
Epoch [ 22]: Loss 0.00864
Validation:	Loss 0.00797	Accuracy 1.00000
Epoch [ 23]: Loss 0.00788
Validation:	Loss 0.00730	Accuracy 1.00000
Epoch [ 24]: Loss 0.00722
Validation:	Loss 0.00673	Accuracy 1.00000
Epoch [ 25]: Loss 0.00667
Validation:	Loss 0.00622	Accuracy 1.00000

```

We can also train the compact model with the exact same code!

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.54203
Validation:	Loss 0.43600	Accuracy 1.00000
Epoch [  2]: Loss 0.38115
Validation:	Loss 0.30775	Accuracy 1.00000
Epoch [  3]: Loss 0.26487
Validation:	Loss 0.20723	Accuracy 1.00000
Epoch [  4]: Loss 0.17577
Validation:	Loss 0.13886	Accuracy 1.00000
Epoch [  5]: Loss 0.11795
Validation:	Loss 0.09383	Accuracy 1.00000
Epoch [  6]: Loss 0.08037
Validation:	Loss 0.06452	Accuracy 1.00000
Epoch [  7]: Loss 0.05578
Validation:	Loss 0.04609	Accuracy 1.00000
Epoch [  8]: Loss 0.04042
Validation:	Loss 0.03421	Accuracy 1.00000
Epoch [  9]: Loss 0.03045
Validation:	Loss 0.02638	Accuracy 1.00000
Epoch [ 10]: Loss 0.02385
Validation:	Loss 0.02086	Accuracy 1.00000
Epoch [ 11]: Loss 0.01911
Validation:	Loss 0.01697	Accuracy 1.00000
Epoch [ 12]: Loss 0.01571
Validation:	Loss 0.01417	Accuracy 1.00000
Epoch [ 13]: Loss 0.01324
Validation:	Loss 0.01215	Accuracy 1.00000
Epoch [ 14]: Loss 0.01147
Validation:	Loss 0.01064	Accuracy 1.00000
Epoch [ 15]: Loss 0.01012
Validation:	Loss 0.00947	Accuracy 1.00000
Epoch [ 16]: Loss 0.00907
Validation:	Loss 0.00855	Accuracy 1.00000
Epoch [ 17]: Loss 0.00822
Validation:	Loss 0.00779	Accuracy 1.00000
Epoch [ 18]: Loss 0.00752
Validation:	Loss 0.00716	Accuracy 1.00000
Epoch [ 19]: Loss 0.00694
Validation:	Loss 0.00663	Accuracy 1.00000
Epoch [ 20]: Loss 0.00643
Validation:	Loss 0.00616	Accuracy 1.00000
Epoch [ 21]: Loss 0.00599
Validation:	Loss 0.00575	Accuracy 1.00000
Epoch [ 22]: Loss 0.00560
Validation:	Loss 0.00539	Accuracy 1.00000
Epoch [ 23]: Loss 0.00525
Validation:	Loss 0.00507	Accuracy 1.00000
Epoch [ 24]: Loss 0.00495
Validation:	Loss 0.00478	Accuracy 1.00000
Epoch [ 25]: Loss 0.00467
Validation:	Loss 0.00452	Accuracy 1.00000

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
  CPU: 4 × AMD EPYC 9V45 96-Core Processor
  WORD_SIZE: 64
  LLVM: libLLVM-20.1.8 (ORCJIT, znver5)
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
