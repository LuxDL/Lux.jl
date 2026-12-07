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
Epoch [  1]: Loss 0.59019
Validation:	Loss 0.46795	Accuracy 1.00000
Epoch [  2]: Loss 0.40491
Validation:	Loss 0.32921	Accuracy 1.00000
Epoch [  3]: Loss 0.28815
Validation:	Loss 0.23834	Accuracy 1.00000
Epoch [  4]: Loss 0.20994
Validation:	Loss 0.17277	Accuracy 1.00000
Epoch [  5]: Loss 0.15141
Validation:	Loss 0.12612	Accuracy 1.00000
Epoch [  6]: Loss 0.11143
Validation:	Loss 0.09334	Accuracy 1.00000
Epoch [  7]: Loss 0.08282
Validation:	Loss 0.07001	Accuracy 1.00000
Epoch [  8]: Loss 0.06262
Validation:	Loss 0.05344	Accuracy 1.00000
Epoch [  9]: Loss 0.04807
Validation:	Loss 0.04155	Accuracy 1.00000
Epoch [ 10]: Loss 0.03771
Validation:	Loss 0.03286	Accuracy 1.00000
Epoch [ 11]: Loss 0.02999
Validation:	Loss 0.02646	Accuracy 1.00000
Epoch [ 12]: Loss 0.02435
Validation:	Loss 0.02174	Accuracy 1.00000
Epoch [ 13]: Loss 0.02018
Validation:	Loss 0.01819	Accuracy 1.00000
Epoch [ 14]: Loss 0.01701
Validation:	Loss 0.01547	Accuracy 1.00000
Epoch [ 15]: Loss 0.01451
Validation:	Loss 0.01334	Accuracy 1.00000
Epoch [ 16]: Loss 0.01258
Validation:	Loss 0.01161	Accuracy 1.00000
Epoch [ 17]: Loss 0.01097
Validation:	Loss 0.01014	Accuracy 1.00000
Epoch [ 18]: Loss 0.00959
Validation:	Loss 0.00891	Accuracy 1.00000
Epoch [ 19]: Loss 0.00848
Validation:	Loss 0.00792	Accuracy 1.00000
Epoch [ 20]: Loss 0.00757
Validation:	Loss 0.00711	Accuracy 1.00000
Epoch [ 21]: Loss 0.00683
Validation:	Loss 0.00644	Accuracy 1.00000
Epoch [ 22]: Loss 0.00621
Validation:	Loss 0.00588	Accuracy 1.00000
Epoch [ 23]: Loss 0.00568
Validation:	Loss 0.00540	Accuracy 1.00000
Epoch [ 24]: Loss 0.00523
Validation:	Loss 0.00499	Accuracy 1.00000
Epoch [ 25]: Loss 0.00484
Validation:	Loss 0.00464	Accuracy 1.00000

```

We can also train the compact model with the exact same code!

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.42036
Validation:	Loss 0.31984	Accuracy 1.00000
Epoch [  2]: Loss 0.26281
Validation:	Loss 0.19563	Accuracy 1.00000
Epoch [  3]: Loss 0.16506
Validation:	Loss 0.12865	Accuracy 1.00000
Epoch [  4]: Loss 0.11121
Validation:	Loss 0.08886	Accuracy 1.00000
Epoch [  5]: Loss 0.07761
Validation:	Loss 0.06284	Accuracy 1.00000
Epoch [  6]: Loss 0.05527
Validation:	Loss 0.04567	Accuracy 1.00000
Epoch [  7]: Loss 0.04073
Validation:	Loss 0.03430	Accuracy 1.00000
Epoch [  8]: Loss 0.03102
Validation:	Loss 0.02669	Accuracy 1.00000
Epoch [  9]: Loss 0.02446
Validation:	Loss 0.02148	Accuracy 1.00000
Epoch [ 10]: Loss 0.01991
Validation:	Loss 0.01781	Accuracy 1.00000
Epoch [ 11]: Loss 0.01670
Validation:	Loss 0.01516	Accuracy 1.00000
Epoch [ 12]: Loss 0.01435
Validation:	Loss 0.01317	Accuracy 1.00000
Epoch [ 13]: Loss 0.01254
Validation:	Loss 0.01163	Accuracy 1.00000
Epoch [ 14]: Loss 0.01116
Validation:	Loss 0.01040	Accuracy 1.00000
Epoch [ 15]: Loss 0.01005
Validation:	Loss 0.00941	Accuracy 1.00000
Epoch [ 16]: Loss 0.00911
Validation:	Loss 0.00857	Accuracy 1.00000
Epoch [ 17]: Loss 0.00835
Validation:	Loss 0.00787	Accuracy 1.00000
Epoch [ 18]: Loss 0.00766
Validation:	Loss 0.00726	Accuracy 1.00000
Epoch [ 19]: Loss 0.00710
Validation:	Loss 0.00674	Accuracy 1.00000
Epoch [ 20]: Loss 0.00660
Validation:	Loss 0.00627	Accuracy 1.00000
Epoch [ 21]: Loss 0.00616
Validation:	Loss 0.00586	Accuracy 1.00000
Epoch [ 22]: Loss 0.00576
Validation:	Loss 0.00550	Accuracy 1.00000
Epoch [ 23]: Loss 0.00540
Validation:	Loss 0.00517	Accuracy 1.00000
Epoch [ 24]: Loss 0.00508
Validation:	Loss 0.00487	Accuracy 1.00000
Epoch [ 25]: Loss 0.00481
Validation:	Loss 0.00460	Accuracy 1.00000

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
