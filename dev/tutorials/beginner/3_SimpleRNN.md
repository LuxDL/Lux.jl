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
Epoch [  1]: Loss 0.45836
Validation:	Loss 0.34768	Accuracy 1.00000
Epoch [  2]: Loss 0.30159
Validation:	Loss 0.24325	Accuracy 1.00000
Epoch [  3]: Loss 0.21448
Validation:	Loss 0.17203	Accuracy 1.00000
Epoch [  4]: Loss 0.14947
Validation:	Loss 0.11879	Accuracy 1.00000
Epoch [  5]: Loss 0.10319
Validation:	Loss 0.08168	Accuracy 1.00000
Epoch [  6]: Loss 0.07100
Validation:	Loss 0.05692	Accuracy 1.00000
Epoch [  7]: Loss 0.04975
Validation:	Loss 0.04064	Accuracy 1.00000
Epoch [  8]: Loss 0.03611
Validation:	Loss 0.03028	Accuracy 1.00000
Epoch [  9]: Loss 0.02744
Validation:	Loss 0.02356	Accuracy 1.00000
Epoch [ 10]: Loss 0.02172
Validation:	Loss 0.01904	Accuracy 1.00000
Epoch [ 11]: Loss 0.01778
Validation:	Loss 0.01587	Accuracy 1.00000
Epoch [ 12]: Loss 0.01491
Validation:	Loss 0.01357	Accuracy 1.00000
Epoch [ 13]: Loss 0.01287
Validation:	Loss 0.01184	Accuracy 1.00000
Epoch [ 14]: Loss 0.01133
Validation:	Loss 0.01048	Accuracy 1.00000
Epoch [ 15]: Loss 0.01009
Validation:	Loss 0.00945	Accuracy 1.00000
Epoch [ 16]: Loss 0.00912
Validation:	Loss 0.00858	Accuracy 1.00000
Epoch [ 17]: Loss 0.00832
Validation:	Loss 0.00788	Accuracy 1.00000
Epoch [ 18]: Loss 0.00769
Validation:	Loss 0.00727	Accuracy 1.00000
Epoch [ 19]: Loss 0.00707
Validation:	Loss 0.00675	Accuracy 1.00000
Epoch [ 20]: Loss 0.00662
Validation:	Loss 0.00628	Accuracy 1.00000
Epoch [ 21]: Loss 0.00614
Validation:	Loss 0.00587	Accuracy 1.00000
Epoch [ 22]: Loss 0.00579
Validation:	Loss 0.00550	Accuracy 1.00000
Epoch [ 23]: Loss 0.00541
Validation:	Loss 0.00517	Accuracy 1.00000
Epoch [ 24]: Loss 0.00508
Validation:	Loss 0.00486	Accuracy 1.00000
Epoch [ 25]: Loss 0.00478
Validation:	Loss 0.00458	Accuracy 1.00000

```

We can also train the compact model with the exact same code!

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.53078
Validation:	Loss 0.39458	Accuracy 1.00000
Epoch [  2]: Loss 0.32958
Validation:	Loss 0.25370	Accuracy 1.00000
Epoch [  3]: Loss 0.21323
Validation:	Loss 0.16318	Accuracy 1.00000
Epoch [  4]: Loss 0.13594
Validation:	Loss 0.10234	Accuracy 1.00000
Epoch [  5]: Loss 0.08519
Validation:	Loss 0.06462	Accuracy 1.00000
Epoch [  6]: Loss 0.05475
Validation:	Loss 0.04268	Accuracy 1.00000
Epoch [  7]: Loss 0.03700
Validation:	Loss 0.03011	Accuracy 1.00000
Epoch [  8]: Loss 0.02671
Validation:	Loss 0.02252	Accuracy 1.00000
Epoch [  9]: Loss 0.02037
Validation:	Loss 0.01764	Accuracy 1.00000
Epoch [ 10]: Loss 0.01624
Validation:	Loss 0.01431	Accuracy 1.00000
Epoch [ 11]: Loss 0.01327
Validation:	Loss 0.01193	Accuracy 1.00000
Epoch [ 12]: Loss 0.01115
Validation:	Loss 0.01013	Accuracy 1.00000
Epoch [ 13]: Loss 0.00955
Validation:	Loss 0.00883	Accuracy 1.00000
Epoch [ 14]: Loss 0.00841
Validation:	Loss 0.00784	Accuracy 1.00000
Epoch [ 15]: Loss 0.00747
Validation:	Loss 0.00702	Accuracy 1.00000
Epoch [ 16]: Loss 0.00673
Validation:	Loss 0.00636	Accuracy 1.00000
Epoch [ 17]: Loss 0.00612
Validation:	Loss 0.00579	Accuracy 1.00000
Epoch [ 18]: Loss 0.00559
Validation:	Loss 0.00531	Accuracy 1.00000
Epoch [ 19]: Loss 0.00514
Validation:	Loss 0.00490	Accuracy 1.00000
Epoch [ 20]: Loss 0.00475
Validation:	Loss 0.00454	Accuracy 1.00000
Epoch [ 21]: Loss 0.00441
Validation:	Loss 0.00422	Accuracy 1.00000
Epoch [ 22]: Loss 0.00410
Validation:	Loss 0.00394	Accuracy 1.00000
Epoch [ 23]: Loss 0.00383
Validation:	Loss 0.00369	Accuracy 1.00000
Epoch [ 24]: Loss 0.00359
Validation:	Loss 0.00346	Accuracy 1.00000
Epoch [ 25]: Loss 0.00338
Validation:	Loss 0.00326	Accuracy 1.00000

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
