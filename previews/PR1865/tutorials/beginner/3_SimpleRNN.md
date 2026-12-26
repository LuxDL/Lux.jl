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
Epoch [  1]: Loss 0.68069
Validation:	Loss 0.52969	Accuracy 1.00000
Epoch [  2]: Loss 0.46164
Validation:	Loss 0.37917	Accuracy 1.00000
Epoch [  3]: Loss 0.33378
Validation:	Loss 0.27146	Accuracy 1.00000
Epoch [  4]: Loss 0.23247
Validation:	Loss 0.18149	Accuracy 1.00000
Epoch [  5]: Loss 0.15317
Validation:	Loss 0.12062	Accuracy 1.00000
Epoch [  6]: Loss 0.10309
Validation:	Loss 0.08353	Accuracy 1.00000
Epoch [  7]: Loss 0.07187
Validation:	Loss 0.05908	Accuracy 1.00000
Epoch [  8]: Loss 0.05177
Validation:	Loss 0.04355	Accuracy 1.00000
Epoch [  9]: Loss 0.03858
Validation:	Loss 0.03351	Accuracy 1.00000
Epoch [ 10]: Loss 0.03022
Validation:	Loss 0.02669	Accuracy 1.00000
Epoch [ 11]: Loss 0.02435
Validation:	Loss 0.02188	Accuracy 1.00000
Epoch [ 12]: Loss 0.02020
Validation:	Loss 0.01838	Accuracy 1.00000
Epoch [ 13]: Loss 0.01712
Validation:	Loss 0.01576	Accuracy 1.00000
Epoch [ 14]: Loss 0.01482
Validation:	Loss 0.01375	Accuracy 1.00000
Epoch [ 15]: Loss 0.01299
Validation:	Loss 0.01218	Accuracy 1.00000
Epoch [ 16]: Loss 0.01154
Validation:	Loss 0.01091	Accuracy 1.00000
Epoch [ 17]: Loss 0.01039
Validation:	Loss 0.00988	Accuracy 1.00000
Epoch [ 18]: Loss 0.00946
Validation:	Loss 0.00902	Accuracy 1.00000
Epoch [ 19]: Loss 0.00865
Validation:	Loss 0.00829	Accuracy 1.00000
Epoch [ 20]: Loss 0.00798
Validation:	Loss 0.00766	Accuracy 1.00000
Epoch [ 21]: Loss 0.00739
Validation:	Loss 0.00712	Accuracy 1.00000
Epoch [ 22]: Loss 0.00688
Validation:	Loss 0.00664	Accuracy 1.00000
Epoch [ 23]: Loss 0.00643
Validation:	Loss 0.00622	Accuracy 1.00000
Epoch [ 24]: Loss 0.00603
Validation:	Loss 0.00584	Accuracy 1.00000
Epoch [ 25]: Loss 0.00568
Validation:	Loss 0.00550	Accuracy 1.00000

```

We can also train the compact model with the exact same code!

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.62547
Validation:	Loss 0.50947	Accuracy 1.00000
Epoch [  2]: Loss 0.46180
Validation:	Loss 0.39257	Accuracy 1.00000
Epoch [  3]: Loss 0.36248
Validation:	Loss 0.31651	Accuracy 1.00000
Epoch [  4]: Loss 0.28976
Validation:	Loss 0.25340	Accuracy 1.00000
Epoch [  5]: Loss 0.22830
Validation:	Loss 0.19626	Accuracy 1.00000
Epoch [  6]: Loss 0.17402
Validation:	Loss 0.14627	Accuracy 1.00000
Epoch [  7]: Loss 0.12898
Validation:	Loss 0.10658	Accuracy 1.00000
Epoch [  8]: Loss 0.09485
Validation:	Loss 0.07853	Accuracy 1.00000
Epoch [  9]: Loss 0.07147
Validation:	Loss 0.05973	Accuracy 1.00000
Epoch [ 10]: Loss 0.05522
Validation:	Loss 0.04687	Accuracy 1.00000
Epoch [ 11]: Loss 0.04385
Validation:	Loss 0.03779	Accuracy 1.00000
Epoch [ 12]: Loss 0.03560
Validation:	Loss 0.03132	Accuracy 1.00000
Epoch [ 13]: Loss 0.02983
Validation:	Loss 0.02659	Accuracy 1.00000
Epoch [ 14]: Loss 0.02550
Validation:	Loss 0.02302	Accuracy 1.00000
Epoch [ 15]: Loss 0.02219
Validation:	Loss 0.02023	Accuracy 1.00000
Epoch [ 16]: Loss 0.01959
Validation:	Loss 0.01799	Accuracy 1.00000
Epoch [ 17]: Loss 0.01750
Validation:	Loss 0.01615	Accuracy 1.00000
Epoch [ 18]: Loss 0.01574
Validation:	Loss 0.01462	Accuracy 1.00000
Epoch [ 19]: Loss 0.01433
Validation:	Loss 0.01333	Accuracy 1.00000
Epoch [ 20]: Loss 0.01310
Validation:	Loss 0.01222	Accuracy 1.00000
Epoch [ 21]: Loss 0.01204
Validation:	Loss 0.01127	Accuracy 1.00000
Epoch [ 22]: Loss 0.01112
Validation:	Loss 0.01044	Accuracy 1.00000
Epoch [ 23]: Loss 0.01031
Validation:	Loss 0.00971	Accuracy 1.00000
Epoch [ 24]: Loss 0.00962
Validation:	Loss 0.00907	Accuracy 1.00000
Epoch [ 25]: Loss 0.00900
Validation:	Loss 0.00849	Accuracy 1.00000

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
