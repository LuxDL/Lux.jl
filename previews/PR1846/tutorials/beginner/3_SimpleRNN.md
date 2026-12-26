---
url: /previews/PR1846/tutorials/beginner/3_SimpleRNN.md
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
Epoch [  1]: Loss 0.49406
Validation:	Loss 0.36013	Accuracy 1.00000
Epoch [  2]: Loss 0.30838
Validation:	Loss 0.21910	Accuracy 1.00000
Epoch [  3]: Loss 0.19946
Validation:	Loss 0.14645	Accuracy 1.00000
Epoch [  4]: Loss 0.13897
Validation:	Loss 0.10139	Accuracy 1.00000
Epoch [  5]: Loss 0.09534
Validation:	Loss 0.06995	Accuracy 1.00000
Epoch [  6]: Loss 0.06635
Validation:	Loss 0.04888	Accuracy 1.00000
Epoch [  7]: Loss 0.04629
Validation:	Loss 0.03533	Accuracy 1.00000
Epoch [  8]: Loss 0.03356
Validation:	Loss 0.02660	Accuracy 1.00000
Epoch [  9]: Loss 0.02546
Validation:	Loss 0.02074	Accuracy 1.00000
Epoch [ 10]: Loss 0.01992
Validation:	Loss 0.01660	Accuracy 1.00000
Epoch [ 11]: Loss 0.01609
Validation:	Loss 0.01359	Accuracy 1.00000
Epoch [ 12]: Loss 0.01327
Validation:	Loss 0.01138	Accuracy 1.00000
Epoch [ 13]: Loss 0.01115
Validation:	Loss 0.00967	Accuracy 1.00000
Epoch [ 14]: Loss 0.00952
Validation:	Loss 0.00836	Accuracy 1.00000
Epoch [ 15]: Loss 0.00826
Validation:	Loss 0.00732	Accuracy 1.00000
Epoch [ 16]: Loss 0.00727
Validation:	Loss 0.00648	Accuracy 1.00000
Epoch [ 17]: Loss 0.00645
Validation:	Loss 0.00580	Accuracy 1.00000
Epoch [ 18]: Loss 0.00578
Validation:	Loss 0.00523	Accuracy 1.00000
Epoch [ 19]: Loss 0.00520
Validation:	Loss 0.00476	Accuracy 1.00000
Epoch [ 20]: Loss 0.00475
Validation:	Loss 0.00436	Accuracy 1.00000
Epoch [ 21]: Loss 0.00435
Validation:	Loss 0.00401	Accuracy 1.00000
Epoch [ 22]: Loss 0.00402
Validation:	Loss 0.00372	Accuracy 1.00000
Epoch [ 23]: Loss 0.00373
Validation:	Loss 0.00346	Accuracy 1.00000
Epoch [ 24]: Loss 0.00347
Validation:	Loss 0.00324	Accuracy 1.00000
Epoch [ 25]: Loss 0.00325
Validation:	Loss 0.00304	Accuracy 1.00000

```

We can also train the compact model with the exact same code!

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.54286
Validation:	Loss 0.46634	Accuracy 1.00000
Epoch [  2]: Loss 0.41764
Validation:	Loss 0.35968	Accuracy 1.00000
Epoch [  3]: Loss 0.31709
Validation:	Loss 0.26137	Accuracy 1.00000
Epoch [  4]: Loss 0.22785
Validation:	Loss 0.17995	Accuracy 1.00000
Epoch [  5]: Loss 0.15778
Validation:	Loss 0.12439	Accuracy 1.00000
Epoch [  6]: Loss 0.11022
Validation:	Loss 0.08835	Accuracy 1.00000
Epoch [  7]: Loss 0.07912
Validation:	Loss 0.06488	Accuracy 1.00000
Epoch [  8]: Loss 0.05870
Validation:	Loss 0.04952	Accuracy 1.00000
Epoch [  9]: Loss 0.04549
Validation:	Loss 0.03916	Accuracy 1.00000
Epoch [ 10]: Loss 0.03642
Validation:	Loss 0.03195	Accuracy 1.00000
Epoch [ 11]: Loss 0.03000
Validation:	Loss 0.02674	Accuracy 1.00000
Epoch [ 12]: Loss 0.02529
Validation:	Loss 0.02284	Accuracy 1.00000
Epoch [ 13]: Loss 0.02174
Validation:	Loss 0.01980	Accuracy 1.00000
Epoch [ 14]: Loss 0.01888
Validation:	Loss 0.01738	Accuracy 1.00000
Epoch [ 15]: Loss 0.01664
Validation:	Loss 0.01542	Accuracy 1.00000
Epoch [ 16]: Loss 0.01479
Validation:	Loss 0.01383	Accuracy 1.00000
Epoch [ 17]: Loss 0.01331
Validation:	Loss 0.01253	Accuracy 1.00000
Epoch [ 18]: Loss 0.01207
Validation:	Loss 0.01143	Accuracy 1.00000
Epoch [ 19]: Loss 0.01104
Validation:	Loss 0.01051	Accuracy 1.00000
Epoch [ 20]: Loss 0.01015
Validation:	Loss 0.00970	Accuracy 1.00000
Epoch [ 21]: Loss 0.00938
Validation:	Loss 0.00899	Accuracy 1.00000
Epoch [ 22]: Loss 0.00871
Validation:	Loss 0.00837	Accuracy 1.00000
Epoch [ 23]: Loss 0.00811
Validation:	Loss 0.00781	Accuracy 1.00000
Epoch [ 24]: Loss 0.00757
Validation:	Loss 0.00730	Accuracy 1.00000
Epoch [ 25]: Loss 0.00709
Validation:	Loss 0.00685	Accuracy 1.00000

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
