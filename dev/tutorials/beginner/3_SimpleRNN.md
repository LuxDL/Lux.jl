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
Epoch [  1]: Loss 0.75088
Validation:	Loss 0.62660	Accuracy 0.60938
Epoch [  2]: Loss 0.57794
Validation:	Loss 0.49160	Accuracy 1.00000
Epoch [  3]: Loss 0.44184
Validation:	Loss 0.37449	Accuracy 1.00000
Epoch [  4]: Loss 0.32414
Validation:	Loss 0.27085	Accuracy 1.00000
Epoch [  5]: Loss 0.22566
Validation:	Loss 0.18513	Accuracy 1.00000
Epoch [  6]: Loss 0.15325
Validation:	Loss 0.12359	Accuracy 1.00000
Epoch [  7]: Loss 0.10483
Validation:	Loss 0.08395	Accuracy 1.00000
Epoch [  8]: Loss 0.07405
Validation:	Loss 0.05979	Accuracy 1.00000
Epoch [  9]: Loss 0.05474
Validation:	Loss 0.04486	Accuracy 1.00000
Epoch [ 10]: Loss 0.04232
Validation:	Loss 0.03516	Accuracy 1.00000
Epoch [ 11]: Loss 0.03390
Validation:	Loss 0.02859	Accuracy 1.00000
Epoch [ 12]: Loss 0.02806
Validation:	Loss 0.02396	Accuracy 1.00000
Epoch [ 13]: Loss 0.02369
Validation:	Loss 0.02057	Accuracy 1.00000
Epoch [ 14]: Loss 0.02054
Validation:	Loss 0.01800	Accuracy 1.00000
Epoch [ 15]: Loss 0.01796
Validation:	Loss 0.01599	Accuracy 1.00000
Epoch [ 16]: Loss 0.01605
Validation:	Loss 0.01437	Accuracy 1.00000
Epoch [ 17]: Loss 0.01443
Validation:	Loss 0.01303	Accuracy 1.00000
Epoch [ 18]: Loss 0.01308
Validation:	Loss 0.01189	Accuracy 1.00000
Epoch [ 19]: Loss 0.01200
Validation:	Loss 0.01093	Accuracy 1.00000
Epoch [ 20]: Loss 0.01099
Validation:	Loss 0.01009	Accuracy 1.00000
Epoch [ 21]: Loss 0.01016
Validation:	Loss 0.00937	Accuracy 1.00000
Epoch [ 22]: Loss 0.00945
Validation:	Loss 0.00874	Accuracy 1.00000
Epoch [ 23]: Loss 0.00880
Validation:	Loss 0.00818	Accuracy 1.00000
Epoch [ 24]: Loss 0.00823
Validation:	Loss 0.00768	Accuracy 1.00000
Epoch [ 25]: Loss 0.00774
Validation:	Loss 0.00723	Accuracy 1.00000

```

We can also train the compact model with the exact same code!

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.67600
Validation:	Loss 0.50381	Accuracy 1.00000
Epoch [  2]: Loss 0.44735
Validation:	Loss 0.36810	Accuracy 1.00000
Epoch [  3]: Loss 0.32880
Validation:	Loss 0.27266	Accuracy 1.00000
Epoch [  4]: Loss 0.23807
Validation:	Loss 0.19149	Accuracy 1.00000
Epoch [  5]: Loss 0.16353
Validation:	Loss 0.12612	Accuracy 1.00000
Epoch [  6]: Loss 0.10871
Validation:	Loss 0.08255	Accuracy 1.00000
Epoch [  7]: Loss 0.07396
Validation:	Loss 0.05729	Accuracy 1.00000
Epoch [  8]: Loss 0.05310
Validation:	Loss 0.04249	Accuracy 1.00000
Epoch [  9]: Loss 0.04049
Validation:	Loss 0.03336	Accuracy 1.00000
Epoch [ 10]: Loss 0.03256
Validation:	Loss 0.02738	Accuracy 1.00000
Epoch [ 11]: Loss 0.02729
Validation:	Loss 0.02326	Accuracy 1.00000
Epoch [ 12]: Loss 0.02329
Validation:	Loss 0.02026	Accuracy 1.00000
Epoch [ 13]: Loss 0.02054
Validation:	Loss 0.01797	Accuracy 1.00000
Epoch [ 14]: Loss 0.01832
Validation:	Loss 0.01616	Accuracy 1.00000
Epoch [ 15]: Loss 0.01651
Validation:	Loss 0.01469	Accuracy 1.00000
Epoch [ 16]: Loss 0.01512
Validation:	Loss 0.01346	Accuracy 1.00000
Epoch [ 17]: Loss 0.01392
Validation:	Loss 0.01242	Accuracy 1.00000
Epoch [ 18]: Loss 0.01286
Validation:	Loss 0.01151	Accuracy 1.00000
Epoch [ 19]: Loss 0.01200
Validation:	Loss 0.01072	Accuracy 1.00000
Epoch [ 20]: Loss 0.01112
Validation:	Loss 0.01002	Accuracy 1.00000
Epoch [ 21]: Loss 0.01044
Validation:	Loss 0.00940	Accuracy 1.00000
Epoch [ 22]: Loss 0.00981
Validation:	Loss 0.00884	Accuracy 1.00000
Epoch [ 23]: Loss 0.00926
Validation:	Loss 0.00834	Accuracy 1.00000
Epoch [ 24]: Loss 0.00871
Validation:	Loss 0.00788	Accuracy 1.00000
Epoch [ 25]: Loss 0.00832
Validation:	Loss 0.00747	Accuracy 1.00000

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
