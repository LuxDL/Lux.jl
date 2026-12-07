---
url: /previews/PR1898/tutorials/beginner/3_SimpleRNN.md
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
Epoch [  1]: Loss 0.49730
Validation:	Loss 0.37979	Accuracy 1.00000
Epoch [  2]: Loss 0.32713
Validation:	Loss 0.25374	Accuracy 1.00000
Epoch [  3]: Loss 0.21135
Validation:	Loss 0.15503	Accuracy 1.00000
Epoch [  4]: Loss 0.12607
Validation:	Loss 0.09332	Accuracy 1.00000
Epoch [  5]: Loss 0.07866
Validation:	Loss 0.06159	Accuracy 1.00000
Epoch [  6]: Loss 0.05376
Validation:	Loss 0.04405	Accuracy 1.00000
Epoch [  7]: Loss 0.03916
Validation:	Loss 0.03306	Accuracy 1.00000
Epoch [  8]: Loss 0.02982
Validation:	Loss 0.02572	Accuracy 1.00000
Epoch [  9]: Loss 0.02352
Validation:	Loss 0.02070	Accuracy 1.00000
Epoch [ 10]: Loss 0.01919
Validation:	Loss 0.01720	Accuracy 1.00000
Epoch [ 11]: Loss 0.01613
Validation:	Loss 0.01469	Accuracy 1.00000
Epoch [ 12]: Loss 0.01391
Validation:	Loss 0.01282	Accuracy 1.00000
Epoch [ 13]: Loss 0.01222
Validation:	Loss 0.01137	Accuracy 1.00000
Epoch [ 14]: Loss 0.01091
Validation:	Loss 0.01021	Accuracy 1.00000
Epoch [ 15]: Loss 0.00985
Validation:	Loss 0.00927	Accuracy 1.00000
Epoch [ 16]: Loss 0.00896
Validation:	Loss 0.00848	Accuracy 1.00000
Epoch [ 17]: Loss 0.00823
Validation:	Loss 0.00781	Accuracy 1.00000
Epoch [ 18]: Loss 0.00760
Validation:	Loss 0.00723	Accuracy 1.00000
Epoch [ 19]: Loss 0.00704
Validation:	Loss 0.00672	Accuracy 1.00000
Epoch [ 20]: Loss 0.00656
Validation:	Loss 0.00627	Accuracy 1.00000
Epoch [ 21]: Loss 0.00613
Validation:	Loss 0.00587	Accuracy 1.00000
Epoch [ 22]: Loss 0.00574
Validation:	Loss 0.00550	Accuracy 1.00000
Epoch [ 23]: Loss 0.00538
Validation:	Loss 0.00517	Accuracy 1.00000
Epoch [ 24]: Loss 0.00507
Validation:	Loss 0.00487	Accuracy 1.00000
Epoch [ 25]: Loss 0.00478
Validation:	Loss 0.00460	Accuracy 1.00000

```

We can also train the compact model with the exact same code!

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.62008
Validation:	Loss 0.52647	Accuracy 1.00000
Epoch [  2]: Loss 0.46889
Validation:	Loss 0.40692	Accuracy 1.00000
Epoch [  3]: Loss 0.36184
Validation:	Loss 0.31169	Accuracy 1.00000
Epoch [  4]: Loss 0.27299
Validation:	Loss 0.23144	Accuracy 1.00000
Epoch [  5]: Loss 0.19912
Validation:	Loss 0.16440	Accuracy 1.00000
Epoch [  6]: Loss 0.13850
Validation:	Loss 0.11063	Accuracy 1.00000
Epoch [  7]: Loss 0.09321
Validation:	Loss 0.07471	Accuracy 1.00000
Epoch [  8]: Loss 0.06485
Validation:	Loss 0.05352	Accuracy 1.00000
Epoch [  9]: Loss 0.04766
Validation:	Loss 0.04050	Accuracy 1.00000
Epoch [ 10]: Loss 0.03671
Validation:	Loss 0.03198	Accuracy 1.00000
Epoch [ 11]: Loss 0.02933
Validation:	Loss 0.02608	Accuracy 1.00000
Epoch [ 12]: Loss 0.02413
Validation:	Loss 0.02177	Accuracy 1.00000
Epoch [ 13]: Loss 0.02028
Validation:	Loss 0.01844	Accuracy 1.00000
Epoch [ 14]: Loss 0.01725
Validation:	Loss 0.01575	Accuracy 1.00000
Epoch [ 15]: Loss 0.01480
Validation:	Loss 0.01354	Accuracy 1.00000
Epoch [ 16]: Loss 0.01283
Validation:	Loss 0.01181	Accuracy 1.00000
Epoch [ 17]: Loss 0.01133
Validation:	Loss 0.01054	Accuracy 1.00000
Epoch [ 18]: Loss 0.01021
Validation:	Loss 0.00954	Accuracy 1.00000
Epoch [ 19]: Loss 0.00929
Validation:	Loss 0.00873	Accuracy 1.00000
Epoch [ 20]: Loss 0.00853
Validation:	Loss 0.00806	Accuracy 1.00000
Epoch [ 21]: Loss 0.00792
Validation:	Loss 0.00748	Accuracy 1.00000
Epoch [ 22]: Loss 0.00736
Validation:	Loss 0.00698	Accuracy 1.00000
Epoch [ 23]: Loss 0.00689
Validation:	Loss 0.00655	Accuracy 1.00000
Epoch [ 24]: Loss 0.00648
Validation:	Loss 0.00616	Accuracy 1.00000
Epoch [ 25]: Loss 0.00610
Validation:	Loss 0.00581	Accuracy 1.00000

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
  CPU: 4 × Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz
  WORD_SIZE: 64
  LLVM: libLLVM-20.1.8 (ORCJIT, icelake-server)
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
