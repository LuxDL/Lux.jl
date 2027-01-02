---
url: /previews/PR1923/tutorials/beginner/3_SimpleRNN.md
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
Epoch [  1]: Loss 0.54690
Validation:	Loss 0.42936	Accuracy 1.00000
Epoch [  2]: Loss 0.35766
Validation:	Loss 0.26918	Accuracy 1.00000
Epoch [  3]: Loss 0.22579
Validation:	Loss 0.16855	Accuracy 1.00000
Epoch [  4]: Loss 0.14596
Validation:	Loss 0.11237	Accuracy 1.00000
Epoch [  5]: Loss 0.09871
Validation:	Loss 0.07701	Accuracy 1.00000
Epoch [  6]: Loss 0.06815
Validation:	Loss 0.05434	Accuracy 1.00000
Epoch [  7]: Loss 0.04874
Validation:	Loss 0.04019	Accuracy 1.00000
Epoch [  8]: Loss 0.03649
Validation:	Loss 0.03107	Accuracy 1.00000
Epoch [  9]: Loss 0.02871
Validation:	Loss 0.02484	Accuracy 1.00000
Epoch [ 10]: Loss 0.02316
Validation:	Loss 0.02039	Accuracy 1.00000
Epoch [ 11]: Loss 0.01923
Validation:	Loss 0.01716	Accuracy 1.00000
Epoch [ 12]: Loss 0.01630
Validation:	Loss 0.01476	Accuracy 1.00000
Epoch [ 13]: Loss 0.01414
Validation:	Loss 0.01292	Accuracy 1.00000
Epoch [ 14]: Loss 0.01243
Validation:	Loss 0.01149	Accuracy 1.00000
Epoch [ 15]: Loss 0.01110
Validation:	Loss 0.01033	Accuracy 1.00000
Epoch [ 16]: Loss 0.01001
Validation:	Loss 0.00937	Accuracy 1.00000
Epoch [ 17]: Loss 0.00909
Validation:	Loss 0.00856	Accuracy 1.00000
Epoch [ 18]: Loss 0.00833
Validation:	Loss 0.00786	Accuracy 1.00000
Epoch [ 19]: Loss 0.00767
Validation:	Loss 0.00726	Accuracy 1.00000
Epoch [ 20]: Loss 0.00711
Validation:	Loss 0.00674	Accuracy 1.00000
Epoch [ 21]: Loss 0.00660
Validation:	Loss 0.00627	Accuracy 1.00000
Epoch [ 22]: Loss 0.00614
Validation:	Loss 0.00586	Accuracy 1.00000
Epoch [ 23]: Loss 0.00575
Validation:	Loss 0.00549	Accuracy 1.00000
Epoch [ 24]: Loss 0.00539
Validation:	Loss 0.00516	Accuracy 1.00000
Epoch [ 25]: Loss 0.00507
Validation:	Loss 0.00486	Accuracy 1.00000

```

We can also train the compact model with the exact same code!

```
┌ Warning: `replicate` doesn't work for `TaskLocalRNG`. Returning the same `TaskLocalRNG`.
└ @ LuxCore ~/work/Lux.jl/Lux.jl/lib/LuxCore/src/LuxCore.jl:18
Epoch [  1]: Loss 0.47080
Validation:	Loss 0.35640	Accuracy 1.00000
Epoch [  2]: Loss 0.29171
Validation:	Loss 0.21961	Accuracy 1.00000
Epoch [  3]: Loss 0.18639
Validation:	Loss 0.14731	Accuracy 1.00000
Epoch [  4]: Loss 0.12676
Validation:	Loss 0.10195	Accuracy 1.00000
Epoch [  5]: Loss 0.08857
Validation:	Loss 0.07222	Accuracy 1.00000
Epoch [  6]: Loss 0.06330
Validation:	Loss 0.05240	Accuracy 1.00000
Epoch [  7]: Loss 0.04629
Validation:	Loss 0.03880	Accuracy 1.00000
Epoch [  8]: Loss 0.03460
Validation:	Loss 0.02944	Accuracy 1.00000
Epoch [  9]: Loss 0.02653
Validation:	Loss 0.02302	Accuracy 1.00000
Epoch [ 10]: Loss 0.02098
Validation:	Loss 0.01837	Accuracy 1.00000
Epoch [ 11]: Loss 0.01705
Validation:	Loss 0.01531	Accuracy 1.00000
Epoch [ 12]: Loss 0.01435
Validation:	Loss 0.01315	Accuracy 1.00000
Epoch [ 13]: Loss 0.01239
Validation:	Loss 0.01147	Accuracy 1.00000
Epoch [ 14]: Loss 0.01091
Validation:	Loss 0.01018	Accuracy 1.00000
Epoch [ 15]: Loss 0.00974
Validation:	Loss 0.00915	Accuracy 1.00000
Epoch [ 16]: Loss 0.00878
Validation:	Loss 0.00830	Accuracy 1.00000
Epoch [ 17]: Loss 0.00799
Validation:	Loss 0.00759	Accuracy 1.00000
Epoch [ 18]: Loss 0.00732
Validation:	Loss 0.00698	Accuracy 1.00000
Epoch [ 19]: Loss 0.00675
Validation:	Loss 0.00646	Accuracy 1.00000
Epoch [ 20]: Loss 0.00626
Validation:	Loss 0.00600	Accuracy 1.00000
Epoch [ 21]: Loss 0.00583
Validation:	Loss 0.00560	Accuracy 1.00000
Epoch [ 22]: Loss 0.00545
Validation:	Loss 0.00524	Accuracy 1.00000
Epoch [ 23]: Loss 0.00511
Validation:	Loss 0.00492	Accuracy 1.00000
Epoch [ 24]: Loss 0.00480
Validation:	Loss 0.00464	Accuracy 1.00000
Epoch [ 25]: Loss 0.00453
Validation:	Loss 0.00438	Accuracy 1.00000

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
  CPU: 4 × INTEL(R) XEON(R) PLATINUM 8573C
  WORD_SIZE: 64
  LLVM: libLLVM-20.1.8 (ORCJIT, emeraldrapids)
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
