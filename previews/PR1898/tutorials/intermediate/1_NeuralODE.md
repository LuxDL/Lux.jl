---
url: /previews/PR1898/tutorials/intermediate/1_NeuralODE.md
---

::: danger Not Run on CI

This tutorial is not run on CI to reduce the computational burden. If you encounter any issues, please open an issue on the [Lux.jl](https://github.com/LuxDL/Lux.jl) repository.

:::

# MNIST Classification using Neural ODEs {#MNIST-Classification-using-Neural-ODEs}

To understand Neural ODEs, users should look up [these lecture notes](https://book.sciml.ai/notes/11-Differentiable_Programming_and_Neural_Differential_Equations/). We recommend users to directly use [DiffEqFlux.jl](https://docs.sciml.ai/DiffEqFlux/stable/), instead of implementing Neural ODEs from scratch.

## Package Imports {#Package-Imports}

## Loading MNIST {#Loading-MNIST}

## Define the Neural ODE Layer {#Define-the-Neural-ODE-Layer}

First we will use the `@compact` macro to define the Neural ODE Layer.

We recommend using the compact macro for creating custom layers. The below implementation exists mostly for historical reasons when `@compact` was not part of the stable API. Also, it helps users understand how the layer interface of Lux works.

The NeuralODE is a ContainerLayer, which stores a `model`. The parameters and states of the NeuralODE are same as those of the underlying model.

[OrdinaryDiffEq.jl](https://docs.sciml.ai/OrdinaryDiffEq/stable/) can deal with non-Vector Inputs! However, certain discrete sensitivities like `ReverseDiffAdjoint` can't handle non-Vector inputs. Hence, we need to convert the input and output of the ODE solver to a Vector.

## Create and Initialize the Neural ODE Layer {#Create-and-Initialize-the-Neural-ODE-Layer}

## Define Utility Functions {#Define-Utility-Functions}

## Training {#Training}

We can also change the `sensealg` and train the model! `GaussAdjoint` allows you to use any arbitrary parameter structure and not just a flat vector (`ComponentArray`).

But remember some AD backends like `ReverseDiff` is not GPU compatible. For a model this size, you will notice that training time is significantly lower for training on CPU than on GPU.

For completeness, let's also test out discrete sensitivities!

## Alternate Implementation using Stateful Layer {#Alternate-Implementation-using-Stateful-Layer}

Starting `v0.5.5`, Lux provides a `StatefulLuxLayer` which can be used to avoid the [`Box`ing of `st`](https://github.com/JuliaLang/julia/issues/15276). Using the `@compact` API avoids this problem entirely.

## Train the new Stateful Neural ODE {#Train-the-new-Stateful-Neural-ODE}

We might not see a significant difference in the training time, but let us investigate the type stabilities of the layers.

## Type Stability {#Type-Stability}

NeuralODE is not type stable due to the boxing of `st`

We avoid the problem entirely by using `StatefulNeuralODE`

Note, that we still recommend using this layer internally and not exposing this as the default API to the users.

Finally checking the compact model

***

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*
