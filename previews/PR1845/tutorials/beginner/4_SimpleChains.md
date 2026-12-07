---
url: /previews/PR1845/tutorials/beginner/4_SimpleChains.md
---

::: danger Not Run on CI

This tutorial is not run on CI to reduce the computational burden. If you encounter any issues, please open an issue on the [Lux.jl](https://github.com/LuxDL/Lux.jl) repository.

:::

# MNIST Classification with SimpleChains {#MNIST-Classification-with-SimpleChains}

SimpleChains.jl is an excellent framework for training small neural networks. In this tutorial we will demonstrate how to use the same API as Lux.jl to train a model using SimpleChains.jl. We will use the tutorial from [SimpleChains.jl](https://pumasai.github.io/SimpleChains.jl/dev/examples/mnist/) as a reference.

## Package Imports {#Package-Imports}

## Loading MNIST {#Loading-MNIST}

## Define the Model {#Define-the-Model}

We now need to convert the lux_model to SimpleChains.jl. We need to do this by defining the `ToSimpleChainsAdaptor` and providing the input dimensions.

## Helper Functions {#Helper-Functions}

## Define the Training Loop {#Define-the-Training-Loop}

## Finally Training the Model {#Finally-Training-the-Model}

First we will train the Lux model

Now we will train the SimpleChains model

On my local machine we see a 3-4x speedup when using SimpleChains.jl. The conditions of the server this documentation is being built on is not ideal for CPU benchmarking hence, the speedup may not be as significant and even there might be regressions.

***

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*
