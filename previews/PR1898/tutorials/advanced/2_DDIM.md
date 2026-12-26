---
url: /previews/PR1898/tutorials/advanced/2_DDIM.md
---

::: danger Not Run on CI

This tutorial is not run on CI to reduce the computational burden. If you encounter any issues, please open an issue on the [Lux.jl](https://github.com/LuxDL/Lux.jl) repository.

:::

# Denoising Diffusion Implicit Model (DDIM) {#Denoising-Diffusion-Implicit-Model-DDIM}

[Lux.jl](https://github.com/LuxDL/Lux.jl) implementation of Denoising Diffusion Implicit Models ([arXiv:2010.02502](https://arxiv.org/abs/2010.02502)). The model generates images from Gaussian noises by \<em>denoising\</em> iteratively.

## Package Imports {#Package-Imports}

## Model Definition {#Model-Definition}

This DDIM implementation follows [the Keras example](https://keras.io/examples/generative/ddim/). Embed noise variances to embedding.

## Dataset {#Dataset}

We will register the dataset using the [DataDeps.jl](https://github.com/oxinabox/DataDeps.jl) package. The dataset is available at <https://www.robots.ox.ac.uk/~vgg/data/flowers/102/>. This allows us to automatically download the dataset when we run the code.

## Entry Point for our code {#Entry-Point-for-our-code}

model hyper params

inference specific

***

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*
