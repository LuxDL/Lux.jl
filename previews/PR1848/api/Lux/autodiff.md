---
url: /previews/PR1848/api/Lux/autodiff.md
---

# Automatic Differentiation Helpers {#autodiff-lux-helpers}

## JVP & VJP Wrappers {#JVP-and-VJP-Wrappers}

Compute the Jacobian-Vector Product $\left(\frac{\partial f}{\partial x}\right) u$. This is a wrapper around AD backends but allows us to compute gradients of jacobian-vector products efficiently using mixed-mode AD.

**Backends & AD Packages**

| Supported Backends                                                                      | Packages Needed                                                                                                                    | Notes                                                                                             |
|:--------------------------------------------------------------------------------------- |:---------------------------------------------------------------------------------------------------------------------------------- |:------------------------------------------------------------------------------------------------- |
| [`AutoEnzyme`](https://sciml.github.io/ADTypes.jl/stable/#ADTypes.AutoEnzyme)           | [`Enzyme.jl`](https://enzymead.github.io/Enzyme.jl/stable/) / [`Reactant.jl`](https://enzymead.github.io/Reactant.jl/stable/index) | For nested AD support directly using [`Enzyme.jl`](https://enzymead.github.io/Enzyme.jl/stable/). |
| [`AutoForwardDiff`](https://sciml.github.io/ADTypes.jl/stable/#ADTypes.AutoForwardDiff) |                                                                                                                                    |                                                                                                   |

::: warning Only for ChainRules-based AD like Zygote

Gradient wrt `u` in the reverse pass is always dropped (applies to [`ChainRulesCore`](https://juliadiff.org/ChainRulesCore.jl/stable/index.html)-based AD).

:::

**Arguments**

* `f`: The function to compute the jacobian of.

* `backend`: The [`ADTypes.AbstractADType`](https://sciml.github.io/ADTypes.jl/stable/#ADTypes.AbstractADType) backend to use for computing the JVP.

* `x`: The input to the function.

* `u`: An object of the same structure as `x`.

**Returns**

* `v`: The Jacobian Vector Product.

source

Compute the Vector-Jacobian Product $\left(\frac{\partial f}{\partial x}\right)^T u$. This is a wrapper around AD backends but allows us to compute gradients of vector-jacobian products efficiently using mixed-mode AD.

**Backends & AD Packages**

| Supported Backends                                                            | Packages Needed                                                                                                                    | Notes                                                                                             |
|:----------------------------------------------------------------------------- |:---------------------------------------------------------------------------------------------------------------------------------- |:------------------------------------------------------------------------------------------------- |
| [`AutoEnzyme`](https://sciml.github.io/ADTypes.jl/stable/#ADTypes.AutoEnzyme) | [`Enzyme.jl`](https://enzymead.github.io/Enzyme.jl/stable/) / [`Reactant.jl`](https://enzymead.github.io/Reactant.jl/stable/index) | For nested AD support directly using [`Enzyme.jl`](https://enzymead.github.io/Enzyme.jl/stable/). |
| [`AutoZygote`](https://sciml.github.io/ADTypes.jl/stable/#ADTypes.AutoZygote) | [`Zygote.jl`](https://fluxml.ai/Zygote.jl/stable/)                                                                                 |                                                                                                   |

::: warning Only for ChainRules-based AD like Zygote

Gradient wrt `u` in the reverse pass is always dropped (applies to [`ChainRulesCore`](https://juliadiff.org/ChainRulesCore.jl/stable/index.html)-based AD).

:::

**Arguments**

* `f`: The function to compute the jacobian of.

* `backend`: The [`ADTypes.AbstractADType`](https://sciml.github.io/ADTypes.jl/stable/#ADTypes.AbstractADType) backend to use for computing the VJP.

* `x`: The input to the function.

* `u`: An object of the same structure as `f(x)`.

**Returns**

* `v`: The Vector Jacobian Product.

source

## Batched AD {#Batched-AD}

Computes the Jacobian of a function `f` with respect to a batch of inputs `x`. This expects the following properties for `y = f(x)`:

1. `ndims(y) ≥ 2`

2. `size(y, ndims(y)) == size(x, ndims(x))`

**Backends & AD Packages**

| Supported Backends                                                                      | Packages Needed                                                      |
|:--------------------------------------------------------------------------------------- |:-------------------------------------------------------------------- |
| [`AutoEnzyme`](https://sciml.github.io/ADTypes.jl/stable/#ADTypes.AutoEnzyme)           | [`Reactant.jl`](https://enzymead.github.io/Reactant.jl/stable/index) |
| [`AutoForwardDiff`](https://sciml.github.io/ADTypes.jl/stable/#ADTypes.AutoForwardDiff) |                                                                      |
| [`AutoZygote`](https://sciml.github.io/ADTypes.jl/stable/#ADTypes.AutoZygote)           | [`Zygote.jl`](https://fluxml.ai/Zygote.jl/stable/)                   |

**Arguments**

* `f`: The function to compute the jacobian of.

* `backend`: The [`ADTypes.AbstractADType`](https://sciml.github.io/ADTypes.jl/stable/#ADTypes.AbstractADType) backend to use for computing the jacobian.

* `x`: The input to the function. Must have `ndims(x) ≥ 2`.

**Returns**

* `J`: The Jacobian of `f` with respect to `x`. This will be a 3D Array. If the dimensions of `x` are `(N₁, N₂, ..., Nₙ, B)` and of `y` are `(M₁, M₂, ..., Mₘ, B)`, then `J` will be a `((M₁ × M₂ × ... × Mₘ), (N₁ × N₂ × ... × Nₙ), B)` Array.

::: danger Danger

`f(x)` must not be inter-mixing the batch dimensions, else the result will be incorrect. For example, if `f` contains operations like batch normalization, then the result will be incorrect.

:::

source

## Nested 2nd Order AD {#Nested-2nd-Order-AD}

Consult the [manual page on Nested AD](/manual/nested_autodiff#nested_autodiff) for information on nested automatic differentiation.
