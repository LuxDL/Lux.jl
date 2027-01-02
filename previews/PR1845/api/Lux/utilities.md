---
url: /previews/PR1845/api/Lux/utilities.md
---

# Utilities {#Utilities}

## Training API {#Training-API}

Helper Functions making it easier to train `Lux.jl` models.

Training is meant to be simple and provide extremely basic functionality. We provide basic building blocks which can be seamlessly composed to create complex training pipelines.

Training State containing:

* `model`: `Lux` model.

* `parameters`: Trainable Variables of the `model`.

* `states`: Non-trainable Variables of the `model`.

* `optimizer`: Optimizer from [`Optimisers.jl`](https://fluxml.ai/Optimisers.jl/stable/).

* `optimizer_state`: Optimizer State.

* `step`: Number of updates of the parameters made.

Internal fields:

* `cache`: Cached values. Implementations are free to use this for whatever they want.

* `allocator_cache`: Used by GPUArrays compatible backends to cache memory allocations.

* `objective_function`: Objective function might be cached.

::: warning Warning

Constructing this object directly shouldn't be considered a stable API. Use the version with the [Optimisers](https://fluxml.ai/Optimisers.jl/stable/) API.

:::

source

Constructor for [`TrainState`](/api/Lux/utilities#Lux.Training.TrainState).

**Arguments**

* `ps`: Parameters of the model.

* `st`: States of the model.

* `model`: `Lux` model.

* `optimizer`: Optimizer from [`Optimisers.jl`](https://fluxml.ai/Optimisers.jl/stable/).

**Returns**

[`TrainState`](/api/Lux/utilities#Lux.Training.TrainState) object.

source

Compute the gradients of the objective function wrt parameters stored in `ts`.

**Backends & AD Packages**

| Supported Backends                                                                      | Packages Needed                                             |
|:--------------------------------------------------------------------------------------- |:----------------------------------------------------------- |
| [`AutoZygote`](https://sciml.github.io/ADTypes.jl/stable/#ADTypes.AutoZygote)           | [`Zygote.jl`](https://fluxml.ai/Zygote.jl/stable/)          |
| `AutoReverseDiff(; compile)`                                                            | `ReverseDiff.jl`                                            |
| `AutoTracker`                                                                           | `Tracker.jl`                                                |
| [`AutoEnzyme`](https://sciml.github.io/ADTypes.jl/stable/#ADTypes.AutoEnzyme)           | [`Enzyme.jl`](https://enzymead.github.io/Enzyme.jl/stable/) |
| [`AutoForwardDiff`](https://sciml.github.io/ADTypes.jl/stable/#ADTypes.AutoForwardDiff) |                                                             |
| `AutoMooncake`                                                                          | `Mooncake.jl`                                               |

**Arguments**

* `ad`: Backend (from [ADTypes.jl](https://sciml.github.io/ADTypes.jl/stable/)) used to compute the gradients.

* `objective_function`: Objective function. The function must take 4 inputs – model, parameters, states and data. The function must return 3 values – loss, updated_state, and any computed statistics.

* `data`: Data used to compute the gradients.

* `ts`: Current Training State. See [`TrainState`](/api/Lux/utilities#Lux.Training.TrainState).

**Keyword Arguments**

* `sync`: If `true`, then the compiled reactant function is compiled with `sync=true`. Typically reactant functions are asynchronous, which means if used with profiling or for timing, the timing will be inaccurate. Setting `sync=true` will ensure that the function will finish execution before this function returns. This is only used for Reactant Backend.

* `compile_options`: Compile options for the reactant function. See [`Reactant.CompileOptions`](https://enzymead.github.io/Reactant.jl/stable/api/api#Reactant.CompileOptions) for more details. This is only used for Reactant Backend.

**Return**

A 4-Tuple containing:

* `grads`: Computed Gradients.

* `loss`: Loss from the objective function.

* `stats`: Any computed statistics from the objective function.

* `ts`: Updated Training State.

**Known Limitations**

* `AutoReverseDiff(; compile=true)` is not supported for Lux models with non-empty state `st`. Additionally the returned stats must be empty (`NamedTuple()`). We catch these issues in most cases and throw an error.

* [`AutoForwardDiff`](https://sciml.github.io/ADTypes.jl/stable/#ADTypes.AutoForwardDiff) only works with parameters that are AbstractArrays (e.g. `ps=ComponentVector(ps)` from [`ComponentArrays`](https://sciml.github.io/ComponentArrays.jl/stable/))

::: danger Aliased Gradients

`grads` returned by this function might be aliased by the implementation of the gradient backend. For example, if you cache the `grads` from step `i`, the new gradients returned in step `i + 1` might be aliased by the old gradients. If you want to prevent this, simply use `copy(grads)` or `deepcopy(grads)` to make a copy of the gradients.

:::

source

Update the parameters stored in `ts` using the gradients `grads`.

**Arguments**

* `ts`: [`TrainState`](/api/Lux/utilities#Lux.Training.TrainState) object.

* `grads`: Gradients of the loss function wrt `ts.params`.

**Returns**

Updated [`TrainState`](/api/Lux/utilities#Lux.Training.TrainState) object.

source

Update the parameters stored in `ts` using the gradients `grads`. This is an inplace version of [`apply_gradients`](/api/Lux/utilities#Lux.Training.apply_gradients).

**Arguments**

* `ts`: [`TrainState`](/api/Lux/utilities#Lux.Training.TrainState) object.

* `grads`: Gradients of the loss function wrt `ts.params`.

**Returns**

Updated [`TrainState`](/api/Lux/utilities#Lux.Training.TrainState) object.

source

Perform a single training step. Computes the gradients using [`compute_gradients`](/api/Lux/utilities#Lux.Training.compute_gradients) and updates the parameters using [`apply_gradients`](/api/Lux/utilities#Lux.Training.apply_gradients). All backends supported via [`compute_gradients`](/api/Lux/utilities#Lux.Training.compute_gradients) are supported here.

In most cases you should use [`single_train_step!`](/api/Lux/utilities#Lux.Training.single_train_step!) instead of this function.

**Keyword Arguments**

* `return_gradients`: If `True()`, the gradients are returned. If `False()`, the returned gradients are `nothing`. Defaults to `True()`. This is only used for Reactant Backend.

* `sync`: If `true`, then the compiled reactant function is compiled with `sync=true`. Typically reactant functions are asynchronous, which means if used with profiling or for timing, the timing will be inaccurate. Setting `sync=true` will ensure that the function will finish execution before this function returns. This is only used for Reactant Backend.

* `compile_options`: Compile options for the reactant function. See [`Reactant.CompileOptions`](https://enzymead.github.io/Reactant.jl/stable/api/api#Reactant.CompileOptions) for more details. This is only used for Reactant Backend.

**Return**

Returned values are the same as [`single_train_step!`](/api/Lux/utilities#Lux.Training.single_train_step!).

source

Perform a single training step. Computes the gradients using [`compute_gradients`](/api/Lux/utilities#Lux.Training.compute_gradients) and updates the parameters using [`apply_gradients!`](/api/Lux/utilities#Lux.Training.apply_gradients!). All backends supported via [`compute_gradients`](/api/Lux/utilities#Lux.Training.compute_gradients) are supported here.

**Keyword Arguments**

* `return_gradients`: If `True()`, the gradients are returned. If `False()`, the returned gradients are `nothing`. Defaults to `True()`. This is only used for Reactant Backend.

* `sync`: If `true`, then the compiled reactant function is compiled with `sync=true`. Typically reactant functions are asynchronous, which means if used with profiling or for timing, the timing will be inaccurate. Setting `sync=true` will ensure that the function will finish execution before this function returns. This is only used for Reactant Backend.

* `compile_options`: Compile options for the reactant function. See [`Reactant.CompileOptions`](https://enzymead.github.io/Reactant.jl/stable/api/api#Reactant.CompileOptions) for more details. This is only used for Reactant Backend.

**Return**

Returned values are the same as [`compute_gradients`](/api/Lux/utilities#Lux.Training.compute_gradients). Note that despite the `!`, only the parameters in `ts` are updated inplace. Users should be using the returned `ts` object for further training steps, else there is no caching and performance will be suboptimal (and absolutely terrible for backends like `AutoReactant`).

source

## Loss Functions {#Loss-Functions}

Loss Functions Objects take 2 forms of inputs:

1. `ŷ` and `y` where `ŷ` is the predicted output and `y` is the target output.

2. `model`, `ps`, `st`, `(x, y)` where `model` is the model, `ps` are the parameters, `st` are the states and `(x, y)` are the input and target pair. Then it returns the loss, updated states, and an empty named tuple. This makes them compatible with the [Training API](/api/Lux/utilities#Training-API).

::: warning Warning

When using [`ChainRules.jl`](https://juliadiff.org/ChainRulesCore.jl/stable/index.html) compatible AD (like [`Zygote`](https://fluxml.ai/Zygote.jl/stable/)), we only compute the gradients wrt the inputs and drop any gradients wrt the targets.

:::

Takes any function `loss_fn` that maps 2 number inputs to a single number output. Additionally, array inputs are efficiently broadcasted and aggregated using `agg`.

**Special Note**

This function takes any of the [`LossFunctions.jl`](https://juliaml.github.io/LossFunctions.jl/stable/) public functions into the Lux Losses API with efficient aggregation.

source

Binary Cross Entropy Loss with optional label smoothing and fused logit computation.

Returns the binary cross entropy loss computed as:

* If `logits` is either `false` or `Val(false)`:

  $$\text{agg}\left(-\tilde{y} \* \log\left(\hat{y} + \epsilon\right) - (1 - \tilde{y}) \* \log\left(1 - \hat{y} + \epsilon\right)\right)$$

* If `logits` is `true` or `Val(true)`:

  $$\text{agg}\left((1 - \tilde{y}) \* \hat{y} - \log\sigma(\hat{y})\right)$$

The value of $\tilde{y}$ is computed using label smoothing. If `label_smoothing` is `nothing`, then no label smoothing is applied. If `label_smoothing` is a real number $\in \[0, 1]$, then the value of $\tilde{y}$ is:

$$\tilde{y} = (1 - \alpha) \* y + \alpha \* 0.5$$

where $\alpha$ is the value of `label_smoothing`.

**Extended Help**

**Example**

source

Return the binary focal loss \[[5](/references#lin2017focal)]. The model input, $\hat{y}$, is expected to be normalized (i.e. [`softmax`](https://fluxml.ai/NNlib.jl/stable/reference/#NNlib.softmax) output).

For $\gamma = 0$ this is equivalent to [`BinaryCrossEntropyLoss`](/api/Lux/utilities#Lux.BinaryCrossEntropyLoss).

**Example**

source

Return the cross entropy loss which is used in multi-class classification tasks. The input, $\hat{y}$, is expected to be normalized (i.e. [`softmax`](https://fluxml.ai/NNlib.jl/stable/reference/#NNlib.softmax) output) if `logits` is `false` or `Val(false)`.

The loss is calculated as:

$$\text{agg}\left(-\sum \tilde{y} \log(\hat{y} + \epsilon)\right)$$

where $\epsilon$ is added for numerical stability. The value of $\tilde{y}$ is computed using label smoothing. If `label_smoothing` is `nothing`, then no label smoothing is applied. If `label_smoothing` is a real number $\in \[0, 1]$, then the value of $\tilde{y}$ is calculated as:

$$\tilde{y} = (1 - \alpha) \* y + \frac{\alpha}{K}$$

where $\alpha$ is the value of `label_smoothing`, and $K$ is the number of classes along `dims`.

**Extended Help**

**Example**

source

Return the Dice Coefficient loss \[[6](/references#milletari2016v)] which is used in segmentation tasks. The dice coefficient is similar to the F1_score. Loss calculated as:

$$\text{agg}\left(1 - \frac{2 \sum y \hat{y} + \alpha}{\sum y^2 + \sum \hat{y}^2 + \alpha}\right)$$

where $\alpha$ is the smoothing factor (`smooth`).

**Example**

source

Return the focal loss \[[5](/references#lin2017focal)] which can be used in classification tasks with highly imbalanced classes. It down-weights well-classified examples and focuses on hard examples. The input, $\hat{y}$, is expected to be normalized (i.e. [`softmax`](https://fluxml.ai/NNlib.jl/stable/reference/#NNlib.softmax) output).

The modulating factor $\gamma$, controls the down-weighting strength. For $\gamma = 0$ this is equivalent to [`CrossEntropyLoss`](/api/Lux/utilities#Lux.CrossEntropyLoss).

**Example**

source

Return the hinge loss loss given the prediction `ŷ` and true labels `y` (containing 1 or -1); calculated as:

$$\text{agg}\left(\max(0, 1 - y \hat{y})\right)$$

Usually used with classifiers like Support Vector Machines.

**Example**

source

Returns the Huber loss, calculated as:

$$L = \begin{cases}
0.5 \* |y - \hat{y}|^2 & \text{if } |y - \hat{y}| \leq \delta \\
\delta \* (|y - \hat{y}| - 0.5 \* \delta) & \text{otherwise}
\end{cases}$$

where $\delta$ is the `delta` parameter.

**Example**

source

Return the Kullback-Leibler Divergence loss between the predicted distribution $\hat{y}$ and the true distribution $y$:

The KL divergence is a measure of how much one probability distribution is different from the other. It is always non-negative, and zero only when both the distributions are equal.

For `epsilon` and `label_smoothing`, see [`CrossEntropyLoss`](/api/Lux/utilities#Lux.CrossEntropyLoss).

**Example**

source

Returns the loss corresponding to mean absolute error:

$$\text{agg}\left(\left| \hat{y} - y \right|\right)$$

**Example**

source

Returns the loss corresponding to mean squared error:

$$\text{agg}\left(\left( \hat{y} - y \right)^2\right)$$

**Example**

source

Returns the loss corresponding to mean squared logarithmic error:

$$\text{agg}\left(\left( \log\left( \hat{y} + \epsilon \right) - \log\left( y + \epsilon \right) \right)^2\right)$$

`epsilon` is added to both `y` and `ŷ` to prevent taking the logarithm of zero. If `epsilon` is `nothing`, then we set it to `eps(<type of y and ŷ>)`.

**Example**

source

Return how much the predicted distribution $\hat{y}$ diverges from the expected Poisson distribution $y$, calculated as:

$$\text{agg}\left(\hat{y} - y \* \log(\hat{y})\right)$$

**Example**

source

Return the contrastive loss \[[7](/references#hadsell2006dimensionality)] which can be useful for training Siamese Networks. It is given by:

$$\text{agg}\left((1 - y) \hat{y}^2 + y \* \max(0, \text{margin} - \hat{y})^2\right)$$

Specify `margin` to set the baseline for distance at which pairs are dissimilar.

**Example**

source

Return the squared hinge loss loss given the prediction `ŷ` and true labels `y` (containing 1 or -1); calculated as:

$$\text{agg}\left(\max(0, 1 - y \hat{y})^2\right)$$

Usually used with classifiers like Support Vector Machines.

**Example**

source

## LuxOps Module {#LuxOps-Module}

This module is a part of `Lux.jl`. It contains operations that are useful in DL context. Additionally certain operations here alias Base functions to behave more sensibly with GPUArrays.

source

Same as `Base.eachslice` but doesn't produce a `SubArray` for the slices if `x` is a GPUArray.

Additional dispatches for RNN helpers are also provided for `TimeLastIndex` and `BatchLastIndex`.

source

Exactly same as `foldl(op, x; init)` in the forward pass. But, gives gradients wrt `init` in the backward pass.

source

Similar to `Base.getproperty` but requires a `Val` (or `Static.StaticSymbol`). Additionally, if `v` is not present in `x`, then `nothing` is returned.

source

Return `x * log(x)` for `x ≥ 0`, handling `x == 0` by taking the limit from above, to get zero.

source

Return `x * log(y)` for `y > 0`, and zero when `x == 0`.

source

Returns `true` if `training` is `true` or if `st` contains a `training` field with value `true`. Else returns `false`.

source

Split up `x` into `N` equally sized chunks (along dimension `1`).

source

Computes the reciprocal square root of `x`. For all backends except `Reactant.jl`, this falls back to `inv(sqrt(x))`.

source

## Recursive Operations {#Recursive-Operations}

Similar to `fmap(f, args...)` but with restricted support for the notion of "leaf" types. However, this allows for more efficient and type stable implementations of recursive operations.

::: warning Deprecation Warning

Starting Lux v1.3.0, this function is deprecated in favor of [`Functors.fmap`](https://fluxml.ai/Functors.jl/stable/api/#Functors.fmap). Functors v0.5 made significant strides towards improving the performance of `fmap` and hence this function has been deprecated. Users are encouraged to use `Functors.fmap` instead.

:::

**How this works?**

For the following types it directly defines recursion rules:

1. `AbstractArray`: If eltype is `isbitstype`, then `f` is applied to the array, else we recurse on the array.

2. `Tuple/NamedTuple`: We recurse on the values.

3. `Number/Val/Nothing`: We directly apply `f`.

4. For all other types, we recurse on the fields using [`Functors.fmap`](https://fluxml.ai/Functors.jl/stable/api/#Functors.fmap).

::: tip Note

In most cases, users should gravitate towards [`Functors.fmap`](https://fluxml.ai/Functors.jl/stable/api/#Functors.fmap) if it is being used outside of hot loops. Even for other cases, it is always recommended to verify the correctness of this implementation for specific usecases.

:::

source

Recursively add the leaves of two nested structures `x` and `y`. In Functor language, this is equivalent to doing `fmap(+, x, y)`, but this implementation uses type stable code for common cases.

Any leaves of `x` that are arrays and allow in-place addition will be modified in place.

::: warning Deprecation Warning

Starting Lux v1.3.0, this function is deprecated in favor of [`Functors.fmap`](https://fluxml.ai/Functors.jl/stable/api/#Functors.fmap). Functors v0.5 made significant strides towards improving the performance of `fmap` and hence this function has been deprecated. Users are encouraged to use `Functors.fmap` instead.

:::

source

Recursively copy the leaves of two nested structures `x` and `y`. In Functor language, this is equivalent to doing `fmap(copyto!, x, y)`, but this implementation uses type stable code for common cases. Note that any immutable leaf will lead to an error.

::: warning Deprecation Warning

Starting Lux v1.3.0, this function is deprecated in favor of [`Functors.fmap`](https://fluxml.ai/Functors.jl/stable/api/#Functors.fmap). Functors v0.5 made significant strides towards improving the performance of `fmap` and hence this function has been deprecated. Users are encouraged to use `Functors.fmap` instead.

:::

source

Recursively determine the element type of a nested structure `x`. This is equivalent to doing `fmap(Lux.Utils.eltype, x)`, but this implementation uses type stable code for common cases.

For ambiguous inputs like `nothing` and `Val` types we return `Bool` as the eltype.

If `unwrap_ad_types` is set to `Val(true)` then for tracing and operator overloading based ADs (ForwardDiff, ReverseDiff, Tracker), this function will return the eltype of the unwrapped value.

source

Recursively create a zero value for a nested structure `x`. This is equivalent to doing `fmap(zero, x)`, but this implementation uses type stable code for common cases.

See also [`Lux.recursive_make_zero!!`](/api/Lux/utilities#Lux.recursive_make_zero!!).

::: warning Deprecation Warning

Starting Lux v1.3.0, this function is deprecated in favor of [`Functors.fmap`](https://fluxml.ai/Functors.jl/stable/api/#Functors.fmap). Functors v0.5 made significant strides towards improving the performance of `fmap` and hence this function has been deprecated. Users are encouraged to use `Functors.fmap` instead.

:::

source

Recursively create a zero value for a nested structure `x`. Leaves that can be mutated with in-place zeroing will be modified in place.

See also [`Lux.recursive_make_zero`](/api/Lux/utilities#Lux.recursive_make_zero) for fully out-of-place version.

::: warning Deprecation Warning

Starting Lux v1.3.0, this function is deprecated in favor of [`Functors.fmap`](https://fluxml.ai/Functors.jl/stable/api/#Functors.fmap). Functors v0.5 made significant strides towards improving the performance of `fmap` and hence this function has been deprecated. Users are encouraged to use `Functors.fmap` instead.

:::

source

## Updating Floating Point Precision {#Updating-Floating-Point-Precision}

By default, Lux uses Float32 for all parameters and states. To update the precision simply pass the parameters / states / arrays into one of the following functions.

Converts the `eltype` of `m` *floating point* values to `Float16`. To avoid recursion into structs mark them with [`Functors.@leaf`](https://fluxml.ai/Functors.jl/stable/api/#Functors.%40leaf).

source

Converts the `eltype` of `m` *floating point* values to `Float32`. To avoid recursion into structs mark them with [`Functors.@leaf`](https://fluxml.ai/Functors.jl/stable/api/#Functors.%40leaf).

source

Converts the `eltype` of `m` *floating point* values to `Float64`. To avoid recursion into structs mark them with [`Functors.@leaf`](https://fluxml.ai/Functors.jl/stable/api/#Functors.%40leaf).

source

Converts the `eltype` of `m` *floating point* values to `BFloat16`. To avoid recursion into structs mark them with [`Functors.@leaf`](https://fluxml.ai/Functors.jl/stable/api/#Functors.%40leaf).

::: warning Warning

`BFloat16s.jl` needs to be loaded before using this function.

:::

::: tip Support for `BFloat16`

Most Lux operations aren't optimized for `BFloat16` yet. Instead this is meant to be used together with [`Reactant.@compile`](https://enzymead.github.io/Reactant.jl/stable/api/api#Reactant.Compiler.%40compile).

:::

source

## Element Type Matching {#Element-Type-Matching}

Helper function to "maybe" (see below) match the element type of `args...` with the element type of the layer's parameters and states. This is useful for debugging purposes, to track down accidental type-promotions inside Lux layers.

**Extended Help**

**Controlling the Behavior via Preferences**

Behavior of this function is controlled via the  `eltype_mismatch_handling` preference. The following options are supported:

* `"none"`: This is the default behavior. In this case, this function is a no-op, i.e., it simply returns `args...`.

* `"warn"`: This option will issue a warning if the element type of `args...` does not match the element type of the layer's parameters and states. The warning will contain information about the layer and the element type mismatch.

* `"convert"`: This option is same as `"warn"`, but it will also convert the element type of `args...` to match the element type of the layer's parameters and states (for the cases listed below).

* `"error"`: Same as `"warn"`, but instead of issuing a warning, it will throw an error.

::: warning Warning

We print the warning for type-mismatch only once.

:::

**Element Type Conversions**

For `"convert"` only the following conversions are done:

| Element Type of parameters/states | Element Type of `args...` | Converted to |
|:--------------------------------- |:------------------------- |:------------ |
| `Float64`                         | `Integer`                 | `Float64`    |
| `Float32`                         | `Float64`                 | `Float32`    |
| `Float32`                         | `Integer`                 | `Float32`    |
| `Float16`                         | `Float64`                 | `Float16`    |
| `Float16`                         | `Float32`                 | `Float16`    |
| `Float16`                         | `Integer`                 | `Float16`    |

source

## Stateful Layer {#Stateful-Layer}

This layer have been moved to \[`LuxCore.jl`]. See the [documentation](/api/Building_Blocks/LuxCore#LuxCore.StatefulLuxLayerImpl.StatefulLuxLayer) for more details.

## Compact Layer {#Compact-Layer}

Creates a layer by specifying some `parameters`, in the form of keywords, and (usually as a `do` block) a function for the forward pass. You may think of `@compact` as a specialized `let` block creating local variables that are trainable in Lux. Declared variable names may be used within the body of the `forward` function. Note that unlike typical Lux models, the forward function doesn't need to explicitly manage states.

Defining the version with `p` allows you to access the parameters in the forward pass. This is useful when using it with SciML tools which require passing in the parameters explicitly.

**Reserved Kwargs:**

1. `name`: The name of the layer.

2. `dispatch`: The constructed layer has the type `Lux.CompactLuxLayer{dispatch}` which can be used for custom dispatches.

::: tip Tip

Check the Lux tutorials for more examples of using `@compact`.

:::

If you are passing in kwargs by splatting them, they will be passed as is to the function body. This means if your splatted kwargs contain a lux layer that won't be registered in the CompactLuxLayer. Additionally all of the device functions treat these kwargs as leaves.

**Special Syntax**

* `@return`: This macro doesn't really exist, but is used to return a value from the `@compact` block. Without the presence of this macro, we need to rely on closures which can lead to performance penalties in the reverse pass.
  * Having statements after the last `@return` macro might lead to incorrect code.

  * Don't do things like `@return return x`. This will generate non-sensical code like `<new var> = return x`. Essentially, `@return <expr>` supports any expression, that can be assigned to a variable.

  * Since this macro doesn't "exist", it cannot be imported as `using Lux: @return`. Simply use it in code, and `@compact` will understand it.

* `@init_fn`: Provide a function that will be used to initialize the layer's parameters or state. See the docs of [`@init_fn`](/api/Lux/utilities#Lux.@init_fn) for more details.

* `@non_trainable`: Mark a value as non-trainable. This bypasses the regular checks and places the value into the state of the layer. See the docs of [`@non_trainable`](/api/Lux/utilities#Lux.@non_trainable) for more details.

**Extended Help**

**Examples**

Here is a linear model:

Here is a linear model with bias and activation:

Finally, here is a simple MLP. We can train this model just like any Lux model:

You may also specify a `name` for the model, which will be used instead of the default printout, which gives a verbatim representation of the code used to construct the model:

This can be useful when using `@compact` to hierarchically construct complex models to be used inside a `Chain`.

::: tip Type Stability

If your input function `f` is type-stable but the generated model is not type stable, it should be treated as a bug. We will appreciate issues if you find such cases.

:::

::: warning Parameter Count

Array Parameter don't print the number of parameters on the side. However, they do account for the total number of parameters printed at the bottom.

:::

source

Create an initializer function for a parameter or state to be used for in a Compact Lux Layer created using [`@compact`](/api/Lux/utilities#Lux.@compact).

**Arguments**

* `fn`: The function to be used for initializing the parameter or state. This only takes a single argument `rng`.

* `kind`: If set to `:parameter`, the initializer function will be used to initialize the parameters of the layer. If set to `:state`, the initializer function will be used to initialize the states of the layer.

**Examples**

source

Mark a value as non-trainable. This bypasses the regular checks and places the value into the state of the layer.

**Arguments**

* `x`: The value to be marked as non-trainable.

**Examples**

source

## Miscellaneous {#Miscellaneous}

Set the dispatch doctor preference for `LuxCore` and `LuxLib` packages.

`mode` can be `"disable"`, `"warn"`, or `"error"`. For details on the different modes, see the [DispatchDoctor.jl](https://astroautomata.com/DispatchDoctor.jl/dev/) documentation.

If the preferences are already set, then no action is taken. Otherwise the preference is set. For changes to take effect, the Julia session must be restarted.

source
