---
url: /previews/PR1848/api/Testing_Functionality/LuxTestUtils.md
---

# LuxTestUtils {#LuxTestUtils}

::: warning Warning

This is a testing package. Hence, we don't use features like weak dependencies to reduce load times. It is recommended that you exclusively use this package for testing and not add a dependency to it in your main package Project.toml.

:::

Implements utilities for testing **gradient correctness** and **dynamic dispatch** of Lux.jl models.

## Testing using JET.jl {#Testing-using-JET.jl}

Utilities for static analysis and dynamic dispatch testing with [`JET.jl`](https://aviatesk.github.io/JET.jl/stable/).

Run JET tests on the function `f` with the arguments `args...`. If `JET.jl` fails to compile, then the macro will be a no-op.

**Keyword Arguments**

* `call_broken`: Marks the test_call as broken.

* `opt_broken`: Marks the test_opt as broken.

All additional arguments will be forwarded to `JET.@test_call` and `JET.@test_opt`.

::: tip Tip

Instead of specifying `target_modules` with every call, you can set global target modules using [`jet_target_modules!`](/api/Testing_Functionality/LuxTestUtils#LuxTestUtils.jet_target_modules!).

:::

**Example**

source

This sets `target_modules` for all JET tests when using [`@jet`](/api/Testing_Functionality/LuxTestUtils#LuxTestUtils.@jet).

source

## Gradient Correctness {#Gradient-Correctness}

Test the gradients of `f` with respect to `args` using the specified backends. The ground truth gradients are computed using FiniteDiff.jl (unless specified otherwise) on CPU.

| Backend        | ADType              | CPU | GPU | Notes             |
|:-------------- |:------------------- |:--- |:--- |:----------------- |
| Zygote.jl      | `AutoZygote()`      | ✔   | ✔   |                   |
| ForwardDiff.jl | `AutoForwardDiff()` | ✔   | ✖   | `len ≤ 32`        |
| Enzyme.jl      | `AutoEnzyme()`      | ✔   | ✖   | Only Reverse Mode |

**Arguments**

* `f`: The function to test the gradients of.

* `args`: The arguments to test the gradients of. Only `AbstractArray`s are considered for gradient computation. Gradients wrt all other arguments are assumed to be `NoTangent()`.

**Keyword Arguments**

* `skip_backends`: A list of backends to skip.

* `broken_backends`: A list of backends to treat as broken.

* `soft_fail`: If `true`, then the test will be recorded as a `soft_fail` test. This overrides any `broken` kwargs. Alternatively, a list of backends can be passed to `soft_fail` to allow soft_fail tests for only those backends.

* `enzyme_set_runtime_activity`: If `true`, then activate runtime activity for Enzyme.

* `enable_enzyme_reverse_mode`: If `true`, then enable reverse mode for Enzyme.

* `kwargs`: Additional keyword arguments to pass to `check_approx`.

* `ground_truth_backend`: The backend to use for computing the ground truth gradients. Defaults to `AutoFiniteDiff()`.

* `ground_truth_eltype`: The eltype to use for computing the ground truth gradients. Defaults to `Float64`.

**Example**

source

See the documentation of [`test_gradients`](/api/Testing_Functionality/LuxTestUtils#LuxTestUtils.test_gradients) for more details. This macro provides correct line information for the failing tests.

source

## Extensions to `@test` {#Extensions-to-@test}

Evaluate `expr` and record a test result. If `expr` throws an exception, the test result will be recorded as an error. If `expr` returns a value, and it is not a boolean, the test result will be recorded as an error.

If the test result is false then the test will be recorded as a broken test, else it will be recorded as a pass.

source
