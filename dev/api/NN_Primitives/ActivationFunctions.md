---
url: /dev/api/NN_Primitives/ActivationFunctions.md
---

# Activation Functions {#NNlib-ActivationFunctions-API}

Non-linearities that go between layers of your model. Note that, unless otherwise stated, activation functions operate on scalars. To apply them to an array you can call `σ.(xs)`, `relu.(xs)` and so on.

Activation function from ["Continuously Differentiable Exponential Linear Units"](https://arxiv.org/abs/1704.07483).

source

Exponential Linear Unit activation function. See ["Fast and Accurate Deep Network Learning by Exponential Linear Units"](https://arxiv.org/abs/1511.07289). You can also specify the coefficient explicitly, e.g. `elu(x, 1)`.

source

Activation function from ["Gaussian Error Linear Units"](https://arxiv.org/abs/1606.08415).  See [`gelu_tanh`](/api/NN_Primitives/ActivationFunctions#NNlib.gelu_tanh).

source

Piecewise linear approximation of [`sigmoid`](/api/NN_Primitives/ActivationFunctions#NNlib.sigmoid).

source

Piecewise linear approximation of [`sigmoid`](/api/NN_Primitives/ActivationFunctions#NNlib.sigmoid).

source

This used to be a faster, and very slightly less accurate, version of `sigmoid`. For `Float32` and `Float64` the two are now computed in the same way, and differ only in that `sigmoid_fast(x)` is exactly zero for `x < -80`.

See also [`tanh_fast`](/api/NN_Primitives/ActivationFunctions#NNlib.tanh_fast).

source

Segment-wise linear approximation of `tanh`, much cheaper to compute. See ["Large Scale Machine Learning"](https://ronan.collobert.com/pub/matos/2004_phdthesis_lip6.pdf).

See also [`tanh_fast`](/api/NN_Primitives/ActivationFunctions#NNlib.tanh_fast).

source

This is a faster but slighly less accurate version of `tanh`.

Where Julia's `tanh` function has an error under 2 eps, this may be wrong by 5 eps, a reduction by less than one decimal digit.

For `x::Float32` this is usually about 10 times faster, with a smaller speedup for `x::Float64`. `Float16` and `BFloat16` are computed in `Float32`. For any other number types, it just calls `tanh`.

See also [`sigmoid_fast`](/api/NN_Primitives/ActivationFunctions#NNlib.sigmoid_fast).

source

Leaky [Rectified Linear Unit](https://en.wikipedia.org/wiki/Rectifier_\(neural_networks\)) activation function. You can also specify the coefficient explicitly, e.g. `leakyrelu(x, 0.01)`.

source

Activation function from  ["LiSHT: Non-Parametric Linearly Scaled Hyperbolic Tangent ..."](https://arxiv.org/abs/1901.05894)

source

Return `log(cosh(x))` which is computed in a numerically stable way.

source

Return `log(σ(x))` which is computed in a numerically stable way.

source

Return `log(σ(x))` which is computed in a numerically stable way.

source

Activation function from ["Mish: A Self Regularized Non-Monotonic Neural Activation Function"](https://arxiv.org/abs/1908.08681).

source

[Rectified Linear Unit](https://en.wikipedia.org/wiki/Rectifier_\(neural_networks\)) activation function.

source

[Rectified Linear Unit](https://en.wikipedia.org/wiki/Rectifier_\(neural_networks\)) activation function capped at 6. See ["Convolutional Deep Belief Networks"](https://www.cs.toronto.edu/~kriz/conv-cifar10-aug2010.pdf) from CIFAR-10.

source

Randomized Leaky Rectified Linear Unit activation function. See ["Empirical Evaluation of Rectified Activations"](https://arxiv.org/abs/1505.00853) You can also specify the bound explicitly, e.g. `rrelu(x, 0.0, 1.0)`.

source

Scaled exponential linear units. See ["Self-Normalizing Neural Networks"](https://arxiv.org/abs/1706.02515).

source

Classic [sigmoid](https://en.wikipedia.org/wiki/Sigmoid_function) activation function. Unicode `σ` can be entered as `\sigma` then tab, in many editors. The ascii name `sigmoid` is also exported.

See also [`sigmoid_fast`](/api/NN_Primitives/ActivationFunctions#NNlib.sigmoid_fast).

source

Classic [sigmoid](https://en.wikipedia.org/wiki/Sigmoid_function) activation function. Unicode `σ` can be entered as `\sigma` then tab, in many editors. The ascii name `sigmoid` is also exported.

See also [`sigmoid_fast`](/api/NN_Primitives/ActivationFunctions#NNlib.sigmoid_fast).

source

See ["Deep Sparse Rectifier Neural Networks"](http://proceedings.mlr.press/v15/glorot11a/glorot11a.pdf), JMLR 2011.

source

See ["Softshrink Activation Function"](https://www.gabormelli.com/RKB/Softshrink_Activation_Function).

source

See ["Quadratic Polynomials Learn Better Image Features"](http://www.iro.umontreal.ca/~lisa/publications2/index.php/attachments/single/205) (2009).

source

Self-gated activation function. See ["Swish: a Self-Gated Activation Function"](https://arxiv.org/abs/1710.05941).

source

Hard-Swish activation function. See ["Searching for MobileNetV3"](https://arxiv.org/abs/1905.02244).

source

See ["Tanhshrink Activation Function"](https://www.gabormelli.com/RKB/Tanhshrink_Activation_Function).

source

Threshold gated rectified linear activation function. See ["Zero-bias autoencoders and the benefits of co-adapting features"](https://arxiv.org/abs/1402.3337)

source

Activation function from ["Gaussian Error Linear Units"](https://arxiv.org/abs/1606.08415) using tanh approximation.

This implementation uses `tanh` which allows for better pattern matching and fusion in optimizing  compilers compared to the sigmoid-based implementation. For a potentially faster implementation  that uses `sigmoid_fast`, see [`gelu_sigmoid`](/api/NN_Primitives/ActivationFunctions#NNlib.gelu_sigmoid).

source

Alternative implementation of the GELU activation function using `sigmoid` instead of `tanh`. This is mathematically equivalent to [`gelu_tanh`](/api/NN_Primitives/ActivationFunctions#NNlib.gelu_tanh) but may be faster in some cases.

The sigmoid-based implementation may prevent pattern matching and fusion in some optimizing  compilers. Use [`gelu_tanh`](/api/NN_Primitives/ActivationFunctions#NNlib.gelu_tanh) if you need better compiler optimization support.

Not to be confused with [`quick_gelu`](/api/NN_Primitives/ActivationFunctions#NNlib.quick_gelu), the approximation `x * σ(1.702x)` used by CLIP.

See ["Gaussian Error Linear Units"](https://arxiv.org/abs/1606.08415).

source

Activation function from ["Gaussian Error Linear Units"](https://arxiv.org/abs/1606.08415) without approximation. The SpecialFunctions.jl package needs to be loaded to use this function.

source

Sigmoid approximation of GELU from ["Gaussian Error Linear Units"](https://arxiv.org/abs/1606.08415), called QuickGELU. It is the activation of OpenAI's [CLIP](https://arxiv.org/abs/2103.00020), and of the CLIP models trained with it: MetaCLIP, DFN, and those named `*quickgelu*` in open_clip and timm.

This is a different function from [`gelu_sigmoid`](/api/NN_Primitives/ActivationFunctions#NNlib.gelu_sigmoid), which is the tanh approximation written with a sigmoid. The two differ by up to 0.021, near `x = -2.3`.

source
