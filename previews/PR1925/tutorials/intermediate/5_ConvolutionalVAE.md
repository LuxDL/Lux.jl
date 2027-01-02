---
url: /previews/PR1925/tutorials/intermediate/5_ConvolutionalVAE.md
---

# Convolutional VAE for MNIST {#Convolutional-VAE-Tutorial}

Convolutional variational autoencoder (CVAE) implementation in MLX using MNIST. This is based on the [CVAE implementation in MLX](https://github.com/ml-explore/mlx-examples/blob/main/cvae/).

```
false
```

## Model Definition {#Model-Definition}

First we will define the encoder.It maps the input to a normal distribution in latent space and sample a latent vector from that distribution.

Similarly we define the decoder.

## Loading MNIST {#Loading-MNIST}

## Helper Functions {#Helper-Functions}

Generate an Image Grid from a list of images

```
reconstruct_images (generic function with 1 method)
```

## Training the Model {#Training-the-Model}

```
Total Trainable Parameters: 0.0725 M
Epoch 1, Iter 39, Loss: 7061.2451172, Throughput: 29.612020 im/s
Epoch 1, Train Loss: 11027.5439453, Time: 168.7927s, Throughput: 29.574736 im/s
Epoch 2, Iter 39, Loss: 5985.9458008, Throughput: 2492.544030 im/s
Epoch 2, Train Loss: 6437.7739258, Time: 2.0029s, Throughput: 2492.344945 im/s
Epoch 3, Iter 39, Loss: 5547.6953125, Throughput: 2655.981863 im/s
Epoch 3, Train Loss: 5659.3525391, Time: 1.8797s, Throughput: 2655.730215 im/s
Epoch 4, Iter 39, Loss: 5071.2202148, Throughput: 2705.783673 im/s
Epoch 4, Train Loss: 5169.0883789, Time: 1.8451s, Throughput: 2705.503621 im/s
Epoch 5, Iter 39, Loss: 4506.4892578, Throughput: 2704.408442 im/s
Epoch 5, Train Loss: 4865.8134766, Time: 1.8461s, Throughput: 2704.146136 im/s
Epoch 6, Iter 39, Loss: 4537.8417969, Throughput: 2625.748526 im/s
Epoch 6, Train Loss: 4668.4062500, Time: 1.9013s, Throughput: 2625.533192 im/s
Epoch 7, Iter 39, Loss: 4711.5214844, Throughput: 2715.236547 im/s
Epoch 7, Train Loss: 4527.6494141, Time: 1.8387s, Throughput: 2714.980937 im/s
Epoch 8, Iter 39, Loss: 4376.2392578, Throughput: 2744.063266 im/s
Epoch 8, Train Loss: 4415.7690430, Time: 1.8194s, Throughput: 2743.814426 im/s
Epoch 9, Iter 39, Loss: 4490.1972656, Throughput: 2623.678628 im/s
Epoch 9, Train Loss: 4355.0898438, Time: 1.9029s, Throughput: 2623.397563 im/s
Epoch 10, Iter 39, Loss: 4356.7890625, Throughput: 2702.900268 im/s
Epoch 10, Train Loss: 4288.4038086, Time: 1.8471s, Throughput: 2702.582788 im/s
Epoch 11, Iter 39, Loss: 4150.4990234, Throughput: 2703.332299 im/s
Epoch 11, Train Loss: 4224.9047852, Time: 1.8468s, Throughput: 2703.059733 im/s
Epoch 12, Iter 39, Loss: 4278.7583008, Throughput: 2710.802610 im/s
Epoch 12, Train Loss: 4178.4565430, Time: 1.8417s, Throughput: 2710.562573 im/s
Epoch 13, Iter 39, Loss: 4217.3125000, Throughput: 2734.467534 im/s
Epoch 13, Train Loss: 4140.0571289, Time: 1.8258s, Throughput: 2734.148665 im/s
Epoch 14, Iter 39, Loss: 4270.5903320, Throughput: 2620.296376 im/s
Epoch 14, Train Loss: 4120.0078125, Time: 1.9053s, Throughput: 2620.035051 im/s
Epoch 15, Iter 39, Loss: 4015.2260742, Throughput: 2576.201017 im/s
Epoch 15, Train Loss: 4098.2099609, Time: 1.9379s, Throughput: 2575.961723 im/s
Epoch 16, Iter 39, Loss: 3876.9833984, Throughput: 2710.437658 im/s
Epoch 16, Train Loss: 4071.5332031, Time: 1.8419s, Throughput: 2710.178741 im/s
Epoch 17, Iter 39, Loss: 4051.0620117, Throughput: 2497.196114 im/s
Epoch 17, Train Loss: 4047.1870117, Time: 1.9992s, Throughput: 2496.996285 im/s
Epoch 18, Iter 39, Loss: 4235.1933594, Throughput: 2659.139441 im/s
Epoch 18, Train Loss: 4041.1894531, Time: 1.8775s, Throughput: 2658.853429 im/s
Epoch 19, Iter 39, Loss: 4155.6718750, Throughput: 2750.823990 im/s
Epoch 19, Train Loss: 4016.5644531, Time: 1.8149s, Throughput: 2750.587653 im/s
Epoch 20, Iter 39, Loss: 4139.5263672, Throughput: 2636.543879 im/s
Epoch 20, Train Loss: 3997.2207031, Time: 1.8936s, Throughput: 2636.252749 im/s
Epoch 21, Iter 39, Loss: 3942.0190430, Throughput: 2607.835647 im/s
Epoch 21, Train Loss: 3975.3217773, Time: 1.9144s, Throughput: 2607.602781 im/s
Epoch 22, Iter 39, Loss: 3916.6872559, Throughput: 2595.629295 im/s
Epoch 22, Train Loss: 3970.2963867, Time: 1.9234s, Throughput: 2595.375440 im/s
Epoch 23, Iter 39, Loss: 3799.3632812, Throughput: 2564.746929 im/s
Epoch 23, Train Loss: 3958.4650879, Time: 1.9466s, Throughput: 2564.441285 im/s
Epoch 24, Iter 39, Loss: 3735.8666992, Throughput: 2611.894903 im/s
Epoch 24, Train Loss: 3940.8369141, Time: 1.9114s, Throughput: 2611.658379 im/s
Epoch 25, Iter 39, Loss: 3917.3754883, Throughput: 2719.247738 im/s
Epoch 25, Train Loss: 3937.3405762, Time: 1.8360s, Throughput: 2718.977956 im/s
Epoch 26, Iter 39, Loss: 3860.8259277, Throughput: 2686.479290 im/s
Epoch 26, Train Loss: 3932.9106445, Time: 1.8584s, Throughput: 2686.246642 im/s
Epoch 27, Iter 39, Loss: 3760.7475586, Throughput: 2642.975725 im/s
Epoch 27, Train Loss: 3909.6413574, Time: 1.8890s, Throughput: 2642.730871 im/s
Epoch 28, Iter 39, Loss: 3913.3994141, Throughput: 2604.645074 im/s
Epoch 28, Train Loss: 3901.8369141, Time: 1.9168s, Throughput: 2604.386861 im/s
Epoch 29, Iter 39, Loss: 3965.1884766, Throughput: 2564.770492 im/s
Epoch 29, Train Loss: 3910.4169922, Time: 1.9466s, Throughput: 2564.499079 im/s
Epoch 30, Iter 39, Loss: 3844.9272461, Throughput: 2512.223752 im/s
Epoch 30, Train Loss: 3878.3098145, Time: 1.9873s, Throughput: 2512.011565 im/s
Epoch 31, Iter 39, Loss: 4033.2062988, Throughput: 2609.284768 im/s
Epoch 31, Train Loss: 3880.1511230, Time: 1.9133s, Throughput: 2609.039289 im/s
Epoch 32, Iter 39, Loss: 3862.6752930, Throughput: 2693.501068 im/s
Epoch 32, Train Loss: 3887.9604492, Time: 1.8535s, Throughput: 2693.243992 im/s
Epoch 33, Iter 39, Loss: 3932.1054688, Throughput: 2607.917501 im/s
Epoch 33, Train Loss: 3899.4086914, Time: 1.9144s, Throughput: 2607.672279 im/s
Epoch 34, Iter 39, Loss: 3840.6455078, Throughput: 2723.533639 im/s
Epoch 34, Train Loss: 3866.5693359, Time: 1.8331s, Throughput: 2723.255568 im/s
Epoch 35, Iter 39, Loss: 3873.0371094, Throughput: 2727.979499 im/s
Epoch 35, Train Loss: 3835.8476562, Time: 1.8301s, Throughput: 2727.711179 im/s
Epoch 36, Iter 39, Loss: 3778.1950684, Throughput: 2626.561123 im/s
Epoch 36, Train Loss: 3830.8100586, Time: 1.9008s, Throughput: 2626.284711 im/s
Epoch 37, Iter 39, Loss: 3863.8259277, Throughput: 2680.647019 im/s
Epoch 37, Train Loss: 3833.3732910, Time: 1.8624s, Throughput: 2680.392390 im/s
Epoch 38, Iter 39, Loss: 3738.3637695, Throughput: 2600.336036 im/s
Epoch 38, Train Loss: 3830.6655273, Time: 1.9199s, Throughput: 2600.075771 im/s
Epoch 39, Iter 39, Loss: 3816.4809570, Throughput: 2719.022092 im/s
Epoch 39, Train Loss: 3823.4575195, Time: 1.8361s, Throughput: 2718.736468 im/s
Epoch 40, Iter 39, Loss: 3737.9394531, Throughput: 2648.806892 im/s
Epoch 40, Train Loss: 3814.3818359, Time: 1.8848s, Throughput: 2648.527454 im/s
Epoch 41, Iter 39, Loss: 3956.0644531, Throughput: 2668.716565 im/s
Epoch 41, Train Loss: 3812.2617188, Time: 1.8708s, Throughput: 2668.424068 im/s
Epoch 42, Iter 39, Loss: 3870.6862793, Throughput: 2603.499868 im/s
Epoch 42, Train Loss: 3806.8933105, Time: 1.9176s, Throughput: 2603.217607 im/s
Epoch 43, Iter 39, Loss: 3717.5722656, Throughput: 2679.254359 im/s
Epoch 43, Train Loss: 3793.3786621, Time: 1.8634s, Throughput: 2678.972573 im/s
Epoch 44, Iter 39, Loss: 3855.1342773, Throughput: 2667.900795 im/s
Epoch 44, Train Loss: 3790.4055176, Time: 1.8713s, Throughput: 2667.659798 im/s
Epoch 45, Iter 39, Loss: 3823.7353516, Throughput: 2575.119319 im/s
Epoch 45, Train Loss: 3801.3168945, Time: 1.9387s, Throughput: 2574.866927 im/s
Epoch 46, Iter 39, Loss: 3780.0400391, Throughput: 2572.507855 im/s
Epoch 46, Train Loss: 3780.2556152, Time: 1.9407s, Throughput: 2572.246494 im/s
Epoch 47, Iter 39, Loss: 3682.4609375, Throughput: 2632.583787 im/s
Epoch 47, Train Loss: 3784.0344238, Time: 1.8964s, Throughput: 2632.325301 im/s
Epoch 48, Iter 39, Loss: 3751.8081055, Throughput: 2648.800190 im/s
Epoch 48, Train Loss: 3779.1198730, Time: 1.8849s, Throughput: 2648.479546 im/s
Epoch 49, Iter 39, Loss: 3692.2753906, Throughput: 2533.711753 im/s
Epoch 49, Train Loss: 3783.4089355, Time: 1.9704s, Throughput: 2533.479061 im/s
Epoch 50, Iter 39, Loss: 3997.9643555, Throughput: 2617.626888 im/s
Epoch 50, Train Loss: 3761.7331543, Time: 1.9072s, Throughput: 2617.388016 im/s

```

***

## Appendix {#Appendix}

```
Julia Version 1.13.6
Commit e9123f2d814 (2026-12-28 16:20 UTC)
Build Info:
  Official https://julialang.org release
Platform Info:
  OS: Linux (x86_64-linux-gnu)
  CPU: 4 × Intel(R) Xeon(R) 6973P-C
  WORD_SIZE: 64
  LLVM: libLLVM-20.1.8 (ORCJIT, graniterapids)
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
