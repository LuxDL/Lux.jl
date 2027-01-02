---
url: /previews/PR1845/tutorials/intermediate/5_ConvolutionalVAE.md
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
Epoch 1, Iter 39, Loss: 7158.2939453, Throughput: 29.458570 im/s
Epoch 1, Train Loss: 11085.4082031, Time: 169.6717s, Throughput: 29.421532 im/s
Epoch 2, Iter 39, Loss: 6175.9082031, Throughput: 2314.884458 im/s
Epoch 2, Train Loss: 6491.1596680, Time: 2.1566s, Throughput: 2314.721441 im/s
Epoch 3, Iter 39, Loss: 5311.1865234, Throughput: 2302.698771 im/s
Epoch 3, Train Loss: 5658.9140625, Time: 2.1680s, Throughput: 2302.535187 im/s
Epoch 4, Iter 39, Loss: 4927.5004883, Throughput: 2376.264819 im/s
Epoch 4, Train Loss: 5147.0976562, Time: 2.1009s, Throughput: 2376.091695 im/s
Epoch 5, Iter 39, Loss: 4757.4926758, Throughput: 2323.598342 im/s
Epoch 5, Train Loss: 4861.7924805, Time: 2.1485s, Throughput: 2323.432806 im/s
Epoch 6, Iter 39, Loss: 4657.6982422, Throughput: 2341.283314 im/s
Epoch 6, Train Loss: 4652.7221680, Time: 2.1323s, Throughput: 2341.100852 im/s
Epoch 7, Iter 39, Loss: 4499.4970703, Throughput: 2351.358487 im/s
Epoch 7, Train Loss: 4523.9121094, Time: 2.1232s, Throughput: 2351.171283 im/s
Epoch 8, Iter 39, Loss: 4338.6738281, Throughput: 2367.200658 im/s
Epoch 8, Train Loss: 4424.9877930, Time: 2.1090s, Throughput: 2367.020021 im/s
Epoch 9, Iter 39, Loss: 4376.8359375, Throughput: 2313.538273 im/s
Epoch 9, Train Loss: 4350.0737305, Time: 2.1579s, Throughput: 2313.374167 im/s
Epoch 10, Iter 39, Loss: 4113.9941406, Throughput: 2337.385035 im/s
Epoch 10, Train Loss: 4269.8002930, Time: 2.1359s, Throughput: 2337.204484 im/s
Epoch 11, Iter 39, Loss: 4024.2409668, Throughput: 2343.251627 im/s
Epoch 11, Train Loss: 4242.8574219, Time: 2.1305s, Throughput: 2343.079870 im/s
Epoch 12, Iter 39, Loss: 4202.5234375, Throughput: 2359.316648 im/s
Epoch 12, Train Loss: 4197.6875000, Time: 2.1160s, Throughput: 2359.141465 im/s
Epoch 13, Iter 39, Loss: 4286.6455078, Throughput: 2366.727046 im/s
Epoch 13, Train Loss: 4160.6362305, Time: 2.1094s, Throughput: 2366.563333 im/s
Epoch 14, Iter 39, Loss: 4370.3779297, Throughput: 2314.104385 im/s
Epoch 14, Train Loss: 4120.2021484, Time: 2.1574s, Throughput: 2313.946593 im/s
Epoch 15, Iter 39, Loss: 4134.6884766, Throughput: 2316.775546 im/s
Epoch 15, Train Loss: 4107.3876953, Time: 2.1549s, Throughput: 2316.601241 im/s
Epoch 16, Iter 39, Loss: 4112.9423828, Throughput: 2332.610113 im/s
Epoch 16, Train Loss: 4087.9663086, Time: 2.1402s, Throughput: 2332.447708 im/s
Epoch 17, Iter 39, Loss: 3944.8652344, Throughput: 2349.466170 im/s
Epoch 17, Train Loss: 4066.9870605, Time: 2.1249s, Throughput: 2349.293765 im/s
Epoch 18, Iter 39, Loss: 4078.3728027, Throughput: 2319.351392 im/s
Epoch 18, Train Loss: 4019.1020508, Time: 2.1525s, Throughput: 2319.180039 im/s
Epoch 19, Iter 39, Loss: 3892.1633301, Throughput: 2317.389411 im/s
Epoch 19, Train Loss: 4014.0856934, Time: 2.1543s, Throughput: 2317.230400 im/s
Epoch 20, Iter 39, Loss: 4024.5395508, Throughput: 2302.025591 im/s
Epoch 20, Train Loss: 4010.4816895, Time: 2.1687s, Throughput: 2301.863115 im/s
Epoch 21, Iter 39, Loss: 3958.4978027, Throughput: 2316.142278 im/s
Epoch 21, Train Loss: 4009.7343750, Time: 2.1555s, Throughput: 2315.988562 im/s
Epoch 22, Iter 39, Loss: 4073.6237793, Throughput: 2301.427933 im/s
Epoch 22, Train Loss: 3974.9243164, Time: 2.1692s, Throughput: 2301.267817 im/s
Epoch 23, Iter 39, Loss: 4064.0126953, Throughput: 2355.882607 im/s
Epoch 23, Train Loss: 3975.9624023, Time: 2.1191s, Throughput: 2355.690442 im/s
Epoch 24, Iter 39, Loss: 3950.6538086, Throughput: 2246.986671 im/s
Epoch 24, Train Loss: 3956.3830566, Time: 2.2218s, Throughput: 2246.819815 im/s
Epoch 25, Iter 39, Loss: 3916.3666992, Throughput: 2329.894817 im/s
Epoch 25, Train Loss: 3932.3381348, Time: 2.1427s, Throughput: 2329.724236 im/s
Epoch 26, Iter 39, Loss: 3890.9248047, Throughput: 2338.356102 im/s
Epoch 26, Train Loss: 3921.1306152, Time: 2.1350s, Throughput: 2338.170963 im/s
Epoch 27, Iter 39, Loss: 3994.2639160, Throughput: 2303.930450 im/s
Epoch 27, Train Loss: 3916.1906738, Time: 2.1669s, Throughput: 2303.761368 im/s
Epoch 28, Iter 39, Loss: 3954.3437500, Throughput: 2269.605658 im/s
Epoch 28, Train Loss: 3902.2268066, Time: 2.1997s, Throughput: 2269.433459 im/s
Epoch 29, Iter 39, Loss: 3950.5864258, Throughput: 2301.173478 im/s
Epoch 29, Train Loss: 3897.8012695, Time: 2.1695s, Throughput: 2301.007835 im/s
Epoch 30, Iter 39, Loss: 3826.6225586, Throughput: 2319.137911 im/s
Epoch 30, Train Loss: 3891.9482422, Time: 2.1527s, Throughput: 2318.959141 im/s
Epoch 31, Iter 39, Loss: 3639.3476562, Throughput: 2290.762502 im/s
Epoch 31, Train Loss: 3876.4882812, Time: 2.1794s, Throughput: 2290.566028 im/s
Epoch 32, Iter 39, Loss: 3732.8398438, Throughput: 2311.092907 im/s
Epoch 32, Train Loss: 3882.6699219, Time: 2.1602s, Throughput: 2310.916396 im/s
Epoch 33, Iter 39, Loss: 3967.9714355, Throughput: 2258.683623 im/s
Epoch 33, Train Loss: 3882.0993652, Time: 2.2103s, Throughput: 2258.522091 im/s
Epoch 34, Iter 39, Loss: 3727.3466797, Throughput: 2351.286665 im/s
Epoch 34, Train Loss: 3866.7248535, Time: 2.1232s, Throughput: 2351.123761 im/s
Epoch 35, Iter 39, Loss: 3831.9067383, Throughput: 2297.073554 im/s
Epoch 35, Train Loss: 3866.6914062, Time: 2.1734s, Throughput: 2296.890611 im/s
Epoch 36, Iter 39, Loss: 3853.3437500, Throughput: 2353.341667 im/s
Epoch 36, Train Loss: 3852.5754395, Time: 2.1214s, Throughput: 2353.173189 im/s
Epoch 37, Iter 39, Loss: 3670.8041992, Throughput: 2335.562287 im/s
Epoch 37, Train Loss: 3842.0532227, Time: 2.1630s, Throughput: 2307.932538 im/s
Epoch 38, Iter 39, Loss: 3887.8740234, Throughput: 2345.508824 im/s
Epoch 38, Train Loss: 3841.0961914, Time: 2.1285s, Throughput: 2345.334634 im/s
Epoch 39, Iter 39, Loss: 3742.6562500, Throughput: 2343.158010 im/s
Epoch 39, Train Loss: 3839.1232910, Time: 2.1306s, Throughput: 2342.987578 im/s
Epoch 40, Iter 39, Loss: 3897.9594727, Throughput: 2265.518559 im/s
Epoch 40, Train Loss: 3821.7351074, Time: 2.2036s, Throughput: 2265.359234 im/s
Epoch 41, Iter 39, Loss: 3751.4147949, Throughput: 2270.481081 im/s
Epoch 41, Train Loss: 3821.1755371, Time: 2.1988s, Throughput: 2270.291024 im/s
Epoch 42, Iter 39, Loss: 3827.0839844, Throughput: 2286.799208 im/s
Epoch 42, Train Loss: 3818.1481934, Time: 2.1831s, Throughput: 2286.639873 im/s
Epoch 43, Iter 39, Loss: 3803.3884277, Throughput: 2346.901427 im/s
Epoch 43, Train Loss: 3821.3457031, Time: 2.1272s, Throughput: 2346.733606 im/s
Epoch 44, Iter 39, Loss: 3941.5400391, Throughput: 2335.399210 im/s
Epoch 44, Train Loss: 3797.0017090, Time: 2.1377s, Throughput: 2335.220268 im/s
Epoch 45, Iter 39, Loss: 3672.6203613, Throughput: 2368.358458 im/s
Epoch 45, Train Loss: 3793.6979980, Time: 2.1079s, Throughput: 2368.187823 im/s
Epoch 46, Iter 39, Loss: 3781.0583496, Throughput: 2327.746743 im/s
Epoch 46, Train Loss: 3781.8925781, Time: 2.1447s, Throughput: 2327.585273 im/s
Epoch 47, Iter 39, Loss: 3716.0986328, Throughput: 2345.180434 im/s
Epoch 47, Train Loss: 3798.6118164, Time: 2.1288s, Throughput: 2345.009708 im/s
Epoch 48, Iter 39, Loss: 3799.3283691, Throughput: 2318.940649 im/s
Epoch 48, Train Loss: 3790.6125488, Time: 2.1529s, Throughput: 2318.752152 im/s
Epoch 49, Iter 39, Loss: 3849.0493164, Throughput: 2338.108560 im/s
Epoch 49, Train Loss: 3785.7075195, Time: 2.1352s, Throughput: 2337.949826 im/s
Epoch 50, Iter 39, Loss: 3591.3286133, Throughput: 2360.447853 im/s
Epoch 50, Train Loss: 3784.1943359, Time: 2.1150s, Throughput: 2360.291659 im/s

```

***

## Appendix {#Appendix}

```
Julia Version 1.13.5
Commit f7631d18750 (2026-12-10 07:42 UTC)
Build Info:
  Official https://julialang.org release
Platform Info:
  OS: Linux (x86_64-linux-gnu)
  CPU: 4 × AMD EPYC 9V74 80-Core Processor
  WORD_SIZE: 64
  LLVM: libLLVM-20.1.8 (ORCJIT, znver4)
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
