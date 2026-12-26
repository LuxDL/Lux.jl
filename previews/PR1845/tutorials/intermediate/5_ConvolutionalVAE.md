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
Epoch 1, Iter 39, Loss: 7242.9624023, Throughput: 30.329378 im/s
Epoch 1, Train Loss: 11069.0332031, Time: 164.7898s, Throughput: 30.293137 im/s
Epoch 2, Iter 39, Loss: 6162.2568359, Throughput: 2401.095479 im/s
Epoch 2, Train Loss: 6471.3955078, Time: 2.0792s, Throughput: 2400.914038 im/s
Epoch 3, Iter 39, Loss: 5404.4985352, Throughput: 2306.161261 im/s
Epoch 3, Train Loss: 5669.5703125, Time: 2.1648s, Throughput: 2305.986772 im/s
Epoch 4, Iter 39, Loss: 5051.8281250, Throughput: 2409.350104 im/s
Epoch 4, Train Loss: 5163.6865234, Time: 2.0721s, Throughput: 2409.158265 im/s
Epoch 5, Iter 39, Loss: 4702.2104492, Throughput: 2349.774664 im/s
Epoch 5, Train Loss: 4842.0742188, Time: 2.1246s, Throughput: 2349.622253 im/s
Epoch 6, Iter 39, Loss: 4388.1523438, Throughput: 2378.687971 im/s
Epoch 6, Train Loss: 4650.2124023, Time: 2.0988s, Throughput: 2378.510981 im/s
Epoch 7, Iter 39, Loss: 4300.6767578, Throughput: 2346.566073 im/s
Epoch 7, Train Loss: 4512.9296875, Time: 2.1275s, Throughput: 2346.400667 im/s
Epoch 8, Iter 39, Loss: 4596.2695312, Throughput: 2388.704048 im/s
Epoch 8, Train Loss: 4419.8159180, Time: 2.0900s, Throughput: 2388.521204 im/s
Epoch 9, Iter 39, Loss: 4390.1630859, Throughput: 2405.110721 im/s
Epoch 9, Train Loss: 4333.9970703, Time: 2.0757s, Throughput: 2404.946351 im/s
Epoch 10, Iter 39, Loss: 4122.5537109, Throughput: 2372.063303 im/s
Epoch 10, Train Loss: 4269.6220703, Time: 2.1046s, Throughput: 2371.903150 im/s
Epoch 11, Iter 39, Loss: 4386.3115234, Throughput: 2371.082839 im/s
Epoch 11, Train Loss: 4233.5385742, Time: 2.1055s, Throughput: 2370.903757 im/s
Epoch 12, Iter 39, Loss: 4244.0468750, Throughput: 2360.915494 im/s
Epoch 12, Train Loss: 4192.1240234, Time: 2.1146s, Throughput: 2360.734750 im/s
Epoch 13, Iter 39, Loss: 4284.2275391, Throughput: 2324.986727 im/s
Epoch 13, Train Loss: 4159.1020508, Time: 2.1473s, Throughput: 2324.816605 im/s
Epoch 14, Iter 39, Loss: 4070.8461914, Throughput: 2385.136441 im/s
Epoch 14, Train Loss: 4124.1611328, Time: 2.0931s, Throughput: 2384.946265 im/s
Epoch 15, Iter 39, Loss: 4327.1152344, Throughput: 2373.388350 im/s
Epoch 15, Train Loss: 4096.1982422, Time: 2.1035s, Throughput: 2373.231515 im/s
Epoch 16, Iter 39, Loss: 4002.5307617, Throughput: 2344.606368 im/s
Epoch 16, Train Loss: 4069.2993164, Time: 2.1293s, Throughput: 2344.444389 im/s
Epoch 17, Iter 39, Loss: 4095.6098633, Throughput: 2378.284310 im/s
Epoch 17, Train Loss: 4055.9919434, Time: 2.0991s, Throughput: 2378.116563 im/s
Epoch 18, Iter 39, Loss: 3899.1474609, Throughput: 2334.417583 im/s
Epoch 18, Train Loss: 4037.0349121, Time: 2.1386s, Throughput: 2334.252844 im/s
Epoch 19, Iter 39, Loss: 4023.7021484, Throughput: 2386.617590 im/s
Epoch 19, Train Loss: 4027.2111816, Time: 2.0918s, Throughput: 2386.441866 im/s
Epoch 20, Iter 39, Loss: 3997.2827148, Throughput: 2339.306022 im/s
Epoch 20, Train Loss: 4009.1181641, Time: 2.1341s, Throughput: 2339.153659 im/s
Epoch 21, Iter 39, Loss: 4180.2773438, Throughput: 2399.070341 im/s
Epoch 21, Train Loss: 3972.5861816, Time: 2.0809s, Throughput: 2398.907620 im/s
Epoch 22, Iter 39, Loss: 4037.4116211, Throughput: 2340.619310 im/s
Epoch 22, Train Loss: 3966.5224609, Time: 2.1329s, Throughput: 2340.444800 im/s
Epoch 23, Iter 39, Loss: 3950.3569336, Throughput: 2360.679920 im/s
Epoch 23, Train Loss: 3955.3911133, Time: 2.1148s, Throughput: 2360.516777 im/s
Epoch 24, Iter 39, Loss: 4082.6459961, Throughput: 2375.016838 im/s
Epoch 24, Train Loss: 3937.4907227, Time: 2.1020s, Throughput: 2374.851707 im/s
Epoch 25, Iter 39, Loss: 3805.3601074, Throughput: 2394.487155 im/s
Epoch 25, Train Loss: 3940.2192383, Time: 2.0849s, Throughput: 2394.307805 im/s
Epoch 26, Iter 39, Loss: 3949.1040039, Throughput: 2358.433556 im/s
Epoch 26, Train Loss: 3936.3750000, Time: 2.1168s, Throughput: 2358.264348 im/s
Epoch 27, Iter 39, Loss: 3861.6557617, Throughput: 2366.593560 im/s
Epoch 27, Train Loss: 3926.5517578, Time: 2.1095s, Throughput: 2366.426388 im/s
Epoch 28, Iter 39, Loss: 3850.8903809, Throughput: 2350.914421 im/s
Epoch 28, Train Loss: 3899.2568359, Time: 2.1236s, Throughput: 2350.753944 im/s
Epoch 29, Iter 39, Loss: 3828.2724609, Throughput: 2383.612627 im/s
Epoch 29, Train Loss: 3882.0754395, Time: 2.0944s, Throughput: 2383.446570 im/s
Epoch 30, Iter 39, Loss: 4057.8725586, Throughput: 2384.872105 im/s
Epoch 30, Train Loss: 3891.5488281, Time: 2.0934s, Throughput: 2384.686589 im/s
Epoch 31, Iter 39, Loss: 4003.2592773, Throughput: 2350.509312 im/s
Epoch 31, Train Loss: 3877.2160645, Time: 2.1239s, Throughput: 2350.362082 im/s
Epoch 32, Iter 39, Loss: 3884.9355469, Throughput: 2386.560463 im/s
Epoch 32, Train Loss: 3869.8813477, Time: 2.0919s, Throughput: 2386.386107 im/s
Epoch 33, Iter 39, Loss: 3817.6752930, Throughput: 2341.283314 im/s
Epoch 33, Train Loss: 3857.9318848, Time: 2.1323s, Throughput: 2341.107658 im/s
Epoch 34, Iter 39, Loss: 3943.9204102, Throughput: 2358.915015 im/s
Epoch 34, Train Loss: 3847.6213379, Time: 2.1164s, Throughput: 2358.747864 im/s
Epoch 35, Iter 39, Loss: 3732.5390625, Throughput: 2348.584114 im/s
Epoch 35, Train Loss: 3845.6257324, Time: 2.1257s, Throughput: 2348.420530 im/s
Epoch 36, Iter 39, Loss: 3802.4946289, Throughput: 2356.107414 im/s
Epoch 36, Train Loss: 3847.2575684, Time: 2.1189s, Throughput: 2355.943842 im/s
Epoch 37, Iter 39, Loss: 3937.2568359, Throughput: 2358.941060 im/s
Epoch 37, Train Loss: 3833.2675781, Time: 2.1164s, Throughput: 2358.772576 im/s
Epoch 38, Iter 39, Loss: 3863.4243164, Throughput: 2397.288210 im/s
Epoch 38, Train Loss: 3819.5268555, Time: 2.0825s, Throughput: 2397.102952 im/s
Epoch 39, Iter 39, Loss: 3860.6367188, Throughput: 2381.081681 im/s
Epoch 39, Train Loss: 3820.6293945, Time: 2.0967s, Throughput: 2380.906771 im/s
Epoch 40, Iter 39, Loss: 3696.6191406, Throughput: 2380.661507 im/s
Epoch 40, Train Loss: 3820.0561523, Time: 2.0970s, Throughput: 2380.488012 im/s
Epoch 41, Iter 39, Loss: 3761.5073242, Throughput: 2301.585288 im/s
Epoch 41, Train Loss: 3812.8493652, Time: 2.1691s, Throughput: 2301.409972 im/s
Epoch 42, Iter 39, Loss: 3711.3964844, Throughput: 2371.061627 im/s
Epoch 42, Train Loss: 3809.0998535, Time: 2.1055s, Throughput: 2370.900536 im/s
Epoch 43, Iter 39, Loss: 3878.5419922, Throughput: 2347.800911 im/s
Epoch 43, Train Loss: 3796.4113770, Time: 2.1264s, Throughput: 2347.639543 im/s
Epoch 44, Iter 39, Loss: 3710.0488281, Throughput: 2361.993342 im/s
Epoch 44, Train Loss: 3796.4135742, Time: 2.1136s, Throughput: 2361.822291 im/s
Epoch 45, Iter 39, Loss: 3688.6506348, Throughput: 2345.710369 im/s
Epoch 45, Train Loss: 3796.2780762, Time: 2.1283s, Throughput: 2345.542719 im/s
Epoch 46, Iter 39, Loss: 3858.0700684, Throughput: 2375.295970 im/s
Epoch 46, Train Loss: 3792.1333008, Time: 2.1018s, Throughput: 2375.118407 im/s
Epoch 47, Iter 39, Loss: 3888.8774414, Throughput: 2383.504361 im/s
Epoch 47, Train Loss: 3790.2026367, Time: 2.0945s, Throughput: 2383.331537 im/s
Epoch 48, Iter 39, Loss: 3767.5024414, Throughput: 2386.081522 im/s
Epoch 48, Train Loss: 3779.4631348, Time: 2.0923s, Throughput: 2385.896904 im/s
Epoch 49, Iter 39, Loss: 3898.5961914, Throughput: 2369.563515 im/s
Epoch 49, Train Loss: 3770.5920410, Time: 2.1069s, Throughput: 2369.399410 im/s
Epoch 50, Iter 39, Loss: 3721.1091309, Throughput: 2403.130935 im/s
Epoch 50, Train Loss: 3764.8645020, Time: 2.0774s, Throughput: 2402.958562 im/s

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
