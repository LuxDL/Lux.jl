---
url: /previews/PR1865/tutorials/intermediate/5_ConvolutionalVAE.md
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
Epoch 1, Iter 39, Loss: 7209.5732422, Throughput: 31.471898 im/s
Epoch 1, Train Loss: 11016.1689453, Time: 158.8182s, Throughput: 31.432171 im/s
Epoch 2, Iter 39, Loss: 6108.0468750, Throughput: 2397.901823 im/s
Epoch 2, Train Loss: 6391.1479492, Time: 2.0820s, Throughput: 2397.708233 im/s
Epoch 3, Iter 39, Loss: 5402.1201172, Throughput: 2378.762829 im/s
Epoch 3, Train Loss: 5580.2880859, Time: 2.0987s, Throughput: 2378.599608 im/s
Epoch 4, Iter 39, Loss: 4774.2338867, Throughput: 2314.325382 im/s
Epoch 4, Train Loss: 5110.0258789, Time: 2.1572s, Throughput: 2314.164490 im/s
Epoch 5, Iter 39, Loss: 4858.1943359, Throughput: 2380.295059 im/s
Epoch 5, Train Loss: 4827.8779297, Time: 2.0974s, Throughput: 2380.120264 im/s
Epoch 6, Iter 39, Loss: 4338.4721680, Throughput: 2352.351245 im/s
Epoch 6, Train Loss: 4630.4990234, Time: 2.1223s, Throughput: 2352.151728 im/s
Epoch 7, Iter 39, Loss: 4268.6035156, Throughput: 2363.674533 im/s
Epoch 7, Train Loss: 4500.6098633, Time: 2.1121s, Throughput: 2363.501104 im/s
Epoch 8, Iter 39, Loss: 4483.3247070, Throughput: 2396.254701 im/s
Epoch 8, Train Loss: 4407.2749023, Time: 2.0834s, Throughput: 2396.056715 im/s
Epoch 9, Iter 39, Loss: 4325.4648438, Throughput: 2347.516097 im/s
Epoch 9, Train Loss: 4333.9833984, Time: 2.1267s, Throughput: 2347.335030 im/s
Epoch 10, Iter 39, Loss: 4155.1459961, Throughput: 2401.568072 im/s
Epoch 10, Train Loss: 4274.7197266, Time: 2.0788s, Throughput: 2401.384356 im/s
Epoch 11, Iter 39, Loss: 4337.5581055, Throughput: 2338.865713 im/s
Epoch 11, Train Loss: 4216.2734375, Time: 2.1345s, Throughput: 2338.691464 im/s
Epoch 12, Iter 39, Loss: 4272.3261719, Throughput: 2384.687675 im/s
Epoch 12, Train Loss: 4182.2509766, Time: 2.0935s, Throughput: 2384.500829 im/s
Epoch 13, Iter 39, Loss: 4218.3066406, Throughput: 2230.274170 im/s
Epoch 13, Train Loss: 4154.1860352, Time: 2.2384s, Throughput: 2230.133541 im/s
Epoch 14, Iter 39, Loss: 4083.5458984, Throughput: 2364.292415 im/s
Epoch 14, Train Loss: 4116.0244141, Time: 2.1116s, Throughput: 2364.118895 im/s
Epoch 15, Iter 39, Loss: 4076.6271973, Throughput: 2367.040090 im/s
Epoch 15, Train Loss: 4090.2985840, Time: 2.1091s, Throughput: 2366.875264 im/s
Epoch 16, Iter 39, Loss: 4035.3486328, Throughput: 2338.161302 im/s
Epoch 16, Train Loss: 4070.3112793, Time: 2.1352s, Throughput: 2337.995773 im/s
Epoch 17, Iter 39, Loss: 4050.2109375, Throughput: 2346.823038 im/s
Epoch 17, Train Loss: 4043.3198242, Time: 2.1273s, Throughput: 2346.647601 im/s
Epoch 18, Iter 39, Loss: 4043.7192383, Throughput: 2337.303888 im/s
Epoch 18, Train Loss: 4030.0305176, Time: 2.1360s, Throughput: 2337.131176 im/s
Epoch 19, Iter 39, Loss: 3890.7165527, Throughput: 2374.407879 im/s
Epoch 19, Train Loss: 4013.9892578, Time: 2.1026s, Throughput: 2374.235025 im/s
Epoch 20, Iter 39, Loss: 3918.6918945, Throughput: 2329.564306 im/s
Epoch 20, Train Loss: 4001.3981934, Time: 2.1431s, Throughput: 2329.370967 im/s
Epoch 21, Iter 39, Loss: 4200.4301758, Throughput: 2384.223874 im/s
Epoch 21, Train Loss: 3987.5881348, Time: 2.0939s, Throughput: 2384.056645 im/s
Epoch 22, Iter 39, Loss: 3922.6796875, Throughput: 2352.638556 im/s
Epoch 22, Train Loss: 3963.8886719, Time: 2.1221s, Throughput: 2352.437669 im/s
Epoch 23, Iter 39, Loss: 3930.4565430, Throughput: 2360.438806 im/s
Epoch 23, Train Loss: 3945.5585938, Time: 2.1150s, Throughput: 2360.267979 im/s
Epoch 24, Iter 39, Loss: 3927.1257324, Throughput: 2322.406083 im/s
Epoch 24, Train Loss: 3950.3713379, Time: 2.1496s, Throughput: 2322.244066 im/s
Epoch 25, Iter 39, Loss: 3884.1171875, Throughput: 2322.535662 im/s
Epoch 25, Train Loss: 3919.6906738, Time: 2.1495s, Throughput: 2322.379036 im/s
Epoch 26, Iter 39, Loss: 3885.1630859, Throughput: 2362.953768 im/s
Epoch 26, Train Loss: 3916.3850098, Time: 2.1128s, Throughput: 2362.781511 im/s
Epoch 27, Iter 39, Loss: 4004.6154785, Throughput: 2338.881127 im/s
Epoch 27, Train Loss: 3918.8056641, Time: 2.1345s, Throughput: 2338.677358 im/s
Epoch 28, Iter 39, Loss: 3866.8784180, Throughput: 2370.014923 im/s
Epoch 28, Train Loss: 3898.2561035, Time: 2.1065s, Throughput: 2369.836002 im/s
Epoch 29, Iter 39, Loss: 3999.8742676, Throughput: 2372.331796 im/s
Epoch 29, Train Loss: 3880.6955566, Time: 2.1044s, Throughput: 2372.129950 im/s
Epoch 30, Iter 39, Loss: 3924.2958984, Throughput: 2365.737623 im/s
Epoch 30, Train Loss: 3884.8469238, Time: 2.1103s, Throughput: 2365.559348 im/s
Epoch 31, Iter 39, Loss: 3847.8525391, Throughput: 2375.153432 im/s
Epoch 31, Train Loss: 3883.4904785, Time: 2.1019s, Throughput: 2374.975890 im/s
Epoch 32, Iter 39, Loss: 3871.0891113, Throughput: 2331.282174 im/s
Epoch 32, Train Loss: 3863.6010742, Time: 2.1415s, Throughput: 2331.122030 im/s
Epoch 33, Iter 39, Loss: 3709.6279297, Throughput: 2378.235685 im/s
Epoch 33, Train Loss: 3862.4418945, Time: 2.0992s, Throughput: 2378.060113 im/s
Epoch 34, Iter 39, Loss: 3811.1020508, Throughput: 2354.320482 im/s
Epoch 34, Train Loss: 3844.7600098, Time: 2.1205s, Throughput: 2354.144982 im/s
Epoch 35, Iter 39, Loss: 3865.1660156, Throughput: 2363.379985 im/s
Epoch 35, Train Loss: 3833.1669922, Time: 2.1124s, Throughput: 2363.205532 im/s
Epoch 36, Iter 39, Loss: 3912.6518555, Throughput: 2353.704361 im/s
Epoch 36, Train Loss: 3845.1030273, Time: 2.1211s, Throughput: 2353.535831 im/s
Epoch 37, Iter 39, Loss: 3694.1870117, Throughput: 2359.072356 im/s
Epoch 37, Train Loss: 3832.6311035, Time: 2.1162s, Throughput: 2358.894021 im/s
Epoch 38, Iter 39, Loss: 3856.9250488, Throughput: 2352.986489 im/s
Epoch 38, Train Loss: 3829.4951172, Time: 2.1217s, Throughput: 2352.803521 im/s
Epoch 39, Iter 39, Loss: 3776.4912109, Throughput: 2355.135856 im/s
Epoch 39, Train Loss: 3816.2050781, Time: 2.1198s, Throughput: 2354.972418 im/s
Epoch 40, Iter 39, Loss: 3898.0385742, Throughput: 2329.187248 im/s
Epoch 40, Train Loss: 3820.7700195, Time: 2.1434s, Throughput: 2329.010034 im/s
Epoch 41, Iter 39, Loss: 3814.9331055, Throughput: 2299.517864 im/s
Epoch 41, Train Loss: 3807.0280762, Time: 2.1711s, Throughput: 2299.346146 im/s
Epoch 42, Iter 39, Loss: 3931.4106445, Throughput: 2360.608592 im/s
Epoch 42, Train Loss: 3800.0649414, Time: 2.1149s, Throughput: 2360.413260 im/s
Epoch 43, Iter 39, Loss: 3785.1372070, Throughput: 2392.374459 im/s
Epoch 43, Train Loss: 3796.4992676, Time: 2.0868s, Throughput: 2392.187500 im/s
Epoch 44, Iter 39, Loss: 3962.2114258, Throughput: 2322.643613 im/s
Epoch 44, Train Loss: 3784.9167480, Time: 2.1494s, Throughput: 2322.484911 im/s
Epoch 45, Iter 39, Loss: 3828.4020996, Throughput: 2353.171867 im/s
Epoch 45, Train Loss: 3788.1423340, Time: 2.1215s, Throughput: 2353.010024 im/s
Epoch 46, Iter 39, Loss: 3768.5756836, Throughput: 2355.242354 im/s
Epoch 46, Train Loss: 3794.4487305, Time: 2.1197s, Throughput: 2355.065657 im/s
Epoch 47, Iter 39, Loss: 3856.0991211, Throughput: 2361.333253 im/s
Epoch 47, Train Loss: 3776.7106934, Time: 2.1142s, Throughput: 2361.152179 im/s
Epoch 48, Iter 39, Loss: 3722.4687500, Throughput: 2370.158723 im/s
Epoch 48, Train Loss: 3773.3857422, Time: 2.1064s, Throughput: 2369.959393 im/s
Epoch 49, Iter 39, Loss: 3795.1525879, Throughput: 2351.462796 im/s
Epoch 49, Train Loss: 3762.8173828, Time: 2.1231s, Throughput: 2351.299867 im/s
Epoch 50, Iter 39, Loss: 3927.2736816, Throughput: 2354.533870 im/s
Epoch 50, Train Loss: 3760.5954590, Time: 2.1203s, Throughput: 2354.362839 im/s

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
