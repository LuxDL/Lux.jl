---
url: /dev/tutorials/intermediate/5_ConvolutionalVAE.md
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
Epoch 1, Iter 39, Loss: 7136.4125977, Throughput: 34.601324 im/s
Epoch 1, Train Loss: 11035.6376953, Time: 144.4747s, Throughput: 34.552761 im/s
Epoch 2, Iter 39, Loss: 5893.3544922, Throughput: 3037.466241 im/s
Epoch 2, Train Loss: 6479.0927734, Time: 1.6436s, Throughput: 3037.163108 im/s
Epoch 3, Iter 39, Loss: 5335.1137695, Throughput: 2950.771386 im/s
Epoch 3, Train Loss: 5665.6899414, Time: 1.6920s, Throughput: 2950.441654 im/s
Epoch 4, Iter 39, Loss: 5067.8974609, Throughput: 3000.896425 im/s
Epoch 4, Train Loss: 5179.3437500, Time: 1.6637s, Throughput: 3000.593236 im/s
Epoch 5, Iter 39, Loss: 4713.5053711, Throughput: 2997.382771 im/s
Epoch 5, Train Loss: 4879.9213867, Time: 1.6656s, Throughput: 2997.067851 im/s
Epoch 6, Iter 39, Loss: 4523.8173828, Throughput: 2963.882918 im/s
Epoch 6, Train Loss: 4676.2407227, Time: 1.6844s, Throughput: 2963.592615 im/s
Epoch 7, Iter 39, Loss: 4366.8271484, Throughput: 2979.650958 im/s
Epoch 7, Train Loss: 4521.9541016, Time: 1.6755s, Throughput: 2979.346960 im/s
Epoch 8, Iter 39, Loss: 4462.6293945, Throughput: 3013.449952 im/s
Epoch 8, Train Loss: 4409.6611328, Time: 1.6568s, Throughput: 3013.126444 im/s
Epoch 9, Iter 39, Loss: 4267.5600586, Throughput: 3020.637920 im/s
Epoch 9, Train Loss: 4339.7553711, Time: 1.6528s, Throughput: 3020.318094 im/s
Epoch 10, Iter 39, Loss: 4141.1591797, Throughput: 3088.455160 im/s
Epoch 10, Train Loss: 4273.8959961, Time: 1.6166s, Throughput: 3088.040654 im/s
Epoch 11, Iter 39, Loss: 4336.0034180, Throughput: 2947.558704 im/s
Epoch 11, Train Loss: 4223.5927734, Time: 1.6938s, Throughput: 2947.269931 im/s
Epoch 12, Iter 39, Loss: 4329.9868164, Throughput: 3033.648894 im/s
Epoch 12, Train Loss: 4179.4619141, Time: 1.6457s, Throughput: 3033.326307 im/s
Epoch 13, Iter 39, Loss: 4203.9379883, Throughput: 3003.910135 im/s
Epoch 13, Train Loss: 4135.1337891, Time: 1.6620s, Throughput: 3003.610215 im/s
Epoch 14, Iter 39, Loss: 4258.7597656, Throughput: 3020.612645 im/s
Epoch 14, Train Loss: 4125.7626953, Time: 1.6528s, Throughput: 3020.283676 im/s
Epoch 15, Iter 39, Loss: 3957.7172852, Throughput: 3023.613273 im/s
Epoch 15, Train Loss: 4081.9050293, Time: 1.6512s, Throughput: 3023.319883 im/s
Epoch 16, Iter 39, Loss: 4067.5798340, Throughput: 3010.340903 im/s
Epoch 16, Train Loss: 4061.7836914, Time: 1.6584s, Throughput: 3010.044890 im/s
Epoch 17, Iter 39, Loss: 4032.4487305, Throughput: 3050.986526 im/s
Epoch 17, Train Loss: 4050.1806641, Time: 1.6364s, Throughput: 3050.654908 im/s
Epoch 18, Iter 39, Loss: 4043.8066406, Throughput: 2991.783309 im/s
Epoch 18, Train Loss: 4024.0236816, Time: 1.6687s, Throughput: 2991.471274 im/s
Epoch 19, Iter 39, Loss: 3925.2539062, Throughput: 3089.059355 im/s
Epoch 19, Train Loss: 3997.5192871, Time: 1.6162s, Throughput: 3088.713030 im/s
Epoch 20, Iter 39, Loss: 3916.7114258, Throughput: 3046.038429 im/s
Epoch 20, Train Loss: 3988.5910645, Time: 1.6390s, Throughput: 3045.694595 im/s
Epoch 21, Iter 39, Loss: 4022.8588867, Throughput: 3055.855724 im/s
Epoch 21, Train Loss: 3972.6606445, Time: 1.6338s, Throughput: 3055.537762 im/s
Epoch 22, Iter 39, Loss: 3828.6582031, Throughput: 3052.960831 im/s
Epoch 22, Train Loss: 3948.2875977, Time: 1.6353s, Throughput: 3052.638130 im/s
Epoch 23, Iter 39, Loss: 4081.3945312, Throughput: 3061.586800 im/s
Epoch 23, Train Loss: 3942.7043457, Time: 1.6307s, Throughput: 3061.265854 im/s
Epoch 24, Iter 39, Loss: 4046.6127930, Throughput: 2999.843484 im/s
Epoch 24, Train Loss: 3933.2160645, Time: 1.6643s, Throughput: 2999.529766 im/s
Epoch 25, Iter 39, Loss: 3727.5883789, Throughput: 2950.630004 im/s
Epoch 25, Train Loss: 3927.2294922, Time: 1.6920s, Throughput: 2950.343954 im/s
Epoch 26, Iter 39, Loss: 3744.1721191, Throughput: 2994.394556 im/s
Epoch 26, Train Loss: 3915.9880371, Time: 1.6673s, Throughput: 2994.110662 im/s
Epoch 27, Iter 39, Loss: 3819.3403320, Throughput: 3007.495275 im/s
Epoch 27, Train Loss: 3891.9226074, Time: 1.6601s, Throughput: 3007.134606 im/s
Epoch 28, Iter 39, Loss: 3929.2080078, Throughput: 2974.190576 im/s
Epoch 28, Train Loss: 3882.6166992, Time: 1.6786s, Throughput: 2973.901629 im/s
Epoch 29, Iter 39, Loss: 4044.0161133, Throughput: 3058.409401 im/s
Epoch 29, Train Loss: 3876.6655273, Time: 1.6324s, Throughput: 3058.090907 im/s
Epoch 30, Iter 39, Loss: 3706.7878418, Throughput: 2926.981841 im/s
Epoch 30, Train Loss: 3862.7543945, Time: 1.7057s, Throughput: 2926.684813 im/s
Epoch 31, Iter 39, Loss: 3922.3803711, Throughput: 2963.000020 im/s
Epoch 31, Train Loss: 3865.3093262, Time: 1.6850s, Throughput: 2962.676353 im/s
Epoch 32, Iter 39, Loss: 3753.9614258, Throughput: 3007.605869 im/s
Epoch 32, Train Loss: 3844.2651367, Time: 1.6600s, Throughput: 3007.290525 im/s
Epoch 33, Iter 39, Loss: 3972.6230469, Throughput: 2954.059428 im/s
Epoch 33, Train Loss: 3844.9006348, Time: 1.6901s, Throughput: 2953.721877 im/s
Epoch 34, Iter 39, Loss: 3739.0805664, Throughput: 2979.603044 im/s
Epoch 34, Train Loss: 3847.3161621, Time: 1.6756s, Throughput: 2979.304566 im/s
Epoch 35, Iter 39, Loss: 3576.6020508, Throughput: 2963.810756 im/s
Epoch 35, Train Loss: 3840.7812500, Time: 1.6845s, Throughput: 2963.518790 im/s
Epoch 36, Iter 39, Loss: 3934.2475586, Throughput: 2958.236433 im/s
Epoch 36, Train Loss: 3829.8854980, Time: 1.6877s, Throughput: 2957.920909 im/s
Epoch 37, Iter 39, Loss: 3895.8806152, Throughput: 2980.469136 im/s
Epoch 37, Train Loss: 3822.6394043, Time: 1.6751s, Throughput: 2980.152670 im/s
Epoch 38, Iter 39, Loss: 3762.6318359, Throughput: 2992.242503 im/s
Epoch 38, Train Loss: 3817.3261719, Time: 1.6685s, Throughput: 2991.926525 im/s
Epoch 39, Iter 39, Loss: 3867.0983887, Throughput: 2969.143373 im/s
Epoch 39, Train Loss: 3795.0056152, Time: 1.6815s, Throughput: 2968.843198 im/s
Epoch 40, Iter 39, Loss: 3805.2062988, Throughput: 2985.954747 im/s
Epoch 40, Train Loss: 3798.1210938, Time: 1.6720s, Throughput: 2985.645630 im/s
Epoch 41, Iter 39, Loss: 3982.1718750, Throughput: 3053.464826 im/s
Epoch 41, Train Loss: 3802.9438477, Time: 1.6350s, Throughput: 3053.168286 im/s
Epoch 42, Iter 39, Loss: 3833.3215332, Throughput: 2984.294525 im/s
Epoch 42, Train Loss: 3786.3476562, Time: 1.6729s, Throughput: 2983.977245 im/s
Epoch 43, Iter 39, Loss: 4094.6806641, Throughput: 2980.607876 im/s
Epoch 43, Train Loss: 3788.3232422, Time: 1.6750s, Throughput: 2980.307077 im/s
Epoch 44, Iter 39, Loss: 3788.5566406, Throughput: 3031.436557 im/s
Epoch 44, Train Loss: 3774.8925781, Time: 1.6469s, Throughput: 3031.127166 im/s
Epoch 45, Iter 39, Loss: 3835.5717773, Throughput: 3021.471788 im/s
Epoch 45, Train Loss: 3776.2995605, Time: 1.6523s, Throughput: 3021.173583 im/s
Epoch 46, Iter 39, Loss: 3942.2314453, Throughput: 3100.174623 im/s
Epoch 46, Train Loss: 3777.7331543, Time: 1.6104s, Throughput: 3099.862516 im/s
Epoch 47, Iter 39, Loss: 3765.7124023, Throughput: 3025.008964 im/s
Epoch 47, Train Loss: 3774.5661621, Time: 1.6504s, Throughput: 3024.686464 im/s
Epoch 48, Iter 39, Loss: 3791.3666992, Throughput: 3075.169583 im/s
Epoch 48, Train Loss: 3759.2773438, Time: 1.6235s, Throughput: 3074.775793 im/s
Epoch 49, Iter 39, Loss: 3753.6728516, Throughput: 2983.738267 im/s
Epoch 49, Train Loss: 3763.0156250, Time: 1.6732s, Throughput: 2983.438536 im/s
Epoch 50, Iter 39, Loss: 3707.4143066, Throughput: 3025.133962 im/s
Epoch 50, Train Loss: 3738.2885742, Time: 1.6503s, Throughput: 3024.814931 im/s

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
  CPU: 4 × AMD EPYC 9V45 96-Core Processor
  WORD_SIZE: 64
  LLVM: libLLVM-20.1.8 (ORCJIT, znver5)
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
