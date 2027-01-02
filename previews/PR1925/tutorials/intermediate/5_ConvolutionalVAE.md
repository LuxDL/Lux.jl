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
Epoch 1, Iter 39, Loss: 7300.3598633, Throughput: 33.504684 im/s
Epoch 1, Train Loss: 11063.0107422, Time: 149.1888s, Throughput: 33.460962 im/s
Epoch 2, Iter 39, Loss: 6063.3461914, Throughput: 2736.342256 im/s
Epoch 2, Train Loss: 6477.5664062, Time: 1.8245s, Throughput: 2736.096602 im/s
Epoch 3, Iter 39, Loss: 5189.6762695, Throughput: 2842.047767 im/s
Epoch 3, Train Loss: 5659.1650391, Time: 1.7567s, Throughput: 2841.767725 im/s
Epoch 4, Iter 39, Loss: 5198.2456055, Throughput: 2700.986055 im/s
Epoch 4, Train Loss: 5161.6616211, Time: 1.8484s, Throughput: 2700.760991 im/s
Epoch 5, Iter 39, Loss: 4640.6318359, Throughput: 2851.538430 im/s
Epoch 5, Train Loss: 4862.3876953, Time: 1.7508s, Throughput: 2851.279424 im/s
Epoch 6, Iter 39, Loss: 4596.4775391, Throughput: 2827.745549 im/s
Epoch 6, Train Loss: 4661.6547852, Time: 1.7655s, Throughput: 2827.484356 im/s
Epoch 7, Iter 39, Loss: 4532.1923828, Throughput: 2875.554610 im/s
Epoch 7, Train Loss: 4538.1503906, Time: 1.7362s, Throughput: 2875.288064 im/s
Epoch 8, Iter 39, Loss: 4299.0468750, Throughput: 2853.287080 im/s
Epoch 8, Train Loss: 4430.6928711, Time: 1.7497s, Throughput: 2853.037863 im/s
Epoch 9, Iter 39, Loss: 4100.2084961, Throughput: 2818.471148 im/s
Epoch 9, Train Loss: 4371.9506836, Time: 1.7713s, Throughput: 2818.189665 im/s
Epoch 10, Iter 39, Loss: 4281.9267578, Throughput: 2843.419068 im/s
Epoch 10, Train Loss: 4288.0502930, Time: 1.7558s, Throughput: 2843.182383 im/s
Epoch 11, Iter 39, Loss: 4408.0126953, Throughput: 2841.410232 im/s
Epoch 11, Train Loss: 4233.8251953, Time: 1.7570s, Throughput: 2841.130316 im/s
Epoch 12, Iter 39, Loss: 4132.0644531, Throughput: 2860.620103 im/s
Epoch 12, Train Loss: 4205.3505859, Time: 1.7452s, Throughput: 2860.408680 im/s
Epoch 13, Iter 39, Loss: 4236.2001953, Throughput: 2818.288291 im/s
Epoch 13, Train Loss: 4161.5917969, Time: 1.7715s, Throughput: 2818.011395 im/s
Epoch 14, Iter 39, Loss: 4270.4580078, Throughput: 2840.676245 im/s
Epoch 14, Train Loss: 4120.0244141, Time: 1.7575s, Throughput: 2840.436934 im/s
Epoch 15, Iter 39, Loss: 3972.2604980, Throughput: 2827.369049 im/s
Epoch 15, Train Loss: 4103.5693359, Time: 1.7658s, Throughput: 2827.122430 im/s
Epoch 16, Iter 39, Loss: 3974.9211426, Throughput: 2887.330169 im/s
Epoch 16, Train Loss: 4077.8293457, Time: 1.7291s, Throughput: 2887.098060 im/s
Epoch 17, Iter 39, Loss: 4209.3398438, Throughput: 2852.009189 im/s
Epoch 17, Train Loss: 4043.1926270, Time: 1.7505s, Throughput: 2851.736891 im/s
Epoch 18, Iter 39, Loss: 3921.6125488, Throughput: 2871.125310 im/s
Epoch 18, Train Loss: 4039.3842773, Time: 1.7388s, Throughput: 2870.902491 im/s
Epoch 19, Iter 39, Loss: 4130.4248047, Throughput: 2816.941117 im/s
Epoch 19, Train Loss: 4027.1943359, Time: 1.7723s, Throughput: 2816.670927 im/s
Epoch 20, Iter 39, Loss: 4019.9814453, Throughput: 2763.623794 im/s
Epoch 20, Train Loss: 3997.0532227, Time: 1.8065s, Throughput: 2763.353158 im/s
Epoch 21, Iter 39, Loss: 3960.0419922, Throughput: 2819.835357 im/s
Epoch 21, Train Loss: 3984.5495605, Time: 1.7705s, Throughput: 2819.588533 im/s
Epoch 22, Iter 39, Loss: 3942.1225586, Throughput: 2761.283566 im/s
Epoch 22, Train Loss: 3969.9387207, Time: 1.8081s, Throughput: 2760.961326 im/s
Epoch 23, Iter 39, Loss: 4085.2241211, Throughput: 2807.477192 im/s
Epoch 23, Train Loss: 3969.6687012, Time: 1.7783s, Throughput: 2807.151608 im/s
Epoch 24, Iter 39, Loss: 3883.6699219, Throughput: 2793.503921 im/s
Epoch 24, Train Loss: 3959.7756348, Time: 1.7872s, Throughput: 2793.208398 im/s
Epoch 25, Iter 39, Loss: 3806.3574219, Throughput: 2753.343825 im/s
Epoch 25, Train Loss: 3943.8955078, Time: 1.8132s, Throughput: 2753.122260 im/s
Epoch 26, Iter 39, Loss: 3764.4284668, Throughput: 2845.256747 im/s
Epoch 26, Train Loss: 3942.4912109, Time: 1.7547s, Throughput: 2844.990763 im/s
Epoch 27, Iter 39, Loss: 3991.9482422, Throughput: 2784.154358 im/s
Epoch 27, Train Loss: 3914.2751465, Time: 1.7932s, Throughput: 2783.879686 im/s
Epoch 28, Iter 39, Loss: 4004.9338379, Throughput: 2825.467842 im/s
Epoch 28, Train Loss: 3906.1848145, Time: 1.7670s, Throughput: 2825.163993 im/s
Epoch 29, Iter 39, Loss: 4065.1472168, Throughput: 2791.184275 im/s
Epoch 29, Train Loss: 3893.2800293, Time: 1.7886s, Throughput: 2790.959554 im/s
Epoch 30, Iter 39, Loss: 3864.6872559, Throughput: 2823.118812 im/s
Epoch 30, Train Loss: 3899.1669922, Time: 1.7684s, Throughput: 2822.855428 im/s
Epoch 31, Iter 39, Loss: 3955.8618164, Throughput: 2795.689302 im/s
Epoch 31, Train Loss: 3895.8063965, Time: 1.7858s, Throughput: 2795.424667 im/s
Epoch 32, Iter 39, Loss: 4016.9079590, Throughput: 2837.100409 im/s
Epoch 32, Train Loss: 3884.3444824, Time: 1.7597s, Throughput: 2836.834410 im/s
Epoch 33, Iter 39, Loss: 3797.6826172, Throughput: 2800.760635 im/s
Epoch 33, Train Loss: 3876.8151855, Time: 1.7825s, Throughput: 2800.521634 im/s
Epoch 34, Iter 39, Loss: 3805.9416504, Throughput: 2769.957248 im/s
Epoch 34, Train Loss: 3867.3918457, Time: 1.8024s, Throughput: 2769.688301 im/s
Epoch 35, Iter 39, Loss: 3775.5710449, Throughput: 2839.160515 im/s
Epoch 35, Train Loss: 3849.5344238, Time: 1.7584s, Throughput: 2838.897594 im/s
Epoch 36, Iter 39, Loss: 3860.1977539, Throughput: 2771.470402 im/s
Epoch 36, Train Loss: 3859.6342773, Time: 1.8014s, Throughput: 2771.197861 im/s
Epoch 37, Iter 39, Loss: 3747.5991211, Throughput: 2802.137750 im/s
Epoch 37, Train Loss: 3838.8986816, Time: 1.7817s, Throughput: 2801.883140 im/s
Epoch 38, Iter 39, Loss: 4006.8491211, Throughput: 2774.470794 im/s
Epoch 38, Train Loss: 3845.2512207, Time: 1.7994s, Throughput: 2774.206852 im/s
Epoch 39, Iter 39, Loss: 3778.1455078, Throughput: 2843.534143 im/s
Epoch 39, Train Loss: 3840.1401367, Time: 1.7558s, Throughput: 2843.226396 im/s
Epoch 40, Iter 39, Loss: 3917.5302734, Throughput: 2790.076645 im/s
Epoch 40, Train Loss: 3821.7219238, Time: 1.7894s, Throughput: 2789.819390 im/s
Epoch 41, Iter 39, Loss: 3859.8066406, Throughput: 2826.125707 im/s
Epoch 41, Train Loss: 3821.4306641, Time: 1.7665s, Throughput: 2825.855278 im/s
Epoch 42, Iter 39, Loss: 3783.5957031, Throughput: 2832.672953 im/s
Epoch 42, Train Loss: 3811.8176270, Time: 1.7625s, Throughput: 2832.382112 im/s
Epoch 43, Iter 39, Loss: 4073.1374512, Throughput: 2801.244758 im/s
Epoch 43, Train Loss: 3810.8112793, Time: 1.7823s, Throughput: 2800.952466 im/s
Epoch 44, Iter 39, Loss: 3976.7170410, Throughput: 2841.057840 im/s
Epoch 44, Train Loss: 3799.0363770, Time: 1.7573s, Throughput: 2840.787630 im/s
Epoch 45, Iter 39, Loss: 3614.9833984, Throughput: 2796.817459 im/s
Epoch 45, Train Loss: 3802.4191895, Time: 1.7850s, Throughput: 2796.580997 im/s
Epoch 46, Iter 39, Loss: 3674.8754883, Throughput: 2847.873234 im/s
Epoch 46, Train Loss: 3797.0861816, Time: 1.7531s, Throughput: 2847.590882 im/s
Epoch 47, Iter 39, Loss: 3650.5346680, Throughput: 2772.891198 im/s
Epoch 47, Train Loss: 3791.4536133, Time: 1.8004s, Throughput: 2772.650688 im/s
Epoch 48, Iter 39, Loss: 3864.7255859, Throughput: 2808.744114 im/s
Epoch 48, Train Loss: 3785.3730469, Time: 1.7775s, Throughput: 2808.438954 im/s
Epoch 49, Iter 39, Loss: 3874.3276367, Throughput: 2806.754233 im/s
Epoch 49, Train Loss: 3803.9135742, Time: 1.7787s, Throughput: 2806.492013 im/s
Epoch 50, Iter 39, Loss: 3641.0317383, Throughput: 2710.501166 im/s
Epoch 50, Train Loss: 3773.8032227, Time: 1.8419s, Throughput: 2710.233117 im/s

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
  CPU: 4 × Intel(R) Xeon(R) 6975P-C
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
