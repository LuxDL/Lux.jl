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
Total Trainable Parameters: 0.1493 M
Epoch 1, Iter 39, Loss: 25082.0644531, Throughput: 18.715727 im/s
Epoch 1, Train Loss: 40393.4023438, Time: 266.9857s, Throughput: 18.697632 im/s
Epoch 2, Iter 39, Loss: 18128.2988281, Throughput: 147.173851 im/s
Epoch 2, Train Loss: 20565.7441406, Time: 33.9193s, Throughput: 147.173010 im/s
Epoch 3, Iter 39, Loss: 16500.3437500, Throughput: 146.627252 im/s
Epoch 3, Train Loss: 17037.6035156, Time: 34.0457s, Throughput: 146.626541 im/s
Epoch 4, Iter 39, Loss: 15543.1884766, Throughput: 146.828526 im/s
Epoch 4, Train Loss: 15474.0917969, Time: 33.9990s, Throughput: 146.827765 im/s
Epoch 5, Iter 39, Loss: 13471.6250000, Throughput: 146.739983 im/s
Epoch 5, Train Loss: 14490.3046875, Time: 34.0195s, Throughput: 146.739236 im/s
Epoch 6, Iter 39, Loss: 12503.1679688, Throughput: 147.182703 im/s
Epoch 6, Train Loss: 13890.0400391, Time: 33.9172s, Throughput: 147.181987 im/s
Epoch 7, Iter 39, Loss: 12354.3984375, Throughput: 147.045482 im/s
Epoch 7, Train Loss: 13242.9433594, Time: 33.9488s, Throughput: 147.044832 im/s
Epoch 8, Iter 39, Loss: 13071.7148438, Throughput: 146.443723 im/s
Epoch 8, Train Loss: 13020.9667969, Time: 34.0883s, Throughput: 146.443002 im/s
Epoch 9, Iter 39, Loss: 12374.7558594, Throughput: 146.813948 im/s
Epoch 9, Train Loss: 12584.3242188, Time: 34.0024s, Throughput: 146.813058 im/s
Epoch 10, Iter 39, Loss: 11584.8652344, Throughput: 146.646286 im/s
Epoch 10, Train Loss: 12274.4707031, Time: 34.0413s, Throughput: 146.645553 im/s
Epoch 11, Iter 39, Loss: 12697.7968750, Throughput: 147.000116 im/s
Epoch 11, Train Loss: 12106.7470703, Time: 33.9593s, Throughput: 146.999376 im/s
Epoch 12, Iter 39, Loss: 11293.7070312, Throughput: 146.648044 im/s
Epoch 12, Train Loss: 11994.9492188, Time: 34.0409s, Throughput: 146.647324 im/s
Epoch 13, Iter 39, Loss: 11711.6767578, Throughput: 147.824138 im/s
Epoch 13, Train Loss: 11778.4775391, Time: 33.7700s, Throughput: 147.823473 im/s
Epoch 14, Iter 39, Loss: 11297.2695312, Throughput: 146.918983 im/s
Epoch 14, Train Loss: 11665.7783203, Time: 33.9781s, Throughput: 146.918292 im/s
Epoch 15, Iter 39, Loss: 11074.0957031, Throughput: 147.426230 im/s
Epoch 15, Train Loss: 11385.1640625, Time: 33.8611s, Throughput: 147.425611 im/s
Epoch 16, Iter 39, Loss: 10950.3691406, Throughput: 147.481436 im/s
Epoch 16, Train Loss: 11390.5976562, Time: 33.8485s, Throughput: 147.480791 im/s
Epoch 17, Iter 39, Loss: 10797.6308594, Throughput: 146.915499 im/s
Epoch 17, Train Loss: 11307.4287109, Time: 33.9789s, Throughput: 146.914729 im/s
Epoch 18, Iter 39, Loss: 11701.5585938, Throughput: 147.540014 im/s
Epoch 18, Train Loss: 11096.0009766, Time: 33.8351s, Throughput: 147.539295 im/s
Epoch 19, Iter 39, Loss: 11158.6660156, Throughput: 147.029886 im/s
Epoch 19, Train Loss: 10975.9853516, Time: 33.9524s, Throughput: 147.029180 im/s
Epoch 20, Iter 39, Loss: 10868.2324219, Throughput: 146.119697 im/s
Epoch 20, Train Loss: 10951.3632812, Time: 34.1639s, Throughput: 146.119009 im/s
Epoch 21, Iter 39, Loss: 10465.5029297, Throughput: 145.831834 im/s
Epoch 21, Train Loss: 10940.7373047, Time: 34.2314s, Throughput: 145.830820 im/s
Epoch 22, Iter 39, Loss: 10753.2919922, Throughput: 146.058590 im/s
Epoch 22, Train Loss: 10786.7402344, Time: 34.1782s, Throughput: 146.057856 im/s
Epoch 23, Iter 39, Loss: 11425.3085938, Throughput: 146.189857 im/s
Epoch 23, Train Loss: 10710.7753906, Time: 34.1475s, Throughput: 146.189172 im/s
Epoch 24, Iter 39, Loss: 11064.7363281, Throughput: 145.425663 im/s
Epoch 24, Train Loss: 10666.0771484, Time: 34.3270s, Throughput: 145.424719 im/s
Epoch 25, Iter 39, Loss: 10070.2871094, Throughput: 146.362063 im/s
Epoch 25, Train Loss: 10537.8437500, Time: 34.1073s, Throughput: 146.361415 im/s
Epoch 26, Iter 39, Loss: 11051.2128906, Throughput: 146.868860 im/s
Epoch 26, Train Loss: 10560.9609375, Time: 33.9897s, Throughput: 146.868074 im/s
Epoch 27, Iter 39, Loss: 10661.0244141, Throughput: 147.149005 im/s
Epoch 27, Train Loss: 10570.1083984, Time: 33.9250s, Throughput: 147.148298 im/s
Epoch 28, Iter 39, Loss: 10373.4648438, Throughput: 146.543588 im/s
Epoch 28, Train Loss: 10405.0986328, Time: 34.0651s, Throughput: 146.542857 im/s
Epoch 29, Iter 39, Loss: 10130.5175781, Throughput: 146.815554 im/s
Epoch 29, Train Loss: 10362.2861328, Time: 34.0020s, Throughput: 146.814803 im/s
Epoch 30, Iter 39, Loss: 10370.6894531, Throughput: 145.267323 im/s
Epoch 30, Train Loss: 10312.9355469, Time: 34.3644s, Throughput: 145.266566 im/s
Epoch 31, Iter 39, Loss: 9989.4697266, Throughput: 145.376029 im/s
Epoch 31, Train Loss: 10281.4072266, Time: 34.3387s, Throughput: 145.375178 im/s
Epoch 32, Iter 39, Loss: 10525.7265625, Throughput: 146.501958 im/s
Epoch 32, Train Loss: 10221.1464844, Time: 34.0748s, Throughput: 146.501244 im/s
Epoch 33, Iter 39, Loss: 9794.1914062, Throughput: 146.764823 im/s
Epoch 33, Train Loss: 10130.5585938, Time: 34.0138s, Throughput: 146.764124 im/s
Epoch 34, Iter 39, Loss: 9594.8486328, Throughput: 146.735510 im/s
Epoch 34, Train Loss: 10155.4960938, Time: 34.0206s, Throughput: 146.734741 im/s
Epoch 35, Iter 39, Loss: 10067.3837891, Throughput: 145.813786 im/s
Epoch 35, Train Loss: 10019.8916016, Time: 34.2356s, Throughput: 145.813156 im/s
Epoch 36, Iter 39, Loss: 9538.0742188, Throughput: 146.850390 im/s
Epoch 36, Train Loss: 10090.7011719, Time: 33.9939s, Throughput: 146.849690 im/s
Epoch 37, Iter 39, Loss: 9472.4785156, Throughput: 146.681068 im/s
Epoch 37, Train Loss: 10031.8349609, Time: 34.0332s, Throughput: 146.680361 im/s
Epoch 38, Iter 39, Loss: 10509.7011719, Throughput: 146.695171 im/s
Epoch 38, Train Loss: 9990.2773438, Time: 34.0299s, Throughput: 146.694542 im/s
Epoch 39, Iter 39, Loss: 9686.8173828, Throughput: 147.016034 im/s
Epoch 39, Train Loss: 9998.8574219, Time: 33.9557s, Throughput: 147.015194 im/s
Epoch 40, Iter 39, Loss: 9941.8476562, Throughput: 145.837777 im/s
Epoch 40, Train Loss: 9945.1582031, Time: 34.2300s, Throughput: 145.837036 im/s
Epoch 41, Iter 39, Loss: 10233.5019531, Throughput: 146.889552 im/s
Epoch 41, Train Loss: 9884.1640625, Time: 33.9849s, Throughput: 146.888834 im/s
Epoch 42, Iter 39, Loss: 9470.1718750, Throughput: 146.687736 im/s
Epoch 42, Train Loss: 9862.7275391, Time: 34.0316s, Throughput: 146.686998 im/s
Epoch 43, Iter 39, Loss: 9713.3398438, Throughput: 146.992355 im/s
Epoch 43, Train Loss: 9816.0126953, Time: 33.9611s, Throughput: 146.991641 im/s
Epoch 44, Iter 39, Loss: 9895.1816406, Throughput: 146.974944 im/s
Epoch 44, Train Loss: 9866.4707031, Time: 33.9651s, Throughput: 146.974187 im/s
Epoch 45, Iter 39, Loss: 10367.6181641, Throughput: 146.662072 im/s
Epoch 45, Train Loss: 9777.3681641, Time: 34.0376s, Throughput: 146.661408 im/s
Epoch 46, Iter 39, Loss: 10203.3193359, Throughput: 146.958091 im/s
Epoch 46, Train Loss: 9798.5644531, Time: 33.9690s, Throughput: 146.957490 im/s
Epoch 47, Iter 39, Loss: 9133.2724609, Throughput: 146.223869 im/s
Epoch 47, Train Loss: 9738.7744141, Time: 34.1396s, Throughput: 146.223051 im/s
Epoch 48, Iter 39, Loss: 9312.3789062, Throughput: 146.710183 im/s
Epoch 48, Train Loss: 9664.6777344, Time: 34.0264s, Throughput: 146.709428 im/s
Epoch 49, Iter 39, Loss: 9380.0273438, Throughput: 146.404383 im/s
Epoch 49, Train Loss: 9665.0390625, Time: 34.0975s, Throughput: 146.403674 im/s
Epoch 50, Iter 39, Loss: 9479.3828125, Throughput: 146.746427 im/s
Epoch 50, Train Loss: 9558.8544922, Time: 34.0180s, Throughput: 146.745810 im/s

```

***

## Appendix {#Appendix}

```
Julia Version 1.13.4
Commit c1ac32ab733 (2026-11-13 17:30 UTC)
Build Info:
  Official https://julialang.org release
Platform Info:
  OS: Linux (x86_64-linux-gnu)
  CPU: 4 × AMD EPYC 7763 64-Core Processor
  WORD_SIZE: 64
  LLVM: libLLVM-20.1.8 (ORCJIT, znver3)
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
