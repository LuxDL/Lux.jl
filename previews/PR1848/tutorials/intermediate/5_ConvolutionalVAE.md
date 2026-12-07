---
url: /previews/PR1848/tutorials/intermediate/5_ConvolutionalVAE.md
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
Epoch 1, Iter 39, Loss: 24140.1679688, Throughput: 21.128088 im/s
Epoch 1, Train Loss: 40144.5273438, Time: 236.4804s, Throughput: 21.109569 im/s
Epoch 2, Iter 39, Loss: 17776.7851562, Throughput: 89.874912 im/s
Epoch 2, Train Loss: 20602.1835938, Time: 55.5441s, Throughput: 89.874582 im/s
Epoch 3, Iter 39, Loss: 16042.8623047, Throughput: 89.894784 im/s
Epoch 3, Train Loss: 17180.6875000, Time: 55.5318s, Throughput: 89.894471 im/s
Epoch 4, Iter 39, Loss: 14648.4570312, Throughput: 90.076056 im/s
Epoch 4, Train Loss: 15652.8281250, Time: 55.4200s, Throughput: 90.075765 im/s
Epoch 5, Iter 39, Loss: 13569.2939453, Throughput: 89.834443 im/s
Epoch 5, Train Loss: 14621.0156250, Time: 55.5691s, Throughput: 89.834152 im/s
Epoch 6, Iter 39, Loss: 13522.2910156, Throughput: 89.701780 im/s
Epoch 6, Train Loss: 13889.3496094, Time: 55.6513s, Throughput: 89.701486 im/s
Epoch 7, Iter 39, Loss: 12745.0917969, Throughput: 89.830350 im/s
Epoch 7, Train Loss: 13405.1494141, Time: 55.5716s, Throughput: 89.830089 im/s
Epoch 8, Iter 39, Loss: 12625.1191406, Throughput: 89.661074 im/s
Epoch 8, Train Loss: 12918.4843750, Time: 55.6765s, Throughput: 89.660758 im/s
Epoch 9, Iter 39, Loss: 12620.8632812, Throughput: 89.733460 im/s
Epoch 9, Train Loss: 12593.8085938, Time: 55.6316s, Throughput: 89.733180 im/s
Epoch 10, Iter 39, Loss: 12781.3945312, Throughput: 89.672584 im/s
Epoch 10, Train Loss: 12414.0986328, Time: 55.6694s, Throughput: 89.672296 im/s
Epoch 11, Iter 39, Loss: 12377.0048828, Throughput: 89.629776 im/s
Epoch 11, Train Loss: 12129.1494141, Time: 55.6959s, Throughput: 89.629536 im/s
Epoch 12, Iter 39, Loss: 12176.3359375, Throughput: 90.156026 im/s
Epoch 12, Train Loss: 12038.7480469, Time: 55.3708s, Throughput: 90.155746 im/s
Epoch 13, Iter 39, Loss: 11753.6074219, Throughput: 90.381965 im/s
Epoch 13, Train Loss: 11781.6542969, Time: 55.2324s, Throughput: 90.381678 im/s
Epoch 14, Iter 39, Loss: 12116.6767578, Throughput: 90.206068 im/s
Epoch 14, Train Loss: 11608.8105469, Time: 55.3401s, Throughput: 90.205794 im/s
Epoch 15, Iter 39, Loss: 11865.7558594, Throughput: 90.019814 im/s
Epoch 15, Train Loss: 11509.0751953, Time: 55.4546s, Throughput: 90.019535 im/s
Epoch 16, Iter 39, Loss: 11861.3222656, Throughput: 89.678573 im/s
Epoch 16, Train Loss: 11466.0800781, Time: 55.6656s, Throughput: 89.678302 im/s
Epoch 17, Iter 39, Loss: 11349.7382812, Throughput: 89.856121 im/s
Epoch 17, Train Loss: 11224.3945312, Time: 55.5557s, Throughput: 89.855826 im/s
Epoch 18, Iter 39, Loss: 11048.7011719, Throughput: 89.858186 im/s
Epoch 18, Train Loss: 11169.4589844, Time: 55.5544s, Throughput: 89.857887 im/s
Epoch 19, Iter 39, Loss: 10710.6542969, Throughput: 89.825113 im/s
Epoch 19, Train Loss: 11025.4580078, Time: 55.5748s, Throughput: 89.824818 im/s
Epoch 20, Iter 39, Loss: 11086.2421875, Throughput: 90.123182 im/s
Epoch 20, Train Loss: 10985.8818359, Time: 55.3910s, Throughput: 90.122902 im/s
Epoch 21, Iter 39, Loss: 10570.0058594, Throughput: 90.190818 im/s
Epoch 21, Train Loss: 10854.9882812, Time: 55.3495s, Throughput: 90.190544 im/s
Epoch 22, Iter 39, Loss: 10911.0742188, Throughput: 90.075120 im/s
Epoch 22, Train Loss: 10817.5595703, Time: 55.4206s, Throughput: 90.074851 im/s
Epoch 23, Iter 39, Loss: 10987.9589844, Throughput: 89.898525 im/s
Epoch 23, Train Loss: 10792.4804688, Time: 55.5295s, Throughput: 89.898225 im/s
Epoch 24, Iter 39, Loss: 10919.2568359, Throughput: 90.044337 im/s
Epoch 24, Train Loss: 10755.4111328, Time: 55.4396s, Throughput: 90.044018 im/s
Epoch 25, Iter 39, Loss: 11064.6289062, Throughput: 89.756355 im/s
Epoch 25, Train Loss: 10663.7753906, Time: 55.6174s, Throughput: 89.756062 im/s
Epoch 26, Iter 39, Loss: 10371.5820312, Throughput: 89.625345 im/s
Epoch 26, Train Loss: 10603.2519531, Time: 55.6987s, Throughput: 89.625069 im/s
Epoch 27, Iter 39, Loss: 11134.8369141, Throughput: 89.730082 im/s
Epoch 27, Train Loss: 10517.3544922, Time: 55.6337s, Throughput: 89.729847 im/s
Epoch 28, Iter 39, Loss: 10811.9355469, Throughput: 90.451762 im/s
Epoch 28, Train Loss: 10524.6425781, Time: 55.1898s, Throughput: 90.451484 im/s
Epoch 29, Iter 39, Loss: 10202.9003906, Throughput: 90.184980 im/s
Epoch 29, Train Loss: 10486.0693359, Time: 55.3531s, Throughput: 90.184695 im/s
Epoch 30, Iter 39, Loss: 9826.4179688, Throughput: 90.420320 im/s
Epoch 30, Train Loss: 10341.5830078, Time: 55.2090s, Throughput: 90.420003 im/s
Epoch 31, Iter 39, Loss: 10254.9355469, Throughput: 90.123029 im/s
Epoch 31, Train Loss: 10360.2197266, Time: 55.3911s, Throughput: 90.122759 im/s
Epoch 32, Iter 39, Loss: 10461.0634766, Throughput: 88.726854 im/s
Epoch 32, Train Loss: 10346.9101562, Time: 56.2627s, Throughput: 88.726570 im/s
Epoch 33, Iter 39, Loss: 10356.5117188, Throughput: 89.457748 im/s
Epoch 33, Train Loss: 10192.5380859, Time: 55.8031s, Throughput: 89.457452 im/s
Epoch 34, Iter 39, Loss: 10311.2763672, Throughput: 89.330171 im/s
Epoch 34, Train Loss: 10164.1835938, Time: 55.8827s, Throughput: 89.329893 im/s
Epoch 35, Iter 39, Loss: 10353.5136719, Throughput: 89.952423 im/s
Epoch 35, Train Loss: 10112.4023438, Time: 55.4962s, Throughput: 89.952118 im/s
Epoch 36, Iter 39, Loss: 9820.3291016, Throughput: 89.929117 im/s
Epoch 36, Train Loss: 10155.9111328, Time: 55.5105s, Throughput: 89.928892 im/s
Epoch 37, Iter 39, Loss: 10100.2597656, Throughput: 90.098818 im/s
Epoch 37, Train Loss: 10076.1025391, Time: 55.4060s, Throughput: 90.098560 im/s
Epoch 38, Iter 39, Loss: 10067.8652344, Throughput: 89.997384 im/s
Epoch 38, Train Loss: 10097.1269531, Time: 55.4685s, Throughput: 89.997095 im/s
Epoch 39, Iter 39, Loss: 9875.8378906, Throughput: 90.239576 im/s
Epoch 39, Train Loss: 9952.7968750, Time: 55.3196s, Throughput: 90.239292 im/s
Epoch 40, Iter 39, Loss: 9858.4746094, Throughput: 89.808057 im/s
Epoch 40, Train Loss: 9997.2031250, Time: 55.5854s, Throughput: 89.807768 im/s
Epoch 41, Iter 39, Loss: 9896.3154297, Throughput: 89.766599 im/s
Epoch 41, Train Loss: 9974.0517578, Time: 55.6111s, Throughput: 89.766323 im/s
Epoch 42, Iter 39, Loss: 10179.6503906, Throughput: 89.580146 im/s
Epoch 42, Train Loss: 9838.6201172, Time: 55.7268s, Throughput: 89.579859 im/s
Epoch 43, Iter 39, Loss: 10440.9365234, Throughput: 89.834401 im/s
Epoch 43, Train Loss: 9889.6669922, Time: 55.5691s, Throughput: 89.834107 im/s
Epoch 44, Iter 39, Loss: 10047.6767578, Throughput: 89.913766 im/s
Epoch 44, Train Loss: 9775.8076172, Time: 55.5200s, Throughput: 89.913511 im/s
Epoch 45, Iter 39, Loss: 9764.2919922, Throughput: 89.960304 im/s
Epoch 45, Train Loss: 9768.1708984, Time: 55.4913s, Throughput: 89.960019 im/s
Epoch 46, Iter 39, Loss: 10017.1074219, Throughput: 89.723799 im/s
Epoch 46, Train Loss: 9761.6025391, Time: 55.6376s, Throughput: 89.723551 im/s
Epoch 47, Iter 39, Loss: 10073.1953125, Throughput: 89.688346 im/s
Epoch 47, Train Loss: 9812.5380859, Time: 55.6596s, Throughput: 89.688051 im/s
Epoch 48, Iter 39, Loss: 9471.3339844, Throughput: 89.703570 im/s
Epoch 48, Train Loss: 9774.6474609, Time: 55.6502s, Throughput: 89.703256 im/s
Epoch 49, Iter 39, Loss: 10714.6953125, Throughput: 90.048533 im/s
Epoch 49, Train Loss: 9714.2802734, Time: 55.4369s, Throughput: 90.048250 im/s
Epoch 50, Iter 39, Loss: 9871.9511719, Throughput: 90.215624 im/s
Epoch 50, Train Loss: 9661.3349609, Time: 55.3343s, Throughput: 90.215318 im/s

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
  CPU: 4 × INTEL(R) XEON(R) PLATINUM 8573C
  WORD_SIZE: 64
  LLVM: libLLVM-20.1.8 (ORCJIT, emeraldrapids)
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
