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
Epoch 1, Iter 39, Loss: 7105.1386719, Throughput: 33.020319 im/s
Epoch 1, Train Loss: 11027.1396484, Time: 151.4216s, Throughput: 32.967551 im/s
Epoch 2, Iter 39, Loss: 5943.5415039, Throughput: 2745.664545 im/s
Epoch 2, Train Loss: 6487.3364258, Time: 1.8183s, Throughput: 2745.382297 im/s
Epoch 3, Iter 39, Loss: 5372.3383789, Throughput: 2750.647998 im/s
Epoch 3, Train Loss: 5667.5874023, Time: 1.8150s, Throughput: 2750.391820 im/s
Epoch 4, Iter 39, Loss: 5010.5156250, Throughput: 2739.484221 im/s
Epoch 4, Train Loss: 5171.6259766, Time: 1.8224s, Throughput: 2739.208976 im/s
Epoch 5, Iter 39, Loss: 5007.5688477, Throughput: 2872.862201 im/s
Epoch 5, Train Loss: 4839.3906250, Time: 1.7378s, Throughput: 2872.541374 im/s
Epoch 6, Iter 39, Loss: 4595.1850586, Throughput: 2740.714544 im/s
Epoch 6, Train Loss: 4641.9497070, Time: 1.8216s, Throughput: 2740.455550 im/s
Epoch 7, Iter 39, Loss: 4644.4916992, Throughput: 2813.925739 im/s
Epoch 7, Train Loss: 4495.9370117, Time: 1.7743s, Throughput: 2813.570679 im/s
Epoch 8, Iter 39, Loss: 4442.9321289, Throughput: 2768.377661 im/s
Epoch 8, Train Loss: 4401.7836914, Time: 1.8034s, Throughput: 2768.109022 im/s
Epoch 9, Iter 39, Loss: 4360.5683594, Throughput: 2795.403393 im/s
Epoch 9, Train Loss: 4318.9008789, Time: 1.7860s, Throughput: 2795.102618 im/s
Epoch 10, Iter 39, Loss: 4223.9458008, Throughput: 2737.464888 im/s
Epoch 10, Train Loss: 4261.1313477, Time: 1.8238s, Throughput: 2737.188617 im/s
Epoch 11, Iter 39, Loss: 4255.9633789, Throughput: 2782.824076 im/s
Epoch 11, Train Loss: 4229.5937500, Time: 1.7940s, Throughput: 2782.577772 im/s
Epoch 12, Iter 39, Loss: 4290.6640625, Throughput: 2810.969265 im/s
Epoch 12, Train Loss: 4196.6049805, Time: 1.7761s, Throughput: 2810.662112 im/s
Epoch 13, Iter 39, Loss: 4073.5957031, Throughput: 2720.252123 im/s
Epoch 13, Train Loss: 4139.0981445, Time: 1.8353s, Throughput: 2719.966241 im/s
Epoch 14, Iter 39, Loss: 4010.5224609, Throughput: 2754.158350 im/s
Epoch 14, Train Loss: 4103.4506836, Time: 1.8127s, Throughput: 2753.889203 im/s
Epoch 15, Iter 39, Loss: 3981.5703125, Throughput: 2702.591509 im/s
Epoch 15, Train Loss: 4086.7675781, Time: 1.8473s, Throughput: 2702.329555 im/s
Epoch 16, Iter 39, Loss: 4120.5024414, Throughput: 2760.121669 im/s
Epoch 16, Train Loss: 4061.1323242, Time: 1.8088s, Throughput: 2759.869908 im/s
Epoch 17, Iter 39, Loss: 4006.0568848, Throughput: 2737.061236 im/s
Epoch 17, Train Loss: 4037.2893066, Time: 1.8240s, Throughput: 2736.817957 im/s
Epoch 18, Iter 39, Loss: 3993.4919434, Throughput: 2806.116262 im/s
Epoch 18, Train Loss: 4016.0476074, Time: 1.7791s, Throughput: 2805.867321 im/s
Epoch 19, Iter 39, Loss: 3954.1906738, Throughput: 2784.392055 im/s
Epoch 19, Train Loss: 4010.2575684, Time: 1.7930s, Throughput: 2784.157690 im/s
Epoch 20, Iter 39, Loss: 3982.5717773, Throughput: 2831.799077 im/s
Epoch 20, Train Loss: 3984.9538574, Time: 1.7630s, Throughput: 2831.506501 im/s
Epoch 21, Iter 39, Loss: 4067.6120605, Throughput: 2789.721259 im/s
Epoch 21, Train Loss: 3960.6457520, Time: 1.7896s, Throughput: 2789.442144 im/s
Epoch 22, Iter 39, Loss: 3906.8452148, Throughput: 2742.768496 im/s
Epoch 22, Train Loss: 3951.9714355, Time: 1.8202s, Throughput: 2742.500134 im/s
Epoch 23, Iter 39, Loss: 4122.4033203, Throughput: 2804.866362 im/s
Epoch 23, Train Loss: 3938.1081543, Time: 1.7800s, Throughput: 2804.551150 im/s
Epoch 24, Iter 39, Loss: 3886.7377930, Throughput: 2783.089661 im/s
Epoch 24, Train Loss: 3927.0444336, Time: 1.7939s, Throughput: 2782.837022 im/s
Epoch 25, Iter 39, Loss: 3962.1625977, Throughput: 2813.159769 im/s
Epoch 25, Train Loss: 3938.3107910, Time: 1.7747s, Throughput: 2812.914111 im/s
Epoch 26, Iter 39, Loss: 3950.4741211, Throughput: 2765.013915 im/s
Epoch 26, Train Loss: 3924.9519043, Time: 1.8056s, Throughput: 2764.744103 im/s
Epoch 27, Iter 39, Loss: 3928.3005371, Throughput: 2806.249023 im/s
Epoch 27, Train Loss: 3892.9812012, Time: 1.7790s, Throughput: 2805.999683 im/s
Epoch 28, Iter 39, Loss: 3959.9824219, Throughput: 2794.521774 im/s
Epoch 28, Train Loss: 3898.3710938, Time: 1.7865s, Throughput: 2794.263698 im/s
Epoch 29, Iter 39, Loss: 3952.6118164, Throughput: 2817.530939 im/s
Epoch 29, Train Loss: 3881.4948730, Time: 1.7719s, Throughput: 2817.289067 im/s
Epoch 30, Iter 39, Loss: 3928.8408203, Throughput: 2790.900403 im/s
Epoch 30, Train Loss: 3874.1735840, Time: 1.7888s, Throughput: 2790.653783 im/s
Epoch 31, Iter 39, Loss: 3970.8725586, Throughput: 2763.236823 im/s
Epoch 31, Train Loss: 3870.9648438, Time: 1.8068s, Throughput: 2762.938554 im/s
Epoch 32, Iter 39, Loss: 3738.4716797, Throughput: 2805.966591 im/s
Epoch 32, Train Loss: 3852.8525391, Time: 1.7792s, Throughput: 2805.711285 im/s
Epoch 33, Iter 39, Loss: 3977.0395508, Throughput: 2757.477562 im/s
Epoch 33, Train Loss: 3857.1162109, Time: 1.8105s, Throughput: 2757.199052 im/s
Epoch 34, Iter 39, Loss: 3883.4047852, Throughput: 2807.254356 im/s
Epoch 34, Train Loss: 3858.5100098, Time: 1.7784s, Throughput: 2806.992419 im/s
Epoch 35, Iter 39, Loss: 3812.3728027, Throughput: 2752.702034 im/s
Epoch 35, Train Loss: 3832.0844727, Time: 1.8137s, Throughput: 2752.417975 im/s
Epoch 36, Iter 39, Loss: 3845.4584961, Throughput: 2780.730028 im/s
Epoch 36, Train Loss: 3826.5808105, Time: 1.7954s, Throughput: 2780.462309 im/s
Epoch 37, Iter 39, Loss: 3987.2758789, Throughput: 2763.065438 im/s
Epoch 37, Train Loss: 3847.6293945, Time: 1.8069s, Throughput: 2762.769029 im/s
Epoch 38, Iter 39, Loss: 3860.7719727, Throughput: 2749.021412 im/s
Epoch 38, Train Loss: 3817.5229492, Time: 1.8161s, Throughput: 2748.785385 im/s
Epoch 39, Iter 39, Loss: 3754.4958496, Throughput: 2784.331331 im/s
Epoch 39, Train Loss: 3811.9670410, Time: 1.7930s, Throughput: 2784.090682 im/s
Epoch 40, Iter 39, Loss: 3819.1049805, Throughput: 2802.905609 im/s
Epoch 40, Train Loss: 3805.1474609, Time: 1.7812s, Throughput: 2802.648984 im/s
Epoch 41, Iter 39, Loss: 3797.3061523, Throughput: 2792.889840 im/s
Epoch 41, Train Loss: 3797.6357422, Time: 1.7876s, Throughput: 2792.583645 im/s
Epoch 42, Iter 39, Loss: 3873.0107422, Throughput: 2717.657713 im/s
Epoch 42, Train Loss: 3795.6574707, Time: 1.8371s, Throughput: 2717.388599 im/s
Epoch 43, Iter 39, Loss: 3958.9916992, Throughput: 2824.176268 im/s
Epoch 43, Train Loss: 3797.4262695, Time: 1.7678s, Throughput: 2823.859748 im/s
Epoch 44, Iter 39, Loss: 3920.9931641, Throughput: 2754.409070 im/s
Epoch 44, Train Loss: 3785.4213867, Time: 1.8126s, Throughput: 2754.123210 im/s
Epoch 45, Iter 39, Loss: 3919.0034180, Throughput: 2766.411284 im/s
Epoch 45, Train Loss: 3787.1076660, Time: 1.8047s, Throughput: 2766.153624 im/s
Epoch 46, Iter 39, Loss: 3715.8559570, Throughput: 2749.707348 im/s
Epoch 46, Train Loss: 3782.8654785, Time: 1.8156s, Throughput: 2749.428600 im/s
Epoch 47, Iter 39, Loss: 3799.3532715, Throughput: 2844.583764 im/s
Epoch 47, Train Loss: 3778.4682617, Time: 1.7551s, Throughput: 2844.301677 im/s
Epoch 48, Iter 39, Loss: 3822.5737305, Throughput: 2801.199036 im/s
Epoch 48, Train Loss: 3760.0400391, Time: 1.7823s, Throughput: 2800.904880 im/s
Epoch 49, Iter 39, Loss: 3730.7275391, Throughput: 2753.086059 im/s
Epoch 49, Train Loss: 3768.9611816, Time: 1.8134s, Throughput: 2752.817484 im/s
Epoch 50, Iter 39, Loss: 3669.8706055, Throughput: 2800.488671 im/s
Epoch 50, Train Loss: 3781.6325684, Time: 1.7827s, Throughput: 2800.226122 im/s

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
