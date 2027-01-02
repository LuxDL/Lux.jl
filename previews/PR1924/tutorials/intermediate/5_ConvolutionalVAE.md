---
url: /previews/PR1924/tutorials/intermediate/5_ConvolutionalVAE.md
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
Epoch 1, Iter 39, Loss: 7148.5844727, Throughput: 33.155141 im/s
Epoch 1, Train Loss: 11085.5175781, Time: 150.8124s, Throughput: 33.100734 im/s
Epoch 2, Iter 39, Loss: 6115.8403320, Throughput: 2688.206622 im/s
Epoch 2, Train Loss: 6516.2753906, Time: 1.8572s, Throughput: 2687.914323 im/s
Epoch 3, Iter 39, Loss: 5351.3251953, Throughput: 2639.196221 im/s
Epoch 3, Train Loss: 5701.9604492, Time: 1.8917s, Throughput: 2638.898851 im/s
Epoch 4, Iter 39, Loss: 5037.8798828, Throughput: 2684.139485 im/s
Epoch 4, Train Loss: 5198.5092773, Time: 1.8600s, Throughput: 2683.862519 im/s
Epoch 5, Iter 39, Loss: 4544.3334961, Throughput: 2662.520865 im/s
Epoch 5, Train Loss: 4886.9916992, Time: 1.8751s, Throughput: 2662.222616 im/s
Epoch 6, Iter 39, Loss: 4553.4375000, Throughput: 2612.817623 im/s
Epoch 6, Train Loss: 4673.4165039, Time: 1.9108s, Throughput: 2612.548334 im/s
Epoch 7, Iter 39, Loss: 4583.7890625, Throughput: 2672.698852 im/s
Epoch 7, Train Loss: 4526.8198242, Time: 1.8680s, Throughput: 2672.423900 im/s
Epoch 8, Iter 39, Loss: 4599.8920898, Throughput: 2570.953746 im/s
Epoch 8, Train Loss: 4427.8759766, Time: 1.9419s, Throughput: 2570.679760 im/s
Epoch 9, Iter 39, Loss: 4603.7534180, Throughput: 2632.794652 im/s
Epoch 9, Train Loss: 4365.0283203, Time: 1.8963s, Throughput: 2632.539434 im/s
Epoch 10, Iter 39, Loss: 4332.0551758, Throughput: 2565.165777 im/s
Epoch 10, Train Loss: 4291.9467773, Time: 1.9463s, Throughput: 2564.915332 im/s
Epoch 11, Iter 39, Loss: 4091.9013672, Throughput: 2637.762543 im/s
Epoch 11, Train Loss: 4249.8657227, Time: 1.8927s, Throughput: 2637.484101 im/s
Epoch 12, Iter 39, Loss: 4184.8603516, Throughput: 2623.983429 im/s
Epoch 12, Train Loss: 4196.3159180, Time: 1.9027s, Throughput: 2623.673368 im/s
Epoch 13, Iter 39, Loss: 4149.3896484, Throughput: 2694.120401 im/s
Epoch 13, Train Loss: 4170.2734375, Time: 1.8531s, Throughput: 2693.835479 im/s
Epoch 14, Iter 39, Loss: 4081.0517578, Throughput: 2701.111842 im/s
Epoch 14, Train Loss: 4128.5253906, Time: 1.8483s, Throughput: 2700.823698 im/s
Epoch 15, Iter 39, Loss: 3999.5864258, Throughput: 2630.060667 im/s
Epoch 15, Train Loss: 4113.3027344, Time: 1.8983s, Throughput: 2629.777903 im/s
Epoch 16, Iter 39, Loss: 3874.9367676, Throughput: 2701.712369 im/s
Epoch 16, Train Loss: 4076.4606934, Time: 1.8479s, Throughput: 2701.439084 im/s
Epoch 17, Iter 39, Loss: 4181.8378906, Throughput: 2671.285808 im/s
Epoch 17, Train Loss: 4055.4406738, Time: 1.8690s, Throughput: 2671.005695 im/s
Epoch 18, Iter 39, Loss: 4140.8066406, Throughput: 2651.897040 im/s
Epoch 18, Train Loss: 4032.0017090, Time: 1.8826s, Throughput: 2651.630717 im/s
Epoch 19, Iter 39, Loss: 3969.0288086, Throughput: 2691.119621 im/s
Epoch 19, Train Loss: 4008.5012207, Time: 1.8552s, Throughput: 2690.839483 im/s
Epoch 20, Iter 39, Loss: 3889.1479492, Throughput: 2719.985322 im/s
Epoch 20, Train Loss: 4010.3276367, Time: 1.8355s, Throughput: 2719.686071 im/s
Epoch 21, Iter 39, Loss: 4169.2324219, Throughput: 2623.470536 im/s
Epoch 21, Train Loss: 3988.9274902, Time: 1.9030s, Throughput: 2623.164539 im/s
Epoch 22, Iter 39, Loss: 4123.2011719, Throughput: 2683.679167 im/s
Epoch 22, Train Loss: 3972.9262695, Time: 1.8603s, Throughput: 2683.402296 im/s
Epoch 23, Iter 39, Loss: 3974.1286621, Throughput: 2665.714042 im/s
Epoch 23, Train Loss: 3961.5732422, Time: 1.8729s, Throughput: 2665.423560 im/s
Epoch 24, Iter 39, Loss: 4032.2031250, Throughput: 2705.635074 im/s
Epoch 24, Train Loss: 3943.0969238, Time: 1.8452s, Throughput: 2705.375676 im/s
Epoch 25, Iter 39, Loss: 3866.5688477, Throughput: 2668.464198 im/s
Epoch 25, Train Loss: 3935.4919434, Time: 1.8709s, Throughput: 2668.195897 im/s
Epoch 26, Iter 39, Loss: 3804.3889160, Throughput: 2655.303834 im/s
Epoch 26, Train Loss: 3922.6298828, Time: 1.8802s, Throughput: 2655.036826 im/s
Epoch 27, Iter 39, Loss: 3884.7680664, Throughput: 2730.375387 im/s
Epoch 27, Train Loss: 3901.6713867, Time: 1.8285s, Throughput: 2730.067795 im/s
Epoch 28, Iter 39, Loss: 3973.8115234, Throughput: 2627.761340 im/s
Epoch 28, Train Loss: 3894.1186523, Time: 1.8999s, Throughput: 2627.499843 im/s
Epoch 29, Iter 39, Loss: 3700.0668945, Throughput: 2709.949337 im/s
Epoch 29, Train Loss: 3886.5537109, Time: 1.8423s, Throughput: 2709.672629 im/s
Epoch 30, Iter 39, Loss: 3987.1210938, Throughput: 2619.169148 im/s
Epoch 30, Train Loss: 3885.3994141, Time: 1.9062s, Throughput: 2618.869395 im/s
Epoch 31, Iter 39, Loss: 4045.6660156, Throughput: 2620.626632 im/s
Epoch 31, Train Loss: 3877.0356445, Time: 1.9051s, Throughput: 2620.358354 im/s
Epoch 32, Iter 39, Loss: 3739.7265625, Throughput: 2633.847495 im/s
Epoch 32, Train Loss: 3876.5263672, Time: 1.8955s, Throughput: 2633.562923 im/s
Epoch 33, Iter 39, Loss: 3890.1401367, Throughput: 2671.734724 im/s
Epoch 33, Train Loss: 3861.7368164, Time: 1.8687s, Throughput: 2671.436111 im/s
Epoch 34, Iter 39, Loss: 3793.4409180, Throughput: 2631.099090 im/s
Epoch 34, Train Loss: 3851.7431641, Time: 1.8975s, Throughput: 2630.835606 im/s
Epoch 35, Iter 39, Loss: 3736.5161133, Throughput: 2620.490190 im/s
Epoch 35, Train Loss: 3845.3254395, Time: 1.9052s, Throughput: 2620.221941 im/s
Epoch 36, Iter 39, Loss: 3730.7783203, Throughput: 2616.038067 im/s
Epoch 36, Train Loss: 3835.1169434, Time: 1.9084s, Throughput: 2615.774977 im/s
Epoch 37, Iter 39, Loss: 4084.2653809, Throughput: 2594.264083 im/s
Epoch 37, Train Loss: 3843.0556641, Time: 1.9244s, Throughput: 2593.989285 im/s
Epoch 38, Iter 39, Loss: 3957.3442383, Throughput: 2667.103869 im/s
Epoch 38, Train Loss: 3835.5600586, Time: 1.8719s, Throughput: 2666.790666 im/s
Epoch 39, Iter 39, Loss: 3993.5178223, Throughput: 2665.325503 im/s
Epoch 39, Train Loss: 3830.6169434, Time: 1.8731s, Throughput: 2665.052405 im/s
Epoch 40, Iter 39, Loss: 3902.7258301, Throughput: 2700.781196 im/s
Epoch 40, Train Loss: 3815.8020020, Time: 1.8486s, Throughput: 2700.488943 im/s
Epoch 41, Iter 39, Loss: 3730.6791992, Throughput: 2656.127417 im/s
Epoch 41, Train Loss: 3803.2487793, Time: 1.8796s, Throughput: 2655.840705 im/s
Epoch 42, Iter 39, Loss: 3761.1855469, Throughput: 2680.930531 im/s
Epoch 42, Train Loss: 3809.5305176, Time: 1.8622s, Throughput: 2680.648392 im/s
Epoch 43, Iter 39, Loss: 3783.4113770, Throughput: 2724.938679 im/s
Epoch 43, Train Loss: 3800.9943848, Time: 1.8322s, Throughput: 2724.661739 im/s
Epoch 44, Iter 39, Loss: 3630.6025391, Throughput: 2662.986822 im/s
Epoch 44, Train Loss: 3800.5637207, Time: 1.8748s, Throughput: 2662.712511 im/s
Epoch 45, Iter 39, Loss: 3916.3662109, Throughput: 2622.429912 im/s
Epoch 45, Train Loss: 3799.2368164, Time: 1.9038s, Throughput: 2622.153055 im/s
Epoch 46, Iter 39, Loss: 3879.6081543, Throughput: 2672.707381 im/s
Epoch 46, Train Loss: 3794.8244629, Time: 1.8680s, Throughput: 2672.387063 im/s
Epoch 47, Iter 39, Loss: 3867.1372070, Throughput: 2666.940465 im/s
Epoch 47, Train Loss: 3800.3874512, Time: 1.8720s, Throughput: 2666.632734 im/s
Epoch 48, Iter 39, Loss: 3713.5014648, Throughput: 2716.669694 im/s
Epoch 48, Train Loss: 3781.3911133, Time: 1.8378s, Throughput: 2716.334171 im/s
Epoch 49, Iter 39, Loss: 3804.4086914, Throughput: 2732.910318 im/s
Epoch 49, Train Loss: 3763.3830566, Time: 1.8268s, Throughput: 2732.623196 im/s
Epoch 50, Iter 39, Loss: 3854.1376953, Throughput: 2674.613139 im/s
Epoch 50, Train Loss: 3776.0292969, Time: 1.8666s, Throughput: 2674.348041 im/s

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
