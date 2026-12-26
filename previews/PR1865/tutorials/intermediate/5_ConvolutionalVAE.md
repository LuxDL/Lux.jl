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
Epoch 1, Iter 39, Loss: 7301.5615234, Throughput: 30.804589 im/s
Epoch 1, Train Loss: 11080.0302734, Time: 162.2946s, Throughput: 30.758883 im/s
Epoch 2, Iter 39, Loss: 5933.7890625, Throughput: 2836.168477 im/s
Epoch 2, Train Loss: 6508.0078125, Time: 1.7603s, Throughput: 2835.926851 im/s
Epoch 3, Iter 39, Loss: 5556.3862305, Throughput: 2520.538616 im/s
Epoch 3, Train Loss: 5699.6079102, Time: 1.9807s, Throughput: 2520.308337 im/s
Epoch 4, Iter 39, Loss: 4895.6303711, Throughput: 2807.617236 im/s
Epoch 4, Train Loss: 5207.9189453, Time: 1.7782s, Throughput: 2807.356736 im/s
Epoch 5, Iter 39, Loss: 4408.0268555, Throughput: 2807.308180 im/s
Epoch 5, Train Loss: 4907.7001953, Time: 1.7784s, Throughput: 2807.061662 im/s
Epoch 6, Iter 39, Loss: 4597.2099609, Throughput: 2743.580730 im/s
Epoch 6, Train Loss: 4688.0151367, Time: 1.8197s, Throughput: 2743.378705 im/s
Epoch 7, Iter 39, Loss: 4398.7509766, Throughput: 2744.496327 im/s
Epoch 7, Train Loss: 4540.9384766, Time: 1.8191s, Throughput: 2744.272945 im/s
Epoch 8, Iter 39, Loss: 4486.5068359, Throughput: 2770.169071 im/s
Epoch 8, Train Loss: 4410.7792969, Time: 1.8022s, Throughput: 2769.947720 im/s
Epoch 9, Iter 39, Loss: 4394.2587891, Throughput: 2811.044743 im/s
Epoch 9, Train Loss: 4332.8583984, Time: 1.7760s, Throughput: 2810.775683 im/s
Epoch 10, Iter 39, Loss: 4246.7246094, Throughput: 2740.223860 im/s
Epoch 10, Train Loss: 4265.3496094, Time: 1.8219s, Throughput: 2739.983245 im/s
Epoch 11, Iter 39, Loss: 4272.7397461, Throughput: 2764.133112 im/s
Epoch 11, Train Loss: 4233.0498047, Time: 1.8061s, Throughput: 2763.902144 im/s
Epoch 12, Iter 39, Loss: 4011.9641113, Throughput: 2749.469398 im/s
Epoch 12, Train Loss: 4194.4389648, Time: 1.8158s, Throughput: 2749.211996 im/s
Epoch 13, Iter 39, Loss: 4000.0625000, Throughput: 2806.864478 im/s
Epoch 13, Train Loss: 4127.1035156, Time: 1.7786s, Throughput: 2806.637225 im/s
Epoch 14, Iter 39, Loss: 4152.3935547, Throughput: 2799.632665 im/s
Epoch 14, Train Loss: 4106.5239258, Time: 1.7833s, Throughput: 2799.383002 im/s
Epoch 15, Iter 39, Loss: 3908.5288086, Throughput: 2800.674095 im/s
Epoch 15, Train Loss: 4081.1914062, Time: 1.7826s, Throughput: 2800.399152 im/s
Epoch 16, Iter 39, Loss: 3976.2944336, Throughput: 2748.754711 im/s
Epoch 16, Train Loss: 4064.4194336, Time: 1.8162s, Throughput: 2748.574654 im/s
Epoch 17, Iter 39, Loss: 3895.4697266, Throughput: 2852.194894 im/s
Epoch 17, Train Loss: 4044.1613770, Time: 1.7504s, Throughput: 2851.975003 im/s
Epoch 18, Iter 39, Loss: 4013.1801758, Throughput: 2787.129607 im/s
Epoch 18, Train Loss: 4026.2419434, Time: 1.7912s, Throughput: 2786.922601 im/s
Epoch 19, Iter 39, Loss: 4031.0668945, Throughput: 2808.437447 im/s
Epoch 19, Train Loss: 4008.1530762, Time: 1.7777s, Throughput: 2808.181315 im/s
Epoch 20, Iter 39, Loss: 4023.9538574, Throughput: 2758.841876 im/s
Epoch 20, Train Loss: 4005.9367676, Time: 1.8096s, Throughput: 2758.603796 im/s
Epoch 21, Iter 39, Loss: 3872.5908203, Throughput: 2793.389878 im/s
Epoch 21, Train Loss: 3976.9123535, Time: 1.7872s, Throughput: 2793.163311 im/s
Epoch 22, Iter 39, Loss: 3938.4355469, Throughput: 2804.400144 im/s
Epoch 22, Train Loss: 3962.1574707, Time: 1.7802s, Throughput: 2804.181176 im/s
Epoch 23, Iter 39, Loss: 4075.1264648, Throughput: 2784.489811 im/s
Epoch 23, Train Loss: 3961.6838379, Time: 1.7930s, Throughput: 2784.229143 im/s
Epoch 24, Iter 39, Loss: 4027.2062988, Throughput: 2803.514718 im/s
Epoch 24, Train Loss: 3945.4807129, Time: 1.7807s, Throughput: 2803.322912 im/s
Epoch 25, Iter 39, Loss: 3951.4443359, Throughput: 2773.379325 im/s
Epoch 25, Train Loss: 3933.7023926, Time: 1.8001s, Throughput: 2773.122202 im/s
Epoch 26, Iter 39, Loss: 3874.6457520, Throughput: 2781.129672 im/s
Epoch 26, Train Loss: 3913.9250488, Time: 1.7951s, Throughput: 2780.923557 im/s
Epoch 27, Iter 39, Loss: 3908.4484863, Throughput: 2693.512503 im/s
Epoch 27, Train Loss: 3899.2338867, Time: 1.8535s, Throughput: 2693.262699 im/s
Epoch 28, Iter 39, Loss: 3861.6816406, Throughput: 2723.516988 im/s
Epoch 28, Train Loss: 3896.3593750, Time: 1.8331s, Throughput: 2723.300197 im/s
Epoch 29, Iter 39, Loss: 4061.4758301, Throughput: 2721.566044 im/s
Epoch 29, Train Loss: 3887.7919922, Time: 1.8344s, Throughput: 2721.343550 im/s
Epoch 30, Iter 39, Loss: 3695.0703125, Throughput: 2771.788863 im/s
Epoch 30, Train Loss: 3885.8823242, Time: 1.8012s, Throughput: 2771.517727 im/s
Epoch 31, Iter 39, Loss: 3958.2929688, Throughput: 2756.536591 im/s
Epoch 31, Train Loss: 3872.9606934, Time: 1.8111s, Throughput: 2756.309794 im/s
Epoch 32, Iter 39, Loss: 3790.6403809, Throughput: 2714.031450 im/s
Epoch 32, Train Loss: 3870.3364258, Time: 1.8395s, Throughput: 2713.769033 im/s
Epoch 33, Iter 39, Loss: 3955.6625977, Throughput: 2714.828510 im/s
Epoch 33, Train Loss: 3858.9848633, Time: 1.8389s, Throughput: 2714.608524 im/s
Epoch 34, Iter 39, Loss: 3744.9555664, Throughput: 2791.365493 im/s
Epoch 34, Train Loss: 3863.2617188, Time: 1.7885s, Throughput: 2791.148556 im/s
Epoch 35, Iter 39, Loss: 3846.1264648, Throughput: 2732.022040 im/s
Epoch 35, Train Loss: 3851.7187500, Time: 1.8274s, Throughput: 2731.758984 im/s
Epoch 36, Iter 39, Loss: 3893.7124023, Throughput: 2750.952655 im/s
Epoch 36, Train Loss: 3833.3710938, Time: 1.8148s, Throughput: 2750.743399 im/s
Epoch 37, Iter 39, Loss: 3874.6381836, Throughput: 2742.212430 im/s
Epoch 37, Train Loss: 3841.3520508, Time: 1.8206s, Throughput: 2741.951717 im/s
Epoch 38, Iter 39, Loss: 3746.3947754, Throughput: 2764.595892 im/s
Epoch 38, Train Loss: 3837.4226074, Time: 1.8059s, Throughput: 2764.268134 im/s
Epoch 39, Iter 39, Loss: 3760.1323242, Throughput: 2722.710571 im/s
Epoch 39, Train Loss: 3822.8354492, Time: 1.8336s, Throughput: 2722.467004 im/s
Epoch 40, Iter 39, Loss: 3848.4599609, Throughput: 2713.412072 im/s
Epoch 40, Train Loss: 3819.5773926, Time: 1.8399s, Throughput: 2713.190910 im/s
Epoch 41, Iter 39, Loss: 3935.7561035, Throughput: 2757.293456 im/s
Epoch 41, Train Loss: 3794.7756348, Time: 1.8107s, Throughput: 2757.016435 im/s
Epoch 42, Iter 39, Loss: 3870.8776855, Throughput: 2790.259578 im/s
Epoch 42, Train Loss: 3801.4892578, Time: 1.7893s, Throughput: 2789.958421 im/s
Epoch 43, Iter 39, Loss: 3801.7622070, Throughput: 2745.858265 im/s
Epoch 43, Train Loss: 3795.1210938, Time: 1.8182s, Throughput: 2745.604419 im/s
Epoch 44, Iter 39, Loss: 3799.4169922, Throughput: 2747.269497 im/s
Epoch 44, Train Loss: 3796.5148926, Time: 1.8172s, Throughput: 2747.016831 im/s
Epoch 45, Iter 39, Loss: 3880.0986328, Throughput: 2709.332872 im/s
Epoch 45, Train Loss: 3790.4643555, Time: 1.8427s, Throughput: 2709.113776 im/s
Epoch 46, Iter 39, Loss: 3890.9355469, Throughput: 2740.541278 im/s
Epoch 46, Train Loss: 3803.8005371, Time: 1.8217s, Throughput: 2740.291641 im/s
Epoch 47, Iter 39, Loss: 3882.5761719, Throughput: 2730.348684 im/s
Epoch 47, Train Loss: 3783.0793457, Time: 1.8285s, Throughput: 2730.109444 im/s
Epoch 48, Iter 39, Loss: 3889.9094238, Throughput: 2757.298176 im/s
Epoch 48, Train Loss: 3775.4692383, Time: 1.8106s, Throughput: 2757.045478 im/s
Epoch 49, Iter 39, Loss: 3814.0092773, Throughput: 2743.591515 im/s
Epoch 49, Train Loss: 3773.7419434, Time: 1.8197s, Throughput: 2743.351746 im/s
Epoch 50, Iter 39, Loss: 3792.7897949, Throughput: 2786.441933 im/s
Epoch 50, Train Loss: 3768.0717773, Time: 1.7917s, Throughput: 2786.190168 im/s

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
