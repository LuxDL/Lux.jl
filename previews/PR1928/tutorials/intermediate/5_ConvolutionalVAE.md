---
url: /previews/PR1928/tutorials/intermediate/5_ConvolutionalVAE.md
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
Epoch 1, Iter 39, Loss: 6932.8583984, Throughput: 41.617098 im/s
Epoch 1, Train Loss: 11057.6142578, Time: 120.1394s, Throughput: 41.551728 im/s
Epoch 2, Iter 39, Loss: 6034.7177734, Throughput: 3305.471777 im/s
Epoch 2, Train Loss: 6475.4838867, Time: 1.5104s, Throughput: 3305.088795 im/s
Epoch 3, Iter 39, Loss: 5234.2094727, Throughput: 3225.762880 im/s
Epoch 3, Train Loss: 5658.7475586, Time: 1.5477s, Throughput: 3225.398145 im/s
Epoch 4, Iter 39, Loss: 4872.7114258, Throughput: 3333.573568 im/s
Epoch 4, Train Loss: 5165.7309570, Time: 1.4977s, Throughput: 3333.220130 im/s
Epoch 5, Iter 39, Loss: 4924.7202148, Throughput: 3400.653913 im/s
Epoch 5, Train Loss: 4868.9057617, Time: 1.4681s, Throughput: 3400.276168 im/s
Epoch 6, Iter 39, Loss: 4588.7548828, Throughput: 3225.193452 im/s
Epoch 6, Train Loss: 4680.3481445, Time: 1.5480s, Throughput: 3224.820899 im/s
Epoch 7, Iter 39, Loss: 4414.8750000, Throughput: 3244.879143 im/s
Epoch 7, Train Loss: 4531.6030273, Time: 1.5386s, Throughput: 3244.514598 im/s
Epoch 8, Iter 39, Loss: 4376.9848633, Throughput: 3181.684960 im/s
Epoch 8, Train Loss: 4428.1044922, Time: 1.5691s, Throughput: 3181.348009 im/s
Epoch 9, Iter 39, Loss: 4461.5859375, Throughput: 3333.876651 im/s
Epoch 9, Train Loss: 4352.9824219, Time: 1.4975s, Throughput: 3333.473791 im/s
Epoch 10, Iter 39, Loss: 4324.8251953, Throughput: 3181.608088 im/s
Epoch 10, Train Loss: 4301.5825195, Time: 1.5692s, Throughput: 3181.277437 im/s
Epoch 11, Iter 39, Loss: 4114.1835938, Throughput: 3224.616280 im/s
Epoch 11, Train Loss: 4241.8212891, Time: 1.5483s, Throughput: 3224.268686 im/s
Epoch 12, Iter 39, Loss: 4238.9101562, Throughput: 3142.636828 im/s
Epoch 12, Train Loss: 4209.9790039, Time: 1.5887s, Throughput: 3142.274614 im/s
Epoch 13, Iter 39, Loss: 4235.2211914, Throughput: 3193.242839 im/s
Epoch 13, Train Loss: 4168.9360352, Time: 1.5635s, Throughput: 3192.899541 im/s
Epoch 14, Iter 39, Loss: 4183.7817383, Throughput: 3181.125187 im/s
Epoch 14, Train Loss: 4133.5390625, Time: 1.5694s, Throughput: 3180.776757 im/s
Epoch 15, Iter 39, Loss: 3922.4074707, Throughput: 3265.239901 im/s
Epoch 15, Train Loss: 4121.6459961, Time: 1.5290s, Throughput: 3264.882985 im/s
Epoch 16, Iter 39, Loss: 4103.8857422, Throughput: 3278.548625 im/s
Epoch 16, Train Loss: 4090.7885742, Time: 1.5228s, Throughput: 3278.154406 im/s
Epoch 17, Iter 39, Loss: 3810.4206543, Throughput: 3195.270535 im/s
Epoch 17, Train Loss: 4060.1767578, Time: 1.5625s, Throughput: 3194.943376 im/s
Epoch 18, Iter 39, Loss: 4017.0424805, Throughput: 3302.861017 im/s
Epoch 18, Train Loss: 4025.1130371, Time: 1.5116s, Throughput: 3302.500518 im/s
Epoch 19, Iter 39, Loss: 4107.6669922, Throughput: 3278.223695 im/s
Epoch 19, Train Loss: 4030.0300293, Time: 1.5230s, Throughput: 3277.812621 im/s
Epoch 20, Iter 39, Loss: 4030.0141602, Throughput: 3447.844891 im/s
Epoch 20, Train Loss: 4024.2392578, Time: 1.4480s, Throughput: 3447.463401 im/s
Epoch 21, Iter 39, Loss: 4108.8125000, Throughput: 3318.624024 im/s
Epoch 21, Train Loss: 3991.6750488, Time: 1.5044s, Throughput: 3318.262179 im/s
Epoch 22, Iter 39, Loss: 4040.9270020, Throughput: 3278.300687 im/s
Epoch 22, Train Loss: 3984.8293457, Time: 1.5229s, Throughput: 3277.945529 im/s
Epoch 23, Iter 39, Loss: 4028.2617188, Throughput: 3210.318292 im/s
Epoch 23, Train Loss: 3977.6894531, Time: 1.5552s, Throughput: 3209.971805 im/s
Epoch 24, Iter 39, Loss: 3974.5766602, Throughput: 3168.298317 im/s
Epoch 24, Train Loss: 3952.9318848, Time: 1.5758s, Throughput: 3167.976658 im/s
Epoch 25, Iter 39, Loss: 4101.7734375, Throughput: 3265.118205 im/s
Epoch 25, Train Loss: 3945.1899414, Time: 1.5291s, Throughput: 3264.742480 im/s
Epoch 26, Iter 39, Loss: 4014.1494141, Throughput: 3175.053358 im/s
Epoch 26, Train Loss: 3936.5625000, Time: 1.5725s, Throughput: 3174.659565 im/s
Epoch 27, Iter 39, Loss: 3963.4870605, Throughput: 3159.167753 im/s
Epoch 27, Train Loss: 3927.9399414, Time: 1.5803s, Throughput: 3158.802195 im/s
Epoch 28, Iter 39, Loss: 3931.7158203, Throughput: 3226.050154 im/s
Epoch 28, Train Loss: 3915.1618652, Time: 1.5476s, Throughput: 3225.666967 im/s
Epoch 29, Iter 39, Loss: 3837.0300293, Throughput: 3192.481352 im/s
Epoch 29, Train Loss: 3896.0380859, Time: 1.5638s, Throughput: 3192.132378 im/s
Epoch 30, Iter 39, Loss: 3978.4633789, Throughput: 3103.871896 im/s
Epoch 30, Train Loss: 3901.2351074, Time: 1.6085s, Throughput: 3103.536043 im/s
Epoch 31, Iter 39, Loss: 3816.1152344, Throughput: 3179.152084 im/s
Epoch 31, Train Loss: 3891.7656250, Time: 1.5704s, Throughput: 3178.816152 im/s
Epoch 32, Iter 39, Loss: 4259.7695312, Throughput: 3169.862003 im/s
Epoch 32, Train Loss: 3890.7607422, Time: 1.5750s, Throughput: 3169.529471 im/s
Epoch 33, Iter 39, Loss: 3920.9050293, Throughput: 3132.691279 im/s
Epoch 33, Train Loss: 3880.0087891, Time: 1.5937s, Throughput: 3132.373060 im/s
Epoch 34, Iter 39, Loss: 3899.0654297, Throughput: 3197.319361 im/s
Epoch 34, Train Loss: 3877.3100586, Time: 1.5615s, Throughput: 3196.928325 im/s
Epoch 35, Iter 39, Loss: 3774.5869141, Throughput: 3249.572745 im/s
Epoch 35, Train Loss: 3861.9245605, Time: 1.5364s, Throughput: 3249.210674 im/s
Epoch 36, Iter 39, Loss: 3824.3276367, Throughput: 3240.626354 im/s
Epoch 36, Train Loss: 3852.1992188, Time: 1.5406s, Throughput: 3240.235184 im/s
Epoch 37, Iter 39, Loss: 3927.6318359, Throughput: 3270.969368 im/s
Epoch 37, Train Loss: 3849.1623535, Time: 1.5263s, Throughput: 3270.603024 im/s
Epoch 38, Iter 39, Loss: 4021.3984375, Throughput: 3176.758670 im/s
Epoch 38, Train Loss: 3832.9414062, Time: 1.5716s, Throughput: 3176.368792 im/s
Epoch 39, Iter 39, Loss: 3713.2724609, Throughput: 3252.138297 im/s
Epoch 39, Train Loss: 3833.4467773, Time: 1.5352s, Throughput: 3251.767574 im/s
Epoch 40, Iter 39, Loss: 3952.5832520, Throughput: 3170.085650 im/s
Epoch 40, Train Loss: 3834.6875000, Time: 1.5749s, Throughput: 3169.705086 im/s
Epoch 41, Iter 39, Loss: 3879.8793945, Throughput: 3179.798084 im/s
Epoch 41, Train Loss: 3833.3029785, Time: 1.5701s, Throughput: 3179.449463 im/s
Epoch 42, Iter 39, Loss: 3839.6386719, Throughput: 3181.092805 im/s
Epoch 42, Train Loss: 3811.2226562, Time: 1.5694s, Throughput: 3180.754530 im/s
Epoch 43, Iter 39, Loss: 3863.8554688, Throughput: 3156.453112 im/s
Epoch 43, Train Loss: 3819.0317383, Time: 1.5817s, Throughput: 3156.108163 im/s
Epoch 44, Iter 39, Loss: 3899.2021484, Throughput: 3196.672568 im/s
Epoch 44, Train Loss: 3812.9831543, Time: 1.5618s, Throughput: 3196.336826 im/s
Epoch 45, Iter 39, Loss: 3740.4736328, Throughput: 3191.813646 im/s
Epoch 45, Train Loss: 3805.0888672, Time: 1.5642s, Throughput: 3191.462385 im/s
Epoch 46, Iter 39, Loss: 3767.1347656, Throughput: 3051.292870 im/s
Epoch 46, Train Loss: 3799.4604492, Time: 1.6362s, Throughput: 3050.973633 im/s
Epoch 47, Iter 39, Loss: 3949.1335449, Throughput: 3163.249436 im/s
Epoch 47, Train Loss: 3801.6081543, Time: 1.5783s, Throughput: 3162.922590 im/s
Epoch 48, Iter 39, Loss: 3703.0065918, Throughput: 3133.924461 im/s
Epoch 48, Train Loss: 3793.3630371, Time: 1.5931s, Throughput: 3133.503288 im/s
Epoch 49, Iter 39, Loss: 3859.8383789, Throughput: 3173.224832 im/s
Epoch 49, Train Loss: 3783.9536133, Time: 1.5733s, Throughput: 3172.869958 im/s
Epoch 50, Iter 39, Loss: 3796.1098633, Throughput: 3190.955090 im/s
Epoch 50, Train Loss: 3787.8881836, Time: 1.5646s, Throughput: 3190.559289 im/s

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
