---
url: /previews/PR1882/tutorials/intermediate/5_ConvolutionalVAE.md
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
Epoch 1, Iter 39, Loss: 24677.8906250, Throughput: 24.272646 im/s
Epoch 1, Train Loss: 40138.7070312, Time: 205.8601s, Throughput: 24.249481 im/s
Epoch 2, Iter 39, Loss: 17790.0429688, Throughput: 175.111396 im/s
Epoch 2, Train Loss: 20660.4589844, Time: 28.5077s, Throughput: 175.110338 im/s
Epoch 3, Iter 39, Loss: 16354.7656250, Throughput: 175.314798 im/s
Epoch 3, Train Loss: 17049.0996094, Time: 28.4747s, Throughput: 175.313826 im/s
Epoch 4, Iter 39, Loss: 15146.8876953, Throughput: 174.961281 im/s
Epoch 4, Train Loss: 15425.6718750, Time: 28.5322s, Throughput: 174.960214 im/s
Epoch 5, Iter 39, Loss: 14813.2763672, Throughput: 174.853000 im/s
Epoch 5, Train Loss: 14531.4902344, Time: 28.5499s, Throughput: 174.851867 im/s
Epoch 6, Iter 39, Loss: 13569.8271484, Throughput: 175.227308 im/s
Epoch 6, Train Loss: 13995.4677734, Time: 28.4889s, Throughput: 175.226411 im/s
Epoch 7, Iter 39, Loss: 13071.3144531, Throughput: 174.660009 im/s
Epoch 7, Train Loss: 13287.2363281, Time: 28.5814s, Throughput: 174.658957 im/s
Epoch 8, Iter 39, Loss: 12892.8632812, Throughput: 174.723849 im/s
Epoch 8, Train Loss: 12954.8125000, Time: 28.5709s, Throughput: 174.722932 im/s
Epoch 9, Iter 39, Loss: 13069.3369141, Throughput: 174.818532 im/s
Epoch 9, Train Loss: 12602.3417969, Time: 28.5555s, Throughput: 174.817534 im/s
Epoch 10, Iter 39, Loss: 12109.8544922, Throughput: 174.913538 im/s
Epoch 10, Train Loss: 12309.1845703, Time: 28.5400s, Throughput: 174.912521 im/s
Epoch 11, Iter 39, Loss: 11824.6835938, Throughput: 175.407311 im/s
Epoch 11, Train Loss: 12087.0869141, Time: 28.4597s, Throughput: 175.406159 im/s
Epoch 12, Iter 39, Loss: 12667.9951172, Throughput: 174.782364 im/s
Epoch 12, Train Loss: 11943.0175781, Time: 28.5614s, Throughput: 174.781080 im/s
Epoch 13, Iter 39, Loss: 12467.1181641, Throughput: 174.302248 im/s
Epoch 13, Train Loss: 11739.6308594, Time: 28.6401s, Throughput: 174.301268 im/s
Epoch 14, Iter 39, Loss: 10877.7392578, Throughput: 174.491253 im/s
Epoch 14, Train Loss: 11540.2675781, Time: 28.6091s, Throughput: 174.490203 im/s
Epoch 15, Iter 39, Loss: 10697.8535156, Throughput: 174.453555 im/s
Epoch 15, Train Loss: 11546.2763672, Time: 28.6152s, Throughput: 174.452477 im/s
Epoch 16, Iter 39, Loss: 11411.1103516, Throughput: 174.065605 im/s
Epoch 16, Train Loss: 11329.8710938, Time: 28.6790s, Throughput: 174.064537 im/s
Epoch 17, Iter 39, Loss: 12483.5937500, Throughput: 173.362149 im/s
Epoch 17, Train Loss: 11160.9814453, Time: 28.7954s, Throughput: 173.361101 im/s
Epoch 18, Iter 39, Loss: 10506.3173828, Throughput: 174.576152 im/s
Epoch 18, Train Loss: 11113.4873047, Time: 28.5951s, Throughput: 174.575164 im/s
Epoch 19, Iter 39, Loss: 11209.3085938, Throughput: 175.107052 im/s
Epoch 19, Train Loss: 11038.7587891, Time: 28.5085s, Throughput: 175.105831 im/s
Epoch 20, Iter 39, Loss: 10982.5625000, Throughput: 175.033566 im/s
Epoch 20, Train Loss: 10880.7656250, Time: 28.5204s, Throughput: 175.032548 im/s
Epoch 21, Iter 39, Loss: 10357.4824219, Throughput: 174.853974 im/s
Epoch 21, Train Loss: 10871.7119141, Time: 28.5497s, Throughput: 174.853054 im/s
Epoch 22, Iter 39, Loss: 10892.5703125, Throughput: 174.652047 im/s
Epoch 22, Train Loss: 10867.3681641, Time: 28.5827s, Throughput: 174.651075 im/s
Epoch 23, Iter 39, Loss: 10994.3496094, Throughput: 174.967419 im/s
Epoch 23, Train Loss: 10670.6464844, Time: 28.5312s, Throughput: 174.966334 im/s
Epoch 24, Iter 39, Loss: 10406.1250000, Throughput: 175.161674 im/s
Epoch 24, Train Loss: 10565.9423828, Time: 28.4996s, Throughput: 175.160587 im/s
Epoch 25, Iter 39, Loss: 11613.0107422, Throughput: 174.486293 im/s
Epoch 25, Train Loss: 10557.8994141, Time: 28.6099s, Throughput: 174.485335 im/s
Epoch 26, Iter 39, Loss: 9883.7841797, Throughput: 175.102016 im/s
Epoch 26, Train Loss: 10469.9550781, Time: 28.5093s, Throughput: 175.100855 im/s
Epoch 27, Iter 39, Loss: 10197.9755859, Throughput: 174.597138 im/s
Epoch 27, Train Loss: 10478.9394531, Time: 28.5917s, Throughput: 174.595947 im/s
Epoch 28, Iter 39, Loss: 10694.5253906, Throughput: 175.184314 im/s
Epoch 28, Train Loss: 10324.4521484, Time: 28.4959s, Throughput: 175.183213 im/s
Epoch 29, Iter 39, Loss: 10170.4794922, Throughput: 174.938008 im/s
Epoch 29, Train Loss: 10372.1376953, Time: 28.5360s, Throughput: 174.937094 im/s
Epoch 30, Iter 39, Loss: 10283.5683594, Throughput: 174.762398 im/s
Epoch 30, Train Loss: 10305.6894531, Time: 28.5647s, Throughput: 174.761339 im/s
Epoch 31, Iter 39, Loss: 10364.6953125, Throughput: 174.915639 im/s
Epoch 31, Train Loss: 10249.1884766, Time: 28.5397s, Throughput: 174.914463 im/s
Epoch 32, Iter 39, Loss: 10039.6044922, Throughput: 174.723899 im/s
Epoch 32, Train Loss: 10164.9042969, Time: 28.5710s, Throughput: 174.722817 im/s
Epoch 33, Iter 39, Loss: 10227.7177734, Throughput: 174.797157 im/s
Epoch 33, Train Loss: 10157.9580078, Time: 28.5590s, Throughput: 174.795816 im/s
Epoch 34, Iter 39, Loss: 10390.3935547, Throughput: 174.173095 im/s
Epoch 34, Train Loss: 10065.2343750, Time: 28.6613s, Throughput: 174.171940 im/s
Epoch 35, Iter 39, Loss: 10233.5576172, Throughput: 175.091305 im/s
Epoch 35, Train Loss: 10057.9804688, Time: 28.5110s, Throughput: 175.090132 im/s
Epoch 36, Iter 39, Loss: 10120.2900391, Throughput: 174.082928 im/s
Epoch 36, Train Loss: 10059.6269531, Time: 28.6762s, Throughput: 174.081885 im/s
Epoch 37, Iter 39, Loss: 9259.3085938, Throughput: 174.868576 im/s
Epoch 37, Train Loss: 10035.1210938, Time: 28.5473s, Throughput: 174.867590 im/s
Epoch 38, Iter 39, Loss: 9504.7099609, Throughput: 174.930560 im/s
Epoch 38, Train Loss: 9958.9951172, Time: 28.5372s, Throughput: 174.929548 im/s
Epoch 39, Iter 39, Loss: 10703.6816406, Throughput: 175.099553 im/s
Epoch 39, Train Loss: 9936.6630859, Time: 28.5097s, Throughput: 175.098399 im/s
Epoch 40, Iter 39, Loss: 10130.9863281, Throughput: 174.644617 im/s
Epoch 40, Train Loss: 9866.7275391, Time: 28.5840s, Throughput: 174.643401 im/s
Epoch 41, Iter 39, Loss: 9733.5185547, Throughput: 175.085778 im/s
Epoch 41, Train Loss: 9799.2236328, Time: 28.5119s, Throughput: 175.084820 im/s
Epoch 42, Iter 39, Loss: 9827.2402344, Throughput: 175.069604 im/s
Epoch 42, Train Loss: 9779.0371094, Time: 28.5146s, Throughput: 175.068314 im/s
Epoch 43, Iter 39, Loss: 9858.8154297, Throughput: 174.292128 im/s
Epoch 43, Train Loss: 9733.7910156, Time: 28.6417s, Throughput: 174.291149 im/s
Epoch 44, Iter 39, Loss: 10513.7167969, Throughput: 173.797033 im/s
Epoch 44, Train Loss: 9722.5605469, Time: 28.7233s, Throughput: 173.796077 im/s
Epoch 45, Iter 39, Loss: 10411.7871094, Throughput: 173.980099 im/s
Epoch 45, Train Loss: 9735.0976562, Time: 28.6931s, Throughput: 173.979171 im/s
Epoch 46, Iter 39, Loss: 9952.4023438, Throughput: 174.114029 im/s
Epoch 46, Train Loss: 9669.0644531, Time: 28.6710s, Throughput: 174.113107 im/s
Epoch 47, Iter 39, Loss: 10350.4755859, Throughput: 174.651901 im/s
Epoch 47, Train Loss: 9627.7539062, Time: 28.5827s, Throughput: 174.650916 im/s
Epoch 48, Iter 39, Loss: 10059.6835938, Throughput: 173.844285 im/s
Epoch 48, Train Loss: 9658.5380859, Time: 28.7156s, Throughput: 173.842960 im/s
Epoch 49, Iter 39, Loss: 9688.6308594, Throughput: 173.989333 im/s
Epoch 49, Train Loss: 9596.2255859, Time: 28.6916s, Throughput: 173.988418 im/s
Epoch 50, Iter 39, Loss: 9505.6718750, Throughput: 173.977643 im/s
Epoch 50, Train Loss: 9579.0703125, Time: 28.6935s, Throughput: 173.976722 im/s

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
