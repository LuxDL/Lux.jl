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
Epoch 1, Iter 39, Loss: 24633.8261719, Throughput: 24.902346 im/s
Epoch 1, Train Loss: 40261.7812500, Time: 200.6289s, Throughput: 24.881764 im/s
Epoch 2, Iter 39, Loss: 18985.8125000, Throughput: 99.531633 im/s
Epoch 2, Train Loss: 20957.4453125, Time: 50.1551s, Throughput: 99.531321 im/s
Epoch 3, Iter 39, Loss: 16768.5546875, Throughput: 100.957666 im/s
Epoch 3, Train Loss: 17247.0468750, Time: 49.4467s, Throughput: 100.957266 im/s
Epoch 4, Iter 39, Loss: 14513.4121094, Throughput: 99.537865 im/s
Epoch 4, Train Loss: 15633.9697266, Time: 50.1520s, Throughput: 99.537472 im/s
Epoch 5, Iter 39, Loss: 14582.3867188, Throughput: 101.136034 im/s
Epoch 5, Train Loss: 14582.8779297, Time: 49.3595s, Throughput: 101.135647 im/s
Epoch 6, Iter 39, Loss: 13313.7705078, Throughput: 99.970177 im/s
Epoch 6, Train Loss: 13817.9521484, Time: 49.9351s, Throughput: 99.969835 im/s
Epoch 7, Iter 39, Loss: 13630.5390625, Throughput: 98.449556 im/s
Epoch 7, Train Loss: 13276.6347656, Time: 50.7063s, Throughput: 98.449241 im/s
Epoch 8, Iter 39, Loss: 12112.9042969, Throughput: 99.021964 im/s
Epoch 8, Train Loss: 12839.2939453, Time: 50.4132s, Throughput: 99.021589 im/s
Epoch 9, Iter 39, Loss: 12247.0878906, Throughput: 98.429263 im/s
Epoch 9, Train Loss: 12555.1757812, Time: 50.7168s, Throughput: 98.428884 im/s
Epoch 10, Iter 39, Loss: 12163.6640625, Throughput: 98.401009 im/s
Epoch 10, Train Loss: 12305.1962891, Time: 50.7314s, Throughput: 98.400664 im/s
Epoch 11, Iter 39, Loss: 12329.8017578, Throughput: 99.202521 im/s
Epoch 11, Train Loss: 12082.5468750, Time: 50.3215s, Throughput: 99.202215 im/s
Epoch 12, Iter 39, Loss: 11537.0224609, Throughput: 100.297646 im/s
Epoch 12, Train Loss: 11827.8281250, Time: 49.7720s, Throughput: 100.297310 im/s
Epoch 13, Iter 39, Loss: 11644.3867188, Throughput: 98.632696 im/s
Epoch 13, Train Loss: 11831.9521484, Time: 50.6122s, Throughput: 98.632336 im/s
Epoch 14, Iter 39, Loss: 11541.7275391, Throughput: 97.926051 im/s
Epoch 14, Train Loss: 11514.6669922, Time: 50.9774s, Throughput: 97.925711 im/s
Epoch 15, Iter 39, Loss: 11701.2089844, Throughput: 96.878255 im/s
Epoch 15, Train Loss: 11366.0966797, Time: 51.5288s, Throughput: 96.877932 im/s
Epoch 16, Iter 39, Loss: 11016.5097656, Throughput: 96.927927 im/s
Epoch 16, Train Loss: 11277.0615234, Time: 51.5023s, Throughput: 96.927616 im/s
Epoch 17, Iter 39, Loss: 10934.3125000, Throughput: 97.454320 im/s
Epoch 17, Train Loss: 11225.5136719, Time: 51.2242s, Throughput: 97.454004 im/s
Epoch 18, Iter 39, Loss: 10774.6787109, Throughput: 98.172931 im/s
Epoch 18, Train Loss: 11065.3066406, Time: 50.8492s, Throughput: 98.172566 im/s
Epoch 19, Iter 39, Loss: 11121.5664062, Throughput: 99.266348 im/s
Epoch 19, Train Loss: 10915.5830078, Time: 50.2891s, Throughput: 99.266032 im/s
Epoch 20, Iter 39, Loss: 11091.0966797, Throughput: 100.177643 im/s
Epoch 20, Train Loss: 10828.3701172, Time: 49.8316s, Throughput: 100.177331 im/s
Epoch 21, Iter 39, Loss: 10704.9677734, Throughput: 99.754564 im/s
Epoch 21, Train Loss: 10743.3242188, Time: 50.0430s, Throughput: 99.754247 im/s
Epoch 22, Iter 39, Loss: 10659.0048828, Throughput: 97.642251 im/s
Epoch 22, Train Loss: 10722.6181641, Time: 51.1256s, Throughput: 97.641943 im/s
Epoch 23, Iter 39, Loss: 11447.7089844, Throughput: 98.402902 im/s
Epoch 23, Train Loss: 10663.2998047, Time: 50.7304s, Throughput: 98.402600 im/s
Epoch 24, Iter 39, Loss: 10227.4414062, Throughput: 99.567815 im/s
Epoch 24, Train Loss: 10565.6816406, Time: 50.1369s, Throughput: 99.567466 im/s
Epoch 25, Iter 39, Loss: 10198.8535156, Throughput: 99.902184 im/s
Epoch 25, Train Loss: 10514.1728516, Time: 49.9690s, Throughput: 99.901881 im/s
Epoch 26, Iter 39, Loss: 9561.2246094, Throughput: 98.748929 im/s
Epoch 26, Train Loss: 10405.9306641, Time: 50.5526s, Throughput: 98.748618 im/s
Epoch 27, Iter 39, Loss: 10695.3359375, Throughput: 98.907508 im/s
Epoch 27, Train Loss: 10439.6816406, Time: 50.4716s, Throughput: 98.907171 im/s
Epoch 28, Iter 39, Loss: 10586.4550781, Throughput: 99.968796 im/s
Epoch 28, Train Loss: 10315.9277344, Time: 49.9357s, Throughput: 99.968486 im/s
Epoch 29, Iter 39, Loss: 9969.8945312, Throughput: 100.037494 im/s
Epoch 29, Train Loss: 10280.5380859, Time: 49.9014s, Throughput: 100.037181 im/s
Epoch 30, Iter 39, Loss: 9817.3798828, Throughput: 99.159784 im/s
Epoch 30, Train Loss: 10216.5693359, Time: 50.3432s, Throughput: 99.159455 im/s
Epoch 31, Iter 39, Loss: 9722.4316406, Throughput: 98.598804 im/s
Epoch 31, Train Loss: 10211.8759766, Time: 50.6296s, Throughput: 98.598471 im/s
Epoch 32, Iter 39, Loss: 10394.8974609, Throughput: 99.878072 im/s
Epoch 32, Train Loss: 10135.4990234, Time: 49.9811s, Throughput: 99.877724 im/s
Epoch 33, Iter 39, Loss: 10230.5957031, Throughput: 99.865024 im/s
Epoch 33, Train Loss: 10109.2431641, Time: 49.9876s, Throughput: 99.864716 im/s
Epoch 34, Iter 39, Loss: 11109.6523438, Throughput: 100.476758 im/s
Epoch 34, Train Loss: 10069.6796875, Time: 49.6833s, Throughput: 100.476397 im/s
Epoch 35, Iter 39, Loss: 10305.3027344, Throughput: 99.554373 im/s
Epoch 35, Train Loss: 10030.8593750, Time: 50.1436s, Throughput: 99.554015 im/s
Epoch 36, Iter 39, Loss: 10321.2363281, Throughput: 100.453524 im/s
Epoch 36, Train Loss: 9968.8964844, Time: 49.6948s, Throughput: 100.453176 im/s
Epoch 37, Iter 39, Loss: 10298.7451172, Throughput: 99.260150 im/s
Epoch 37, Train Loss: 10037.4541016, Time: 50.2922s, Throughput: 99.259844 im/s
Epoch 38, Iter 39, Loss: 10008.2167969, Throughput: 99.324883 im/s
Epoch 38, Train Loss: 9901.3906250, Time: 50.2595s, Throughput: 99.324599 im/s
Epoch 39, Iter 39, Loss: 10951.1171875, Throughput: 99.911553 im/s
Epoch 39, Train Loss: 9922.6367188, Time: 49.9644s, Throughput: 99.911235 im/s
Epoch 40, Iter 39, Loss: 9404.2519531, Throughput: 99.762056 im/s
Epoch 40, Train Loss: 9833.2265625, Time: 50.0392s, Throughput: 99.761761 im/s
Epoch 41, Iter 39, Loss: 10264.6894531, Throughput: 100.299000 im/s
Epoch 41, Train Loss: 9774.4042969, Time: 49.7714s, Throughput: 100.298644 im/s
Epoch 42, Iter 39, Loss: 9596.2626953, Throughput: 100.464991 im/s
Epoch 42, Train Loss: 9827.1005859, Time: 49.6891s, Throughput: 100.464655 im/s
Epoch 43, Iter 39, Loss: 9613.6308594, Throughput: 99.970646 im/s
Epoch 43, Train Loss: 9781.8203125, Time: 49.9348s, Throughput: 99.970329 im/s
Epoch 44, Iter 39, Loss: 9954.0263672, Throughput: 100.098442 im/s
Epoch 44, Train Loss: 9703.1513672, Time: 49.8711s, Throughput: 100.098099 im/s
Epoch 45, Iter 39, Loss: 9008.7685547, Throughput: 100.739665 im/s
Epoch 45, Train Loss: 9665.6982422, Time: 49.5536s, Throughput: 100.739312 im/s
Epoch 46, Iter 39, Loss: 9879.0068359, Throughput: 100.537402 im/s
Epoch 46, Train Loss: 9601.9257812, Time: 49.6533s, Throughput: 100.537053 im/s
Epoch 47, Iter 39, Loss: 8969.3349609, Throughput: 99.461365 im/s
Epoch 47, Train Loss: 9609.7763672, Time: 50.1905s, Throughput: 99.461022 im/s
Epoch 48, Iter 39, Loss: 9624.5224609, Throughput: 100.743370 im/s
Epoch 48, Train Loss: 9532.7353516, Time: 49.5518s, Throughput: 100.743010 im/s
Epoch 49, Iter 39, Loss: 10209.2021484, Throughput: 99.354114 im/s
Epoch 49, Train Loss: 9557.9433594, Time: 50.2447s, Throughput: 99.353751 im/s
Epoch 50, Iter 39, Loss: 9984.0429688, Throughput: 99.087777 im/s
Epoch 50, Train Loss: 9515.1308594, Time: 50.3798s, Throughput: 99.087427 im/s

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
