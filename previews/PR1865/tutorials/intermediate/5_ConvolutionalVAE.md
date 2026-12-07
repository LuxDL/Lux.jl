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
Total Trainable Parameters: 0.1493 M
Epoch 1, Iter 39, Loss: 23095.0996094, Throughput: 21.343927 im/s
Epoch 1, Train Loss: 39844.5507812, Time: 234.1380s, Throughput: 21.320763 im/s
Epoch 2, Iter 39, Loss: 18304.6835938, Throughput: 171.388921 im/s
Epoch 2, Train Loss: 20429.9453125, Time: 29.1269s, Throughput: 171.387768 im/s
Epoch 3, Iter 39, Loss: 17185.8574219, Throughput: 170.913653 im/s
Epoch 3, Train Loss: 17054.7539062, Time: 29.2079s, Throughput: 170.912764 im/s
Epoch 4, Iter 39, Loss: 14833.0195312, Throughput: 170.448119 im/s
Epoch 4, Train Loss: 15536.2753906, Time: 29.2877s, Throughput: 170.446962 im/s
Epoch 5, Iter 39, Loss: 14196.6796875, Throughput: 165.699594 im/s
Epoch 5, Train Loss: 14619.3652344, Time: 30.1270s, Throughput: 165.698527 im/s
Epoch 6, Iter 39, Loss: 13788.6503906, Throughput: 163.599659 im/s
Epoch 6, Train Loss: 14019.7021484, Time: 30.5137s, Throughput: 163.598802 im/s
Epoch 7, Iter 39, Loss: 12814.9130859, Throughput: 168.333824 im/s
Epoch 7, Train Loss: 13462.4375000, Time: 29.6555s, Throughput: 168.332961 im/s
Epoch 8, Iter 39, Loss: 14233.2929688, Throughput: 171.315609 im/s
Epoch 8, Train Loss: 13163.0644531, Time: 29.1394s, Throughput: 171.314610 im/s
Epoch 9, Iter 39, Loss: 12687.5585938, Throughput: 170.572325 im/s
Epoch 9, Train Loss: 12739.2255859, Time: 29.2663s, Throughput: 170.571369 im/s
Epoch 10, Iter 39, Loss: 12018.5507812, Throughput: 170.770063 im/s
Epoch 10, Train Loss: 12473.1669922, Time: 29.2325s, Throughput: 170.769093 im/s
Epoch 11, Iter 39, Loss: 13099.6484375, Throughput: 170.471676 im/s
Epoch 11, Train Loss: 12272.6357422, Time: 29.2837s, Throughput: 170.470518 im/s
Epoch 12, Iter 39, Loss: 11734.3144531, Throughput: 171.433558 im/s
Epoch 12, Train Loss: 12083.2753906, Time: 29.1193s, Throughput: 171.432428 im/s
Epoch 13, Iter 39, Loss: 12909.1357422, Throughput: 172.569443 im/s
Epoch 13, Train Loss: 11854.1210938, Time: 28.9277s, Throughput: 172.568441 im/s
Epoch 14, Iter 39, Loss: 11602.0000000, Throughput: 172.355021 im/s
Epoch 14, Train Loss: 11787.8144531, Time: 28.9636s, Throughput: 172.354098 im/s
Epoch 15, Iter 39, Loss: 10629.1816406, Throughput: 170.554032 im/s
Epoch 15, Train Loss: 11530.9990234, Time: 29.2695s, Throughput: 170.552988 im/s
Epoch 16, Iter 39, Loss: 10842.2460938, Throughput: 168.761131 im/s
Epoch 16, Train Loss: 11407.5917969, Time: 29.5804s, Throughput: 168.760138 im/s
Epoch 17, Iter 39, Loss: 10558.4941406, Throughput: 168.627592 im/s
Epoch 17, Train Loss: 11325.5781250, Time: 29.6039s, Throughput: 168.626601 im/s
Epoch 18, Iter 39, Loss: 10986.1230469, Throughput: 163.952367 im/s
Epoch 18, Train Loss: 11204.7314453, Time: 30.4480s, Throughput: 163.951451 im/s
Epoch 19, Iter 39, Loss: 11842.6425781, Throughput: 166.692812 im/s
Epoch 19, Train Loss: 11092.6669922, Time: 29.9475s, Throughput: 166.691961 im/s
Epoch 20, Iter 39, Loss: 11588.3750000, Throughput: 167.399340 im/s
Epoch 20, Train Loss: 11109.0820312, Time: 29.8211s, Throughput: 167.398375 im/s
Epoch 21, Iter 39, Loss: 10776.5595703, Throughput: 166.275028 im/s
Epoch 21, Train Loss: 11039.7070312, Time: 30.0227s, Throughput: 166.274125 im/s
Epoch 22, Iter 39, Loss: 11150.7470703, Throughput: 165.426373 im/s
Epoch 22, Train Loss: 10865.8681641, Time: 30.1767s, Throughput: 165.425469 im/s
Epoch 23, Iter 39, Loss: 10804.9941406, Throughput: 166.358333 im/s
Epoch 23, Train Loss: 10869.0927734, Time: 30.0077s, Throughput: 166.357257 im/s
Epoch 24, Iter 39, Loss: 10475.0820312, Throughput: 172.859315 im/s
Epoch 24, Train Loss: 10733.1103516, Time: 28.8791s, Throughput: 172.858292 im/s
Epoch 25, Iter 39, Loss: 10162.7412109, Throughput: 172.044214 im/s
Epoch 25, Train Loss: 10689.7050781, Time: 29.0160s, Throughput: 172.043189 im/s
Epoch 26, Iter 39, Loss: 10891.4052734, Throughput: 169.645753 im/s
Epoch 26, Train Loss: 10567.0214844, Time: 29.4262s, Throughput: 169.644878 im/s
Epoch 27, Iter 39, Loss: 10968.0683594, Throughput: 169.247160 im/s
Epoch 27, Train Loss: 10568.2304688, Time: 29.4955s, Throughput: 169.246179 im/s
Epoch 28, Iter 39, Loss: 10850.9257812, Throughput: 167.591970 im/s
Epoch 28, Train Loss: 10541.6035156, Time: 29.7868s, Throughput: 167.591003 im/s
Epoch 29, Iter 39, Loss: 10736.5957031, Throughput: 164.336584 im/s
Epoch 29, Train Loss: 10555.3232422, Time: 30.3769s, Throughput: 164.335593 im/s
Epoch 30, Iter 39, Loss: 10523.8730469, Throughput: 167.219968 im/s
Epoch 30, Train Loss: 10513.4511719, Time: 29.8530s, Throughput: 167.219100 im/s
Epoch 31, Iter 39, Loss: 10057.7402344, Throughput: 170.570937 im/s
Epoch 31, Train Loss: 10342.6914062, Time: 29.2666s, Throughput: 170.569951 im/s
Epoch 32, Iter 39, Loss: 9569.4404297, Throughput: 169.830688 im/s
Epoch 32, Train Loss: 10272.5273438, Time: 29.3942s, Throughput: 169.829711 im/s
Epoch 33, Iter 39, Loss: 10376.4589844, Throughput: 169.766060 im/s
Epoch 33, Train Loss: 10372.4082031, Time: 29.4053s, Throughput: 169.765158 im/s
Epoch 34, Iter 39, Loss: 10191.3369141, Throughput: 172.188126 im/s
Epoch 34, Train Loss: 10225.7490234, Time: 28.9917s, Throughput: 172.187081 im/s
Epoch 35, Iter 39, Loss: 10722.2783203, Throughput: 171.666552 im/s
Epoch 35, Train Loss: 10200.3349609, Time: 29.0798s, Throughput: 171.665478 im/s
Epoch 36, Iter 39, Loss: 10160.0185547, Throughput: 169.769431 im/s
Epoch 36, Train Loss: 10232.4414062, Time: 29.4048s, Throughput: 169.768352 im/s
Epoch 37, Iter 39, Loss: 10248.7587891, Throughput: 169.643089 im/s
Epoch 37, Train Loss: 10127.4130859, Time: 29.4267s, Throughput: 169.642086 im/s
Epoch 38, Iter 39, Loss: 10310.7148438, Throughput: 171.102906 im/s
Epoch 38, Train Loss: 10095.6035156, Time: 29.1756s, Throughput: 171.101832 im/s
Epoch 39, Iter 39, Loss: 9674.9667969, Throughput: 171.592374 im/s
Epoch 39, Train Loss: 10055.8886719, Time: 29.0924s, Throughput: 171.591401 im/s
Epoch 40, Iter 39, Loss: 10164.0888672, Throughput: 172.141713 im/s
Epoch 40, Train Loss: 9940.4775391, Time: 28.9995s, Throughput: 172.140726 im/s
Epoch 41, Iter 39, Loss: 10165.4101562, Throughput: 171.601345 im/s
Epoch 41, Train Loss: 10039.6123047, Time: 29.0908s, Throughput: 171.600418 im/s
Epoch 42, Iter 39, Loss: 10704.4394531, Throughput: 169.653289 im/s
Epoch 42, Train Loss: 9893.7294922, Time: 29.4249s, Throughput: 169.652240 im/s
Epoch 43, Iter 39, Loss: 10365.4833984, Throughput: 167.299894 im/s
Epoch 43, Train Loss: 9892.7724609, Time: 29.8388s, Throughput: 167.298785 im/s
Epoch 44, Iter 39, Loss: 10350.3232422, Throughput: 166.617853 im/s
Epoch 44, Train Loss: 9856.5205078, Time: 29.9610s, Throughput: 166.616835 im/s
Epoch 45, Iter 39, Loss: 9701.4628906, Throughput: 163.487551 im/s
Epoch 45, Train Loss: 9780.1738281, Time: 30.5346s, Throughput: 163.486711 im/s
Epoch 46, Iter 39, Loss: 10137.8134766, Throughput: 165.050256 im/s
Epoch 46, Train Loss: 9779.0732422, Time: 30.2456s, Throughput: 165.049067 im/s
Epoch 47, Iter 39, Loss: 9780.7285156, Throughput: 163.620180 im/s
Epoch 47, Train Loss: 9841.7861328, Time: 30.5099s, Throughput: 163.619247 im/s
Epoch 48, Iter 39, Loss: 10156.3466797, Throughput: 165.419564 im/s
Epoch 48, Train Loss: 9768.2861328, Time: 30.1780s, Throughput: 165.418391 im/s
Epoch 49, Iter 39, Loss: 10483.8750000, Throughput: 163.759734 im/s
Epoch 49, Train Loss: 9720.2392578, Time: 30.4839s, Throughput: 163.758510 im/s
Epoch 50, Iter 39, Loss: 10073.2656250, Throughput: 165.635630 im/s
Epoch 50, Train Loss: 9780.3701172, Time: 30.1386s, Throughput: 165.634619 im/s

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
