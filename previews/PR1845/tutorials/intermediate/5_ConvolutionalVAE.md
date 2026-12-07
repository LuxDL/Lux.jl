---
url: /previews/PR1845/tutorials/intermediate/5_ConvolutionalVAE.md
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
Epoch 1, Iter 39, Loss: 24218.7910156, Throughput: 22.797945 im/s
Epoch 1, Train Loss: 40077.4414062, Time: 219.1769s, Throughput: 22.776120 im/s
Epoch 2, Iter 39, Loss: 18284.7988281, Throughput: 173.520429 im/s
Epoch 2, Train Loss: 20635.2070312, Time: 28.7691s, Throughput: 173.519360 im/s
Epoch 3, Iter 39, Loss: 16496.7480469, Throughput: 172.969551 im/s
Epoch 3, Train Loss: 17095.5527344, Time: 28.8607s, Throughput: 172.968514 im/s
Epoch 4, Iter 39, Loss: 14323.8740234, Throughput: 173.352692 im/s
Epoch 4, Train Loss: 15580.2851562, Time: 28.7970s, Throughput: 173.351566 im/s
Epoch 5, Iter 39, Loss: 13893.1767578, Throughput: 173.246482 im/s
Epoch 5, Train Loss: 14616.2529297, Time: 28.8146s, Throughput: 173.245568 im/s
Epoch 6, Iter 39, Loss: 14054.3574219, Throughput: 173.680151 im/s
Epoch 6, Train Loss: 14021.9482422, Time: 28.7427s, Throughput: 173.679165 im/s
Epoch 7, Iter 39, Loss: 13195.7500000, Throughput: 174.043977 im/s
Epoch 7, Train Loss: 13450.4667969, Time: 28.6826s, Throughput: 174.042801 im/s
Epoch 8, Iter 39, Loss: 13057.0410156, Throughput: 174.509082 im/s
Epoch 8, Train Loss: 13133.7207031, Time: 28.6061s, Throughput: 174.507934 im/s
Epoch 9, Iter 39, Loss: 13005.8730469, Throughput: 175.049709 im/s
Epoch 9, Train Loss: 12770.2031250, Time: 28.5178s, Throughput: 175.048623 im/s
Epoch 10, Iter 39, Loss: 11693.6865234, Throughput: 174.532926 im/s
Epoch 10, Train Loss: 12551.6718750, Time: 28.6022s, Throughput: 174.531834 im/s
Epoch 11, Iter 39, Loss: 11626.2226562, Throughput: 174.217530 im/s
Epoch 11, Train Loss: 12254.1191406, Time: 28.6540s, Throughput: 174.216642 im/s
Epoch 12, Iter 39, Loss: 11906.6806641, Throughput: 174.150396 im/s
Epoch 12, Train Loss: 12047.8828125, Time: 28.6651s, Throughput: 174.149211 im/s
Epoch 13, Iter 39, Loss: 12239.5449219, Throughput: 173.938202 im/s
Epoch 13, Train Loss: 12003.9511719, Time: 28.7000s, Throughput: 173.937221 im/s
Epoch 14, Iter 39, Loss: 11918.9511719, Throughput: 173.789174 im/s
Epoch 14, Train Loss: 11723.9785156, Time: 28.7247s, Throughput: 173.787915 im/s
Epoch 15, Iter 39, Loss: 11911.9394531, Throughput: 173.617717 im/s
Epoch 15, Train Loss: 11601.5361328, Time: 28.7548s, Throughput: 173.605635 im/s
Epoch 16, Iter 39, Loss: 11539.8476562, Throughput: 173.267047 im/s
Epoch 16, Train Loss: 11430.7226562, Time: 28.8112s, Throughput: 173.266073 im/s
Epoch 17, Iter 39, Loss: 11565.8867188, Throughput: 173.861588 im/s
Epoch 17, Train Loss: 11454.9355469, Time: 28.7126s, Throughput: 173.860699 im/s
Epoch 18, Iter 39, Loss: 11544.5000000, Throughput: 173.881300 im/s
Epoch 18, Train Loss: 11324.1425781, Time: 28.7094s, Throughput: 173.880234 im/s
Epoch 19, Iter 39, Loss: 11513.3271484, Throughput: 174.330844 im/s
Epoch 19, Train Loss: 11198.3769531, Time: 28.6354s, Throughput: 174.329919 im/s
Epoch 20, Iter 39, Loss: 11428.2539062, Throughput: 173.876086 im/s
Epoch 20, Train Loss: 11138.2753906, Time: 28.7103s, Throughput: 173.875159 im/s
Epoch 21, Iter 39, Loss: 11275.2734375, Throughput: 174.816505 im/s
Epoch 21, Train Loss: 11055.7050781, Time: 28.5558s, Throughput: 174.815630 im/s
Epoch 22, Iter 39, Loss: 10447.6259766, Throughput: 174.415045 im/s
Epoch 22, Train Loss: 10915.6093750, Time: 28.6216s, Throughput: 174.413973 im/s
Epoch 23, Iter 39, Loss: 11241.9492188, Throughput: 174.783228 im/s
Epoch 23, Train Loss: 10896.0439453, Time: 28.5612s, Throughput: 174.782297 im/s
Epoch 24, Iter 39, Loss: 10911.2548828, Throughput: 173.310484 im/s
Epoch 24, Train Loss: 10839.1787109, Time: 28.8040s, Throughput: 173.309365 im/s
Epoch 25, Iter 39, Loss: 10378.0087891, Throughput: 174.087719 im/s
Epoch 25, Train Loss: 10702.8906250, Time: 28.6753s, Throughput: 174.086816 im/s
Epoch 26, Iter 39, Loss: 10001.0839844, Throughput: 174.093936 im/s
Epoch 26, Train Loss: 10655.8417969, Time: 28.6743s, Throughput: 174.093037 im/s
Epoch 27, Iter 39, Loss: 10750.5966797, Throughput: 173.838497 im/s
Epoch 27, Train Loss: 10577.1855469, Time: 28.7165s, Throughput: 173.837612 im/s
Epoch 28, Iter 39, Loss: 10586.6679688, Throughput: 173.988945 im/s
Epoch 28, Train Loss: 10583.4619141, Time: 28.6917s, Throughput: 173.987896 im/s
Epoch 29, Iter 39, Loss: 10708.3847656, Throughput: 173.746137 im/s
Epoch 29, Train Loss: 10467.3896484, Time: 28.7318s, Throughput: 173.744976 im/s
Epoch 30, Iter 39, Loss: 10784.4326172, Throughput: 174.578679 im/s
Epoch 30, Train Loss: 10444.5146484, Time: 28.5947s, Throughput: 174.577769 im/s
Epoch 31, Iter 39, Loss: 11415.0527344, Throughput: 174.013387 im/s
Epoch 31, Train Loss: 10444.0478516, Time: 28.6876s, Throughput: 174.012394 im/s
Epoch 32, Iter 39, Loss: 10846.6982422, Throughput: 173.321122 im/s
Epoch 32, Train Loss: 10404.4755859, Time: 28.8022s, Throughput: 173.320189 im/s
Epoch 33, Iter 39, Loss: 10161.9052734, Throughput: 173.708767 im/s
Epoch 33, Train Loss: 10254.2607422, Time: 28.7379s, Throughput: 173.707885 im/s
Epoch 34, Iter 39, Loss: 9754.4267578, Throughput: 173.696806 im/s
Epoch 34, Train Loss: 10286.1347656, Time: 28.7399s, Throughput: 173.695827 im/s
Epoch 35, Iter 39, Loss: 10330.7597656, Throughput: 174.005066 im/s
Epoch 35, Train Loss: 10182.7978516, Time: 28.6890s, Throughput: 174.004047 im/s
Epoch 36, Iter 39, Loss: 9882.9853516, Throughput: 174.025471 im/s
Epoch 36, Train Loss: 10122.3457031, Time: 28.6856s, Throughput: 174.024518 im/s
Epoch 37, Iter 39, Loss: 10194.5937500, Throughput: 173.684568 im/s
Epoch 37, Train Loss: 10091.2353516, Time: 28.7419s, Throughput: 173.683649 im/s
Epoch 38, Iter 39, Loss: 10513.3593750, Throughput: 173.693403 im/s
Epoch 38, Train Loss: 10066.3818359, Time: 28.7404s, Throughput: 173.692508 im/s
Epoch 39, Iter 39, Loss: 9662.9794922, Throughput: 174.361309 im/s
Epoch 39, Train Loss: 10080.2500000, Time: 28.6304s, Throughput: 174.360236 im/s
Epoch 40, Iter 39, Loss: 10560.5078125, Throughput: 174.047989 im/s
Epoch 40, Train Loss: 9957.7958984, Time: 28.6819s, Throughput: 174.047048 im/s
Epoch 41, Iter 39, Loss: 10589.3066406, Throughput: 173.120136 im/s
Epoch 41, Train Loss: 10026.9570312, Time: 28.8356s, Throughput: 173.119249 im/s
Epoch 42, Iter 39, Loss: 9786.1757812, Throughput: 173.538537 im/s
Epoch 42, Train Loss: 9944.8544922, Time: 28.7661s, Throughput: 173.537625 im/s
Epoch 43, Iter 39, Loss: 9781.6025391, Throughput: 173.502823 im/s
Epoch 43, Train Loss: 9918.1269531, Time: 28.7720s, Throughput: 173.501877 im/s
Epoch 44, Iter 39, Loss: 9823.1289062, Throughput: 173.593373 im/s
Epoch 44, Train Loss: 9875.3828125, Time: 28.7570s, Throughput: 173.592413 im/s
Epoch 45, Iter 39, Loss: 10014.3261719, Throughput: 173.892367 im/s
Epoch 45, Train Loss: 9811.1943359, Time: 28.7076s, Throughput: 173.891471 im/s
Epoch 46, Iter 39, Loss: 10299.0664062, Throughput: 174.261621 im/s
Epoch 46, Train Loss: 9855.9355469, Time: 28.6468s, Throughput: 174.260587 im/s
Epoch 47, Iter 39, Loss: 10156.6621094, Throughput: 174.101884 im/s
Epoch 47, Train Loss: 9847.8769531, Time: 28.6730s, Throughput: 174.100846 im/s
Epoch 48, Iter 39, Loss: 10090.9160156, Throughput: 173.599525 im/s
Epoch 48, Train Loss: 9793.3652344, Time: 28.7560s, Throughput: 173.598409 im/s
Epoch 49, Iter 39, Loss: 9616.3203125, Throughput: 174.015947 im/s
Epoch 49, Train Loss: 9804.5654297, Time: 28.6872s, Throughput: 174.014940 im/s
Epoch 50, Iter 39, Loss: 9644.0195312, Throughput: 174.767990 im/s
Epoch 50, Train Loss: 9717.9970703, Time: 28.5637s, Throughput: 174.767024 im/s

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
