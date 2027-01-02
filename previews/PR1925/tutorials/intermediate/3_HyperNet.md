---
url: /previews/PR1925/tutorials/intermediate/3_HyperNet.md
---

# Training a HyperNetwork on MNIST and FashionMNIST {#Training-a-HyperNetwork-on-MNIST-and-FashionMNIST}

## Package Imports {#Package-Imports}

## Loading Datasets {#Loading-Datasets}

## Implement a HyperNet Layer {#Implement-a-HyperNet-Layer}

Defining functions on the CompactLuxLayer requires some understanding of how the layer is structured, as such we don't recommend doing it unless you are familiar with the internals. In this case, we simply write it to ignore the initialization of the `core_network` parameters.

## Create and Initialize the HyperNet {#Create-and-Initialize-the-HyperNet}

## Define Utility Functions {#Define-Utility-Functions}

## Training {#Training}

```
┌ Warning: Reactant unsafe_free! is not defined for OneHotArrays.OneHotMatrix{UInt32, Reactant.ConcretePJRTArray{UInt32, 1, 1}}.
└ @ ReactantExt ~/work/Lux.jl/Lux.jl/lib/MLDataDevices/ext/ReactantExt.jl:106
[  1/ 50]	       MNIST	Time 32.65528s	Training Accuracy: 35.35%	Test Accuracy: 37.50%
[  1/ 50]	FashionMNIST	Time 0.01344s	Training Accuracy: 32.81%	Test Accuracy: 43.75%
[  2/ 50]	       MNIST	Time 0.01515s	Training Accuracy: 41.70%	Test Accuracy: 40.62%
[  2/ 50]	FashionMNIST	Time 0.01889s	Training Accuracy: 58.20%	Test Accuracy: 65.62%
[  3/ 50]	       MNIST	Time 0.01707s	Training Accuracy: 56.05%	Test Accuracy: 43.75%
[  3/ 50]	FashionMNIST	Time 0.01622s	Training Accuracy: 68.36%	Test Accuracy: 68.75%
[  4/ 50]	       MNIST	Time 0.04129s	Training Accuracy: 66.70%	Test Accuracy: 56.25%
[  4/ 50]	FashionMNIST	Time 0.01062s	Training Accuracy: 74.22%	Test Accuracy: 65.62%
[  5/ 50]	       MNIST	Time 0.01239s	Training Accuracy: 75.78%	Test Accuracy: 56.25%
[  5/ 50]	FashionMNIST	Time 0.01054s	Training Accuracy: 78.32%	Test Accuracy: 65.62%
[  6/ 50]	       MNIST	Time 0.03507s	Training Accuracy: 80.08%	Test Accuracy: 56.25%
[  6/ 50]	FashionMNIST	Time 0.01037s	Training Accuracy: 82.91%	Test Accuracy: 68.75%
[  7/ 50]	       MNIST	Time 0.00975s	Training Accuracy: 85.25%	Test Accuracy: 56.25%
[  7/ 50]	FashionMNIST	Time 0.00887s	Training Accuracy: 84.38%	Test Accuracy: 68.75%
[  8/ 50]	       MNIST	Time 0.00988s	Training Accuracy: 88.87%	Test Accuracy: 59.38%
[  8/ 50]	FashionMNIST	Time 0.00987s	Training Accuracy: 87.40%	Test Accuracy: 68.75%
[  9/ 50]	       MNIST	Time 0.02480s	Training Accuracy: 91.80%	Test Accuracy: 71.88%
[  9/ 50]	FashionMNIST	Time 0.01124s	Training Accuracy: 90.62%	Test Accuracy: 68.75%
[ 10/ 50]	       MNIST	Time 0.01015s	Training Accuracy: 95.41%	Test Accuracy: 71.88%
[ 10/ 50]	FashionMNIST	Time 0.00999s	Training Accuracy: 92.68%	Test Accuracy: 71.88%
[ 11/ 50]	       MNIST	Time 0.01100s	Training Accuracy: 97.27%	Test Accuracy: 71.88%
[ 11/ 50]	FashionMNIST	Time 0.02345s	Training Accuracy: 93.46%	Test Accuracy: 75.00%
[ 12/ 50]	       MNIST	Time 0.01142s	Training Accuracy: 98.24%	Test Accuracy: 75.00%
[ 12/ 50]	FashionMNIST	Time 0.00999s	Training Accuracy: 94.92%	Test Accuracy: 71.88%
[ 13/ 50]	       MNIST	Time 0.01208s	Training Accuracy: 99.71%	Test Accuracy: 75.00%
[ 13/ 50]	FashionMNIST	Time 0.01053s	Training Accuracy: 95.41%	Test Accuracy: 71.88%
[ 14/ 50]	       MNIST	Time 0.02174s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 14/ 50]	FashionMNIST	Time 0.00975s	Training Accuracy: 97.85%	Test Accuracy: 71.88%
[ 15/ 50]	       MNIST	Time 0.00940s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 15/ 50]	FashionMNIST	Time 0.00946s	Training Accuracy: 98.83%	Test Accuracy: 75.00%
[ 16/ 50]	       MNIST	Time 0.01028s	Training Accuracy: 100.00%	Test Accuracy: 71.88%
[ 16/ 50]	FashionMNIST	Time 0.02093s	Training Accuracy: 99.32%	Test Accuracy: 78.12%
[ 17/ 50]	       MNIST	Time 0.01059s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 17/ 50]	FashionMNIST	Time 0.00909s	Training Accuracy: 97.17%	Test Accuracy: 75.00%
[ 18/ 50]	       MNIST	Time 0.00950s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 18/ 50]	FashionMNIST	Time 0.00915s	Training Accuracy: 99.32%	Test Accuracy: 75.00%
[ 19/ 50]	       MNIST	Time 0.01952s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 19/ 50]	FashionMNIST	Time 0.01116s	Training Accuracy: 99.51%	Test Accuracy: 75.00%
[ 20/ 50]	       MNIST	Time 0.00888s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 20/ 50]	FashionMNIST	Time 0.01027s	Training Accuracy: 99.80%	Test Accuracy: 75.00%
[ 21/ 50]	       MNIST	Time 0.00990s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 21/ 50]	FashionMNIST	Time 0.05294s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 22/ 50]	       MNIST	Time 0.00966s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 22/ 50]	FashionMNIST	Time 0.01027s	Training Accuracy: 99.80%	Test Accuracy: 81.25%
[ 23/ 50]	       MNIST	Time 0.01413s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 23/ 50]	FashionMNIST	Time 0.00973s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 24/ 50]	       MNIST	Time 0.01949s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 24/ 50]	FashionMNIST	Time 0.00941s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 25/ 50]	       MNIST	Time 0.00936s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 25/ 50]	FashionMNIST	Time 0.01053s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 26/ 50]	       MNIST	Time 0.01060s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 26/ 50]	FashionMNIST	Time 0.02159s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 27/ 50]	       MNIST	Time 0.00842s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 27/ 50]	FashionMNIST	Time 0.00984s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 28/ 50]	       MNIST	Time 0.01011s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 28/ 50]	FashionMNIST	Time 0.01121s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 29/ 50]	       MNIST	Time 0.02118s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 29/ 50]	FashionMNIST	Time 0.01110s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 30/ 50]	       MNIST	Time 0.01278s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 30/ 50]	FashionMNIST	Time 0.01107s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 31/ 50]	       MNIST	Time 0.01065s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 31/ 50]	FashionMNIST	Time 0.02391s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 32/ 50]	       MNIST	Time 0.00968s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 32/ 50]	FashionMNIST	Time 0.01013s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 33/ 50]	       MNIST	Time 0.01118s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 33/ 50]	FashionMNIST	Time 0.00948s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 34/ 50]	       MNIST	Time 0.01096s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 34/ 50]	FashionMNIST	Time 0.01038s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 35/ 50]	       MNIST	Time 0.01068s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 35/ 50]	FashionMNIST	Time 0.01959s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 36/ 50]	       MNIST	Time 0.00937s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 36/ 50]	FashionMNIST	Time 0.01037s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 37/ 50]	       MNIST	Time 0.01534s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 37/ 50]	FashionMNIST	Time 0.01283s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 38/ 50]	       MNIST	Time 0.02027s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 38/ 50]	FashionMNIST	Time 0.01008s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 39/ 50]	       MNIST	Time 0.00963s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 39/ 50]	FashionMNIST	Time 0.01115s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 40/ 50]	       MNIST	Time 0.01450s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 40/ 50]	FashionMNIST	Time 0.02294s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 41/ 50]	       MNIST	Time 0.01006s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 41/ 50]	FashionMNIST	Time 0.01022s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 42/ 50]	       MNIST	Time 0.01093s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 42/ 50]	FashionMNIST	Time 0.01214s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 43/ 50]	       MNIST	Time 0.02129s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 43/ 50]	FashionMNIST	Time 0.00987s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 44/ 50]	       MNIST	Time 0.00942s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 44/ 50]	FashionMNIST	Time 0.01131s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 45/ 50]	       MNIST	Time 0.01173s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 45/ 50]	FashionMNIST	Time 0.02186s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 46/ 50]	       MNIST	Time 0.01206s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 46/ 50]	FashionMNIST	Time 0.01069s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 47/ 50]	       MNIST	Time 0.01023s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 47/ 50]	FashionMNIST	Time 0.01152s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 48/ 50]	       MNIST	Time 0.02208s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 48/ 50]	FashionMNIST	Time 0.01074s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 49/ 50]	       MNIST	Time 0.01024s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 49/ 50]	FashionMNIST	Time 0.00961s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 50/ 50]	       MNIST	Time 0.01094s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 50/ 50]	FashionMNIST	Time 0.02317s	Training Accuracy: 100.00%	Test Accuracy: 78.12%

[FINAL]	       MNIST	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[FINAL]	FashionMNIST	Training Accuracy: 100.00%	Test Accuracy: 78.12%

```

## Appendix {#Appendix}

```
Julia Version 1.13.5
Commit f7631d18750 (2026-12-10 07:42 UTC)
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
