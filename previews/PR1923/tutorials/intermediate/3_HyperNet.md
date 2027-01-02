---
url: /previews/PR1923/tutorials/intermediate/3_HyperNet.md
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
[  1/ 50]	       MNIST	Time 37.23478s	Training Accuracy: 35.35%	Test Accuracy: 37.50%
[  1/ 50]	FashionMNIST	Time 0.01519s	Training Accuracy: 32.62%	Test Accuracy: 43.75%
[  2/ 50]	       MNIST	Time 0.01375s	Training Accuracy: 41.80%	Test Accuracy: 37.50%
[  2/ 50]	FashionMNIST	Time 0.01382s	Training Accuracy: 57.62%	Test Accuracy: 65.62%
[  3/ 50]	       MNIST	Time 0.06990s	Training Accuracy: 55.76%	Test Accuracy: 46.88%
[  3/ 50]	FashionMNIST	Time 0.01233s	Training Accuracy: 67.19%	Test Accuracy: 68.75%
[  4/ 50]	       MNIST	Time 0.01310s	Training Accuracy: 66.41%	Test Accuracy: 56.25%
[  4/ 50]	FashionMNIST	Time 0.01273s	Training Accuracy: 74.51%	Test Accuracy: 65.62%
[  5/ 50]	       MNIST	Time 0.01314s	Training Accuracy: 75.78%	Test Accuracy: 53.12%
[  5/ 50]	FashionMNIST	Time 0.02375s	Training Accuracy: 78.91%	Test Accuracy: 65.62%
[  6/ 50]	       MNIST	Time 0.01390s	Training Accuracy: 80.66%	Test Accuracy: 56.25%
[  6/ 50]	FashionMNIST	Time 0.01372s	Training Accuracy: 82.52%	Test Accuracy: 68.75%
[  7/ 50]	       MNIST	Time 0.02280s	Training Accuracy: 84.96%	Test Accuracy: 59.38%
[  7/ 50]	FashionMNIST	Time 0.01435s	Training Accuracy: 84.28%	Test Accuracy: 68.75%
[  8/ 50]	       MNIST	Time 0.01402s	Training Accuracy: 89.84%	Test Accuracy: 62.50%
[  8/ 50]	FashionMNIST	Time 0.01436s	Training Accuracy: 87.01%	Test Accuracy: 68.75%
[  9/ 50]	       MNIST	Time 0.01361s	Training Accuracy: 92.29%	Test Accuracy: 68.75%
[  9/ 50]	FashionMNIST	Time 0.02301s	Training Accuracy: 91.02%	Test Accuracy: 71.88%
[ 10/ 50]	       MNIST	Time 0.01392s	Training Accuracy: 95.51%	Test Accuracy: 71.88%
[ 10/ 50]	FashionMNIST	Time 0.01505s	Training Accuracy: 91.89%	Test Accuracy: 71.88%
[ 11/ 50]	       MNIST	Time 0.01466s	Training Accuracy: 96.78%	Test Accuracy: 68.75%
[ 11/ 50]	FashionMNIST	Time 0.01381s	Training Accuracy: 93.36%	Test Accuracy: 71.88%
[ 12/ 50]	       MNIST	Time 0.02231s	Training Accuracy: 98.73%	Test Accuracy: 68.75%
[ 12/ 50]	FashionMNIST	Time 0.01299s	Training Accuracy: 95.70%	Test Accuracy: 71.88%
[ 13/ 50]	       MNIST	Time 0.01380s	Training Accuracy: 99.71%	Test Accuracy: 75.00%
[ 13/ 50]	FashionMNIST	Time 0.01805s	Training Accuracy: 95.31%	Test Accuracy: 75.00%
[ 14/ 50]	       MNIST	Time 0.01321s	Training Accuracy: 100.00%	Test Accuracy: 71.88%
[ 14/ 50]	FashionMNIST	Time 0.01168s	Training Accuracy: 98.44%	Test Accuracy: 75.00%
[ 15/ 50]	       MNIST	Time 0.01201s	Training Accuracy: 100.00%	Test Accuracy: 68.75%
[ 15/ 50]	FashionMNIST	Time 0.01216s	Training Accuracy: 99.32%	Test Accuracy: 78.12%
[ 16/ 50]	       MNIST	Time 0.02169s	Training Accuracy: 100.00%	Test Accuracy: 71.88%
[ 16/ 50]	FashionMNIST	Time 0.01599s	Training Accuracy: 99.71%	Test Accuracy: 81.25%
[ 17/ 50]	       MNIST	Time 0.01457s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 17/ 50]	FashionMNIST	Time 0.01457s	Training Accuracy: 97.17%	Test Accuracy: 78.12%
[ 18/ 50]	       MNIST	Time 0.01668s	Training Accuracy: 100.00%	Test Accuracy: 71.88%
[ 18/ 50]	FashionMNIST	Time 0.02296s	Training Accuracy: 99.71%	Test Accuracy: 75.00%
[ 19/ 50]	       MNIST	Time 0.01364s	Training Accuracy: 100.00%	Test Accuracy: 71.88%
[ 19/ 50]	FashionMNIST	Time 0.01229s	Training Accuracy: 99.71%	Test Accuracy: 75.00%
[ 20/ 50]	       MNIST	Time 0.01406s	Training Accuracy: 100.00%	Test Accuracy: 71.88%
[ 20/ 50]	FashionMNIST	Time 0.01346s	Training Accuracy: 99.80%	Test Accuracy: 78.12%
[ 21/ 50]	       MNIST	Time 0.01441s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 21/ 50]	FashionMNIST	Time 0.01318s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 22/ 50]	       MNIST	Time 0.01314s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 22/ 50]	FashionMNIST	Time 0.02262s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 23/ 50]	       MNIST	Time 0.01398s	Training Accuracy: 100.00%	Test Accuracy: 71.88%
[ 23/ 50]	FashionMNIST	Time 0.01433s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 24/ 50]	       MNIST	Time 0.01392s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 24/ 50]	FashionMNIST	Time 0.01444s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 25/ 50]	       MNIST	Time 0.02234s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 25/ 50]	FashionMNIST	Time 0.01442s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 26/ 50]	       MNIST	Time 0.01387s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 26/ 50]	FashionMNIST	Time 0.01138s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 27/ 50]	       MNIST	Time 0.01337s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 27/ 50]	FashionMNIST	Time 0.02512s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 28/ 50]	       MNIST	Time 0.01217s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 28/ 50]	FashionMNIST	Time 0.01384s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 29/ 50]	       MNIST	Time 0.02411s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 29/ 50]	FashionMNIST	Time 0.01343s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 30/ 50]	       MNIST	Time 0.01124s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 30/ 50]	FashionMNIST	Time 0.01331s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 31/ 50]	       MNIST	Time 0.01408s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 31/ 50]	FashionMNIST	Time 0.02348s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 32/ 50]	       MNIST	Time 0.01467s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 32/ 50]	FashionMNIST	Time 0.01154s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 33/ 50]	       MNIST	Time 0.01181s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 33/ 50]	FashionMNIST	Time 0.01453s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 34/ 50]	       MNIST	Time 0.02217s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 34/ 50]	FashionMNIST	Time 0.01274s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 35/ 50]	       MNIST	Time 0.01385s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 35/ 50]	FashionMNIST	Time 0.01498s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 36/ 50]	       MNIST	Time 0.01168s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 36/ 50]	FashionMNIST	Time 0.01132s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 37/ 50]	       MNIST	Time 0.01427s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 37/ 50]	FashionMNIST	Time 0.01399s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 38/ 50]	       MNIST	Time 0.02224s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 38/ 50]	FashionMNIST	Time 0.01229s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 39/ 50]	       MNIST	Time 0.01275s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 39/ 50]	FashionMNIST	Time 0.01130s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 40/ 50]	       MNIST	Time 0.01276s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 40/ 50]	FashionMNIST	Time 0.02290s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 41/ 50]	       MNIST	Time 0.01278s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 41/ 50]	FashionMNIST	Time 0.01235s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 42/ 50]	       MNIST	Time 0.01440s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 42/ 50]	FashionMNIST	Time 0.01180s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 43/ 50]	       MNIST	Time 0.01233s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 43/ 50]	FashionMNIST	Time 0.01473s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 44/ 50]	       MNIST	Time 0.01066s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 44/ 50]	FashionMNIST	Time 0.02308s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 45/ 50]	       MNIST	Time 0.01558s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 45/ 50]	FashionMNIST	Time 0.01292s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 46/ 50]	       MNIST	Time 0.01261s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 46/ 50]	FashionMNIST	Time 0.01388s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 47/ 50]	       MNIST	Time 0.03986s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 47/ 50]	FashionMNIST	Time 0.01307s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 48/ 50]	       MNIST	Time 0.01374s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 48/ 50]	FashionMNIST	Time 0.01263s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 49/ 50]	       MNIST	Time 0.01346s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 49/ 50]	FashionMNIST	Time 0.02362s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 50/ 50]	       MNIST	Time 0.01398s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 50/ 50]	FashionMNIST	Time 0.01311s	Training Accuracy: 100.00%	Test Accuracy: 75.00%

[FINAL]	       MNIST	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[FINAL]	FashionMNIST	Training Accuracy: 100.00%	Test Accuracy: 75.00%

```

## Appendix {#Appendix}

```
Julia Version 1.13.6
Commit e9123f2d814 (2026-12-28 16:20 UTC)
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
