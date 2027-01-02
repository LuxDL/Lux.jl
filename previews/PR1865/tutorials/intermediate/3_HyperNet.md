---
url: /previews/PR1865/tutorials/intermediate/3_HyperNet.md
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
[  1/ 50]	       MNIST	Time 43.07956s	Training Accuracy: 35.35%	Test Accuracy: 37.50%
[  1/ 50]	FashionMNIST	Time 0.01677s	Training Accuracy: 32.81%	Test Accuracy: 43.75%
[  2/ 50]	       MNIST	Time 0.01942s	Training Accuracy: 41.70%	Test Accuracy: 40.62%
[  2/ 50]	FashionMNIST	Time 0.01563s	Training Accuracy: 58.20%	Test Accuracy: 65.62%
[  3/ 50]	       MNIST	Time 0.03036s	Training Accuracy: 56.05%	Test Accuracy: 43.75%
[  3/ 50]	FashionMNIST	Time 0.01599s	Training Accuracy: 68.36%	Test Accuracy: 68.75%
[  4/ 50]	       MNIST	Time 0.01529s	Training Accuracy: 66.70%	Test Accuracy: 56.25%
[  4/ 50]	FashionMNIST	Time 0.01642s	Training Accuracy: 74.22%	Test Accuracy: 65.62%
[  5/ 50]	       MNIST	Time 0.01469s	Training Accuracy: 75.78%	Test Accuracy: 56.25%
[  5/ 50]	FashionMNIST	Time 0.02341s	Training Accuracy: 78.32%	Test Accuracy: 65.62%
[  6/ 50]	       MNIST	Time 0.01445s	Training Accuracy: 80.18%	Test Accuracy: 56.25%
[  6/ 50]	FashionMNIST	Time 0.01547s	Training Accuracy: 82.71%	Test Accuracy: 68.75%
[  7/ 50]	       MNIST	Time 0.01425s	Training Accuracy: 85.45%	Test Accuracy: 56.25%
[  7/ 50]	FashionMNIST	Time 0.01608s	Training Accuracy: 84.47%	Test Accuracy: 68.75%
[  8/ 50]	       MNIST	Time 0.02550s	Training Accuracy: 88.67%	Test Accuracy: 59.38%
[  8/ 50]	FashionMNIST	Time 0.01698s	Training Accuracy: 86.72%	Test Accuracy: 71.88%
[  9/ 50]	       MNIST	Time 0.01461s	Training Accuracy: 91.99%	Test Accuracy: 71.88%
[  9/ 50]	FashionMNIST	Time 0.01568s	Training Accuracy: 91.60%	Test Accuracy: 68.75%
[ 10/ 50]	       MNIST	Time 0.01536s	Training Accuracy: 95.70%	Test Accuracy: 71.88%
[ 10/ 50]	FashionMNIST	Time 0.02623s	Training Accuracy: 91.80%	Test Accuracy: 71.88%
[ 11/ 50]	       MNIST	Time 0.01440s	Training Accuracy: 96.58%	Test Accuracy: 65.62%
[ 11/ 50]	FashionMNIST	Time 0.01452s	Training Accuracy: 92.97%	Test Accuracy: 71.88%
[ 12/ 50]	       MNIST	Time 0.01483s	Training Accuracy: 98.73%	Test Accuracy: 68.75%
[ 12/ 50]	FashionMNIST	Time 0.01517s	Training Accuracy: 95.31%	Test Accuracy: 68.75%
[ 13/ 50]	       MNIST	Time 0.02390s	Training Accuracy: 99.80%	Test Accuracy: 75.00%
[ 13/ 50]	FashionMNIST	Time 0.01505s	Training Accuracy: 94.82%	Test Accuracy: 78.12%
[ 14/ 50]	       MNIST	Time 0.01411s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 14/ 50]	FashionMNIST	Time 0.01552s	Training Accuracy: 98.24%	Test Accuracy: 75.00%
[ 15/ 50]	       MNIST	Time 0.02810s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 15/ 50]	FashionMNIST	Time 0.02712s	Training Accuracy: 98.73%	Test Accuracy: 71.88%
[ 16/ 50]	       MNIST	Time 0.01502s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 16/ 50]	FashionMNIST	Time 0.01479s	Training Accuracy: 99.61%	Test Accuracy: 81.25%
[ 17/ 50]	       MNIST	Time 0.01543s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 17/ 50]	FashionMNIST	Time 0.01399s	Training Accuracy: 96.97%	Test Accuracy: 75.00%
[ 18/ 50]	       MNIST	Time 0.02735s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 18/ 50]	FashionMNIST	Time 0.01711s	Training Accuracy: 99.61%	Test Accuracy: 75.00%
[ 19/ 50]	       MNIST	Time 0.01711s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 19/ 50]	FashionMNIST	Time 0.01464s	Training Accuracy: 99.71%	Test Accuracy: 71.88%
[ 20/ 50]	       MNIST	Time 0.01436s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 20/ 50]	FashionMNIST	Time 0.02635s	Training Accuracy: 99.71%	Test Accuracy: 75.00%
[ 21/ 50]	       MNIST	Time 0.01548s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 21/ 50]	FashionMNIST	Time 0.01667s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 22/ 50]	       MNIST	Time 0.01579s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 22/ 50]	FashionMNIST	Time 0.01647s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 23/ 50]	       MNIST	Time 0.02309s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 23/ 50]	FashionMNIST	Time 0.01567s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 24/ 50]	       MNIST	Time 0.01337s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 24/ 50]	FashionMNIST	Time 0.01501s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 25/ 50]	       MNIST	Time 0.01515s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 25/ 50]	FashionMNIST	Time 0.02418s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 26/ 50]	       MNIST	Time 0.01475s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 26/ 50]	FashionMNIST	Time 0.01489s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 27/ 50]	       MNIST	Time 0.01565s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 27/ 50]	FashionMNIST	Time 0.01823s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 28/ 50]	       MNIST	Time 0.04348s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 28/ 50]	FashionMNIST	Time 0.01554s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 29/ 50]	       MNIST	Time 0.01617s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 29/ 50]	FashionMNIST	Time 0.01415s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 30/ 50]	       MNIST	Time 0.01542s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 30/ 50]	FashionMNIST	Time 0.02424s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 31/ 50]	       MNIST	Time 0.01532s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 31/ 50]	FashionMNIST	Time 0.01473s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 32/ 50]	       MNIST	Time 0.01536s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 32/ 50]	FashionMNIST	Time 0.01468s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 33/ 50]	       MNIST	Time 0.01609s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 33/ 50]	FashionMNIST	Time 0.01510s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 34/ 50]	       MNIST	Time 0.01593s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 34/ 50]	FashionMNIST	Time 0.01553s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 35/ 50]	       MNIST	Time 0.01549s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 35/ 50]	FashionMNIST	Time 0.01481s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 36/ 50]	       MNIST	Time 0.01450s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 36/ 50]	FashionMNIST	Time 0.02517s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 37/ 50]	       MNIST	Time 0.01436s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 37/ 50]	FashionMNIST	Time 0.01525s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 38/ 50]	       MNIST	Time 0.01368s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 38/ 50]	FashionMNIST	Time 0.01396s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 39/ 50]	       MNIST	Time 0.02437s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 39/ 50]	FashionMNIST	Time 0.01866s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 40/ 50]	       MNIST	Time 0.01519s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 40/ 50]	FashionMNIST	Time 0.01652s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 41/ 50]	       MNIST	Time 0.01645s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 41/ 50]	FashionMNIST	Time 0.02701s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 42/ 50]	       MNIST	Time 0.01538s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 42/ 50]	FashionMNIST	Time 0.01532s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 43/ 50]	       MNIST	Time 0.01465s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 43/ 50]	FashionMNIST	Time 0.01450s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 44/ 50]	       MNIST	Time 0.02557s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 44/ 50]	FashionMNIST	Time 0.01791s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 45/ 50]	       MNIST	Time 0.01458s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 45/ 50]	FashionMNIST	Time 0.01368s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 46/ 50]	       MNIST	Time 0.01450s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 46/ 50]	FashionMNIST	Time 0.02413s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 47/ 50]	       MNIST	Time 0.01451s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 47/ 50]	FashionMNIST	Time 0.01521s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 48/ 50]	       MNIST	Time 0.01655s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 48/ 50]	FashionMNIST	Time 0.01483s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 49/ 50]	       MNIST	Time 0.02328s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 49/ 50]	FashionMNIST	Time 0.01644s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 50/ 50]	       MNIST	Time 0.01457s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 50/ 50]	FashionMNIST	Time 0.01553s	Training Accuracy: 100.00%	Test Accuracy: 78.12%

[FINAL]	       MNIST	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[FINAL]	FashionMNIST	Training Accuracy: 100.00%	Test Accuracy: 78.12%

```

## Appendix {#Appendix}

```
Julia Version 1.13.6
Commit e9123f2d814 (2026-12-28 16:20 UTC)
Build Info:
  Official https://julialang.org release
Platform Info:
  OS: Linux (x86_64-linux-gnu)
  CPU: 4 × AMD EPYC 7763 64-Core Processor
  WORD_SIZE: 64
  LLVM: libLLVM-20.1.8 (ORCJIT, znver3)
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
