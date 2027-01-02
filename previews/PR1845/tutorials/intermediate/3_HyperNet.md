---
url: /previews/PR1845/tutorials/intermediate/3_HyperNet.md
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
[  1/ 50]	       MNIST	Time 30.76076s	Training Accuracy: 35.35%	Test Accuracy: 37.50%
[  1/ 50]	FashionMNIST	Time 0.01778s	Training Accuracy: 32.81%	Test Accuracy: 43.75%
[  2/ 50]	       MNIST	Time 0.01769s	Training Accuracy: 41.70%	Test Accuracy: 40.62%
[  2/ 50]	FashionMNIST	Time 0.01622s	Training Accuracy: 58.20%	Test Accuracy: 65.62%
[  3/ 50]	       MNIST	Time 0.03085s	Training Accuracy: 56.05%	Test Accuracy: 43.75%
[  3/ 50]	FashionMNIST	Time 0.01442s	Training Accuracy: 68.36%	Test Accuracy: 68.75%
[  4/ 50]	       MNIST	Time 0.01553s	Training Accuracy: 66.70%	Test Accuracy: 56.25%
[  4/ 50]	FashionMNIST	Time 0.01373s	Training Accuracy: 74.22%	Test Accuracy: 65.62%
[  5/ 50]	       MNIST	Time 0.01366s	Training Accuracy: 75.78%	Test Accuracy: 56.25%
[  5/ 50]	FashionMNIST	Time 0.01954s	Training Accuracy: 78.32%	Test Accuracy: 65.62%
[  6/ 50]	       MNIST	Time 0.01441s	Training Accuracy: 80.18%	Test Accuracy: 56.25%
[  6/ 50]	FashionMNIST	Time 0.01362s	Training Accuracy: 82.71%	Test Accuracy: 68.75%
[  7/ 50]	       MNIST	Time 0.01532s	Training Accuracy: 84.96%	Test Accuracy: 56.25%
[  7/ 50]	FashionMNIST	Time 0.01470s	Training Accuracy: 84.47%	Test Accuracy: 68.75%
[  8/ 50]	       MNIST	Time 0.01754s	Training Accuracy: 89.55%	Test Accuracy: 59.38%
[  8/ 50]	FashionMNIST	Time 0.01379s	Training Accuracy: 87.21%	Test Accuracy: 75.00%
[  9/ 50]	       MNIST	Time 0.01394s	Training Accuracy: 92.29%	Test Accuracy: 71.88%
[  9/ 50]	FashionMNIST	Time 0.01576s	Training Accuracy: 91.60%	Test Accuracy: 68.75%
[ 10/ 50]	       MNIST	Time 0.01372s	Training Accuracy: 95.70%	Test Accuracy: 71.88%
[ 10/ 50]	FashionMNIST	Time 0.01849s	Training Accuracy: 92.29%	Test Accuracy: 68.75%
[ 11/ 50]	       MNIST	Time 0.01540s	Training Accuracy: 96.78%	Test Accuracy: 75.00%
[ 11/ 50]	FashionMNIST	Time 0.02095s	Training Accuracy: 92.87%	Test Accuracy: 75.00%
[ 12/ 50]	       MNIST	Time 0.01508s	Training Accuracy: 98.73%	Test Accuracy: 71.88%
[ 12/ 50]	FashionMNIST	Time 0.01553s	Training Accuracy: 95.61%	Test Accuracy: 71.88%
[ 13/ 50]	       MNIST	Time 0.01130s	Training Accuracy: 99.80%	Test Accuracy: 75.00%
[ 13/ 50]	FashionMNIST	Time 0.01601s	Training Accuracy: 95.80%	Test Accuracy: 78.12%
[ 14/ 50]	       MNIST	Time 0.02259s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 14/ 50]	FashionMNIST	Time 0.01419s	Training Accuracy: 98.73%	Test Accuracy: 78.12%
[ 15/ 50]	       MNIST	Time 0.01164s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 15/ 50]	FashionMNIST	Time 0.01299s	Training Accuracy: 99.12%	Test Accuracy: 75.00%
[ 16/ 50]	       MNIST	Time 0.01292s	Training Accuracy: 100.00%	Test Accuracy: 71.88%
[ 16/ 50]	FashionMNIST	Time 0.02101s	Training Accuracy: 99.80%	Test Accuracy: 78.12%
[ 17/ 50]	       MNIST	Time 0.01302s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 17/ 50]	FashionMNIST	Time 0.01457s	Training Accuracy: 97.36%	Test Accuracy: 75.00%
[ 18/ 50]	       MNIST	Time 0.01409s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 18/ 50]	FashionMNIST	Time 0.01913s	Training Accuracy: 99.61%	Test Accuracy: 78.12%
[ 19/ 50]	       MNIST	Time 0.02274s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 19/ 50]	FashionMNIST	Time 0.01307s	Training Accuracy: 99.71%	Test Accuracy: 78.12%
[ 20/ 50]	       MNIST	Time 0.01267s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 20/ 50]	FashionMNIST	Time 0.01497s	Training Accuracy: 99.71%	Test Accuracy: 75.00%
[ 21/ 50]	       MNIST	Time 0.01610s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 21/ 50]	FashionMNIST	Time 0.02661s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 22/ 50]	       MNIST	Time 0.01196s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 22/ 50]	FashionMNIST	Time 0.01334s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 23/ 50]	       MNIST	Time 0.01196s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 23/ 50]	FashionMNIST	Time 0.01525s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 24/ 50]	       MNIST	Time 0.02486s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 24/ 50]	FashionMNIST	Time 0.01537s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 25/ 50]	       MNIST	Time 0.01200s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 25/ 50]	FashionMNIST	Time 0.01232s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 26/ 50]	       MNIST	Time 0.01273s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 26/ 50]	FashionMNIST	Time 0.01979s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 27/ 50]	       MNIST	Time 0.01563s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 27/ 50]	FashionMNIST	Time 0.01286s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 28/ 50]	       MNIST	Time 0.01380s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 28/ 50]	FashionMNIST	Time 0.01505s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 29/ 50]	       MNIST	Time 0.02622s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 29/ 50]	FashionMNIST	Time 0.01383s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 30/ 50]	       MNIST	Time 0.01303s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 30/ 50]	FashionMNIST	Time 0.01170s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 31/ 50]	       MNIST	Time 0.01325s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 31/ 50]	FashionMNIST	Time 0.02565s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 32/ 50]	       MNIST	Time 0.01415s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 32/ 50]	FashionMNIST	Time 0.01269s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 33/ 50]	       MNIST	Time 0.01585s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 33/ 50]	FashionMNIST	Time 0.01813s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 34/ 50]	       MNIST	Time 0.02369s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 34/ 50]	FashionMNIST	Time 0.01330s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 35/ 50]	       MNIST	Time 0.01412s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 35/ 50]	FashionMNIST	Time 0.01270s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 36/ 50]	       MNIST	Time 0.01452s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 36/ 50]	FashionMNIST	Time 0.02218s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 37/ 50]	       MNIST	Time 0.01577s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 37/ 50]	FashionMNIST	Time 0.01469s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 38/ 50]	       MNIST	Time 0.01193s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 38/ 50]	FashionMNIST	Time 0.01523s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 39/ 50]	       MNIST	Time 0.02208s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 39/ 50]	FashionMNIST	Time 0.01441s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 40/ 50]	       MNIST	Time 0.01539s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 40/ 50]	FashionMNIST	Time 0.01213s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 41/ 50]	       MNIST	Time 0.01608s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 41/ 50]	FashionMNIST	Time 0.02362s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 42/ 50]	       MNIST	Time 0.01451s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 42/ 50]	FashionMNIST	Time 0.01233s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 43/ 50]	       MNIST	Time 0.01653s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 43/ 50]	FashionMNIST	Time 0.01259s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 44/ 50]	       MNIST	Time 0.02339s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 44/ 50]	FashionMNIST	Time 0.01241s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 45/ 50]	       MNIST	Time 0.01495s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 45/ 50]	FashionMNIST	Time 0.01274s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 46/ 50]	       MNIST	Time 0.01384s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 46/ 50]	FashionMNIST	Time 0.02125s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 47/ 50]	       MNIST	Time 0.01243s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 47/ 50]	FashionMNIST	Time 0.01302s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 48/ 50]	       MNIST	Time 0.01184s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 48/ 50]	FashionMNIST	Time 0.01165s	Training Accuracy: 100.00%	Test Accuracy: 75.00%
[ 49/ 50]	       MNIST	Time 0.02395s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 49/ 50]	FashionMNIST	Time 0.01162s	Training Accuracy: 100.00%	Test Accuracy: 78.12%
[ 50/ 50]	       MNIST	Time 0.01332s	Training Accuracy: 100.00%	Test Accuracy: 81.25%
[ 50/ 50]	FashionMNIST	Time 0.01219s	Training Accuracy: 100.00%	Test Accuracy: 78.12%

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
