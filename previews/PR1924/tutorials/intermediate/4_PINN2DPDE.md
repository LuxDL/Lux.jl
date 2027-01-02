---
url: /previews/PR1924/tutorials/intermediate/4_PINN2DPDE.md
---

# Training a PINN on 2D PDE {#Training-a-PINN-on-2D-PDE}

In this tutorial we will go over using a PINN to solve 2D PDEs. We will be using the system from [NeuralPDE Tutorials](https://docs.sciml.ai/NeuralPDE/stable/tutorials/gpu/). However, we will be using our custom loss function and use nested AD capabilities of Lux.jl.

This is a demonstration of Lux.jl. For serious use cases of PINNs, please refer to the package: [NeuralPDE.jl](https://github.com/SciML/NeuralPDE.jl).

## Package Imports {#Package-Imports}

## Problem Definition {#Problem-Definition}

Since Lux supports efficient nested AD upto 2nd order, we will rewrite the problem with first order derivatives, so that we can compute the gradients of the loss using 2nd order AD.

## Define the Neural Networks {#Define-the-Neural-Networks}

All the networks take 3 input variables and output a scalar value. Here, we will define a wrapper over the 3 networks, so that we can train them using [`Training.TrainState`](/api/Lux/utilities#Lux.Training.TrainState).

## Define the Loss Functions {#Define-the-Loss-Functions}

We will define a custom loss function to compute the loss using 2nd order AD. For that, first we'll need to define the derivatives of our model:

We will use the following loss function

Additionally, we need to compute the loss with respect to the boundary conditions.

## Generate the Data {#Generate-the-Data}

We will generate some random data to train the model on. We will take data on a square spatial and temporal domain $x \in \[0, 2]$, $y \in \[0, 2]$, and $t \in \[0, 2]$. Typically, you want to be smarter about the sampling process, but for the sake of simplicity, we will skip that.

## Training {#Training}

```
Iteration: [     1/ 50000] 	 Loss: 19.575366974 (19.575366974) 	 Physics Loss: 15.844472885 (15.844472885) 	 Data Loss: 2.297609568 (2.297609568) 	 BC Loss: 1.433284163 (1.433284163)
Iteration: [  1001/ 50000] 	 Loss: 0.025148276 (0.019106077) 	 Physics Loss: 0.003428092 (0.000862863) 	 Data Loss: 0.009048490 (0.007053738) 	 BC Loss: 0.012671693 (0.011189474)
Iteration: [  2001/ 50000] 	 Loss: 0.021117318 (0.017542740) 	 Physics Loss: 0.000905018 (0.001242500) 	 Data Loss: 0.008763543 (0.005630508) 	 BC Loss: 0.011448757 (0.010669732)
Iteration: [  3001/ 50000] 	 Loss: 0.008555483 (0.010197170) 	 Physics Loss: 0.001972696 (0.001689511) 	 Data Loss: 0.002368481 (0.002719692) 	 BC Loss: 0.004214307 (0.005787966)
Iteration: [  4001/ 50000] 	 Loss: 0.006072182 (0.005380661) 	 Physics Loss: 0.003486669 (0.002218245) 	 Data Loss: 0.000967413 (0.001407740) 	 BC Loss: 0.001618100 (0.001754677)
Iteration: [  5001/ 50000] 	 Loss: 0.008616874 (0.007206521) 	 Physics Loss: 0.003514723 (0.002858887) 	 Data Loss: 0.002132422 (0.001567828) 	 BC Loss: 0.002969729 (0.002779806)
Iteration: [  6001/ 50000] 	 Loss: 0.000957837 (0.001163225) 	 Physics Loss: 0.000243303 (0.000295285) 	 Data Loss: 0.000533937 (0.000659711) 	 BC Loss: 0.000180597 (0.000208230)
Iteration: [  7001/ 50000] 	 Loss: 0.000703386 (0.000939127) 	 Physics Loss: 0.000262342 (0.000367633) 	 Data Loss: 0.000289743 (0.000464106) 	 BC Loss: 0.000151302 (0.000107388)
Iteration: [  8001/ 50000] 	 Loss: 0.000405607 (0.000732700) 	 Physics Loss: 0.000133809 (0.000293588) 	 Data Loss: 0.000203801 (0.000351066) 	 BC Loss: 0.000067997 (0.000088047)
Iteration: [  9001/ 50000] 	 Loss: 0.000474520 (0.000634458) 	 Physics Loss: 0.000249289 (0.000250849) 	 Data Loss: 0.000166131 (0.000314989) 	 BC Loss: 0.000059100 (0.000068619)
Iteration: [ 10001/ 50000] 	 Loss: 0.000661251 (0.000737905) 	 Physics Loss: 0.000351033 (0.000383716) 	 Data Loss: 0.000236849 (0.000283683) 	 BC Loss: 0.000073369 (0.000070506)
Iteration: [ 11001/ 50000] 	 Loss: 0.000390803 (0.000328851) 	 Physics Loss: 0.000055386 (0.000055381) 	 Data Loss: 0.000307521 (0.000240085) 	 BC Loss: 0.000027895 (0.000033384)
Iteration: [ 12001/ 50000] 	 Loss: 0.000261743 (0.000334979) 	 Physics Loss: 0.000054526 (0.000060114) 	 Data Loss: 0.000167240 (0.000241700) 	 BC Loss: 0.000039977 (0.000033165)
Iteration: [ 13001/ 50000] 	 Loss: 0.000237221 (0.000313533) 	 Physics Loss: 0.000039461 (0.000052515) 	 Data Loss: 0.000170957 (0.000228960) 	 BC Loss: 0.000026803 (0.000032058)
Iteration: [ 14001/ 50000] 	 Loss: 0.000263457 (0.000322707) 	 Physics Loss: 0.000053779 (0.000057258) 	 Data Loss: 0.000179363 (0.000235663) 	 BC Loss: 0.000030315 (0.000029786)
Iteration: [ 15001/ 50000] 	 Loss: 0.000227889 (0.000308592) 	 Physics Loss: 0.000043714 (0.000053417) 	 Data Loss: 0.000153047 (0.000226801) 	 BC Loss: 0.000031128 (0.000028373)
Iteration: [ 16001/ 50000] 	 Loss: 0.000303633 (0.000283470) 	 Physics Loss: 0.000050324 (0.000049497) 	 Data Loss: 0.000225925 (0.000206323) 	 BC Loss: 0.000027384 (0.000027650)
Iteration: [ 17001/ 50000] 	 Loss: 0.000362009 (0.000276655) 	 Physics Loss: 0.000059492 (0.000046903) 	 Data Loss: 0.000265454 (0.000203490) 	 BC Loss: 0.000037063 (0.000026261)
Iteration: [ 18001/ 50000] 	 Loss: 0.000292608 (0.000278691) 	 Physics Loss: 0.000058429 (0.000055513) 	 Data Loss: 0.000214893 (0.000196133) 	 BC Loss: 0.000019286 (0.000027045)
Iteration: [ 19001/ 50000] 	 Loss: 0.000293470 (0.000267471) 	 Physics Loss: 0.000053855 (0.000052934) 	 Data Loss: 0.000211188 (0.000187889) 	 BC Loss: 0.000028427 (0.000026648)
Iteration: [ 20001/ 50000] 	 Loss: 0.000256466 (0.000260736) 	 Physics Loss: 0.000043838 (0.000048229) 	 Data Loss: 0.000192189 (0.000186312) 	 BC Loss: 0.000020439 (0.000026195)
Iteration: [ 21001/ 50000] 	 Loss: 0.000338583 (0.000262330) 	 Physics Loss: 0.000067300 (0.000053255) 	 Data Loss: 0.000249706 (0.000184416) 	 BC Loss: 0.000021577 (0.000024659)
Iteration: [ 22001/ 50000] 	 Loss: 0.000339037 (0.000269896) 	 Physics Loss: 0.000093070 (0.000061721) 	 Data Loss: 0.000220507 (0.000183919) 	 BC Loss: 0.000025460 (0.000024257)
Iteration: [ 23001/ 50000] 	 Loss: 0.000232653 (0.000232917) 	 Physics Loss: 0.000024789 (0.000036530) 	 Data Loss: 0.000186917 (0.000172909) 	 BC Loss: 0.000020948 (0.000023479)
Iteration: [ 24001/ 50000] 	 Loss: 0.000267876 (0.000229546) 	 Physics Loss: 0.000035674 (0.000035564) 	 Data Loss: 0.000206042 (0.000170932) 	 BC Loss: 0.000026160 (0.000023050)
Iteration: [ 25001/ 50000] 	 Loss: 0.000280650 (0.000225378) 	 Physics Loss: 0.000050443 (0.000042577) 	 Data Loss: 0.000202174 (0.000160666) 	 BC Loss: 0.000028033 (0.000022135)
Iteration: [ 26001/ 50000] 	 Loss: 0.000184614 (0.000233662) 	 Physics Loss: 0.000024796 (0.000039680) 	 Data Loss: 0.000140018 (0.000171871) 	 BC Loss: 0.000019800 (0.000022111)
Iteration: [ 27001/ 50000] 	 Loss: 0.000205192 (0.000218997) 	 Physics Loss: 0.000037766 (0.000038122) 	 Data Loss: 0.000150366 (0.000159801) 	 BC Loss: 0.000017060 (0.000021074)
Iteration: [ 28001/ 50000] 	 Loss: 0.000203026 (0.000218104) 	 Physics Loss: 0.000030134 (0.000034461) 	 Data Loss: 0.000156082 (0.000161949) 	 BC Loss: 0.000016810 (0.000021694)
Iteration: [ 29001/ 50000] 	 Loss: 0.000243192 (0.000217361) 	 Physics Loss: 0.000039499 (0.000034379) 	 Data Loss: 0.000187389 (0.000162229) 	 BC Loss: 0.000016304 (0.000020752)
Iteration: [ 30001/ 50000] 	 Loss: 0.000197665 (0.000199120) 	 Physics Loss: 0.000034120 (0.000027537) 	 Data Loss: 0.000148257 (0.000150468) 	 BC Loss: 0.000015288 (0.000021115)
Iteration: [ 31001/ 50000] 	 Loss: 0.000176578 (0.000206602) 	 Physics Loss: 0.000030755 (0.000027054) 	 Data Loss: 0.000128774 (0.000159860) 	 BC Loss: 0.000017049 (0.000019688)
Iteration: [ 32001/ 50000] 	 Loss: 0.000197445 (0.000210871) 	 Physics Loss: 0.000022141 (0.000032034) 	 Data Loss: 0.000155139 (0.000155882) 	 BC Loss: 0.000020166 (0.000022956)
Iteration: [ 33001/ 50000] 	 Loss: 0.000238902 (0.000201804) 	 Physics Loss: 0.000035837 (0.000028541) 	 Data Loss: 0.000185083 (0.000153600) 	 BC Loss: 0.000017982 (0.000019664)
Iteration: [ 34001/ 50000] 	 Loss: 0.000173185 (0.000209561) 	 Physics Loss: 0.000027357 (0.000034773) 	 Data Loss: 0.000131095 (0.000154581) 	 BC Loss: 0.000014732 (0.000020208)
Iteration: [ 35001/ 50000] 	 Loss: 0.000186365 (0.000195387) 	 Physics Loss: 0.000022253 (0.000027022) 	 Data Loss: 0.000141791 (0.000145653) 	 BC Loss: 0.000022321 (0.000022713)
Iteration: [ 36001/ 50000] 	 Loss: 0.000176144 (0.000215074) 	 Physics Loss: 0.000030963 (0.000043881) 	 Data Loss: 0.000127314 (0.000150593) 	 BC Loss: 0.000017866 (0.000020601)
Iteration: [ 37001/ 50000] 	 Loss: 0.000199643 (0.000201535) 	 Physics Loss: 0.000026501 (0.000024166) 	 Data Loss: 0.000156282 (0.000156585) 	 BC Loss: 0.000016860 (0.000020784)
Iteration: [ 38001/ 50000] 	 Loss: 0.000166938 (0.000201251) 	 Physics Loss: 0.000016581 (0.000029231) 	 Data Loss: 0.000134128 (0.000152279) 	 BC Loss: 0.000016228 (0.000019741)
Iteration: [ 39001/ 50000] 	 Loss: 0.000201972 (0.000193635) 	 Physics Loss: 0.000033071 (0.000024761) 	 Data Loss: 0.000147885 (0.000149238) 	 BC Loss: 0.000021017 (0.000019635)
Iteration: [ 40001/ 50000] 	 Loss: 0.000239721 (0.000207564) 	 Physics Loss: 0.000025076 (0.000039455) 	 Data Loss: 0.000197438 (0.000147420) 	 BC Loss: 0.000017207 (0.000020690)
Iteration: [ 41001/ 50000] 	 Loss: 0.000234169 (0.000187532) 	 Physics Loss: 0.000039560 (0.000025350) 	 Data Loss: 0.000174748 (0.000143188) 	 BC Loss: 0.000019861 (0.000018995)
Iteration: [ 42001/ 50000] 	 Loss: 0.000227852 (0.000198565) 	 Physics Loss: 0.000025449 (0.000033556) 	 Data Loss: 0.000182612 (0.000145292) 	 BC Loss: 0.000019791 (0.000019717)
Iteration: [ 43001/ 50000] 	 Loss: 0.000194963 (0.000195270) 	 Physics Loss: 0.000021753 (0.000023661) 	 Data Loss: 0.000149994 (0.000151097) 	 BC Loss: 0.000023216 (0.000020512)
Iteration: [ 44001/ 50000] 	 Loss: 0.000172744 (0.000185057) 	 Physics Loss: 0.000017986 (0.000025047) 	 Data Loss: 0.000136608 (0.000141385) 	 BC Loss: 0.000018149 (0.000018625)
Iteration: [ 45001/ 50000] 	 Loss: 0.000159184 (0.000188592) 	 Physics Loss: 0.000041909 (0.000029548) 	 Data Loss: 0.000096519 (0.000139073) 	 BC Loss: 0.000020756 (0.000019971)
Iteration: [ 46001/ 50000] 	 Loss: 0.000207590 (0.000212624) 	 Physics Loss: 0.000051468 (0.000044277) 	 Data Loss: 0.000137611 (0.000146817) 	 BC Loss: 0.000018511 (0.000021530)
Iteration: [ 47001/ 50000] 	 Loss: 0.000175594 (0.000189197) 	 Physics Loss: 0.000038043 (0.000028039) 	 Data Loss: 0.000112131 (0.000141358) 	 BC Loss: 0.000025421 (0.000019800)
Iteration: [ 48001/ 50000] 	 Loss: 0.000164427 (0.000198987) 	 Physics Loss: 0.000029136 (0.000036008) 	 Data Loss: 0.000117387 (0.000142856) 	 BC Loss: 0.000017904 (0.000020123)
Iteration: [ 49001/ 50000] 	 Loss: 0.000178164 (0.000183742) 	 Physics Loss: 0.000014406 (0.000023895) 	 Data Loss: 0.000144714 (0.000140328) 	 BC Loss: 0.000019044 (0.000019518)

```

## Visualizing the Results {#Visualizing-the-Results}

## Appendix {#Appendix}

```
Julia Version 1.13.6
Commit e9123f2d814 (2026-12-28 16:20 UTC)
Build Info:
  Official https://julialang.org release
Platform Info:
  OS: Linux (x86_64-linux-gnu)
  CPU: 4 × INTEL(R) XEON(R) PLATINUM 8573C
  WORD_SIZE: 64
  LLVM: libLLVM-20.1.8 (ORCJIT, emeraldrapids)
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
