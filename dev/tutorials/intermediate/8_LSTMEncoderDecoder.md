---
url: /dev/tutorials/intermediate/8_LSTMEncoderDecoder.md
---

# Building a LSTM Encoder-Decoder model using Lux.jl {#Building-a-LSTM-Encoder-Decoder-model-using-Lux.jl}

This examples is based on [LSTM_encoder_decoder](https://github.com/lkulowski/LSTM_encoder_decoder) by [Laura Kulowski](https://github.com/lkulowski).

## Generate synthetic data {#Generate-synthetic-data}

***

***

## Define the model {#Define-the-model}

## Training {#Training}

```
StatefulLuxLayer{Val{true}()}(
    RNNEncoderDecoder(
        encoder = RNNEncoder(
            cell = LSTMCell(1 => 32),             # 4_480 parameters, plus 1 non-trainable
        ),
        decoder = RNNDecoder(
            cell = LSTMCell(1 => 32),             # 4_480 parameters, plus 1 non-trainable
            linear = Dense(32 => 1),              # 33 parameters
        ),
    ),
)         # Total: 8_993 parameters,
          #        plus 2 states.
```

## Making Predictions {#Making-Predictions}

## Appendix {#Appendix}

```
Julia Version 1.13.4
Commit c1ac32ab733 (2026-11-13 17:30 UTC)
Build Info:
  Official https://julialang.org release
Platform Info:
  OS: Linux (x86_64-linux-gnu)
  CPU: 4 × Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz
  WORD_SIZE: 64
  LLVM: libLLVM-20.1.8 (ORCJIT, icelake-server)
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
