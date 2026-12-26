---
url: /previews/PR1865/manual/autodiff.md
---

# Automatic Differentiation {#autodiff-lux}

Lux is not an AD package, but it composes with most AD backends in the Julia ecosystem. This page summarizes Lux support and recommendations across AD backends.

## Overview {#Overview}

| AD Package                                                                                                                              | Mode              | CPU   | GPU   | TPU | Nested 2nd Order AD | Support Class |
|:--------------------------------------------------------------------------------------------------------------------------------------- |:----------------- |:----- |:----- |:--- |:------------------- |:------------- |
| [`Reactant.jl`](https://enzymead.github.io/Reactant.jl/stable/index)\[^re] + [`Enzyme.jl`](https://enzymead.github.io/Enzyme.jl/stable/) | Reverse / Forward | ✔️    | ✔️    | ✔️  | ✔️                  | Tier I        |
| [`ChainRulesCore.jl`](https://juliadiff.org/ChainRulesCore.jl/stable/index.html)\[^cr]                                                   | Reverse           | ✔️    | ✔️    | ❌   | ✔️                  | Tier I        |
| [`Enzyme.jl`](https://enzymead.github.io/Enzyme.jl/stable/)                                                                             | Reverse / Forward | ✔️    | ❓\[^q] | ❌   | ❓\[^q]               | Tier I\[^e]    |
| [`Zygote.jl`](https://fluxml.ai/Zygote.jl/stable/)                                                                                      | Reverse           | ✔️    | ✔️    | ❌   | ✔️                  | Tier I        |
| [`ForwardDiff.jl`](https://juliadiff.org/ForwardDiff.jl/stable/)                                                                        | Forward           | ✔️    | ✔️    | ❌   | ✔️                  | Tier I        |
| [`Mooncake.jl`](https://github.com/compintell/Mooncake.jl)                                                                              | Reverse           | ❓\[^q] | ❌     | ❌   | ❌                   | Tier III      |
| [`ReverseDiff.jl`](https://github.com/JuliaDiff/ReverseDiff.jl)                                                                         | Reverse           | ✔️    | ❌     | ❌   | ❌                   | Tier IV       |
| [`Tracker.jl`](https://github.com/FluxML/Tracker.jl)                                                                                    | Reverse           | ✔️    | ✔️    | ❌   | ❌                   | Tier IV       |
| [`Diffractor.jl`](https://github.com/JuliaDiff/Diffractor.jl)                                                                           | Forward           | ❓\[^q] | ❓\[^q] | ❌   | ❓\[^q]               | Tier IV       |

\[^e]: Enzyme generally outperforms other AD backends on CPU, though some standalone (non-Reactant) edge cases remain. Please report issues and try Reactant if something fails.

\[^q]: Supported downstream, but not extensively tested in Lux CI.

\[^cr]: Lux provides first-class `rrule` support via [ChainRulesCore.jl](https://juliadiff.org/ChainRulesCore.jl/stable/index.html).

\[^re]: Lux provides first-class support for compiling inference and training with [Reactant.jl](https://enzymead.github.io/Reactant.jl/stable/index) and differentiating via EnzymeMLIR; see the [Reactant.jl AD tutorial](https://enzymead.github.io/Reactant.jl/stable/tutorials/automatic-differentiation).

## Recommendations {#autodiff-recommendations}

* For CPU Use cases:
  1. Use `Reactant.jl` + `Enzyme.jl` for the best performance and mutation support.

  2. Use `Zygote.jl` for the most reliable non-Reactant CPU option (see [Zygote limitations](https://fluxml.ai/Zygote.jl/stable/limitations/) for known constraints).

  3. Use `Enzyme.jl` directly if your code mutates arrays or `Zygote.jl` fails.

  4. If `Enzyme.jl` fails, open an issue and try `ReverseDiff.jl` ([possibly with compiled mode](https://juliadiff.org/ReverseDiff.jl/dev/api/#ReverseDiff.compile)).

* For GPU Use cases:
  1. Use `Reactant.jl` + `Enzyme.jl` for the best performance and reliability on both NVIDIA and AMD GPUs.

  2. Use `Zygote.jl` for the most reliable non-Reactant GPU option while standalone GPU `Enzyme.jl` support is being expanded.

* For TPU Use cases:
  1. Use `Reactant.jl` (the only supported option).

## Support Class {#Support-Class}

1. **Tier I**: Fully supported and extensively tested, often with custom rules for performance. Highest issue priority.

2. **Tier II**: Supported and tested, though performance may not be optimal (some edge cases, especially on AMDGPU, may fail).

3. **Tier III**: Untested by Lux CI; contributions and tests welcome, but low priority.

4. **Tier IV**: Unmaintained legacy backends; existing compatibility code may be removed in a future breaking release and is not recommended.

## Footnotes {#Footnotes}
