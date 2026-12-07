---
url: /previews/PR1898/manual/distributed_utils.md
---

# Distributed Data Parallel Training {#Distributed-Data-Parallel-Training}

::: tip Tip

For a fully functional example, see the [ImageNet Training Example](https://github.com/LuxDL/Lux.jl/tree/main/examples/ImageNet).

:::

DDP Training using `Lux.DistributedUtils` is a spiritual successor to [FluxMPI.jl](https://github.com/avik-pal/FluxMPI.jl), but has some key differences.

## Guide to Integrating DistributedUtils into your code {#Guide-to-Integrating-DistributedUtils-into-your-code}

* Initialize the respective backend with [`DistributedUtils.initialize`](/api/Lux/distributed_utils#Lux.DistributedUtils.initialize), by passing in a backend type. It is important that you pass in the type, i.e. `NCCLBackend` and not the object `NCCLBackend()`.

* Obtain the backend via [`DistributedUtils.get_distributed_backend`](/api/Lux/distributed_utils#Lux.DistributedUtils.get_distributed_backend) by passing in the type of the backend (same note as last point applies here again).

  It is important that you use this function instead of directly constructing the backend, since there are certain internal states that need to be synchronized.

* Next synchronize the parameters and states of the model. This is done by calling [`DistributedUtils.synchronize!!`](/api/Lux/distributed_utils#Lux.DistributedUtils.synchronize!!) with the backend and the respective input.

* To split the data uniformly across the processes use [`DistributedUtils.DistributedDataContainer`](/api/Lux/distributed_utils#Lux.DistributedUtils.DistributedDataContainer). Alternatively, one can manually split the data. For the provided container to work [`MLUtils.jl`](https://juliaml.github.io/MLUtils.jl/stable/) must be installed and loaded.

* Wrap the optimizer in [`DistributedUtils.DistributedOptimizer`](/api/Lux/distributed_utils#Lux.DistributedUtils.DistributedOptimizer) to ensure that the optimizer is correctly synchronized across all processes before parameter updates. After initializing the state of the optimizer, synchronize the state across all processes.

* Finally change all logging and serialization code to trigger on `local_rank(backend) == 0`. This ensures that only the master process logs and serializes the model.

## Migration Guide from `FluxMPI.jl` {#Migration-Guide-from-FluxMPI.jl}

Comparing with the [FluxMPI.jl integration guide](https://avik-pal.github.io/FluxMPI.jl/dev/guide/):

| `FluxMPI.jl`                                                             | `Lux.DistributedUtils`                                                                                                                                                                                                                                                                                                                | Notes                                                                                  |
|:------------------------------------------------------------------------ |:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |:-------------------------------------------------------------------------------------- |
| `FluxMPI.Init`                                                           | [`DistributedUtils.initialize`](/api/Lux/distributed_utils#Lux.DistributedUtils.initialize)                                                                                                                                                                                                                                           | Pass a [communication backend](/api/Lux/distributed_utils#communication-backends) type |
| `FluxMPI.synchronize!(x)`                                                | [`DistributedUtils.synchronize!!`](/api/Lux/distributed_utils#Lux.DistributedUtils.synchronize!!)`(backend, x)`                                                                                                                                                                                                                       | Not all inputs are updated in-place                                                    |
| `FluxMPI.DistributedDataContainer`, `local_rank`, `DistributedOptimizer` | [`DistributedUtils.DistributedDataContainer`](/api/Lux/distributed_utils#Lux.DistributedUtils.DistributedDataContainer), [`DistributedUtils.local_rank`](/api/Lux/distributed_utils#Lux.DistributedUtils.local_rank), [`DistributedUtils.DistributedOptimizer`](/api/Lux/distributed_utils#Lux.DistributedUtils.DistributedOptimizer) | Require `backend` as the first argument                                                |
| `FluxMPI.allreduce_gradients`                                            | *Removed*                                                                                                                                                                                                                                                                                                                             | No longer needed with `NCCL.jl`                                                        |
| `FluxMPIFluxModel`                                                       | *Removed*                                                                                                                                                                                                                                                                                                                             | [`Flux`](https://fluxml.ai/Flux.jl/stable/) is no longer supported                     |

### Key Differences {#Key-Differences}

1. All functions require a [communication backend](/api/Lux/distributed_utils#communication-backends) as input.

2. GPU-aware [MPI](https://juliaparallel.org/MPI.jl/stable/) is not auto-detected; configure it via [GPU-aware MPI preferences](/manual/preferences#gpu-aware-mpi-preferences).

3. Call [`gpu_device`](/api/Accelerator_Support/MLDataDevices#MLDataDevices.gpu_device) after [`DistributedUtils.initialize`](/api/Lux/distributed_utils#Lux.DistributedUtils.initialize) so `CUDADevice` or `AMDGPUDevice` matches the initialized distributed device.

## Known Shortcomings {#Known-Shortcomings}

1. Currently we don't run tests with [CUDA](https://cuda.juliagpu.org/stable/) or ROCM aware MPI, use those features at your own risk. We are working on adding tests for these features.

2. Native AMDGPU.jl support is experimental and causes deadlocks in certain situations. **For AMD GPUs, we strongly recommend using [Reactant](https://enzymead.github.io/Reactant.jl/stable/index) instead of native AMDGPU.jl for distributed training.** If you have a minimal reproducer for AMDGPU.jl issues, please open an issue.
