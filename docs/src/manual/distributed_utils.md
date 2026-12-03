# Distributed Data Parallel Training

!!! tip

    For a fully functional example, see the
    [ImageNet Training Example](https://github.com/LuxDL/Lux.jl/tree/main/examples/ImageNet).

DDP Training using `Lux.DistributedUtils` is a spiritual successor to
[FluxMPI.jl](https://github.com/avik-pal/FluxMPI.jl), but has some key differences.

## Guide to Integrating DistributedUtils into your code

* Initialize the respective backend with [`DistributedUtils.initialize`](@ref), by passing
  in a backend type. It is important that you pass in the type, i.e. `NCCLBackend` and not
  the object `NCCLBackend()`.

  ```julia
  DistributedUtils.initialize(NCCLBackend)
  ```

* Obtain the backend via [`DistributedUtils.get_distributed_backend`](@ref) by passing in
  the type of the backend (same note as last point applies here again).

  ```julia
  backend = DistributedUtils.get_distributed_backend(NCCLBackend)
  ```

  It is important that you use this function instead of directly constructing the backend,
  since there are certain internal states that need to be synchronized.

* Next synchronize the parameters and states of the model. This is done by calling
  [`DistributedUtils.synchronize!!`](@ref) with the backend and the respective input.

  ```julia
  ps = DistributedUtils.synchronize!!(backend, ps)
  st = DistributedUtils.synchronize!!(backend, st)
  ```

* To split the data uniformly across the processes use
  [`DistributedUtils.DistributedDataContainer`](@ref). Alternatively, one can manually
  split the data. For the provided container to work
  [`MLUtils.jl`](@extref MLUtils :doc:`index`) must be installed and loaded.

  ```julia
  data = DistributedUtils.DistributedDataContainer(backend, data)
  ```

* Wrap the optimizer in [`DistributedUtils.DistributedOptimizer`](@ref) to ensure that the
  optimizer is correctly synchronized across all processes before parameter updates. After
  initializing the state of the optimizer, synchronize the state across all processes.

  ```julia
  opt = DistributedUtils.DistributedOptimizer(backend, opt)
  opt_state = Optimisers.setup(opt, ps)
  opt_state = DistributedUtils.synchronize!!(backend, opt_state)
  ```

* Finally change all logging and serialization code to trigger on
  `local_rank(backend) == 0`. This ensures that only the master process logs and serializes
  the model.

## Migration Guide from `FluxMPI.jl`

Comparing with the
[FluxMPI.jl integration guide](https://avik-pal.github.io/FluxMPI.jl/dev/guide/):

| `FluxMPI.jl` | `Lux.DistributedUtils` | Notes |
| :--- | :--- | :--- |
| `FluxMPI.Init` | [`DistributedUtils.initialize`](@ref) | Pass a [communication backend](@ref communication-backends) type |
| `FluxMPI.synchronize!(x)` | [`DistributedUtils.synchronize!!`](@ref)`(backend, x)` | Not all inputs are updated in-place |
| `FluxMPI.DistributedDataContainer`, `local_rank`, `DistributedOptimizer` | [`DistributedUtils.DistributedDataContainer`](@ref), [`DistributedUtils.local_rank`](@ref), [`DistributedUtils.DistributedOptimizer`](@ref) | Require `backend` as the first argument |
| `FluxMPI.allreduce_gradients` | *Removed* | No longer needed with `NCCL.jl` |
| `FluxMPIFluxModel` | *Removed* | [`Flux`](@extref Flux :doc:`index`) is no longer supported |

### Key Differences

1. All functions require a [communication backend](@ref communication-backends) as input.
2. GPU-aware [MPI](@extref MPI :doc:`index`) is not auto-detected; configure it via
   [GPU-aware MPI preferences](@ref gpu-aware-mpi-preferences).
3. Call [`gpu_device`](@ref) after [`DistributedUtils.initialize`](@ref) so `CUDADevice` or
   `AMDGPUDevice` matches the initialized distributed device.

## Known Shortcomings

1. Currently we don't run tests with [CUDA](@extref CUDA :doc:`index`) or ROCM aware MPI,
   use those features at your own risk. We are working on adding tests for these features.
2. Native AMDGPU.jl support is experimental and causes deadlocks in certain situations. **For
   AMD GPUs, we strongly recommend using [Reactant](@extref Reactant :doc:`index`) instead
   of native AMDGPU.jl for distributed training.** If you have a minimal reproducer for
   AMDGPU.jl issues, please open an issue.
