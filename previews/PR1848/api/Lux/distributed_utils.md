---
url: /previews/PR1848/api/Lux/distributed_utils.md
---

# Distributed Utils {#Distributed-Utils}

::: tip Note

These functionalities are available via the `Lux.DistributedUtils` module.

:::

## Backends {#communication-backends}

Create an MPI backend for distributed training. Users should not use this function directly. Instead use [`DistributedUtils.get_distributed_backend(MPIBackend)`](/api/Lux/distributed_utils#Lux.DistributedUtils.get_distributed_backend).

source

Create an NCCL backend for distributed training. Users should not use this function directly. Instead use [`DistributedUtils.get_distributed_backend(NCCLBackend)`](/api/Lux/distributed_utils#Lux.DistributedUtils.get_distributed_backend).

source

## Initialization {#Initialization}

Initialize the given backend. Users can supply `cuda_devices` and `amdgpu_devices` to initialize the backend with the given devices. These can be set to `missing` to prevent initialization of the given device type. If set to `nothing`, and the backend is functional we assign GPUs in a round-robin fashion. Finally, a list of integers can be supplied to initialize the backend with the given devices.

Possible values for `backend` are:

* `MPIBackend`: MPI backend for distributed training. Requires [`MPI.jl`](https://juliaparallel.org/MPI.jl/stable/) to be installed.

* `NCCLBackend`: NCCL backend for CUDA distributed training. Requires [`CUDA.jl`](https://cuda.juliagpu.org/stable/), [`MPI.jl`](https://juliaparallel.org/MPI.jl/stable/), and `NCCL.jl` to be installed. This also wraps `MPI` backend for non-CUDA communications.

source

Check if the given backend is initialized.

source

Get the distributed backend for the given backend type. Possible values are:

* `MPIBackend`: MPI backend for distributed training. Requires [`MPI.jl`](https://juliaparallel.org/MPI.jl/stable/) to be installed.

* `NCCLBackend`: NCCL backend for CUDA distributed training. Requires [`CUDA.jl`](https://cuda.juliagpu.org/stable/), [`MPI.jl`](https://juliaparallel.org/MPI.jl/stable/), and `NCCL.jl` to be installed. This also wraps `MPI` backend for non-CUDA communications.

::: danger Danger

`initialize(backend; kwargs...)` must be called before calling this function.

:::

source

## Helper Functions {#Helper-Functions}

Get the local rank for the given backend.

source

Get the total number of workers for the given backend.

source

## Communication Primitives {#Communication-Primitives}

Backend Agnostic API to perform an allreduce operation on the given buffer `sendrecvbuf` or `sendbuf` and store the result in `recvbuf`.

`op` allows a special `DistributedUtils.avg` operation that averages the result across all workers.

source

Backend Agnostic API to broadcast the given buffer `sendrecvbuf` or `sendbuf` to all workers into `recvbuf`. The value at `root` will be broadcasted to all other workers.

source

Backend Agnostic API to perform a reduce operation on the given buffer `sendrecvbuf` or `sendbuf` and store the result in `recvbuf`.

`op` allows a special `DistributedUtils.avg` operation that averages the result across all workers.

source

Synchronize the given structure `ps` using the given backend. The value at `root` will be broadcasted to all other workers.

source

## Optimizers.jl Integration {#Optimizers.jl-Integration}

Wrap the `optimizer` in a `DistributedOptimizer`. Before updating the parameters, this averages the gradients across the processes using Allreduce.

**Arguments**

* `optimizer`: An Optimizer compatible with the [`Optimisers.jl`](https://fluxml.ai/Optimisers.jl/stable/) package

source

## MLUtils.jl Integration {#MLUtils.jl-Integration}

`data` must be compatible with [`MLUtils`](https://juliaml.github.io/MLUtils.jl/stable/) interface. The returned container is compatible with `MLUtils` interface and is used to partition the dataset across the available processes.

::: danger Load `MLUtils.jl`

[`MLUtils.jl`](https://juliaml.github.io/MLUtils.jl/stable/) must be installed and loaded before using this.

:::

source
