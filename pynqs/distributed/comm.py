import torch
import torch.distributed as dist
import math

from torch import Tensor


def get_world_size() -> int:
    if not dist.is_available():
        return 1
    if not dist.is_initialized():
        return 1
    return dist.get_world_size()


def get_rank() -> int:
    if not dist.is_available():
        return 0
    if not dist.is_initialized():
        return 0
    return dist.get_rank()


def processes_synchronize() -> None:
    """
    Helper function to synchronize (barrier) among all processes when
    using distributed training
    """
    if not dist.is_available():
        return None
    if not dist.is_initialized():
        return None
    world_size = dist.get_world_size()
    if world_size == 1:
        return None
    dist.barrier()


def all_reduce_tensor(
    tensors: Tensor | list[Tensor],
    op=dist.ReduceOp.SUM,
    in_place: bool = True,
) -> list[Tensor] | None:
    """
    All Reduce Tensor or List[Tensor]
    """
    if isinstance(tensors, list):
        tensor_list = tensors
    elif isinstance(tensors, Tensor):
        tensor_list = [tensors]
    else:
        raise TypeError(f"tensors must be Tensor or List[Tensor]")

    if get_world_size() == 1:
        return [tensors]

    if not in_place:
        tensors_clone: list[Tensor] = []

    for tensor in tensor_list:
        if not in_place:
            tensor = tensor.clone()
        # The synchronous collective orders consumers on the current stream.
        if tensor.layout == torch.strided and not tensor.is_contiguous():
            packed = tensor.contiguous()
            dist.all_reduce(packed, op)
            with torch.no_grad():
                tensor.copy_(packed)
        else:
            dist.all_reduce(tensor, op)

        if not in_place:
            tensors_clone.append(tensor)

    if not in_place:
        return tensors_clone


def _broadcast_shape(tensor: Tensor | None, device: torch.device, master_rank: int) -> tuple[int, ...]:
    """Share the entire shape, including the row count, without reading a sample."""
    source = get_rank() == master_rank
    ndim = torch.tensor(tensor.ndim if source else 0, device=device, dtype=torch.int64)
    dist.broadcast(ndim, src=master_rank)
    n = tensor.ndim if source else int(ndim.item())
    if not n:
        return ()
    if source:
        shape = torch.tensor(tensor.shape, device=device, dtype=torch.int64)
    else:
        shape = torch.empty(n, device=device, dtype=torch.int64)
    dist.broadcast(shape, src=master_rank)
    return tuple(tensor.shape) if source else tuple(shape.tolist())


def scatter_tensor(
    tensor: Tensor | None,
    device: torch.device,
    dtype: torch.dtype,
    world_size: int | None = None,
    master_rank: int = 0,
) -> Tensor:
    """Scatter rows in rank order, assigning one extra row to each of the first remainder ranks."""
    if world_size is None:
        world_size = get_world_size()
    if world_size == 1:
        return tensor

    shape = _broadcast_shape(tensor, device, master_rank)
    if not shape:
        raise ValueError("scatter_tensor requires a row dimension")
    if shape[0] == 0:
        return torch.empty(shape, device=device, dtype=dtype)

    rank = get_rank()
    base, remainder = divmod(shape[0], world_size)
    width = base + int(remainder > 0)
    data = torch.empty((width, *shape[1:]), device=device, dtype=dtype)
    parts = None
    if rank == master_rank:
        source = tensor.to(device=device, dtype=dtype)
        parts = [_pad_dim0(part, width) for part in source.tensor_split(world_size, dim=0)]
    dist.scatter(data, parts, src=master_rank)
    return data[: base + int(rank < remainder)]


def broadcast_tensor(
    tensor: Tensor | None,
    device: torch.device,
    dtype: torch.dtype,
    master_rank: int = 0,
) -> Tensor:
    """
    Broadcast tensor, support complex-tensor(complex128, complex64)

    Returns
    -------
        tensor: Tensor, convert to dtype
    """
    if get_world_size() == 1:
        return tensor

    shape = _broadcast_shape(tensor, device, master_rank)
    if get_rank() == master_rank:
        tensor = tensor.to(device=device, dtype=dtype).contiguous()
    else:
        assert tensor is None
        tensor = torch.empty(shape, dtype=dtype, device=device)

    if tensor.is_complex():
        tensor = tensor.resolve_conj()
        dist.broadcast(torch.view_as_real(tensor), src=master_rank)
    else:
        dist.broadcast(tensor, src=master_rank)
    return tensor


def _gather_dim0_sizes(size: int, device: torch.device, world_size: int) -> list[int]:
    """Exchange current rank lengths once for tensors sharing the same rows."""
    if world_size == 1:
        return [size]
    local = torch.tensor(size, device=device, dtype=torch.int64)
    sizes = [torch.empty_like(local) for _ in range(world_size)]
    dist.all_gather(sizes, local)
    return torch.stack(sizes).tolist()


def _pad_dim0(tensor: Tensor, width: int) -> Tensor:
    missing = width - tensor.size(0)
    if missing:
        padding = tensor.new_zeros((missing, *tensor.shape[1:]))
        tensor = torch.cat((tensor, padding))
    return tensor.contiguous()


def _all_gather_dim0(tensor: Tensor, sizes: list[int]) -> list[Tensor]:
    """Gather rows in rank order using lengths exchanged by the caller."""
    if len(sizes) == 1:
        return [tensor]
    padded = _pad_dim0(tensor, max(sizes))
    gathered = [torch.empty_like(padded) for _ in sizes]
    dist.all_gather(gathered, padded)
    return [item[:size] for item, size in zip(gathered, sizes)]


def gather_tensor(
    tensor: Tensor,
    device: torch.device,
    world_size: int | None = None,
    master_rank: int = 0,
) -> list[Tensor] | None:
    """
    Gathers tensor(1D, 2D, ...) of different lengths across multiple gpus in master rank
    Notice: the others dims(>0) must be the same.
    this the progress is similar to the "all_gather_tensor",
    support complex-tensor(complex128, complex64)

    Parameters
    ----------
        tensor : Tensor
        device : current gpu device
        world_size : world size, default: 1
        master_rank: the master rank, default: 0

    Returns
    -------
        all_tensor: if rank == master_rank: list of gathered tensor arrays from all the gpus
    else: None
    """
    if world_size is None:
        world_size = get_world_size()

    if world_size == 1:
        return [tensor]

    sizes = _gather_dim0_sizes(tensor.size(0), device, world_size)
    padded = _pad_dim0(tensor, max(sizes))
    if tensor.is_complex():
        padded = torch.view_as_real(padded.resolve_conj())
    if get_rank() != master_rank:
        dist.gather(padded, dst=master_rank)
        return None

    gathered = [torch.empty_like(padded) for _ in sizes]
    dist.gather(padded, gather_list=gathered, dst=master_rank)
    if tensor.is_complex():
        gathered = [torch.view_as_complex(item) for item in gathered]
    return [item[:size] for item, size in zip(gathered, sizes)]


def all_gather_tensor(
    tensor: Tensor,
    device: torch.device,
    world_size: int | None = None,
) -> list[Tensor]:
    """
    All_Gathers tensor(1D, 2D, ...) of different lengths across multiple gpus
    Notice: the others dims(>0) must be the same.
    ref:
        https://github.com/facebookresearch/maskrcnn-benchmark/blob/main/maskrcnn_benchmark/utils/comm.py
        https://stackoverflow.com/questions/71433507/pytorch-python-distributed-multiprocessing-gather-concatenate-tensor-arrays-of
    1. Use dist.all_gather to get sizes of all arrays.
    2. Find the max size and other dim.
    3. Pad local tensor to max size using zeros/constants.
    4. Use dist.all_gather to get all padded arrays.
    5. Unpad the added zeros/constants using sizes found in step 1.

    Parameters
    ----------
        tensor : Tensor
        world_size : world size, default: 1
        device : current gpu device

    Returns
    -------
        all_tensor : list of gathered tensor arrays from all the gpus

    """
    if world_size is None:
        world_size = get_world_size()

    if world_size == 1:
        return [tensor]
    sizes = _gather_dim0_sizes(tensor.size(0), device, world_size)
    return _all_gather_dim0(tensor, sizes)


class SyncFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor):
        ctx.batch_size = tensor.shape[0]

        all_tensor = all_gather_tensor(tensor, tensor.device, get_world_size())
        all_tensor = torch.cat(all_tensor)

        return all_tensor

    @staticmethod
    def backward(ctx, grad_output):
        grad_input = grad_output.clone()
        torch.distributed.all_reduce(grad_input, op=torch.distributed.ReduceOp.SUM, async_op=False)

        idx_from = torch.distributed.get_rank() * ctx.batch_size
        idx_to = (torch.distributed.get_rank() + 1) * ctx.batch_size
        return grad_input[idx_from:idx_to]


class AllReduceFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs) -> Tensor:
        if get_world_size() == 1:
            return inputs
        dist.all_reduce(inputs, op=dist.ReduceOp.SUM)
        return inputs

    @staticmethod
    def backward(ctx, grad_output) -> Tensor:
        if get_world_size() == 1:
            return grad_output
        dist.all_reduce(grad_output, op=dist.ReduceOp.SUM)
        return grad_output


def destroy_all_rank(stop: bool = True, device: str = "cuda") -> None:
    stop_flag = torch.tensor([int(stop)], device=device)
    dist.all_reduce(stop_flag, op=dist.ReduceOp.MAX)
    if stop_flag.item() == 1:
        dist.destroy_process_group()
        # sys.exit(1)


def all_to_all_tensor(
    tensor: Tensor | list[Tensor],
    world_size: int,
    return_storage: bool = False,
) -> list[Tensor] | Tensor:
    """
    All-to-All tensor(1D, 2D), support length % world_size != 0:

    NOTICE, if backend='nccl', tensor must be in different device.

    e.g:
        GPU0: 0 1 2 3 4 5 6 7 8
        GPU1: 0 2 4 6 8 10 12 14 16
         all-to-all:
        GPU0: 0 1 2 3 4 | 0 2 4 6 8
        GPU1: 4 5 6 7 8 | 10 12 14 16

    Parameters
    ----------
        tensor : Tensor
        word_size: world size, default: 1
        same_device : all-tensor in same gpu device, default: False

    Returns
    -------
        out_tensor : list of all-to-all tensor arrays from all the gpus

    """
    backend = dist.get_backend()
    rank = get_rank()
    world_size = get_world_size()
    if isinstance(tensor, Tensor):
        if world_size == 1:
            return [tensor]
        if tensor.dim() == 1:
            tensor = tensor.reshape(1, -1)
        assert tensor.size(1) > world_size and tensor.dim() == 2
        length = tensor.size(1)
        res = length % world_size
        min_batch = math.ceil(length / world_size)
        size_diff = min_batch * world_size - length
        device = tensor.device
        dtype = tensor.dtype

        tensor_list = list(tensor.chunk(world_size, dim=1))

        if res != 0:
            padding = torch.zeros(tensor.size(0), size_diff, device=device, dtype=dtype)
            tensor_list[-1] = torch.cat((tensor_list[-1], padding), dim=1)

        # memory must be contiguous
        for i in range(len(tensor_list)):
            tensor_list[i] = tensor_list[i].contiguous()
        N_single = tensor.size(0)
    else:
        # reduce the memory
        tensor_list = tensor
        if world_size == 1:
            return tensor_list[0]
        min_batch = tensor_list[0].size(1)
        res = 0
        device = tensor_list[0].device
        dtype = tensor_list[0].dtype

        for t in tensor_list:
            assert t.dim() == 2
            assert t.size(1) == min_batch
            if not t.is_contiguous():
                raise NotImplementedError(f"tensor_list must be is contiguous")
        N_single = tensor_list[0].size(0)

    N_single = torch.tensor([N_single], device=device, dtype=torch.int64)
    N_all = torch.cat(all_gather_tensor(N_single, device=device))
    out_storage = torch.empty(N_all.sum().item(), min_batch, device=device, dtype=dtype)
    out_tensor = list(out_storage.split(list(N_all.cpu())))

    if backend == "nccl" or backend == "mpi":
        # NCCL in different GPU
        dist.all_to_all(out_tensor, tensor_list)
    elif backend == "gloo":
        for i in range(world_size):
            dist.scatter(out_tensor[i], tensor_list if i == rank else None, src=i)
    else:
        raise NotImplementedError()

    if res != 0:
        if rank == world_size - 1:
            for i in range(world_size):
                out_tensor[i] = out_tensor[i][:, : min_batch - size_diff]

    if return_storage:
        return out_storage
    else:
        return out_tensor
