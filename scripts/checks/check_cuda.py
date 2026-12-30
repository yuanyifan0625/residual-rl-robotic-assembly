"""Identify the CUDA build, test a known product, and verify an SGD step."""

import os

import torch


def main():
    torch.set_num_threads(1)
    print(f"torch={torch.__version__} CUDA_runtime={torch.version.cuda} "
          f"available={torch.cuda.is_available()} "
          f"CUDA_VISIBLE_DEVICES={os.getenv('CUDA_VISIBLE_DEVICES', '<unset>')}")
    if torch.version.cuda is None:
        raise RuntimeError("CPU-only PyTorch. Check the wheel index and rebuild.")
    if not torch.cuda.is_available():
        torch.cuda.init()  # Show the original driver or device error.
        raise RuntimeError("Check the GPU reservation and device visibility.")
    device = torch.device("cuda:0")
    print(f"device={device} name={torch.cuda.get_device_name(device)}")
    a = torch.tensor([[1., 2.], [3., 4.]], device=device)
    w = torch.nn.Parameter(torch.tensor([[2.], [1.]], device=device))
    optimizer = torch.optim.SGD([w], lr=0.01)
    product = a @ w
    torch.testing.assert_close(product, torch.tensor([[4.], [10.]], device=device))
    loss = product.square().mean()
    loss.backward()
    assert w.grad is not None and w.grad.is_cuda
    torch.testing.assert_close(w.grad, torch.tensor([[34.], [48.]], device=device))
    optimizer.step()
    torch.testing.assert_close(w, torch.tensor([[1.66], [0.52]], device=device))
    torch.cuda.synchronize()
    print(f"PASS CUDA matmul={product.detach().flatten().tolist()} "
          f"grad={w.grad.flatten().tolist()} updated={w[0].item():.2f},{w[1].item():.2f}")


if __name__ == "__main__":
    main()
