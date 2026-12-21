"""Compare CPU kernels on fixed synthetic inputs without training or loading a model."""
import hashlib
import json


def probe():
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(2)
    torch.manual_seed(11)
    tags = {}

    def record(name, x):
        tags[name] = hashlib.sha256(x.detach().contiguous().numpy().tobytes()).hexdigest()

    def inputs(*shape):
        return (torch.randint(-512, 513, shape).float() / 513).requires_grad_()

    for n in (16, 512):
        x, w = inputs(n, 3136), inputs(512, 3136)
        out = F.linear(x, w)
        record(f"linear{n}", out)
        if n == 512:
            out.backward(inputs(n, 512).detach())
            record("linear_bw", w.grad)
            record("linear_dx", x.grad)
        x, w = inputs(n, 32, 20, 20), inputs(64, 32, 4, 4)
        out = F.conv2d(x, w, stride=2)
        record(f"conv{n}", out)
        if n == 512:
            out.backward(inputs(*out.shape).detach())
            record("conv_bw", w.grad)
            record("conv_dx", x.grad)
    record("logp", inputs(512, 7).log_softmax(-1))
    record("norm", inputs(512, 3136).norm())
    return tags


if __name__ == "__main__":
    print(json.dumps(probe(), sort_keys=True))
