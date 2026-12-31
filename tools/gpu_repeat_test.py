#!/usr/bin/env python3
"""Look for rare, silent GPU calculation errors.

Repeats the same operations on the same inputs and compares every result, bit for bit, with a
settled reference. Stops at the first difference. A healthy GPU gives none.

usage: gpu_repeat_test.py [MINUTES]     (default 10; needs PyTorch and torchvulkan)
exit code: 0 clean, 3 a result differed, 4 an operation never settled
"""
import glob
import sys
import time

import torch
import torch.nn.functional as F
import torchvulkan  # noqa: F401  (registers the "vulkan" device)

MINUTES = float(sys.argv[1]) if len(sys.argv) > 1 else 10
START = time.time()
HWMON = next(h for h in glob.glob("/sys/class/hwmon/hwmon*") if open(h + "/name").read().strip() == "amdgpu")


def sensors():
    read = lambda name: int(open(f"{HWMON}/{name}").read())
    return f"{read('temp1_input') // 1000}C {read('freq1_input') // 10**6}MHz {read('in0_input')}mV"


def say(*parts):
    print(f"[{(time.time() - START) / 60:5.1f}m]", *parts, flush=True)


def rand(*shape, scale=1.0):
    return (torch.randn(*shape) * scale).half().to("vulkan")


def bits(t):
    return t.view(torch.int16) if t.dtype == torch.float16 else t


torch.manual_seed(0)
image, bias, gain = rand(2, 320, 64, 64), rand(320), rand(320)
conv3, conv1 = rand(320, 320, 3, 3, scale=0.02), rand(320, 320, 1, 1, scale=0.05)
tokens, weight = rand(2, 4096, 320), rand(1280, 320, scale=0.05)
q, k, v = (rand(2, 8, 4096, 40) for _ in range(3))
big, big2 = rand(24_000_000), rand(24_000_000)
ints = torch.randint(0, 2**30, (12_000_000,), dtype=torch.int32).to("vulkan")

# name: (repeats per round, operation)
OPS = {
    "float multiply": (6, lambda: big * big2),
    "float add": (6, lambda: big + big2),
    "integer multiply": (6, lambda: ints * 1664525),
    "integer add": (6, lambda: ints + 1013904223),
    "copy": (6, lambda: big.clone()),
    "silu": (6, lambda: F.silu(big)),
    "convolution 3x3": (12, lambda: F.conv2d(image, conv3, bias, padding=1)),
    "convolution 1x1": (12, lambda: F.conv2d(image, conv1, bias)),
    "matmul": (12, lambda: F.linear(tokens, weight)),
    "attention": (12, lambda: F.scaled_dot_product_attention(q, k, v)),
    "group norm": (12, lambda: F.group_norm(image, 32, gain, bias)),
}

with torch.no_grad():
    # torchvulkan may try several kernels at first, so wait for four matching results in a row
    reference = {}
    for name, (_, op) in OPS.items():
        last, same = op(), 1
        for _ in range(12):
            new = op()
            same = same + 1 if torch.equal(bits(new).cpu(), bits(last).cpu()) else 1
            last = new
            if same == 4:
                break
        else:
            say(f"{name}: never gave the same result four times running;", sensors())
            sys.exit(4)
        reference[name] = last.clone()
    say("references settled;", sensors())

    runs, rounds, next_report = 0, 0, 0.0
    while time.time() - START < MINUTES * 60:
        if rounds % 3 == 0:
            time.sleep(0.25)  # let the clock drop and climb again, as it does in real use
        for name, (repeats, op) in OPS.items():
            results = [op() for _ in range(repeats)]
            wrong = torch.stack([(bits(r) != bits(reference[name])).sum() for r in results]).cpu()
            runs += repeats
            if wrong.any():
                say(f"DIFFERENT RESULT in {name}: {int(wrong.max())} values, after {runs} runs;", sensors())
                sys.exit(3)
        rounds += 1
        if time.time() >= next_report:
            next_report = time.time() + 60
            say(f"{runs} runs, all identical;", sensors())
say(f"CLEAN: {runs} runs, all identical")
