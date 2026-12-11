# GPU keepalive

During the short I/O waits between expert reads, the GPU can lower its clock
frequency. On the tested **M4 Pro**, it did not return to maximum frequency
quickly enough when computation resumed. Keeping the GPU active avoids those
repeated frequency drops and helps sustain maximum frequency during inference.
This behavior has been tested only on M4 Pro.

## Configuration

The model profile enables keepalive by default:

```json
"env": {
  "LLAMA_GPU_KEEPALIVE": 1
}
```

Set this entry to `0` to disable it. Edit the JSON configuration; shell exports
are not inherited by the inference worker.

Keepalive only helps while the model computes. It pauses after 30 seconds
without a request or a decoded batch, so an idle worker lets the GPU rest, and
resumes as soon as the next request starts. `LLAMA_GPU_KEEPALIVE_IDLE_S` sets
the delay in seconds; `0` keeps the GPU active for the worker's lifetime, as
before, which shows as close to 100% GPU utilization in Activity Monitor even
while idle.

## Implementation and lifetime

`tools/server/gpu-keepalive.mm` runs a small compute kernel on a separate Metal
queue and a 512-byte buffer. It does not access model tensors. Each command uses
one 32-thread threadgroup and 500,000 FMA iterations; the CPU waits for completion.
Commands run back to back, about 148 per second on the M5 Max, so the GPU always
has work while keepalive runs.

The server reports activity when it starts a request and before each batch it
decodes (`server_context::on_decode`). The keepalive thread waits on a condition
variable while paused, and a report wakes it. The exit log line counts the
pauses.

Keepalive starts before model loading. Initialization failure prevents worker
startup; subsequent Metal errors are logged and end the keepalive thread.
Normal worker shutdown signals and joins the thread, including on model-load
failure. The parent-process guard terminates the inference worker if the main
server disappears, so its readers and keepalive do not outlive the server.

The process-lifetime check is `tests/test-moeshift-parent.py`; it requires a real
model configuration and tests parent termination with keepalive enabled.
