#### 1. Docker

```bash
podman run \
    -itd \
    --privileged \
    --group-add keep-groups \
    --network=host \
    --ipc=host \
    --security-opt seccomp=unconfined \
    --device=/dev/kfd \
    --device=/dev/dri \
    -v /shared:/shared \
    -v ${HOMED}:/home/yuxu \
    -v /shareddata:/shareddata \
    --name xyt_docker \
    rocm/atom-dev:vllm-latest \
    bash
```

```bash
podman exec -it --privileged xyt_docker /bin/bash
podman stop xyt_docker ; podman rm xyt_docker
```

#### 2. Serve Model

https://github.com/ROCm/ATOM/tree/main/recipes

```bash
export HIP_VISIBLE_DEVICES=0,1,2,3
export MODEL_PATH=/shared/data/amd_int/models/gpt-oss-120b
export SERVE_PORT=8900
export TRACE_DIR=/home/yuxu/trace
```

```bash
export VLLM_CACHE_ROOT=/root/.cache/vllm
export TORCHINDUCTOR_CACHE_DIR=/root/.cache/inductor

vllm serve ${MODEL_PATH} \
  --host localhost \
  --port ${SERVE_PORT}\
  --async-scheduling \
  --load-format fastsafetensors \
  --compilation-config '{"cudagraph_mode": "FULL_AND_PIECEWISE"}' \
  --trust-remote-code \
  --kv-cache-dtype fp8 \
  --trust-remote-code \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.8 \
  --max-num-batched-tokens 16384 \
  --max-model-len 16384 \
  --no-enable-prefix-caching \
  --profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"${TRACE_DIR}\",\"torch_profiler_with_stack\":false,\"torch_profiler_use_gzip\":true}"

```

#### 3. Eval Model

```bash
lm_eval \
  --model local-chat-completions \
  --apply_chat_template \
  --output_path /tmp/eval_out-5gtcCE \
  --log_samples \
  --tasks gsm8k \
  --model_args "model=${MODEL_PATH},base_url=http://0.0.0.0:${SERVE_PORT}/v1/chat/completions,api_key=EMPTY,eos_string=</s>,max_retries=5,num_concurrent=128,timeout=1800,tokenized_requests=False,max_length=32768" \
  --gen_kwargs max_tokens=16384,temperature=0,top_p=1 2>&1 | tee lm_eval.log

```

#### 4. Bench Profile

```bash
ISL=1024
OSL=32
CONC=16
NUM_PROMPTS=16

python -m atom.benchmarks.benchmark_serving \
  --model="${MODEL_PATH}" \
  --backend=vllm \
  --base-url="http://localhost:${SERVE_PORT}" \
  --dataset-name=random \
  --random-input-len="${ISL}" \
  --random-output-len="${OSL}" \
  --random-range-ratio=1.0 \
  --num-prompts="${NUM_PROMPTS}" \
  --max-concurrency="${CONC}" \
  --request-rate=inf \
  --ignore-eos \
  --use-chat-template \
  --profile

```
