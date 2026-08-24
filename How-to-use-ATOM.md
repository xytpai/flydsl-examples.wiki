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

#### 2. Serve model

```bash
export HIP_VISIBLE_DEVICES=0,1,2,3
model_path=/shared/data/amd_int/models/gpt-oss-120b
export VLLM_CACHE_ROOT=/root/.cache/vllm
export TORCHINDUCTOR_CACHE_DIR=/root/.cache/inductor
 
vllm serve ${model_path} \
  --host localhost \
  --port 8900 \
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
  --no-enable-prefix-caching

```

#### 3. Eval model

```bash
lm_eval \
  --model local-chat-completions \
  --apply_chat_template \
  --output_path /tmp/eval_out-5gtcCE \
  --log_samples \
  --tasks gsm8k \
  --model_args 'model=/shared/data/amd_int/models/MiniMax-M3-MXFP8,base_url=http://0.0.0.0:8776/v1/chat/completions,api_key=EMPTY,eos_string=</s>,max_retries=5,num_concurrent=128,timeout=1800,tokenized_requests=False,max_length=32768' \
  --gen_kwargs max_tokens=16384,temperature=0,top_p=1 2>&1 | tee m3-mxfp8-accuracy.log

```
