# Atomic Qwen4 Q6_K on two RTX 3060 12 GB cards
The reference is the released 0.1.74 q4_lite GGUF engine (CUDA 13.0). The candidate is upstream f60fcb314 compiled for SM86 and q4_lite with CUDA 13.3.73 and Q6_K experts enabled. Candidate defaults were used; the experimental 512-thread decode kernels stay off on SM86. The same Python server and tokenization, Atomic Q6_K target, model-specific MTP at depth 4, 24/16 layer split, int8 KV, 32,768 resident KV and 524,288 context ceiling were used in both arms.

| Test (median engine rate) | Release | Upstream |
|---|---:|---:|
| 6.5K fresh prompt, 3 runs | 863.4 tok/s | 917.3 tok/s |
| 31.4K fresh prompt, 3 runs | 1271.7 tok/s | 1345.5 tok/s |
| 200-token cached code follow-ups, 6 runs | 49.6 tok/s | 47.05 tok/s |
| Retrieved correct code | 6/6 | 6/6 |
| Returned code alone as requested | 2/6 | 0/6 |

The candidate reports fused prefill on 40/40 layers instead of 10/40. Prompt-processing medians fell from 7.60 to 7.15 s and from 24.67 to 23.34 s. The gain cannot be attributed solely to one kernel. This was a sequential release/candidate comparison, with a learned expert cache and ordinary service traffic. Use engine times, not client time including queues. Replies are greedy but can vary across restarts. This small retrieval check does not establish overall accuracy or changes in refusal behavior. The baseline configuration was restored.

To replay, set STRATA_BENCH_MODEL and STRATA_BENCH_API_KEY in the environment, then run compare.py with the localhost port and a new JSONL output path once per arm. There is one short warm-up. The six distinct inventories each have one cold lookup and one cached coding follow-up.
