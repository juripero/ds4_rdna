# Sources and attribution

- SGLang Paged Experts supplied the host-bank, resident-slot, device-decode and eager-wave design. The wave executor and vLLM glue in this package are Python adaptations. SGLang is not imported. [Implementation at 5a7d5a5](https://github.com/sgl-project/sglang/tree/5a7d5a53e46b6b1b95489c72f1dfaad316b53764/python/sglang/srt/layers/moe/paged_experts) · [Project description](https://www.lmsys.org/blog/2026-12-02-paged-experts)
- The two AMD model integrations and two DSpark loader integrations include modified vLLM source. Original notices are retained. [vLLM v0.34.0](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca) · [vLLM development revision](https://github.com/vllm-project/vllm/tree/9a6032dbeebd8d78addcc8573119edfaf9daf3d9)
- The plugin builds on the earlier DeepSeek V4.1 MXFP4 speculative adapter 0.4.0 and the davetha expert-cache loader design. [Earlier published gfx1201 integration](https://github.com/juripero/Temp/tree/e0e0f60ee0325c2badccc1cda11177e41ba0dfc4/deepseek_v41_triton_mxfp4_no_eager) · [vllm-expert-cache at 813b97f](https://github.com/davetha/vllm-expert-cache/tree/813b97ffc8c7646dc7a790a6ef956efcd45f9ece)

Distributed under the [Apache License 2.0](LICENSE). This is an out-of-tree integration.
