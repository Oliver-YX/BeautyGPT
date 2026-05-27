##################### API #############################
# export HF_ENDPOINT=https://hf-mirror.com
# export HF_HUB_DOWNLOAD_TIMEOUT=60
# export HF_HUB_ETAG_TIMEOUT=60
# # ##  InternVL3-14B base  ##
# API_PORT=7980 llamafactory-cli api \
#     --model_name_or_path OpenGVLab/InternVL3-14B-hf\
#     --template intern_vl \
#     --finetuning_type lora \
#     --trust_remote_code true \
#     --infer_backend huggingface \
#     --infer_dtype auto \
#     --enable_thinking false \
#     --do_sample true \
#     --top_k 20 


#################  Qwen Series  #######################
# ##  Qwen 2_5 base  ##
# API_PORT=8000 llamafactory-cli api \
#     --model_name_or_path Qwen/Qwen2___5-VL-7B-Instruct\
#     --template qwen2_vl \
#     --finetuning_type lora

# # # # # ##  Qwen 3 base  ##
# API_PORT=7880 llamafactory-cli api \
#     --model_name_or_path Qwen/Qwen3-VL-8B-Instruct\
#     --template qwen3_vl \
#     --finetuning_type lora \
#     --trust_remote_code true \
#     --infer_backend huggingface \
#     --infer_dtype auto \
#     --enable_thinking false \
#     --do_sample true \
#     --top_k 20 


    # --model_name_or_path saves/BeautyGPT/stage1_domain_merged\
    # --model_name_or_path saves/BeautyGPT/stage2_core_merged\
API_PORT=8000 llamafactory-cli api \
    --model_name_or_path saves/BeautyGPT/stage3_cot_merged\
    --template qwen3_vl \
    --finetuning_type lora \
    --infer_backend huggingface \
    --infer_dtype auto \
    --enable_thinking true \
    --do_sample true \
    --top_k 20 \
    --repetition_penalty 1.05 
