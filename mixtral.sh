# get expert frequencies in advance, save a json file
# base_model_path=mistralai/Mixtral-8x7B-Instruct-v0.1
base_model_path=mistralai/Mixtral-8x7B-v0.1
# save_path=results/Mixtral-8x7B-Instruct
save_path=results/Mixtral-8x7B
dataset=wikitext

# python preprocess/get_expert_freq.py \
#     --base_model_path=${base_model_path} \
#     --save_path=${save_path} \
#     --model_type=mixtral \
#     --dataset_name=${dataset} \
#     --split=train \
#     --seed=42 \
#     --max_samples=20000 \

# #get fisher information of model in advance (20 mins)
# python preprocess/get_fisher.py \
#     --base_model_path=${base_model_path} \
#     --save_path=${save_path} \
#     --num_samples=1024 \
#     --scale_type fisher \

# get the SVD scale of model in advance
# python preprocess/get_scale.py \
#     --base_model_path=${base_model_path} \
#     --save_path=${save_path} \
#     --model_type=mixtral \
#     --dataset_name=${dataset} \
#     --split=train \
#     --seed=42 \
#     --max_samples=256 \

# determine compression rate
# python cal_params.py \
#    --model_type mixtral \
# 	--model_path ${base_model_path} \
# 	--target_compression_ratio 0.5 \
# 	--pp_ratio 0.1  # per table 12, for "performance""


# run the D2-MoE, the evaluation results will be saved in the result_path, update files below
delta_ratio=0.3698  # this is for 50% compression with pp ratio of 0.1
pp_ratio=0.1  # per table 12, for "performance"
expert_freq_path=results/Mixtral-8x7B/mixtral_wikitext_20000_expert_frequencies.json
fisher_path=results/Mixtral-8x7B/fisher_Mixtral-8x7B-v0.1_processed.pt
svd_scale_path=results/Mixtral-8x7B/SVD_scale_mixtral_all_256.pt
python D2-mixtral.py \
    --control_name=wikitext-2v1_llama-2-7b_clm_20_1024_0.1_ppwandasp_probe-default_sync_c4-2000_0.5+0.05-0.5+0.05-0.5+0.05-0.5+0.05-0.5+0.05-seqrank+bszrank_default \
    --base_model_path=${base_model_path} \
    --expert_freq_path=${expert_freq_path} \
    --fisher_path=${fisher_path} \
    --svd_scale_path=${svd_scale_path} \
    --result_path=${save_path} \
    --pp_ratio=${pp_ratio} \
    --delta_ratio=${delta_ratio} \
    --share_ratio=1 \
    --merge_method=fisher


# TODO: Add compressed model code https://huggingface.co/docs/transformers/en/add_new_model#adapt-the-model-code