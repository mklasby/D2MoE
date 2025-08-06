from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.models.mixtral.modeling_mixtral import *
from transformers.models.qwen2_moe.modeling_qwen2_moe import *
import torch
from datasets import load_dataset
import torch.nn.functional as F
import torch
from tqdm import tqdm
import gc
import random
import argparse


parser = argparse.ArgumentParser()
parser.add_argument("--base_model_path", type=str, default="", help='Path to base model')
parser.add_argument("--save_path", type=str, default="", help='Path to save SVD scale')
parser.add_argument("--model_type", type=str, default="mixtral", choices=["mixtral", "deepseek", "phi", "qwen"])
parser.add_argument("--dataset_name", type=str, default="wikitext", choices=["wikitext", "ptb", "c4"])
parser.add_argument("--split", type=str, default="train", choices=["train", "valid", "test"])
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max_samples", type=int, default=256)
parser.add_argument("--batch_size", type=int, default=1)
parser.add_argument("--selected_layers", type=str, default=None, help='Comma separated list of layer indices to select')
parser.add_argument("--seqlen", type=int, default=2048)

args = parser.parse_args()

path = args.base_model_path

# model = AutoModelForCausalLM.from_pretrained(path, device_map="auto", trust_remote_code=True, 
#                                              torch_dtype=torch.bfloat16)
model = AutoModelForCausalLM.from_pretrained(path, device_map="cpu", trust_remote_code=True, 
                                             torch_dtype=torch.bfloat16)

tokenizer = AutoTokenizer.from_pretrained(path, use_fast=False)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


def get_free_gpu():
    num_gpus = torch.cuda.device_count()
    if num_gpus == 0:
        return 'cpu'
    free_memory = [torch.cuda.mem_get_info(i)[0] for i in range(num_gpus)]
    most_free_gpu_index = int(torch.argmax(torch.tensor(free_memory)))
    # return f'cuda:{most_free_gpu_index}'
    return "cuda:0"

def process_scaling_matrix(raw_matrix, name, module_device):
    """Helper function to process scaling matrix"""
    if isinstance(raw_matrix, (float, int)):
        return raw_matrix

    matrix = raw_matrix.clone()

    # Ensure the matrix is symmetric
    matrix = (matrix + matrix.T) / 2

    # 进行特征值分解
    eigenvalues, eigenvectors = torch.linalg.eigh(matrix)
    
    # 检查最小特征值
    min_eigenval = eigenvalues.min().item()
    if min_eigenval <= 0:
        # 如果特征值接近0（比如小于1e-5），将其调整为一个小的正数
        eigenvalues = torch.clamp(eigenvalues, min=1e-5)
        # 用调整后的特征值重构矩阵
        matrix = eigenvectors @ torch.diag(eigenvalues) @ eigenvectors.T

    # 进行 Cholesky 分解
    cholesky_matrix = torch.linalg.cholesky(matrix)
    return cholesky_matrix


def find_layers(module, layers=[nn.Conv2d, nn.Linear, MixtralSparseMoeBlock], name='', process_moe_block=False):
    res = {}

    if isinstance(module, MixtralSparseMoeBlock) or type(module).__name__ == 'MoEGate' or type(module).__name__ == 'PhiMoESparseMoeBlock':
        if process_moe_block:
            res[name] = module
            for name1, child in module.named_children():
                res.update(find_layers(
                    child, layers=layers, name=name + '.' + name1 if name != '' else name1, process_moe_block=process_moe_block
                ))
        else:
            for name1, child in module.named_children():
                res.update(find_layers(
                    child, layers=layers, name=name + '.' + name1 if name != '' else name1, process_moe_block=False
                ))
        return res 
    elif type(module) in layers or 'gate' in name:
        res[name] = module
    else:
        for name1, child in module.named_children():
            res.update(find_layers(
                child, layers=layers, name=name + '.' + name1 if name != '' else name1, process_moe_block=process_moe_block
            ))
    return res

def find_linear_layers(module, layers=[nn.Linear], name=''):
    if type(module) in layers:
        return {name: module}
    res = {}
    for name1, child in module.named_children():
        res.update(find_layers(
            child, layers=layers, name=name + '.' + name1 if name != '' else name1
        ))
    return res



@torch.no_grad()
def get_svd_scale(model, tokenizer, model_name, dataset_name='wikitext', split='train', 
                    seed=42, seqlen=2048, batch_size=1, max_samples=None, selected_layers=None):
    layers = model.model.layers
    layers[0] = layers[0]
    if dataset_name == 'wikitext':
        dataset = load_dataset('wikitext', 'wikitext-103-raw-v1', split=split)
        text_column = 'text'
        tot_text = "\n\n".join(dataset[text_column])

    elif 'ptb' in dataset_name:
        dataset = load_dataset('ptb_text_only', 'penn_treebank', split=split)
        text_column = 'sentence'
        tot_text = "\n\n".join(dataset[text_column])

    elif 'c4' in dataset_name:
        dataset = load_dataset(
            'allenai/c4', 
            'en', 
            data_files={'train': ['en/c4-train.00000-of-01024.json.gz']},
            streaming=True, trust_remote_code=True  # 使用流式加载来处理大数据集
        )['train']
        text_column = 'text'
        tot_text = "\n\n".join(dataset[text_column])

    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    
    calib_loader = []
    for s in range(max_samples):
        i = random.randint(0, len(tot_text) - seqlen - 1)
        j = i + seqlen * 10
        trainenc = tokenizer(tot_text[i:j], return_tensors="pt")
        if trainenc.input_ids.shape[1] < seqlen:
            s = s - 1
            continue
        if s % batch_size == 0:
            if s != 0:
                attention_mask = torch.ones_like(inp)
                calib_loader.append({"input_ids": inp, "attention_mask": attention_mask})
            inp = trainenc.input_ids[:, :seqlen]
        else:
            inp = torch.cat((inp, trainenc.input_ids[:, :seqlen]), dim=0)

    if selected_layers is None:
        selected_layers = list(range(len(layers)))
    else:
        selected_layers = selected_layers
    

    dtype = next(iter(model.parameters())).dtype
    device = get_free_gpu()

    inps = torch.zeros(
        (len(calib_loader), seqlen, model.config.hidden_size), dtype=dtype, device="cpu"
    )
    # inps = torch.zeros(
    #     (len(calib_loader), seqlen, model.config.hidden_size), dtype=dtype, device=device
    # )
    cache = {'i': 0, 'attention_mask': None, "position_ids": None}
    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
        def forward(self, inp, **kwargs):
            inps[cache['i']] = inp.detach()
            cache['i'] += 1
            if cache['attention_mask'] is None:
                cache['attention_mask'] = kwargs['attention_mask']
                if "opt" not in model_name:
                    cache['position_ids'] = kwargs['position_ids']
            else:
                cache['attention_mask'] = torch.cat((cache['attention_mask'], kwargs['attention_mask'].detach()), dim=0)
                if "opt" not in model_name:
                    cache['position_ids'] = torch.cat((cache['position_ids'], kwargs['position_ids'].detach()), dim=0)
            raise ValueError
    layers[0] = Catcher(layers[0])

    for batch in calib_loader:
        try:
            # batch = {k: v.to("device") for k, v in batch.items()}
            batch = {k: v.to("cpu") for k, v in batch.items()}
            model(**batch)
        except ValueError:
            pass

    layers[0] = layers[0].module

    torch.cuda.empty_cache()
    outs = torch.zeros_like(inps)
    attention_masks = cache['attention_mask']
    if "opt" not in model_name:
        position_ids = cache['position_ids'].detach()
    profiling_mat = {}
    for i in tqdm(range(len(layers))):
        layer_profile = {}
        process_subset = {}
        layer = layers[i]
        layer = layer.to(device)
        # subset = find_layers(module = layer, layers=[nn.Linear, MixtralSparseMoeBlock], process_moe_block=True) 
        if i in selected_layers:
            subset = find_linear_layers(module = layer, layers=[nn.Linear])

            for name, module in subset.items():
                if 'experts' in name and "shared" not in name:
                    process_subset[name] = module

        def hook_factory(name):
            def hook(module, input, output):
                module_device = next(module.parameters()).device
                inp = input[0].detach().float().to(module_device)
                if inp.dim() == 2:  # for opt
                    inp = inp.unsqueeze(0)
                inp = inp.view(-1, inp.size(-1))
                adds = torch.matmul(inp.transpose(0, 1), inp)
                scaling_diag_matrices[name] += adds
                del inp, adds, output
                torch.cuda.empty_cache()
            return hook
        
        handles = []
        scaling_diag_matrices = {}
        for name in process_subset:
            scaling_diag_matrices[name] = 0
            handles.append(process_subset[name].register_forward_hook(hook_factory(name)))

        for j in range(inps.shape[0]):
            if attention_masks is not None:
                outs[j] = layer(inps[j].unsqueeze(0).to(device), attention_mask=attention_masks[j].unsqueeze(0).to(device))[0]
            else:
                outs[j] = layer(inps[j].unsqueeze(0).to(device))[0]
        outs = outs.to("cpu")
        for h in handles:
            h.remove()
        torch.cuda.empty_cache()
        for name in process_subset:
            device = get_free_gpu()
            raw_scaling_diag_matrix = process_subset[name].scaling_diag_matrix.double().to(device)
            scaling_diag_matrix = process_scaling_matrix(raw_scaling_diag_matrix, name, device)
            layer_profile[name] = scaling_diag_matrix.to(torch.bfloat16).to("cpu")
            scaling_diag_matrix = None
            raw_scaling_diag_matrix = None
            process_subset[name].raw_scaling_diag_matrix = None
            del scaling_diag_matrix, raw_scaling_diag_matrix, process_subset[name].raw_scaling_diag_matrix
            torch.cuda.empty_cache()
        layer = layer.to("cpu")
        layers[i] = layer
        profiling_mat[i] = layer_profile
        inps = None
        inps = outs
        outs = torch.zeros_like(inps)
        # Delete other references from the current loop
        del layer, layer_profile, subset, process_subset
        torch.cuda.empty_cache()
        gc.collect()
    return profiling_mat


@torch.no_grad()
def get_svd_scale_v2(model, tokenizer, model_name, dataset_name='wikitext', split='train', 
                    seed=42, seqlen=2048, batch_size=1, max_samples=None, selected_layers=None):
    """
    Processes a model in a block-wise fashion to calculate SVD scales 
    for specified layers, with robust memory management to prevent OOM errors.
    """
    # --- 1. DATA LOADING AND PREPARATION ---
    layers = model.model.layers
    if dataset_name == 'wikitext':
        dataset = load_dataset('wikitext', 'wikitext-103-raw-v1', split=split)
        text_column = 'text'
        tot_text = "\n\n".join(dataset[text_column])
    elif 'ptb' in dataset_name:
        dataset = load_dataset('ptb_text_only', 'penn_treebank', split=split)
        text_column = 'sentence'
        tot_text = "\n\n".join(dataset[text_column])
    elif 'c4' in dataset_name:
        dataset = load_dataset('allenai/c4', 'en', data_files={'train': ['en/c4-train.00000-of-01024.json.gz']}, streaming=True, trust_remote_code=True)['train']
        # For streaming datasets, only take a reasonable number of samples to build the text
        text_samples = list(islice(iter(dataset), max_samples * 2 if max_samples else 1000))
        tot_text = "\n\n".join([sample['text'] for sample in text_samples])
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    calib_loader = []
    random.seed(seed)
    for _ in range(max_samples):
        start_index = random.randint(0, len(tot_text) - seqlen - 1)
        end_index = start_index + seqlen
        tokenized_sample = tokenizer(
            tot_text[start_index:end_index], 
            return_tensors="pt",
            max_length=seqlen,
            truncation=True
        )
        if tokenized_sample.input_ids.shape[1] == seqlen:
            calib_loader.append(tokenized_sample)

    if selected_layers is None:
        selected_layers = list(range(len(layers)))
    
    dtype = next(iter(model.parameters())).dtype
    device = get_free_gpu()

    # --- 2. ACTIVATION CATCHING ---
    # This captures the initial embeddings to be used as input for the first layer.
    
    # We expect one input per sample in the calib_loader
    inps = torch.zeros((len(calib_loader), seqlen, model.config.hidden_size), dtype=dtype, device="cpu")
    cache = {'i': 0, 'attention_mask': [], "position_ids": []}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
        def forward(self, inp, **kwargs):
            # Capture the input and move it to CPU storage
            inps[cache['i']] = inp.detach().cpu()
            cache['i'] += 1
            # Capture the corresponding masks
            cache['attention_mask'].append(kwargs['attention_mask'].detach().cpu())
            if "position_ids" in kwargs and kwargs['position_ids'] is not None:
                cache['position_ids'].append(kwargs['position_ids'].detach().cpu())
            raise ValueError("Stopping forward pass after catching activations.")

    original_layer_0 = layers[0]
    layers[0] = Catcher(original_layer_0)
    
    # The model is on CPU, so inputs should also be on CPU.
    for batch in calib_loader:
        try:
            model(**{k: v.to("cpu") for k, v in batch.items()})
        except ValueError:
            # This error is expected and used to halt the forward pass.
            pass

    layers[0] = original_layer_0
    
    # Concatenate all captured masks into single tensors
    if 'attention_mask' in cache and cache['attention_mask']:
        attention_masks = torch.cat(cache['attention_mask'], dim=0)
    else:
        attention_masks = None
    position_ids = torch.cat(cache['position_ids'], dim=0) if cache['position_ids'] else None
    
    torch.cuda.empty_cache()
    
    # --- 3. LAYER-WISE PROCESSING LOOP ---
    outs = torch.zeros_like(inps) # This will be a CPU tensor
    profiling_mat = {}

    for i in tqdm(range(len(layers)), desc="Processing Layers"):
        layer = layers[i].to(device)
        
        # FIX: Decouple temporary data from the module by using an external dictionary
        scaling_matrices = {}
        process_subset = {}
        
        if i in selected_layers:
            subset = find_linear_layers(module=layer)
            for name, module in subset.items():
                if 'experts' in name and "shared" not in name:
                    process_subset[name] = module
                    # Initialize the matrix in our external dictionary on the GPU
                    scaling_matrices[name] = torch.zeros(
                        (module.in_features, module.in_features), 
                        dtype=torch.float32, 
                        device=device
                    )
        
        # Use a closure to create a hook that can update the correct matrix in our dictionary
        def create_hook(matrix_to_update):
            def hook(_, T_input, __): # module, input, output
                inp = T_input[0].detach()
                inp = inp.view(-1, inp.shape[-1]).to(torch.float32)
                # In-place addition is more memory efficient
                matrix_to_update.add_(torch.matmul(inp.T, inp))
            return hook

        handles = []
        if scaling_matrices:
            for name, module in process_subset.items():
                handles.append(
                    module.register_forward_hook(create_hook(scaling_matrices[name]))
                )

        # Process all calibration data for the current layer
        for j in range(inps.shape[0]):
            forward_kwargs = {"attention_mask": attention_masks[j].unsqueeze(0).to(device)}
            if position_ids is not None:
                forward_kwargs["position_ids"] = position_ids[j].unsqueeze(0).to(device)
            
            # FIX: Output is computed on GPU and immediately moved to CPU
            outs[j] = layer(inps[j].unsqueeze(0).to(device), **forward_kwargs)[0].cpu()

        for h in handles:
            h.remove()
        
        # Process the results stored in our decoupled dictionary
        layer_profile = {}
        for name, raw_matrix in scaling_matrices.items():
            processed_matrix = process_scaling_matrix(raw_matrix.double(), name, device)
            layer_profile[name] = processed_matrix.to(dtype=torch.bfloat16, device="cpu")
            # Explicitly delete intermediate tensors on GPU
            del raw_matrix, processed_matrix

        # --- 4. STRICT MEMORY CLEANUP ---
        # Move the processed layer back to CPU
        layers[i] = layer.to("cpu")
        profiling_mat[i] = layer_profile
        
        # Explicitly delete all large objects created in this loop iteration
        del layer, scaling_matrices, layer_profile, process_subset, handles
        
        # Swap CPU tensors for the next iteration
        inps = outs
        outs = torch.zeros_like(inps) # Creates a new CPU tensor

        # Force Python's garbage collector and clear PyTorch's CUDA cache
        gc.collect()
        torch.cuda.empty_cache()

    return profiling_mat

if args.selected_layers is not None:
    selected_layers_list = [int(x) for x in args.selected_layers.split(',')]
else:
    selected_layers_list = None
svd_scale = get_svd_scale_v2(model, tokenizer, args.model_type, args.dataset_name, args.split, args.seed, args.seqlen, args.batch_size, args.max_samples, selected_layers_list)
if selected_layers_list is not None:
    selected_layers_str = '_'.join(map(str, selected_layers_list))
else:
    selected_layers_str = "all"

torch.save(svd_scale, f"{args.save_path}/SVD_scale_{args.model_type}_{selected_layers_str}_{args.max_samples}.pt")
