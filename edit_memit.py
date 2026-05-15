import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from easyeditor import MEMITHyperParams, BaseEditor
import json
import time
import re

print("="*60)
print("Task 3: MEMIT 批量编辑（500条本地数据集）")
print("="*60)

with open('/root/zsre_500_ready.json', 'r') as f:
    raw_data = json.load(f)

fixed_data = []
for item in raw_data[:500]:
    prompt = item['prompt']
    words = re.findall(r'\b[A-Za-z][A-Za-z0-9]+\b', prompt)
    subject = words[-1] if words else prompt.split()[-1]
    fixed_data.append({
        "prompt": prompt,
        "target_new": item['target_new'],
        "ground_truth": item['ground_truth'],
        "subject": subject
    })

n = len(fixed_data)
prompts = [item['prompt'] for item in fixed_data]
target_new = [item['target_new'] for item in fixed_data]
ground_truth = [item['ground_truth'] for item in fixed_data]
subjects = [item['subject'] for item in fixed_data]

model_path = '/root/hugging_cache/models--gpt2-xl/snapshots/15ea56dee5df4983c59b2538573817e1667135e2'
tokenizer = GPT2Tokenizer.from_pretrained(model_path)
tokenizer.pad_token = tokenizer.eos_token
model = GPT2LMHeadModel.from_pretrained(model_path, torch_dtype=torch.float16).cuda()

hparams = MEMITHyperParams.from_hparams('/root/EasyEdit/hparams/MEMIT/gpt2-xl.yaml')
hparams.device = 0
editor = BaseEditor.from_hparams(hparams)

torch.cuda.reset_peak_memory_stats()
start = time.time()

metrics, edited_model, _ = editor.batch_edit(
    prompts=prompts,
    ground_truth=ground_truth,
    target_new=target_new,
    subject=subjects,
    keep_original_weight=False
)

elapsed = time.time() - start
mem_mb = torch.cuda.max_memory_allocated() / 1024**2

def check(prompt, expected):
    inputs = tokenizer(prompt, return_tensors='pt').to('cuda')
    outputs = edited_model.generate(**inputs, max_new_tokens=10, pad_token_id=tokenizer.eos_token_id)
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return expected.lower() in response.lower()

eval_n = min(100, n)
es = sum(1 for i in range(eval_n) if check(prompts[i], target_new[i]))

print(f"\n耗时: {elapsed:.2f} 秒 ({elapsed/60:.2f} 分钟)")
print(f"显存: {mem_mb:.0f} MB")
print(f"ES: {es}/{eval_n} = {es/eval_n*100:.1f}%")
print("="*60)