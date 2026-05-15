import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from easyeditor import ROMEHyperParams, BaseEditor
import json

model_path = '/root/hugging_cache/models--gpt2-xl/snapshots/15ea56dee5df4983c59b2538573817e1667135e2'
tokenizer = GPT2Tokenizer.from_pretrained(model_path)
tokenizer.pad_token = tokenizer.eos_token

with open('task1_data.json', 'r') as f:
    data = json.load(f)

print("=" * 60)
print("Task 2: ROME 单条编辑")
print("=" * 60)

results = []
for i, item in enumerate(data):
    print(f"\n编辑第 {i + 1} 条: {item['prompt'][:40]}...")
    print(f"  {item['ground_truth']} -> {item['target_new']}")

    model = GPT2LMHeadModel.from_pretrained(model_path, torch_dtype=torch.float16).cuda()
    hparams = ROMEHyperParams.from_hparams('/root/EasyEdit/hparams/ROME/gpt2-xl.yaml')
    hparams.device = 0
    editor = BaseEditor.from_hparams(hparams)
    metrics, edited_model, _ = editor.edit(
        prompts=[item['prompt']],
        ground_truth=[item['ground_truth']],
        target_new=[item['target_new']],
        subject=[item['subject']],
        keep_original_weight=False
    )

    post = metrics.get('post', {})
    success = post.get('rewrite_acc', [0])[0] if post.get('rewrite_acc') else 0
    results.append(success)
    print(f"  结果: {'✅' if success == 1 else '❌'} ({int(success * 100)}%)")

    del model, edited_model
    torch.cuda.empty_cache()

print(f"\n总成功率: {sum(results)}/{len(results)} ({sum(results) / len(results) * 100:.1f}%)")