### 3. `baseline.py` (Task 1)

```python
import json
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

model_path = '/root/hugging_cache/models--gpt2-xl/snapshots/15ea56dee5df4983c59b2538573817e1667135e2'
model = GPT2LMHeadModel.from_pretrained(model_path)
tokenizer = GPT2Tokenizer.from_pretrained(model_path)
tokenizer.pad_token = tokenizer.eos_token

with open('task1_data.json', 'r') as f:
    data = json.load(f)

print("=" * 60)
print("Task 1: 基线测试")
print("=" * 60)

correct = 0
for i, item in enumerate(data):
    prompt = item['prompt']
    gt = item['ground_truth']
    inputs = tokenizer(prompt, return_tensors='pt')
    outputs = model.generate(**inputs, max_new_tokens=10, pad_token_id=tokenizer.eos_token_id)
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True).replace(prompt, '').strip()

    if gt.lower() in answer.lower():
        correct += 1
    print(f"{i + 1}. {answer[:50]} (期望: {gt})")

print(f"\n结果: {correct}/{len(data)} ({correct / len(data) * 100:.1f}%)")