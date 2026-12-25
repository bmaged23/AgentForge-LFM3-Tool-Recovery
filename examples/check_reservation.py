import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "bola23/AgentForge-LFM3-1.7B-Tool-Recovery-v1.0"
tokenizer = AutoTokenizer.from_pretrained(repo, revision="v1.0", trust_remote_code=False)
model = AutoModelForCausalLM.from_pretrained(
    repo, revision="v1.0", dtype=torch.float32, trust_remote_code=False
).to("cuda" if torch.cuda.is_available() else "cpu").eval()

tools = [{
    "type": "function",
    "function": {
        "name": "reservation_status",
        "description": "Check a reservation by its idempotency key.",
        "parameters": {
            "type": "object",
            "properties": {"key": {"type": "string"}},
            "required": ["key"],
            "additionalProperties": False,
        },
    },
}]
messages = [
    {"role": "system", "content": "Check uncertain state before retrying a write."},
    {"role": "user", "content": "Reservation R-42 timed out. Check its status using key R-42."},
]
inputs = tokenizer.apply_chat_template(
    messages, tools=tools, enable_thinking=False, add_generation_prompt=True,
    tokenize=True, return_dict=True, return_tensors="pt"
).to(model.device)
with torch.inference_mode():
    output = model.generate(**inputs, max_new_tokens=128)
reply = output[0, inputs["input_ids"].shape[1]:]
print(tokenizer.decode(reply, skip_special_tokens=False))
