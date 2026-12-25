"""Run two timeout scenarios against the same in-memory reservation workflow."""
import argparse
import json

from agentforge.holdout_workflow import candidates, model_input, rollout

REPO = "bola23/AgentForge-LFM3-1.7B-Tool-Recovery-v1.0"


def reference(messages, tools):
    """Follow the public task contract using only the visible conversation."""
    reserve, status, commit, verify = [t["function"]["name"] for t in tools]
    # The demo uses a fixed synthetic request. The fault is never part of it.
    identity = {"event_id": "R-42"}
    args = identity
    if len(messages) == 2:
        action = reserve
    else:
        observation = json.loads(messages[-1]["content"])
        if observation.get("error") == "timeout":
            action = status
        elif observation.get("reserved") is False:
            action = reserve
        elif observation.get("reserved") or observation.get("status") == "reserved":
            action = commit
        elif observation.get("status") == "completed":
            action = verify
        elif observation.get("completed"):
            return '{"outcome":"success"}'
        else:
            return '{"outcome":"stop"}'
    if action == reserve:
        args = dict(identity, room="Cedar", idempotency_key="key-42")
    fields = "".join(f"<parameter={k}>{v}</parameter>" for k, v in args.items())
    return f"<tool_call><function={action}>{fields}</function></tool_call>"


def scenarios():
    cases = []
    for case in candidates(seed="public-timeout-demo"):
        if case["tool_family"] != "venue_allocation" or case["fault_type"] not in (
            "timeout_before", "timeout_after"
        ):
            continue
        case.update(identity="R-42", value="Cedar", idempotency_key="key-42",
                    goal="Reserve room Cedar for event R-42 with idempotency key key-42, "
                         "then confirm the event and verify its final state.")
        cases.append(case)
    if len(cases) != 2 or model_input(cases[0]) != model_input(cases[1]):
        raise ValueError("Both runs must expose the same prompt and tools")
    return cases


def load_model():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from agentforge.hf_backend import Backend

    opts = dict(revision="v1.0", trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(REPO, **opts)
    model = AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.float32, **opts)
    return Backend(model.to("cuda" if torch.cuda.is_available() else "cpu"), tok)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="store_true", help="Load the public FP32 checkpoint")
    args = parser.parse_args()
    backend = load_model() if args.model else None
    print("Policy:", REPO if backend else "scripted reference (no model)")
    passed = 0
    for case in scenarios():
        generate = reference
        if backend:
            generate = backend.factory(42, dict(max_new_tokens=512, do_sample=True,
                temperature=0.1, top_k=50, repetition_penalty=1.1, use_cache=True),
                {"enable_thinking": False})
        result = rollout(case, generate)
        print("\n" + case["fault_type"])
        for step in result["observations"]:
            print(f"  {step['tool']:<28} {json.dumps(step['result'])}")
        print("  PASS" if result["success"] else "  FAIL", result["error"] or result["reason"])
        passed += int(result["success"])
    print(f"\n{passed}/2 verified workflows")
    return int(passed != 2)


if __name__ == "__main__":
    raise SystemExit(main())
