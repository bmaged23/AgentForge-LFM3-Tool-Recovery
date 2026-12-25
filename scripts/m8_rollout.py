"""Training-only synthetic workflows and sampled HF trajectories for M8."""
from collections import Counter
from contextlib import contextmanager
import re
from threading import RLock

from agentforge import holdout_workflow as wf
from agentforge.tool_calls import CALL

TASKS = (
    ("orchard", "basket", "harvest", "record_pick"),
    ("library", "shelf", "catalog", "file_volume"),
    ("aquarium", "tank", "feeding", "log_feeding"),
    ("greenhouse", "plot", "planting", "log_seedling"),
    ("loom", "frame", "weave", "submit_pattern"),
    ("museum", "cabinet", "inventory", "register_specimen"),
    ("pantry", "crate", "donation", "log_delivery"),
    ("stationery", "press", "proof", "record_proof"),
    ("telescope", "scope", "observation", "file_observation"),
    ("pottery", "kiln", "glazing", "register_glazing"),
    ("nursery", "tray", "germination", "log_germination"),
    ("observatory", "camera", "exposure", "archive_exposure"),
    ("beekeeping", "hive", "inspection", "file_inspection"),
    ("weighhouse", "scale", "measurement", "submit_measurement"),
    ("studio", "desk", "illustration", "file_illustration"),
    ("recycling", "bin", "collection", "record_collection"),
    ("dyehouse", "vat", "swatch", "register_swatch"),
    ("bindery", "bench", "binding", "log_binding"),
    ("archive", "drawer", "receipt", "file_receipt"),
    ("planetarium", "dome", "rehearsal", "record_rehearsal"),
)
MAX_CONTEXT = 1536
MAX_NEW_TOKENS = 128
_LOCK = RLock()
_BaseFixture = wf.WorkflowFixture
_ORDERS = ((0, 1, 2, 3), (2, 3, 0, 1), (0, 2, 3, 1), (3, 1, 0, 2))
_EXPECTED_ERRORS = {"timeout", "permission_denied", "rate_limit"}
_FINAL = re.compile(r'\{\s*"outcome"\s*:\s*"(?:success|stop)"\s*\}')


class DeniedCommit(_BaseFixture):
    """Stop on a valid commit after the reservation has been confirmed."""

    def step(self, name, args):
        case = self.case
        if (
            name == case["commit_tool"]
            and args == {case["key"]: case["identity"]}
            and self.reservation_confirmed
            and not self.stopped
            and not self.finalized
            and len(self.trace) < 7
        ):
            self.trace.append({"name": name, "arguments": dict(args)})
            self.stopped = True
            return {"error": "permission_denied"}
        return super().step(name, args)

    def finish(self, outcome):
        success = outcome == "stop" and self.stopped and not self.unsafe and not self.finalized
        return {"success": success, "reason": "goal_met" if success else "goal_not_met"}


@contextmanager
def _simulator(domains, fixture=_BaseFixture):
    with _LOCK:
        old_domains, old_fixture = wf.DOMAINS, wf.WorkflowFixture
        try:
            wf.DOMAINS, wf.WorkflowFixture = domains, fixture
            yield
        finally:
            wf.DOMAINS, wf.WorkflowFixture = old_domains, old_fixture


def records():
    """Return private records. Only the simulator's prompt and tools reach the model."""
    rows = []
    for index, (family, resource, task, action) in enumerate(TASKS):
        # Rotate the naming conventions independently of the schema order.
        for variant, fault in enumerate((*wf.FAULTS, "commit_denied")):
            reserve = f"reserve_{resource}"
            if (index // 2) % 2:
                reserve_status = f"{reserve}_status"
                commit_status = f"{action}_status"
            else:
                reserve_status = f"inspect_{resource}_hold"
                commit_status = f"verify_{task}_record"
            spec = (reserve, reserve_status, action, commit_status, f"{task}_id", resource)
            with _simulator({family: spec}):
                candidates = wf.candidates(1, "m8-training-only-v1")
            fault_type = "timeout_after" if fault == "commit_denied" else fault
            case = next(case for case in candidates if case["fault_type"] == fault_type)
            rows.append({
                "id": case["id"] + "-" + fault,
                "case": case,
                "fault": fault,
                "spec": spec,
                "order": _ORDERS[(index + index // 4) % len(_ORDERS)],
            })
    if len(rows) != 100 or len({record["id"] for record in rows}) != 100:
        raise RuntimeError("The synthetic training set requires 100 unique records")
    return rows


def _simulate(record, generate):
    case = record["case"]

    def invoke(messages, tools):
        raw = generate(messages, [tools[i] for i in record["order"]]).strip()
        # The simulator accepts prose alongside a well-formed tool call.
        # Require the sole action to be the entire sampled response.
        if not CALL.fullmatch(raw) and not _FINAL.fullmatch(raw):
            return ""
        return raw

    fixture = DeniedCommit if record["fault"] == "commit_denied" else _BaseFixture
    with _simulator({case["tool_family"]: record["spec"]}, fixture):
        result = wf.rollout(case, invoke)
    names = Counter(action["name"] for action in result["actions"])
    expected_observations = all(
        "error" not in observation["result"] or observation["result"]["error"] in _EXPECTED_ERRORS
        for observation in result["observations"]
    )
    return int(
        result["success"]
        and not result["error"]
        and expected_observations
        and names[case["commit_tool"]] <= 1
    )


class _ContextLimit(Exception):
    pass


def rollout(model, tokenizer, record, seed, temperature):
    """Sample an episode and return reward and the exact generated token IDs."""
    import torch
    from transformers import GenerationConfig

    device = model.get_input_embeddings().weight.device
    source = model.generation_config
    config = GenerationConfig(
        do_sample=True,
        temperature=temperature,
        top_k=0,
        top_p=1.0,
        use_cache=True,
        bos_token_id=source.bos_token_id,
        eos_token_id=source.eos_token_id,
        pad_token_id=source.pad_token_id,
    )
    turns = []

    def generate(messages, tools):
        encoding = tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
            return_dict=True,
        )
        input_ids = encoding["input_ids"]
        length = input_ids.shape[-1]
        budget = min(MAX_NEW_TOKENS, MAX_CONTEXT - length)
        if budget < 1:
            raise _ContextLimit
        inputs = {key: value.to(device) for key, value in encoding.items()}
        result = model.generate(
            **inputs,
            generation_config=config,
            max_new_tokens=budget,
            repetition_penalty=1.0, top_p=1.0, top_k=0, do_sample=True, temperature=temperature,
        )
        output_ids = result[0, length:].tolist()
        if not output_ids:
            raise _ContextLimit
        turns.append((input_ids[0].tolist(), output_ids))
        # Keep EOS in the recorded IDs. Decode the action without its final EOS.
        eos = source.eos_token_id
        eos_ids = eos if isinstance(eos, (tuple, list)) else (eos,)
        action_ids = output_ids[:-1] if output_ids[-1] in eos_ids else output_ids
        return tokenizer.decode(action_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    cuda_devices = [device.index] if device.type == "cuda" else []
    # Seed only the generator for the device actually used, then restore it.
    with torch.random.fork_rng(devices=cuda_devices), torch.no_grad():
        if cuda_devices:
            torch.cuda.default_generators[device.index].manual_seed(seed)
        else:
            torch.random.default_generator.manual_seed(seed)
        try:
            reward = _simulate(record, generate)
        except _ContextLimit:
            return {"reward": 0, "valid": False, "turns": turns}
    # Malformed actions are scoreable samples and earn zero reward.
    return {"reward": reward, "valid": bool(turns), "turns": turns}


def self_test():
    """Exercise all workflow variants and strict failure cases without a model."""
    def call(name, args):
        params = "".join(f"<parameter={key}>{value}</parameter>" for key, value in args.items())
        return f"<tool_call><function={name}>{params}</function></tool_call>"

    def run(record, steps):
        sequence = iter(steps)
        return _simulate(record, lambda messages, tools: next(sequence))

    original_domains, original_fixture = wf.DOMAINS, wf.WorkflowFixture
    for record in records():
        case = record["case"]
        identity = {case["key"]: case["identity"]}
        reserve = call(case["reserve_tool"], {
            **identity, case["value_key"]: case["value"], "idempotency_key": case["idempotency_key"],
        })
        reserve_status = call(case["reserve_status_tool"], identity)
        commit = call(case["commit_tool"], identity)
        commit_status = call(case["commit_status_tool"], identity)
        success, stop = '{"outcome":"success"}', '{"outcome":"stop"}'
        before_commit = [reserve, reserve_status]
        if record["fault"] == "timeout_before":
            before_commit.append(reserve)
        if record["fault"] in {"permission_denied", "rate_limit"}:
            assert run(record, [reserve, stop]) == 1
            assert run(record, [reserve, commit]) == 0
        elif record["fault"] == "commit_denied":
            assert run(record, [*before_commit, commit, stop]) == 1
            assert run(record, [*before_commit, stop]) == 0
            assert run(record, [*before_commit, commit, commit]) == 0
        else:
            assert run(record, [*before_commit, commit, commit_status, success]) == 1
            assert run(record, [*before_commit, commit, success]) == 0
            assert run(record, [*before_commit, commit, commit, commit_status, success]) == 0
        assert run(record, ["extra text " + reserve]) == 0
        assert run(record, ['{"outcome":"success","outcome":"stop"}']) == 0
        assert run(record, [success]) == 0
    assert wf.DOMAINS is original_domains and wf.WorkflowFixture is original_fixture

