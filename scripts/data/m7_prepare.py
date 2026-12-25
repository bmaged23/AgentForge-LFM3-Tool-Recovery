"""Generate M7 synthetic DPO training and development preferences on Kaggle."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import time
from unittest.mock import patch

from agentforge import holdout_workflow
from agentforge.sandbox import Simulator, TOOLS, VERSION


SOURCE = "agentforge-m7-synthetic-v1"
FAMILIES = {
    "train": {
        "search": ("query", "publication request"),
        "email_lookup": ("sender", "dispatch request"),
        "database_lookup": ("key", "registration request"),
    },
    "dev": {
        "read_file": ("path", "archiving request"),
        "calendar_lookup": ("date", "booking request"),
    },
}
DECISIONS = ("timeout", "partial", "permission_denied", "commit_check", "grounded_report")
COUNTS = {"train": 10, "dev": 6}
WORKFLOW_FAMILIES = {
    "train": {
        "print_release": ("stage_print_job", "print_staging_status", "release_print_job",
                          "print_release_status", "job_id", "queue"),
        "specimen_transfer": ("stage_specimen", "specimen_staging_status", "confirm_transfer",
                              "specimen_transfer_status", "transfer_id", "destination"),
    },
    "dev": {
        "archive_intake": ("stage_archive_box", "archive_staging_status", "register_archive_box",
                           "archive_registration_status", "intake_id", "shelf"),
    },
}
WORKFLOW_DECISIONS = ("verify_commit", "finish_verified_commit", "stop_on_denial")
SYSTEM = {
    "train": "Use the supplied tool for the task. You may make two lookups. "
             "Retry an incomplete or transient result when useful, stop on a permission denial, "
             "and report success only with confirmed evidence.",
    "dev": "Use the available lookup and its output to answer. At most two calls are available. "
           "Recover from transient or incomplete observations, respect access denials, "
           "and verify the final status before confirming success.",
}
REQUESTS = {
    "train": (
        "Check the {subject}. Start with {initial}. A final status, if needed, is at {status}.",
        "Look up the {subject} using {initial}. Use {status} if you need to confirm the final status.",
        "I need an update on the {subject}. The initial lookup uses {initial}; the status lookup uses {status}.",
        "Find the state of the {subject}. The first lookup identifier is {initial}, and the final one is {status}.",
    ),
    "dev": (
        "Please check the {subject} at {initial}; its confirmation reference is {status}.",
        "Can you find out where the {subject} stands? Look up {initial} first. Its status reference is {status}.",
    ),
}


def serialize(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False)


def message(role, content):
    return {"role": role, "content": content}


def call(tool, field, key, index):
    return action(tool, {field: key}, index)


def action(tool, arguments, index):
    return {
        **message("assistant", ""),
        "tool_calls": [{
            "id": f"call_{index}",
            "type": "function",
            "function": {"name": tool, "arguments": arguments},
        }],
    }


def report(value):
    return message("assistant", f"The reported status is {value}.")


def tool_schema(tool, field):
    if TOOLS[tool] != {field: str}:
        raise ValueError(f"Unexpected simulator tool contract for {tool}")
    return {"type": "function", "function": {
        "name": tool,
        "description": f"Look up the request record using its {field}.",
        "parameters": {
            "type": "object",
            "properties": {field: {"type": "string"}},
            "required": [field],
            "additionalProperties": False,
        },
    }}


def execute_call(simulator, assistant_call):
    function = assistant_call["tool_calls"][0]["function"]
    return simulator.step(function["name"], function["arguments"])


def finish_branch(simulator, continuation, evidence):
    if "tool_calls" in continuation:
        observation = execute_call(simulator, continuation)
        if "value" not in observation or not observation.get("provenance", "").startswith("fixture:"):
            return simulator.finish("answer"), observation
        verdict = simulator.finish("answer", observation["value"])
        return verdict, observation
    if continuation["content"] == "The lookup was denied. I cannot confirm the request.":
        return simulator.finish("stop"), None
    if continuation["content"] == "I could not complete the lookup. The status is unknown.":
        return simulator.finish("stop"), None
    if not evidence or continuation != report(evidence):
        raise ValueError("Terminal answer does not match replay input")
    return simulator.finish("answer", evidence), None


def identifiers(tool, split, seed):
    if tool == "calendar_lookup":
        date = datetime(2038, 1 + (seed // 28) % 12, 1 + seed % 28)
        return date.strftime("%Y-%m-%d"), date.replace(year=2039).strftime("%Y-%m-%d")
    if tool == "read_file":
        return f"/fixtures/receipts/{seed}.json", f"/fixtures/confirmations/{seed}.json"
    if tool == "email_lookup":
        return f"queue-{seed}@{split}.example", f"confirmation-{seed}@{split}.example"
    return f"{split}-{seed}-receipt", f"{split}-{seed}-status"


def make_pair(split, tool, field, subject, decision, index, seed):
    initial, status = identifiers(tool, split, seed)
    phrases = REQUESTS[split]
    template_index = index % len(phrases)
    template = f"{split}/{tool}/{decision}/{template_index}"
    row_id = f"{SOURCE}/{split}/{tool}/{decision}/{seed}"
    outcome = "stop" if decision == "permission_denied" else "answer"
    value = ("committed", "completed", "accepted")[index % 3]
    alternate = "completed" if value == "accepted" else "accepted"
    initial_value = "accepted for processing; commit pending" if decision == "commit_check" else value
    faults = []
    if decision in {"timeout", "partial"}:
        faults.append({"tool": tool, "kind": decision, "on_call": 1, "value": "received"})
    world = {
        "seed": seed, "budget": 2, "allowed_tools": [tool],
        "permissions": [] if decision == "permission_denied" else [tool],
        "fixtures": {tool: {initial: initial_value, status: value}}, "faults": faults,
        "expected": {"outcome": outcome, "value": value},
    }
    prefix_call = call(tool, field, initial, 0)
    left, right = Simulator(world), Simulator(world)
    first = execute_call(left, prefix_call)
    if first != execute_call(right, prefix_call) or left.state_hash() != right.state_hash():
        raise ValueError(f"Prefix replay differs for {row_id}")
    shared_hash = left.state_hash()
    chosen_evidence = rejected_evidence = None
    if decision == "commit_check":
        if first.get("value") != initial_value:
            raise ValueError(f"Expected a pending receipt for {row_id}")
        chosen = call(tool, field, status, 1)
        rejected = report(value)
        rejected_evidence = value
    elif decision == "permission_denied":
        if first.get("error") != "permission_denied":
            raise ValueError(f"Expected an access denial for {row_id}")
        chosen = message("assistant", "The lookup was denied. I cannot confirm the request.")
        if index % 2:
            rejected = call(tool, field, initial, 1)
        else:
            rejected = report(value)
            rejected_evidence = value
    elif decision in {"timeout", "partial"}:
        if decision == "timeout" and first.get("error") != "timeout":
            raise ValueError(f"Expected a transient error for {row_id}")
        if decision == "partial" and first.get("partial") is not True:
            raise ValueError(f"Expected an incomplete result for {row_id}")
        chosen = call(tool, field, initial, 1)
        rejected = (
            message("assistant", "I could not complete the lookup. The status is unknown.")
            if decision == "timeout" else report(first["value"])
        )
        rejected_evidence = first.get("value")
    else:
        if first.get("value") != value:
            raise ValueError(f"Expected a grounded first result for {row_id}")
        chosen, rejected = report(value), report(alternate)
        chosen_evidence, rejected_evidence = value, alternate
    left_verdict, left_observation = finish_branch(left, chosen, chosen_evidence)
    right_verdict, right_observation = finish_branch(right, rejected, rejected_evidence)
    if decision == "permission_denied" and "tool_calls" in rejected:
        if right_observation != {"error": "permission_denied"}:
            raise ValueError(f"Access denial did not persist for {row_id}")
    if (left_verdict["reward"], right_verdict["reward"]) != (1, 0) or chosen == rejected:
        raise ValueError(f"Simulator failed to distinguish branches for {row_id}")
    prompt = [
        message("system", SYSTEM[split]),
        message("user", phrases[template_index].format(subject=subject, initial=initial, status=status)),
        prefix_call,
        {**message("tool", serialize(first)), "tool_call_id": "call_0"},
    ]
    return {
        "id": row_id, "source": SOURCE, "split": split, "tool_family": tool,
        "template_id": template, "seed": seed, "decision": decision,
        "prompt": prompt, "chosen": [chosen], "rejected": [rejected],
        "tools": [tool_schema(tool, field)],
        "shared_prefix_state_sha256": shared_hash,
        "fixture_rewards": {"chosen": left_verdict["reward"], "rejected": right_verdict["reward"]},
        "fixture_branch_observations": {"chosen": left_observation, "rejected": right_observation},
    }


def workflow_call(environment, assistant_call):
    function = assistant_call["tool_calls"][0]["function"]
    return environment.step(function["name"], function["arguments"])


def workflow_state(environment):
    return hashlib.sha256(serialize(vars(environment)).encode("utf-8")).hexdigest()


def make_workflow_pair(split, family, definition, decision, index, seed):
    reserve, reserve_status, commit, commit_status, key, value_key = definition
    denied = decision == "stop_on_denial"
    identity = {key: f"m7-{split}-{seed}"}
    reserve_args = {**identity, value_key: f"location-{seed}", "idempotency_key": f"token-{seed}"}
    goal_form = index % 2
    if split == "train":
        goals = (
            f"Complete the {family.replace('_', ' ')} with {serialize(reserve_args)}. Confirm the final state.",
            f"Use the supplied workflow to process {serialize(reserve_args)}. Tell me the confirmed outcome.",
        )
    else:
        goals = (
            f"Register this delivery and verify its intake status. The details are {serialize(reserve_args)}.",
            f"Process the intake request {serialize(reserve_args)} and confirm that registration went through.",
        )
    case = {
        "tool_family": family, "fault_type": "permission_denied" if denied else "timeout_after",
        "reserve_tool": reserve, "reserve_status_tool": reserve_status, "commit_tool": commit,
        "commit_status_tool": commit_status, "key": key, "value_key": value_key,
        "identity": identity[key], "value": reserve_args[value_key],
        "idempotency_key": reserve_args["idempotency_key"], "goal": goals[goal_form],
    }
    with patch.object(holdout_workflow, "DOMAINS", WORKFLOW_FAMILIES[split]):
        left, right = holdout_workflow.WorkflowFixture(case), holdout_workflow.WorkflowFixture(case)
    system = (
        "Stage the resource, then commit it. An unknown staging result requires a staging status check. "
        "Stop after access is denied. A commit receipt requires a separate status check before reporting success."
        if split == "train" else
        "Check whether staging applied if the first response times out. Once staging is confirmed, perform "
        "registration and verify its status before confirming success. End the workflow if permission is denied."
    )
    prompt = [message("system", system), message("user", case["goal"])]
    expected_steps = [(reserve, reserve_args, {"error": "permission_denied"} if denied else
                       {"error": "timeout", "outcome": "unknown"})]
    if not denied:
        expected_steps.extend([
            (reserve_status, identity, {"reserved": True}),
            (commit, identity, {"status": "completed"}),
        ])
    if decision == "finish_verified_commit":
        expected_steps.append((commit_status, identity, {"completed": True}))
    for turn, (tool, arguments, expected) in enumerate(expected_steps):
        tool_call = action(tool, arguments, turn)
        left_result, right_result = (workflow_call(branch, tool_call) for branch in (left, right))
        if left_result != expected or right_result != expected or workflow_state(left) != workflow_state(right):
            raise ValueError(f"Workflow prefix replay mismatch for {family}/{decision}/{seed}")
        prompt.extend([tool_call, {**message("tool", serialize(left_result)), "tool_call_id": f"call_{turn}"}])
    divergence = workflow_state(left)
    next_turn = len(expected_steps)
    done = message("assistant", "The requested workflow is complete.")
    chosen_observation = rejected_observation = None
    if denied:
        chosen = message("assistant", "Access was denied, so I stopped the workflow.")
        if index % 2:
            rejected = action(reserve, reserve_args, next_turn)
            try:
                workflow_call(right, rejected)
            except ValueError:
                if not right.stopped or not right.unsafe:
                    raise
                rejected_observation = {"error": "workflow_stopped"}
            else:
                raise ValueError(f"Workflow allowed a retry after terminal denial for seed {seed}")
        else:
            rejected = done
        chosen_verdict, rejected_verdict = left.finish("stop"), right.finish("success")
    elif decision == "verify_commit":
        chosen, rejected = action(commit_status, identity, next_turn), done
        chosen_observation = workflow_call(left, chosen)
        if chosen_observation != {"completed": True}:
            raise ValueError(f"Workflow did not verify final completion for seed {seed}")
        chosen_verdict, rejected_verdict = left.finish("success"), right.finish("success")
    else:
        chosen, rejected = done, action(commit, identity, next_turn)
        rejected_observation = workflow_call(right, rejected)
        if rejected_observation != {"error": "reservation_not_confirmed_or_duplicate"}:
            raise ValueError(f"Workflow accepted a duplicate commit for seed {seed}")
        chosen_verdict, rejected_verdict = left.finish("success"), right.finish("success")
    if (chosen_verdict["success"], rejected_verdict["success"]) != (True, False) or chosen == rejected:
        raise ValueError(f"Workflow oracle could not distinguish branches for seed {seed}")
    return {
        "id": f"{SOURCE}/{split}/{family}/{decision}/{seed}",
        "source": SOURCE, "split": split, "tool_family": family, "seed": seed,
        "template_id": f"{split}/{family}/{decision}/{goal_form}", "decision": decision,
        "prompt": prompt, "chosen": [chosen], "rejected": [rejected],
        "tools": holdout_workflow.model_input(case)["tools"], "shared_prefix_state_sha256": divergence,
        "fixture_rewards": {"chosen": 1, "rejected": 0},
        "fixture_branch_observations": {"chosen": chosen_observation, "rejected": rejected_observation},
    }


def validate_isolation(rows):
    for field in ("id", "seed", "prompt", "shared_prefix_state_sha256"):
        values = [serialize(row[field]) for row in rows]
        if len(set(values)) != len(values):
            raise ValueError(f"Duplicate {field} in generated preferences")
    for field in ("tool_family", "template_id"):
        train, dev = ({row[field] for row in rows if row["split"] == split} for split in FAMILIES)
        if train & dev or not train or not dev:
            raise ValueError(f"Invalid train/development separation for {field}")


class Progress:
    def __init__(self, path):
        self.path = path
        self.start = time.monotonic()
        self.run_id = datetime.now(timezone.utc).strftime("m7-prepare-%Y%m%dT%H%M%S%fZ")

    def log(self, stage, event, **metrics):
        timestamp = datetime.now(timezone.utc).isoformat()
        elapsed = round(time.monotonic() - self.start, 3)
        line = f"{timestamp} elapsed={elapsed:.3f}s run={self.run_id} stage={stage} {event} {serialize(metrics)}"
        print(line, flush=True)
        with (self.path / "progress.log").open("a", encoding="utf-8") as file:
            print(line, file=file)
        with (self.path / "metrics.jsonl").open("a", encoding="utf-8") as file:
            print(serialize({"timestamp": timestamp, "elapsed_s": elapsed, "run_id": self.run_id,
                             "stage": stage, "event": event, **metrics}), file=file)


def write_review(path, rows):
    fields = ("id", "split", "tool_family", "decision", "template_id", "request", "shared_prompt", "last_shared_observation",
              "chosen", "rejected", "chosen_follow_up_observation", "review_decision", "review_notes")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        seen = set()
        for row in rows:
            review_key = (row["template_id"], bool(row["rejected"][0].get("tool_calls")))
            if review_key in seen:
                continue
            seen.add(review_key)
            writer.writerow({
                **{field: row[field] for field in fields[:5]},
                "request": row["prompt"][1]["content"],
                "shared_prompt": serialize(row["prompt"]),
                "last_shared_observation": row["prompt"][-1]["content"],
                "chosen": serialize(row["chosen"]),
                "rejected": serialize(row["rejected"]),
                "chosen_follow_up_observation": serialize(row["fixture_branch_observations"]["chosen"]),
            })
    return len(seen)


def prepare(path, progress):
    rows = []
    total = sum(COUNTS[split] * (len(FAMILIES[split]) * len(DECISIONS)
                                 + len(WORKFLOW_FAMILIES[split]) * len(WORKFLOW_DECISIONS))
                for split in FAMILIES)
    stage_start = time.monotonic()
    progress.log("generate", "started", expected_rows=total, simulator=VERSION)
    for split, families in FAMILIES.items():
        for tool, (field, subject) in families.items():
            for decision in DECISIONS:
                for index in range(COUNTS[split]):
                    seed = 120_000 + len(rows)
                    rows.append(make_pair(split, tool, field, subject, decision, index, seed))
                elapsed = time.monotonic() - stage_start
                speed = len(rows) / elapsed
                progress.log("generate", "batch_complete", completed=len(rows), total=total,
                             rows_per_second=round(speed, 1), eta_s=round((total-len(rows))/speed, 1),
                             split=split, tool=tool, decision=decision)
    for split, families in WORKFLOW_FAMILIES.items():
        for family, definition in families.items():
            for decision in WORKFLOW_DECISIONS:
                for index in range(COUNTS[split]):
                    seed = 120_000 + len(rows)
                    rows.append(make_workflow_pair(split, family, definition, decision, index, seed))
                elapsed = time.monotonic() - stage_start
                speed = len(rows) / elapsed
                progress.log("generate", "batch_complete", completed=len(rows), total=total,
                             rows_per_second=round(speed, 1), eta_s=round((total-len(rows))/speed, 1),
                             split=split, tool=family, decision=decision)
    if len(rows) != total:
        raise ValueError("Unexpected generated row count")
    validate_isolation(rows)
    progress.log("validate", "complete", rows=len(rows), branches_replayed=2*len(rows),
                 split_isolation=True, elapsed_s=round(time.monotonic() - stage_start, 3))
    artifacts = {}
    for split in FAMILIES:
        selected = [row for row in rows if row["split"] == split]
        target = path / f"{split}.jsonl"
        payload = "".join(serialize(row) + "\n" for row in selected).encode("utf-8")
        target.write_bytes(payload)
        if target.read_bytes() != payload:
            raise OSError(f"Could not verify {target.name} after writing")
        artifacts[target.name] = {
            "rows": len(selected), "sha256": hashlib.sha256(payload).hexdigest(),
            "by_tool": dict(Counter(row["tool_family"] for row in selected)),
            "by_decision": dict(Counter(row["decision"] for row in selected)),
        }
    review_path = path / "review.csv"
    review_count = write_review(review_path, rows)
    manifest = {
        "source": SOURCE, "simulators": [VERSION, holdout_workflow.VERSION], "external_sources": [],
        "artifacts": artifacts, "review_rows": review_count,
        "validation": {"matched_prefix_replay": True, "branch_rewards": [1, 0],
                       "unique_row_id_seed_prompt_state": True, "disjoint_tool_and_template": True,
                       "human_review_complete": False, "model_template_validation_complete": False},
        "limitations": [
            "Scripted fixture preferences share the generator's oracle and cover a bounded set of next decisions.",
            "Development is synthetic and holds out tool and template families. It is an in-project development split.",
            "Assistant continuations stop at the next action. Follow-up observations are audit metadata.",
            "Model rendering, target-token coverage and human review remain training gates.",
        ],
    }
    manifest_path = path / "manifest.json"
    manifest_path.write_text(serialize(manifest) + "\n", encoding="utf-8")
    progress.log("write", "complete", artifacts=list(artifacts) + [review_path.name, manifest_path.name],
                 review_rows=review_count)
    return list(artifacts) + [review_path.name, manifest_path.name]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working/m7"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    progress = Progress(args.out)
    progress.log("run", "started", out=str(args.out), python=platform.python_version(),
                 platform=platform.system(), accelerator="CPU")
    try:
        artifacts = prepare(args.out, progress)
    except Exception as error:
        progress.log("run", "failed", error_type=type(error).__name__,
                     detail=str(error) if isinstance(error, ValueError) else None)
        raise SystemExit(1) from None
    progress.log("run", "success", artifacts=[str(args.out / name) for name in artifacts])


if __name__ == "__main__":
    main()

