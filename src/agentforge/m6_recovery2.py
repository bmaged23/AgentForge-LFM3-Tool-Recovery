"""Second version of the M6 recovery demonstrations (more families, wordings and no-tool cases)."""
from types import SimpleNamespace

from . import holdout_arguments_v2, holdout_choice_v2, holdout_stateful, holdout_verification, holdout_workflow
from . import m6_domains2
from .m6_data import V1, build as _build, domains as _domains

VERSION = 'm6-recovery-2'
SEEDS = {'train': 'agentforge-m6r2-train-v1', 'dev': 'agentforge-m6r2-dev-v1'}
POOLS = {'stateful': holdout_stateful, 'verification': holdout_verification, 'workflow': holdout_workflow,
         'decision': holdout_choice_v2, 'arguments': holdout_arguments_v2}
TASKS = {'train': {'stateful': 5, 'verification': 5, 'workflow': 5, 'arguments': 5, 'decision': 12},
         'dev': {'stateful': 4, 'verification': 4, 'workflow': 4, 'arguments': 4, 'decision': 5}}
CONFIG = SimpleNamespace(version=VERSION, seeds=SEEDS, domains=m6_domains2.DOMAINS, goals=m6_domains2.GOALS,
                         notes=m6_domains2.NOTES, policies=m6_domains2.POLICIES, descriptions=m6_domains2.TOOL_DESCRIPTIONS,
                         pools=POOLS, tasks=lambda split, pool: TASKS[split][pool],
                         workflow_roles=('write', 'status', 'write', 'status'))


def build(split):
    return _build(split, cfg=CONFIG)


def domains(split):
    return _domains(split, CONFIG)
