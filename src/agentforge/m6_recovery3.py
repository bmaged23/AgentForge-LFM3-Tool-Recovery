"""Third version of the M6 recovery demonstrations: role-specific tool descriptions and a larger set."""
from types import SimpleNamespace

from . import m6_domains3
from .m6_data import build as _build, domains as _domains
from .m6_recovery2 import POOLS

VERSION = 'm6-recovery-3'
SEEDS = {'train': 'agentforge-m6r3-train-v1', 'dev': 'agentforge-m6r3-dev-v1'}
TASKS = {'train': {'stateful': 8, 'verification': 8, 'workflow': 16, 'arguments': 8, 'decision': 14},
         'dev': {'stateful': 4, 'verification': 4, 'workflow': 6, 'arguments': 4, 'decision': 5}}
CONFIG = SimpleNamespace(version=VERSION, seeds=SEEDS, domains=m6_domains3.DOMAINS, goals=m6_domains3.GOALS,
                         notes=m6_domains3.NOTES, policies=m6_domains3.POLICIES, descriptions=m6_domains3.TOOL_DESCRIPTIONS,
                         pools=POOLS, tasks=lambda split, pool: TASKS[split][pool],
                         workflow_roles=m6_domains3.WORKFLOW_ROLES)


def build(split):
    return _build(split, cfg=CONFIG)


def domains(split):
    return _domains(split, CONFIG)
