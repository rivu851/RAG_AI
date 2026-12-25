"""Static validation of an AgentSpecification. Unsafe or invalid workflows are rejected (errors), never repaired silently."""

from __future__ import annotations

from typing import Iterable

import jsonschema

from app.agentic.graphs.nodes.catalog import NODE_CONFIG_KEYS, template_paths
from app.agentic.tools.tool_registry import ToolRegistry
from app.config.settings import Settings
from app.schemas.agent import (
    AgentSpecification, NodeType, STATE_PATH, SubgraphDefinition, ToolDefinition, ValidationIssue, ValidationReport,
    WorkflowEdge, WorkflowNode,
)
from app.schemas.tenant import TenantContext
from app.utils.exceptions import NotFoundError

SECRET_KEYS = ("password", "apikey", "api_key", "token", "secret", "authorization")
APPROVAL_NODE_TYPES = {NodeType.HUMAN_APPROVAL}


class _Collector:
    def __init__(self) -> None:
        self.errors: list[ValidationIssue] = []
        self.warnings: list[ValidationIssue] = []
        self.checks: list[str] = []

    def err(self, code: str, msg: str, node: str | None = None) -> None:
        self.errors.append(ValidationIssue(code=code, message=msg, nodeId=node))

    def warn(self, code: str, msg: str, node: str | None = None) -> None:
        self.warnings.append(ValidationIssue(code=code, message=msg, nodeId=node, severity="warning"))

    def check(self, name: str) -> None:
        self.checks.append(name)


def _find_cycles(ids: Iterable[str], adj: dict[str, list[str]]) -> set[str]:
    """Return the set of nodes that sit on at least one cycle (iterative Tarjan SCC)."""
    index, low, on, stack, out, counter = {}, {}, set(), [], set(), [0]
    for root in ids:
        if root in index:
            continue
        work = [(root, iter(adj.get(root, [])))]
        index[root] = low[root] = counter[0]; counter[0] += 1; stack.append(root); on.add(root)
        while work:
            v, it = work[-1]
            adv = False
            for w in it:
                if w not in index:
                    index[w] = low[w] = counter[0]; counter[0] += 1; stack.append(w); on.add(w)
                    work.append((w, iter(adj.get(w, [])))); adv = True; break
                if w in on:
                    low[v] = min(low[v], index[w])
            if adv:
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[v])
            if low[v] == index[v]:
                comp = []
                while True:
                    w = stack.pop(); on.discard(w); comp.append(w)
                    if w == v:
                        break
                if len(comp) > 1 or v in adj.get(v, []):
                    out.update(comp)
    return out


def _validate_graph(c: _Collector, nodes: list[WorkflowNode], edges: list[WorkflowEdge], entry: str, scope: str, intents: set[str], fallback: str | None = None) -> None:
    ids = [n.id for n in nodes]
    by_id = {n.id: n for n in nodes}
    if len(set(ids)) != len(ids):
        c.err("duplicate_node_id", f"{scope}: duplicate node ids")
    if entry not in by_id:
        c.err("entry_missing", f"{scope}: entry point '{entry}' is not a node")
        return
    for e in edges:
        if e.source not in by_id or e.target not in by_id:
            c.err("edge_dangling", f"{scope}: edge {e.source}->{e.target} references an unknown node", e.source)
    if any(e.target == "__fail__" or e.source == "__fail__" for e in edges):
        c.err("reserved_id", f"{scope}: '__fail__' is reserved")
    c.check(f"{scope}:structure")
    edges = [e for e in edges if e.source in by_id and e.target in by_id]
    out: dict[str, list[WorkflowEdge]] = {i: [] for i in ids}
    for e in edges:
        out[e.source].append(e)
    adj = {i: [e.target for e in out[i]] for i in ids}
    # terminal nodes: no outgoing edges; non-terminals need a total exit
    for n in nodes:
        es = out[n.id]
        if n.type == NodeType.TERMINAL:
            if es:
                c.err("terminal_has_edges", "terminal nodes cannot have outgoing edges", n.id)
            if n.terminalStatus is None:
                c.err("terminal_status_missing", "terminal nodes must declare terminalStatus", n.id)
            continue
        if not es:
            c.err("dead_end", "non-terminal node has no outgoing edge", n.id)
            continue
        cond = [e for e in es if e.condition is not None]
        defaults = [e for e in es if e.condition is None]
        if len(defaults) > 1:
            c.err("ambiguous_edges", "more than one default/unconditional edge", n.id)
        if cond and not defaults:
            c.err("missing_default", "conditional branches need a default edge so routing is total", n.id)
        for e in cond:
            for p in [*e.condition.all, *e.condition.any]:  # type: ignore[union-attr]
                if p.field == "intent" and intents:
                    vals = p.value if isinstance(p.value, list) else [p.value]
                    for v in vals:
                        if v is not None and v != "other" and v not in intents:
                            c.err("unknown_intent", f"condition references undeclared intent '{v}'", n.id)
    c.check(f"{scope}:branching")
    # reachability (error routing via onError / workflow fallback counts as an edge)
    radj = {i: list(adj[i]) for i in ids}
    for n in nodes:
        if n.type == NodeType.TERMINAL:
            continue
        for t in (n.onError, fallback):
            if t in by_id and t != n.id and t not in radj[n.id]:
                radj[n.id].append(t)
    seen, work = {entry}, [entry]
    while work:
        for t in radj.get(work.pop(), []):
            if t not in seen:
                seen.add(t); work.append(t)
    for n in nodes:
        if n.id not in seen:
            c.err("unreachable_node", "node is not reachable from the entry point", n.id)
    for n in nodes:  # onError/fallback targets count as reachable edges
        for t in [n.onError] if n.onError else []:
            if t not in by_id:
                c.err("onerror_missing", f"onError target '{t}' does not exist", n.id)
            elif t == n.id:
                c.err("onerror_self", "onError cannot point at the node itself", n.id)
    c.check(f"{scope}:reachability")
    # termination: every reachable node must reach a terminal node
    rev: dict[str, list[str]] = {i: [] for i in ids}
    for s, ts in radj.items():
        for t in ts:
            rev[t].append(s)
    can_end, work = {n.id for n in nodes if n.type == NodeType.TERMINAL}, [n.id for n in nodes if n.type == NodeType.TERMINAL]
    if not can_end:
        c.err("no_terminal", f"{scope}: workflow has no terminal node")
    while work:
        for p in rev[work.pop()]:
            if p not in can_end:
                can_end.add(p); work.append(p)
    for n in nodes:
        if n.id in seen and n.id not in can_end:
            c.err("no_termination_path", "node cannot reach a terminal node", n.id)
    c.check(f"{scope}:termination")
    # bounded loops
    cyc = _find_cycles(ids, adj)
    for nid in cyc:
        if by_id[nid].maxVisits is None:
            c.err("unbounded_loop", "node is on a cycle and must set maxVisits", nid)
    c.check(f"{scope}:loops")
    # per-node config
    for n in nodes:
        allowed = NODE_CONFIG_KEYS[n.type]
        extra = set(n.config) - allowed
        if extra:
            c.err("config_keys", f"unsupported config keys for {n.type.value}: {sorted(extra)}", n.id)
        if any(k.lower() in SECRET_KEYS for k in n.config):
            c.err("secret_in_config", "credentials must not appear in node config", n.id)
        if n.type == NodeType.TOOL and not n.toolId:
            c.err("tool_missing", "tool nodes require toolId", n.id)
        if n.type != NodeType.TOOL and n.toolId:
            c.err("tool_on_non_tool", "only tool nodes may reference toolId", n.id)
        if n.type == NodeType.SUBGRAPH and not n.subgraphId:
            c.err("subgraph_missing", "subgraph nodes require subgraphId", n.id)
        for dest, ref in {**n.inputMapping}.items():
            if not ref.startswith("const:") and not STATE_PATH.match(ref):
                c.err("bad_mapping", f"input mapping '{dest}' uses an illegal path", n.id)
        for dest in n.outputMapping:
            if not (dest.startswith("vars.") and STATE_PATH.match(dest)):
                c.err("bad_mapping", f"output mapping target '{dest}' must be vars.<name>", n.id)
        if n.type == NodeType.STATE_UPDATE:
            for dest, ref in (n.config.get("set") or {}).items():
                if not (dest.startswith("vars.") and STATE_PATH.match(dest)) or not (str(ref).startswith("const:") or STATE_PATH.match(str(ref))):
                    c.err("bad_mapping", "state_update.set entries must map vars.<name> to a const or state path", n.id)
        if n.type == NodeType.RESPONSE:
            src = n.config.get("source", "template")
            if src not in ("rag", "template", "llm"):
                c.err("bad_response_source", "response.source must be rag|template|llm", n.id)
            if src == "template" and not n.config.get("template"):
                c.err("template_missing", "template responses need a template", n.id)
        for key in ("template", "message", "queryTemplate"):
            for path in template_paths(str(n.config.get(key, ""))):
                if not STATE_PATH.match(path):
                    c.err("bad_template", f"template placeholder '{{{path}}}' is not an allowed state path", n.id)
        if n.type == NodeType.PLANNER and not n.config.get("options"):
            c.err("planner_options", "planner needs config.options", n.id)
        if n.type == NodeType.RAG and n.config.get("mode", "answer") not in ("answer", "retrieve_only"):
            c.err("rag_mode", "rag.mode must be answer|retrieve_only", n.id)
    c.check(f"{scope}:node_config")


def validate_spec(spec: AgentSpecification, registry: ToolRegistry, tenant: TenantContext, settings: Settings) -> ValidationReport:
    c = _Collector()
    wf = spec.workflow
    # tenant / identity
    if spec.workspaceId != tenant.workspace_id or spec.assistantId != tenant.assistant_id:
        c.err("tenant_mismatch", "specification workspace/assistant do not match the authenticated tenant")
    if spec.knowledge and spec.knowledge.knowledgeBaseId != tenant.knowledge_base_id:
        c.err("kb_mismatch", "specification knowledge base does not match the authenticated tenant")
    c.check("tenant")
    # limits
    p = spec.policies
    for name, val, ceil in (("maxSteps", p.maxSteps, settings.agent_max_steps_ceiling), ("maxToolCalls", p.maxToolCalls, settings.agent_max_tool_calls_ceiling),
                            ("timeoutSeconds", p.timeoutSeconds, settings.agent_timeout_ceiling_seconds), ("maxTokens", p.maxTokens, settings.agent_max_tokens_ceiling)):
        if val > ceil:
            c.err("limit_above_ceiling", f"policies.{name}={val} exceeds the platform ceiling {ceil}")
    if p.maxConcurrentRuns > settings.agent_max_concurrent_runs_per_workspace:
        c.err("limit_above_ceiling", "policies.maxConcurrentRuns exceeds the platform ceiling")
    c.check("limits")
    intents = {i.name for i in spec.intents}
    _validate_graph(c, wf.nodes, wf.edges, wf.entryPoint, "workflow", intents, wf.fallbackNode)
    by_id = {n.id: n for n in wf.nodes}
    if wf.fallbackNode and wf.fallbackNode not in by_id:
        c.err("fallback_missing", f"fallbackNode '{wf.fallbackNode}' does not exist")
    # subgraphs
    subs: dict[str, SubgraphDefinition] = {}
    for s in wf.subgraphs:
        if s.id in subs:
            c.err("duplicate_subgraph", f"duplicate subgraph '{s.id}'")
        subs[s.id] = s
        _validate_graph(c, s.nodes, s.edges, s.entryPoint, f"subgraph:{s.id}", intents)
        for sch_name in ("inputSchema", "outputSchema"):
            try:
                jsonschema.Draft202012Validator.check_schema(getattr(s, sch_name) or {"type": "object"})
            except jsonschema.SchemaError as exc:
                c.err("subgraph_schema", f"{s.id}.{sch_name}: {exc.message[:100]}")
        if s.timeoutSeconds > p.timeoutSeconds or s.maxSteps > p.maxSteps:
            c.err("subgraph_limits", f"subgraph '{s.id}' limits exceed the agent's limits")
        for n in s.nodes:
            if n.type == NodeType.SUBGRAPH:
                c.err("nested_subgraph", "subgraphs cannot contain subgraph nodes", n.id)
            if n.type in APPROVAL_NODE_TYPES:
                c.err("subgraph_approval", "approval nodes are not allowed inside subgraphs", n.id)
            if n.type == NodeType.TOOL and n.toolId not in s.permittedToolIds:
                c.err("subgraph_tool_not_permitted", f"tool '{n.toolId}' is not in the subgraph's permittedToolIds", n.id)
    for n in wf.nodes:
        if n.type == NodeType.SUBGRAPH and n.subgraphId not in subs:
            c.err("subgraph_unknown", f"unknown subgraph '{n.subgraphId}'", n.id)
    c.check("subgraphs")
    # tools
    all_tool_nodes = [(n, None) for n in wf.nodes if n.type == NodeType.TOOL] + [(n, s) for s in wf.subgraphs for n in s.nodes if n.type == NodeType.TOOL]
    resolved: dict[str, ToolDefinition] = {}
    for tid in spec.toolIds:
        try:
            resolved[tid] = registry.get(tenant.workspace_id, tid)
        except NotFoundError:
            c.err("tool_unknown", f"tool '{tid}' is not in this workspace's tool registry")
    for tid, t in resolved.items():
        if not t.enabled:
            c.err("tool_disabled", f"tool '{tid}' is disabled")
        if t.workspaceId not in ("platform", tenant.workspace_id):
            c.err("tool_foreign", f"tool '{tid}' belongs to another workspace")
        missing = [sc for sc in t.requiredScopes if sc not in p.grantedScopes]
        if missing:
            c.err("scope_not_granted", f"tool '{tid}' needs scopes not granted to the agent: {missing}")
        for prob in registry.validate_definition(t):
            c.err("tool_definition", f"tool '{tid}': {prob}")
    gates = {g.forNode for g in wf.approvalGates}
    for g in wf.approvalGates:
        if g.forNode not in by_id or by_id[g.forNode].type != NodeType.TOOL:
            c.err("gate_target", f"approval gate targets '{g.forNode}', which is not a tool node")
    for n, sub in all_tool_nodes:
        if n.toolId not in spec.toolIds:
            c.err("tool_not_in_spec", f"node uses tool '{n.toolId}' that is not listed in toolIds", n.id)
            continue
        t = resolved.get(n.toolId or "")
        if not t:
            continue
        unfed = sorted(set((t.inputSchema or {}).get("required", [])) - set(n.inputMapping))
        if unfed:
            c.err("tool_inputs_missing", f"tool '{t.toolId}' needs inputs the node never provides: {unfed}", n.id)
        need_gate = t.requiresApproval or (t.sideEffects and t.riskLevel.value == "high")
        if need_gate and sub is None and n.id not in gates:
            c.err("approval_gate_missing", f"tool '{t.toolId}' requires approval but node has no approval gate", n.id)
        if t.sideEffects and n.retry.maxAttempts > 1 and not t.supportsIdempotencyKey:
            c.err("unsafe_retry", "side-effecting tools without idempotency support cannot be retried", n.id)
        if n.retry.maxAttempts > p.maxRetries + 1:
            c.err("retry_above_policy", "node retry attempts exceed policies.maxRetries", n.id)
        if n.timeoutSeconds > p.timeoutSeconds:
            c.err("node_timeout", "node timeout exceeds the agent timeout", n.id)
    for n in wf.nodes:
        if n.type == NodeType.RAG and spec.knowledge is None:
            c.err("rag_without_kb", "rag nodes require a knowledge configuration", n.id)
        if n.type == NodeType.RAG and "rag_search" not in spec.toolIds:
            c.warn("rag_tool_unlisted", "rag node without 'rag_search' in toolIds", n.id)
    c.check("tools")
    c.check("approval_gates")
    # intents / slots
    names = [i.name for i in spec.intents]
    if len(names) != len(set(names)):
        c.err("duplicate_intent", "duplicate intent names")
    if any(n.type == NodeType.INTENT_CLASSIFIER for n in wf.nodes) and not spec.intents:
        c.err("no_intents", "an intent_classifier node needs declared intents")
    for n in wf.nodes:
        if n.type == NodeType.SLOT_COLLECTION:
            declared = {s.name for s in spec.slots}
            bad = [s for s in n.config.get("slots", []) if s not in declared]
            if bad:
                c.err("unknown_slot", f"unknown slots {bad}", n.id)
    for s in spec.slots:
        if s.type == "enum" and not s.enum:
            c.err("enum_empty", f"slot '{s.name}' is an enum without values")
    c.check("intents_slots")
    return ValidationReport(valid=not c.errors, errors=c.errors, warnings=c.warnings, checks=c.checks)
