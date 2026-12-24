"""Workflow schema, restricted conditions and the static validator (MOCKED registry/LLM; no real services)."""

import pytest
from pydantic import ValidationError

from app.agentic.factory.agent_builder import build_agent
from app.agentic.factory.agent_validator import validate_spec
from app.agentic.graphs.conditions import eval_condition, resolve_path
from app.schemas.agent import (
    AgentSpecification, ApprovalGate, NodeType, Predicate, RetryPolicy, SubgraphDefinition, WorkflowCondition, WorkflowEdge, WorkflowNode,
)
from app.utils.exceptions import BadRequestError
from tests.fixtures.agent_support import build_agent_env, gen


@pytest.fixture(scope="module")
def ae():
    return build_agent_env()


@pytest.fixture(scope="module")
def specs(ae):
    return {k: gen(ae, k) for k in ("support", "order", "lead")}


def report(ae, spec):
    return validate_spec(spec, ae.pipeline.registry, ae.tenant, ae.pipeline.settings)


def codes(ae, spec):
    return {e.code for e in report(ae, spec).errors}


def mutate(spec: AgentSpecification, fn) -> AgentSpecification:
    s = spec.model_copy(deep=True)
    fn(s)
    return s


# ---------------------------------------------------------------- valid
@pytest.mark.parametrize("key", ["support", "order", "lead"])
def test_generated_specs_validate(ae, specs, key):
    r = report(ae, specs[key])
    assert r.valid, [e.message for e in r.errors]
    assert {"workflow:structure", "workflow:reachability", "workflow:termination", "workflow:loops", "tools", "approval_gates"} <= set(r.checks)


@pytest.mark.parametrize("key", ["support", "order", "lead"])
def test_valid_specs_compile_to_langgraph(ae, specs, key):
    res = build_agent(specs[key], ae.pipeline.registry, ae.tenant, ae.pipeline.settings)
    assert res.status.value == "BUILT" and res.nodeCount >= 5 and len(res.specHash) == 64


def test_builder_refuses_invalid_spec(ae, specs):
    bad = mutate(specs["support"], lambda s: s.workflow.edges.pop())
    with pytest.raises(BadRequestError):
        build_agent(bad, ae.pipeline.registry, ae.tenant, ae.pipeline.settings)


# ---------------------------------------------------------------- invalid graphs
def test_unknown_entry_point_rejected(ae, specs):
    assert "entry_missing" in codes(ae, mutate(specs["support"], lambda s: setattr(s.workflow, "entryPoint", "nope")))


def test_dangling_edge_rejected(ae, specs):
    assert "edge_dangling" in codes(ae, mutate(specs["support"], lambda s: s.workflow.edges.append(WorkflowEdge(source="finalize", target="ghost"))))


def test_unreachable_node_rejected(ae, specs):
    assert "unreachable_node" in codes(ae, mutate(specs["support"], lambda s: s.workflow.nodes.append(WorkflowNode(id="orphan", type=NodeType.ROUTER))))


def test_dead_end_and_missing_terminal_rejected(ae, specs):
    def drop_terminals(s):
        s.workflow.nodes = [n for n in s.workflow.nodes if n.type != NodeType.TERMINAL]
        s.workflow.edges = [e for e in s.workflow.edges if e.target not in ("end_ok", "end_failed", "end_blocked")]
    c = codes(ae, mutate(specs["support"], drop_terminals))
    assert "no_terminal" in c and "dead_end" in c


def test_conditional_branch_without_default_rejected(ae, specs):
    def f(s):
        s.workflow.edges = [e for e in s.workflow.edges if not (e.source == "retrieve_knowledge" and e.condition is None)]
    assert "missing_default" in codes(ae, mutate(specs["support"], f))


def test_two_defaults_are_ambiguous(ae, specs):
    assert "ambiguous_edges" in codes(ae, mutate(specs["support"], lambda s: s.workflow.edges.append(WorkflowEdge(source="finalize", target="end_failed"))))


def test_unbounded_loop_rejected_and_bounded_loop_allowed(ae, specs):
    def loop(s, bound):
        s.workflow.edges = [e for e in s.workflow.edges if not (e.source == "escalate_unanswered")]
        s.workflow.edges.append(WorkflowEdge(source="escalate_unanswered", target="retrieve_knowledge"))
        if bound:
            for n in s.workflow.nodes:
                if n.id in ("retrieve_knowledge", "escalate_unanswered"):
                    n.maxVisits = 2
    assert "unbounded_loop" in codes(ae, mutate(specs["support"], lambda s: loop(s, False)))
    assert "unbounded_loop" not in codes(ae, mutate(specs["support"], lambda s: loop(s, True)))


def test_condition_on_undeclared_intent_rejected(ae, specs):
    def f(s):
        e = next(e for e in s.workflow.edges if e.source == "classify_intent" and e.condition)
        e.condition = WorkflowCondition(all=[Predicate(field="intent", op="eq", value="invented_intent")])
    assert "unknown_intent" in codes(ae, mutate(specs["support"], f))


# ---------------------------------------------------------------- restricted conditions
@pytest.mark.parametrize("field", ["__class__", "vars.__globals__", "os.system", "slots.a b", "state.x", "tool.x", "vars.UPPER"])
def test_condition_fields_are_restricted_to_whitelisted_paths(field):
    with pytest.raises(ValidationError):
        Predicate(field=field, op="eq", value=1)


def test_conditions_are_data_not_code():
    with pytest.raises(ValidationError):
        WorkflowCondition.model_validate({"expression": "1 == 1"})
    with pytest.raises(ValidationError):
        Predicate.model_validate({"field": "intent", "op": "__import__('os')", "value": 1})
    with pytest.raises(ValidationError):
        Predicate(field="rag.best_score", op="gt", value="not-a-number")


def test_condition_evaluation():
    st = {"currentIntent": "order_status", "slots": {"email": "a@b.co"}, "rag": {"sufficient": True, "best_score": 0.7}, "toolResults": {"call_x": {"verified": False}},
          "slotsMissing": ["name"], "approval": {"status": "denied"}, "lastError": {"code": "tool_error"}}
    p = lambda f, o, v=None: WorkflowCondition(all=[Predicate(field=f, op=o, value=v)])
    assert eval_condition(st, p("intent", "in", ["order_status", "x"]))
    assert eval_condition(st, p("tool.call_x.verified", "eq", False))
    assert eval_condition(st, p("rag.best_score", "gte", 0.5)) and not eval_condition(st, p("rag.best_score", "gt", 0.9))
    assert eval_condition(st, p("slots_missing_count", "gt", 0)) and eval_condition(st, p("last_error", "eq", "tool_error"))
    assert eval_condition(st, p("slots.phone", "not_exists")) and eval_condition(st, p("approval.status", "in", ["denied", "expired"]))
    assert eval_condition(st, WorkflowCondition(any=[Predicate(field="intent", op="eq", value="zzz"), Predicate(field="slots.email", op="exists")]))
    with pytest.raises(ValueError):
        resolve_path(st, "__class__")


# ---------------------------------------------------------------- tools / permissions / approvals
def test_unknown_tool_rejected(ae, specs):
    def f(s):
        s.toolIds.append("shell_exec")
    assert "tool_unknown" in codes(ae, mutate(specs["order"], f))


def test_node_using_tool_missing_from_spec_rejected(ae, specs):
    assert "tool_not_in_spec" in codes(ae, mutate(specs["order"], lambda s: setattr(s, "toolIds", [t for t in s.toolIds if t != "order_lookup"])))


def test_other_workspace_tool_is_not_resolvable(ae, specs):
    ae2 = build_agent_env()
    ae2.pipeline.registry._static[("ws_2", "secret_tool")] = next(t for t in ae2.pipeline.registry.list("ws_2") if t.toolId == "order_lookup").model_copy(update={"toolId": "secret_tool", "workspaceId": "ws_2"})
    assert "tool_unknown" in codes(ae2, mutate(specs["order"], lambda s: s.toolIds.append("secret_tool")))


def test_missing_approval_gate_rejected(ae, specs):
    assert "approval_gate_missing" in codes(ae, mutate(specs["lead"], lambda s: setattr(s.workflow, "approvalGates", [])))


def test_gate_must_target_a_tool_node(ae, specs):
    assert "gate_target" in codes(ae, mutate(specs["lead"], lambda s: s.workflow.approvalGates.append(ApprovalGate(forNode="finalize"))))


def test_scope_not_granted_rejected(ae, specs):
    assert "scope_not_granted" in codes(ae, mutate(specs["lead"], lambda s: setattr(s.policies, "grantedScopes", [])))


def test_unsafe_retry_of_non_idempotent_side_effect_rejected(ae, specs):
    ae2 = build_agent_env()
    t = ae2.pipeline.registry._static[("ws_1", "create_lead")]
    ae2.pipeline.registry._static[("ws_1", "create_lead")] = t.model_copy(update={"supportsIdempotencyKey": False})
    def f(s):
        next(n for n in s.workflow.nodes if n.toolId == "create_lead").retry = RetryPolicy(maxAttempts=2)
    assert "unsafe_retry" in codes(ae2, mutate(specs["lead"], f))


@pytest.mark.parametrize("name,val", [("maxSteps", 100), ("maxToolCalls", 50), ("timeoutSeconds", 1000), ("maxTokens", 100_000)])
def test_limits_above_platform_ceiling_rejected(ae, specs, name, val):
    """Schema allows these values; the platform ceilings (settings) reject them."""
    assert "limit_above_ceiling" in codes(ae, mutate(specs["support"], lambda s: setattr(s.policies, name, val)))


def test_absurd_limits_rejected_by_schema():
    from app.schemas.agent import ExecutionPolicy
    with pytest.raises(ValidationError):
        ExecutionPolicy(maxSteps=100_000)


def test_tenant_mismatch_rejected(ae, specs):
    assert "tenant_mismatch" in codes(ae, mutate(specs["support"], lambda s: setattr(s, "workspaceId", "ws_other")))
    assert "kb_mismatch" in codes(ae, mutate(specs["support"], lambda s: setattr(s.knowledge, "knowledgeBaseId", "kb_other")))


# ---------------------------------------------------------------- node config hygiene
def test_unknown_config_keys_and_secrets_rejected(ae, specs):
    def f(s):
        n = next(n for n in s.workflow.nodes if n.type == NodeType.RAG)
        n.config["python"] = "import os"
    assert "config_keys" in codes(ae, mutate(specs["support"], f))

    def g(s):
        next(n for n in s.workflow.nodes if n.type == NodeType.RAG).config["apiKey"] = "x"
    assert "secret_in_config" in codes(ae, mutate(specs["support"], g))


def test_bad_template_and_mapping_paths_rejected(ae, specs):
    def f(s):
        n = next(n for n in s.workflow.nodes if n.id.startswith("reply_"))
        n.config["template"] = "Hi {__class__.__mro__}"
    assert "bad_template" in codes(ae, mutate(specs["lead"], f))

    def g(s):
        next(n for n in s.workflow.nodes if n.toolId == "create_lead").inputMapping["name"] = "os.environ"
    assert "bad_mapping" in codes(ae, mutate(specs["lead"], g))


def test_reserved_node_id_rejected(ae, specs):
    assert "reserved_id" in codes(ae, mutate(specs["support"], lambda s: s.workflow.edges.append(WorkflowEdge(source="finalize", target="__fail__"))))


# ---------------------------------------------------------------- subgraphs
def sub(tools=("order_lookup",), permitted=("order_lookup",), extra_nodes=()):
    nodes = [WorkflowNode(id="s_call", type=NodeType.TOOL, toolId=tools[0], inputMapping={"order_id": "slots.order_id", "email": "slots.email"}),
             WorkflowNode(id="s_end", type=NodeType.TERMINAL, terminalStatus="COMPLETED"), *extra_nodes]
    return SubgraphDefinition(id="lookup_sub", entryPoint="s_call", nodes=nodes, edges=[WorkflowEdge(source="s_call", target="s_end", default=True)],
                              inputSchema={"type": "object"}, outputSchema={"type": "object"}, permittedToolIds=list(permitted))


def test_subgraph_tool_must_be_permitted(ae, specs):
    s = mutate(specs["order"], lambda s: s.workflow.subgraphs.append(sub(permitted=())))
    assert "subgraph_tool_not_permitted" in codes(ae, s)


def test_nested_subgraph_and_subgraph_approval_rejected(ae, specs):
    extra = (WorkflowNode(id="nest", type=NodeType.SUBGRAPH, subgraphId="lookup_sub"), WorkflowNode(id="appr", type=NodeType.HUMAN_APPROVAL, config={"action": "x"}))
    c = codes(ae, mutate(specs["order"], lambda s: s.workflow.subgraphs.append(sub(extra_nodes=extra))))
    assert {"nested_subgraph", "subgraph_approval"} <= c


def test_valid_subgraph_accepted(ae, specs):
    r = report(ae, mutate(specs["order"], lambda s: s.workflow.subgraphs.append(sub())))
    assert not [e for e in r.errors if "subgraph" in e.code]


def test_spec_hash_changes_with_content(specs):
    a = specs["support"]
    b = mutate(a, lambda s: setattr(s, "name", "Other"))
    assert a.canonical_hash() != b.canonical_hash() and a.canonical_hash() == a.model_copy(deep=True).canonical_hash()
