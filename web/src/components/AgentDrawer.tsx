import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Input as GlisseInput, Modal, Select as GlisseSelect, Spinner } from "glisse";
import {
  api,
  type AgentEventItem,
  type AgentSessionDetail,
  type AgentTodoItem,
  type AiConnectionState,
  type DraftObviousResponse,
  type VerifierReport,
} from "../api";
import { useI18n } from "../i18n";
import { AiConnectionBar } from "./AiConnectionBar";
import { QuarantineModal } from "./QuarantineModal";
import { Button, Icon, IconButton, Kbd } from "./ui";
import { Check, Lightning, Lock, Plus, Send, Sparkles, X } from "reicon-react";

const PROMPT_STARTERS = {
  "zh-CN": [
    "帮我复核存疑照片，把明显模糊或闭眼的挑出来",
    "从这一场里帮我挑出最出片的 10 张",
    "把连拍里每组最清晰、表情最好的一张选出来",
  ],
  "en-US": [
    "Review unsure photos and flag obvious blur or closed eyes",
    "Pick the best 10 standout shots from this session",
    "Choose the sharpest, best-expression frame in each burst",
  ],
} as const;

const RULE_PRESETS = {
  "zh-CN": [
    "保留所有人物合影",
    "保留有氛围的慢门/动态虚化",
    "拿不准的先标存疑，不要直接待删",
  ],
  "en-US": [
    "Keep all group photos",
    "Keep intentional slow-shutter motion blur",
    "Mark borderline shots unsure instead of rejecting",
  ],
} as const;

interface AgentDrawerProps {
  open: boolean;
  activeSessionId?: string | null;
  onClose: () => void;
  onPlanApplied?: () => void;
}

const STAGES = ["explore", "review", "propose"] as const;

function renderVerifierSeverity(report: VerifierReport): "green" | "yellow" | "red" {
  if (report.passed === false) return "red";
  if (
    (report.flagged_photos?.length ?? 0) > 0 ||
    report.high_ratio_warning ||
    report.layer2?.status === "flagged"
  ) {
    return "yellow";
  }
  return "green";
}

export function AgentDrawer({
  open,
  activeSessionId,
  onClose,
  onPlanApplied,
}: AgentDrawerProps) {
  const { lang, t } = useI18n();
  const queryClient = useQueryClient();

  const [selectedSessionId, setSelectedSessionId] = useState<string>(activeSessionId ?? "");
  const [agentSession, setAgentSession] = useState<AgentSessionDetail | null>(null);
  const [liveEvents, setLiveEvents] = useState<AgentEventItem[]>([]);
  const [liveTodos, setLiveTodos] = useState<AgentTodoItem[]>([]);
  const [liveStage, setLiveStage] = useState<string>("explore");
  const [inputText, setInputText] = useState("");
  const [constraintInput, setConstraintInput] = useState("");
  const [constraints, setConstraints] = useState<string[]>([]);
  const [constraintsOpen, setConstraintsOpen] = useState(false);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [openingPlan, setOpeningPlan] = useState(false);
  const [approvalDraft, setApprovalDraft] = useState<DraftObviousResponse | null>(null);
  const [aiConn, setAiConn] = useState<AiConnectionState | null>(null);
  const scrollRef = useRef<HTMLDivElement | null>(null);

  const handleConnectionLoaded = useCallback((state: AiConnectionState) => {
    setAiConn(state);
  }, []);

  const agentRoleDisabled = Boolean(
    aiConn?.configured &&
      !aiConn.agent_ready &&
      (aiConn.agent_probes !== null || aiConn.agent_error !== null),
  );

  const sessionsQ = useQuery({
    queryKey: ["sessions"],
    queryFn: () => api.listSessions(),
    enabled: open,
  });
  const sessions = sessionsQ.data?.items ?? [];

  useEffect(() => {
    if (activeSessionId) {
      setSelectedSessionId(activeSessionId);
    } else if (!selectedSessionId && sessions.length > 0) {
      setSelectedSessionId(sessions[0].id);
    }
  }, [activeSessionId, selectedSessionId, sessions]);

  const recentRunsQ = useQuery({
    queryKey: ["agent-sessions", selectedSessionId],
    queryFn: () => api.listAgentSessions(selectedSessionId || undefined),
    enabled: open && Boolean(selectedSessionId),
  });
  const recentRuns = recentRunsQ.data?.items ?? [];

  // Subscribe to SSE `agent.event` stream while drawer is open
  useEffect(() => {
    if (!open || !selectedSessionId) return;
    const es = new EventSource(
      `/api/events?session_id=${encodeURIComponent(selectedSessionId)}`,
    );
    const onAgentEvt = (evt: MessageEvent<string>) => {
      try {
        const data = JSON.parse(evt.data) as Record<string, unknown>;
        const evType = String(data.event_type ?? "");
        const seq = Number(data.seq ?? Date.now());
        if (evType === "plan_todos" && Array.isArray(data.todos)) {
          setLiveTodos(data.todos as AgentTodoItem[]);
        }
        if (evType === "stage_changed" || evType === "stage_rebuild") {
          if (typeof data.to_stage === "string") {
            setLiveStage(data.to_stage);
          }
        }
        setLiveEvents((prev) => {
          if (prev.some((item) => item.seq === seq && item.event_type === evType)) {
            return prev;
          }
          return [
            ...prev,
            {
              seq,
              event_type: evType,
              payload: data,
              created_at: Date.now() / 1000,
            },
          ];
        });
      } catch {
        // ignore malformed SSE event
      }
    };
    es.addEventListener("agent.event", onAgentEvt as EventListener);
    return () => {
      es.close();
    };
  }, [open, selectedSessionId]);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [agentSession?.events.length, liveEvents.length, running]);

  const displayedEvents = useMemo(() => {
    if (running && liveEvents.length > 0) {
      return liveEvents;
    }
    return agentSession?.events ?? liveEvents;
  }, [agentSession?.events, liveEvents, running]);

  const displayedTodos = running && liveTodos.length > 0
    ? liveTodos
    : (agentSession?.todos ?? liveTodos);

  const displayedStage = running ? liveStage : (agentSession?.stage ?? liveStage);
  const displayedConstraints = agentSession?.constraints?.length
    ? agentSession.constraints
    : constraints;

  function handleAddConstraint(value?: string) {
    const trimmed = (value ?? constraintInput).trim();
    if (!trimmed) return;
    if (!constraints.includes(trimmed)) {
      setConstraints((prev) => [...prev, trimmed]);
    }
    if (value === undefined) {
      setConstraintInput("");
    }
  }

  function handleResetConversation() {
    setAgentSession(null);
    setLiveEvents([]);
    setLiveTodos([]);
    setLiveStage("explore");
    setConstraintsOpen(false);
    setError(null);
  }

  async function handleSelectRecent(agentSessionId: string) {
    setError(null);
    try {
      const detail = await api.getAgentSession(agentSessionId);
      setAgentSession(detail);
      setLiveEvents(detail.events);
      setLiveTodos(detail.todos);
      setLiveStage(detail.stage);
      setConstraints(detail.constraints);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  async function handleRunSupervisor() {
    if (!selectedSessionId || running) return;
    setRunning(true);
    setError(null);
    setLiveEvents([]);
    setLiveTodos([]);
    setLiveStage("explore");
    try {
      const res = await api.createAgentSession({
        session_id: selectedSessionId,
        mode: "supervisor",
        constraints,
        lang,
      });
      setAgentSession(res);
      setLiveEvents(res.events);
      setLiveTodos(res.todos);
      setLiveStage(res.stage);
      void queryClient.invalidateQueries({ queryKey: ["agent-sessions"] });
      void queryClient.invalidateQueries({ queryKey: ["llm-traces"] });
      void queryClient.invalidateQueries({ queryKey: ["session-summary"] });
      void queryClient.invalidateQueries({ queryKey: ["session-photos"] });
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      void queryClient.invalidateQueries({ queryKey: ["ai-connection"] });
      setRunning(false);
    }
  }

  async function handleSendMessage(override?: { message?: string; approveAsk?: boolean }) {
    if (!selectedSessionId || running) return;
    const msg = (override?.message ?? inputText).trim();
    if (!msg && override?.approveAsk === undefined) return;
    setRunning(true);
    setError(null);
    if (!override) setInputText("");
    try {
      let res: AgentSessionDetail;
      if (!agentSession) {
        setLiveEvents([]);
        setLiveTodos([]);
        setLiveStage("explore");
        res = await api.createAgentSession({
          session_id: selectedSessionId,
          mode: "chat",
          message: msg,
          constraints,
          lang,
        });
      } else {
        res = await api.sendAgentMessage(agentSession.agent_session_id, {
          message: msg,
          approve_ask: override?.approveAsk,
          constraints,
          lang,
        });
      }
      setAgentSession(res);
      setLiveEvents(res.events);
      setLiveTodos(res.todos);
      setLiveStage(res.stage);
      void queryClient.invalidateQueries({ queryKey: ["agent-sessions"] });
      void queryClient.invalidateQueries({ queryKey: ["llm-traces"] });
      void queryClient.invalidateQueries({ queryKey: ["session-summary"] });
      void queryClient.invalidateQueries({ queryKey: ["session-photos"] });
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      void queryClient.invalidateQueries({ queryKey: ["ai-connection"] });
      setRunning(false);
    }
  }

  async function handleOpenApprovePlan(planId: string) {
    setOpeningPlan(true);
    setError(null);
    try {
      const plan = await api.getPlan(planId, lang);
      const rep = (plan.verifier_report ?? agentSession?.verifier_report ?? {}) as VerifierReport;
      setApprovalDraft({
        plan,
        selected_count: plan.item_count,
        tech_reject_count: Number(rep.tech_reject_count ?? 0),
        burst_non_pick_count: Number(rep.burst_non_pick_count ?? 0),
        manual_reject_count: Number(rep.manual_reject_count ?? 0),
        high_ratio_warning: Boolean(rep.high_ratio_warning),
        excluded_already_quarantined: 0,
        excluded_unconfirmed_burst: 0,
        excluded_in_applying_plan: 0,
        superseded_plan_ids: [],
        verifier_report: rep,
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setOpeningPlan(false);
    }
  }

  const verifierReport = agentSession?.verifier_report ?? null;
  const verifierSeverity = verifierReport ? renderVerifierSeverity(verifierReport) : null;
  const ctxK = ((agentSession?.context_tokens_est ?? 0) / 1000).toFixed(1);

  const stageIdx = STAGES.indexOf(displayedStage as (typeof STAGES)[number]);

  return (
    <>
      <Modal
        open={open}
        onOpenChange={(next) => {
          if (!next) onClose();
        }}
        size="lg"
        style={
          {
            "--lg-modal-width": "680px",
            "--lg-modal-height": "min(760px, 88vh)",
            "--lg-modal-radius": "28px",
          } as CSSProperties
        }
      >
        <Modal.Header>
          <Modal.Title>
            <span className="inline-flex items-center gap-2">
              <Icon as={Sparkles} className="-ml-1" />
              <span>{t.agentDrawerTitle}</span>
              <Kbd>⌘K</Kbd>
            </span>
          </Modal.Title>
          {agentSession && (
            <Modal.Action>
              <Button variant="ghost" size="sm" icon={Plus} onClick={handleResetConversation}>
                {t.agentNewChatBtn}
              </Button>
            </Modal.Action>
          )}
          <Modal.Close />
        </Modal.Header>

        <Modal.Body ref={scrollRef} className="space-y-5">
          {/* AI connection & session controls (clean header, no competing input) */}
          <div className="space-y-3.5">
            <AiConnectionBar open={open} onConnectionLoaded={handleConnectionLoaded} />

            <div className="flex flex-wrap items-center gap-2">
              <GlisseSelect
                size="lg"
                aria-label={t.agentSelectSession}
                value={selectedSessionId}
                disabled={sessions.length === 0}
                onValueChange={(nextId) => {
                  setSelectedSessionId(nextId);
                  handleResetConversation();
                }}
                items={
                  sessions.length === 0
                    ? [{ value: "", label: t.agentNoSessions }]
                    : sessions.map((s) => ({ value: s.id, label: s.name }))
                }
                style={{ flex: 1, minWidth: 200 }}
              />
              <Button
                variant="secondary"
                loading={running}
                disabled={!selectedSessionId || agentRoleDisabled}
                onClick={() => void handleRunSupervisor()}
              >
                {t.agentSupervisorBtn}
              </Button>
            </div>

            {/* Stage pipeline appears once a run is active or has history */}
            {(running || displayedEvents.length > 0) && (
              <div className="flex flex-col gap-2 pt-1">
                <ol className="flex items-center gap-2 text-sm">
                  {STAGES.map((st, idx) => {
                    const active = displayedStage === st;
                    const passed = stageIdx > idx;
                    return (
                      <li key={st} className="flex flex-1 flex-col gap-1.5">
                        <span
                          className={`h-1.5 rounded-full transition-colors duration-300 ${
                            active && running
                              ? "progress-indeterminate bg-black/10"
                              : active
                                ? "bg-[var(--lg-fill)]"
                                : passed
                                  ? "bg-ink-3"
                                  : "bg-black/10"
                          }`}
                        />
                        <span className={active ? "font-medium text-ink" : "text-ink-3"}>
                          {t.agentStageLabels[st] ?? st}
                        </span>
                      </li>
                    );
                  })}
                </ol>
                <div
                  className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-ink-3 tabular-nums"
                  title={`${t.agentWhitelistBadge}\n${t.agentZeroKeyNote}`}
                >
                  <span>{t.agentContextTokens(ctxK)}</span>
                  {(agentSession?.stage_rebuilds ?? 0) > 0 && (
                    <span className="text-ink-2">
                      {t.agentStageRebuilds(agentSession?.stage_rebuilds ?? 0)}
                    </span>
                  )}
                  <span>{t.agentViewedPhotos(agentSession?.viewed_photos ?? 0)}</span>
                  <span>${(agentSession?.spent_usd ?? 0).toFixed(4)}</span>
                </div>
              </div>
            )}
          </div>

          {/* Conversation timeline / starter examples */}
          <div className="space-y-5 border-t border-black/[0.07] pt-5">
            {displayedEvents.length === 0 && !running && (
              <section className="flex flex-col gap-3">
                <div className="space-y-1">
                  <p className="text-sm font-medium text-ink">
                    {lang === "zh-CN" ? "直接告诉我你想怎么选片" : "Tell me how you want to cull"}
                  </p>
                  <p className="text-xs text-ink-2">
                    {lang === "zh-CN"
                      ? "在下方主输入框发指令，或点一个常用示例快速开始；如有全程生效的底线，可在输入框上方添加保护规则。"
                      : "Type your goal below or pick a starter; add optional guardrails above the input if you want rules to stay pinned."}
                  </p>
                </div>
                <div className="flex flex-wrap gap-2">
                  {PROMPT_STARTERS[lang].map((prompt) => (
                    <button
                      key={prompt}
                      type="button"
                      disabled={!selectedSessionId || running}
                      onClick={() => {
                        if (agentRoleDisabled || !selectedSessionId) {
                          setInputText(prompt);
                        } else {
                          void handleSendMessage({ message: prompt });
                        }
                      }}
                      className="rounded-full bg-black/[0.05] px-3.5 py-1.5 text-left text-xs font-medium text-ink transition-colors hover:bg-black/[0.09] disabled:opacity-40"
                    >
                      {prompt}
                    </button>
                  ))}
                </div>
              </section>
            )}
            {displayedTodos.length > 0 && (
              <section className="flex flex-col gap-2">
                <h3 className="text-sm font-medium text-ink">{t.agentTodosTitle}</h3>
                <ul className="flex flex-col gap-1">
                  {displayedTodos.map((todo) => (
                    <li key={todo.id} className="flex items-center gap-2 text-sm">
                      <span className="flex h-6 w-6 shrink-0 items-center justify-center">
                        {todo.status === "done" ? (
                          <Check size={16} strokeWidth={1.5} className="text-keep" />
                        ) : todo.status === "in_progress" ? (
                          <span className="h-2 w-2 animate-pulse rounded-full bg-[var(--lg-fill)]" />
                        ) : (
                          <span className="h-2 w-2 rounded-full shadow-[inset_0_0_0_1.5px_var(--color-ink-3)]" />
                        )}
                      </span>
                      <span
                        className={
                          todo.status === "done"
                            ? "text-ink-3 line-through"
                            : todo.status === "in_progress"
                              ? "font-medium text-ink"
                              : "text-ink-2"
                        }
                      >
                        {todo.title}
                      </span>
                    </li>
                  ))}
                </ul>
              </section>
            )}

            {displayedEvents.length === 0 && !running && recentRuns.length > 0 && (
              <section className="flex flex-col gap-2" title={t.agentEmptyHint}>
                <h3 className="text-sm font-medium text-ink">{t.agentRecentRuns}</h3>
                <div className="-mx-2 flex flex-col">
                  {recentRuns.slice(0, 4).map((run) => (
                    <button
                      key={run.agent_session_id}
                      type="button"
                      onClick={() => void handleSelectRecent(run.agent_session_id)}
                      className="flex h-11 items-center justify-between gap-4 rounded-xl px-3 text-left text-sm transition-colors hover:bg-black/[0.05]"
                    >
                      <span className="truncate text-ink">{run.latest_user_message || run.mode}</span>
                      <span className="shrink-0 text-xs text-ink-3">{run.status}</span>
                    </button>
                  ))}
                </div>
              </section>
            )}

            {displayedEvents.map((ev) => {
              const p = ev.payload;
              if (ev.event_type === "session_started" || ev.event_type === "user_message") {
                const text = String(p.display_text ?? p.message ?? p.text ?? "").trim();
                if (!text) return null;
                return (
                  <div key={`${ev.seq}-${ev.event_type}`} className="flex justify-end">
                    <div className="max-w-[85%] rounded-[20px] rounded-br-[6px] bg-[var(--lg-fill)] px-4 py-2 text-sm leading-6 text-white">
                      {text}
                    </div>
                  </div>
                );
              }

              if (ev.event_type === "stage_rebuild") {
                return (
                  <p key={`${ev.seq}-${ev.event_type}`} className="text-xs text-ink-3 tabular-nums">
                    {String(p.from_stage ?? "")} → {String(p.to_stage ?? "")} ·{" "}
                    {String(p.prev_tokens_est ?? "")} tok
                  </p>
                );
              }

              if (ev.event_type === "assistant_turn") {
                const text = String(p.text ?? "").trim();
                const calls = Array.isArray(p.tool_calls)
                  ? (p.tool_calls as Array<{ id: string; name: string; arguments?: unknown }>)
                  : [];
                return (
                  <div key={`${ev.seq}-${ev.event_type}`} className="flex flex-col gap-2">
                    {calls.length > 0 && (
                      <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-ink-3">
                        {calls.map((c) => (
                          <span key={c.id} className="inline-flex items-center gap-1">
                            <Lightning size={13} strokeWidth={1.6} />
                            {c.name}
                          </span>
                        ))}
                      </div>
                    )}
                    {text && <div className="whitespace-pre-wrap text-sm leading-6 text-ink">{text}</div>}
                  </div>
                );
              }

              if (ev.event_type === "tool_results_turn") {
                const results = Array.isArray(p.tool_results)
                  ? (p.tool_results as Array<{
                      tool_call_id: string;
                      name?: string;
                      is_error?: boolean;
                      hook_decision?: string;
                    }>)
                  : [];
                if (results.length === 0) return null;
                return (
                  <div key={`${ev.seq}-${ev.event_type}`} className="flex flex-wrap gap-x-4 gap-y-1 text-xs">
                    {results.map((r) => {
                      const bad = r.is_error || r.hook_decision === "DENY";
                      return (
                        <span key={r.tool_call_id} className={bad ? "text-mark" : "text-ink-3"}>
                          {r.name ?? "tool"}{" "}
                          {r.hook_decision === "DENY" ? "DENY" : r.is_error ? "ERR" : "OK"}
                        </span>
                      );
                    })}
                  </div>
                );
              }

              return null;
            })}

            {agentSession?.status === "awaiting_user" && agentSession.pending_ask && (
              <section className="fade-enter flex flex-col gap-2 rounded-[18px] bg-black/[0.04] p-4">
                <div className="flex items-center gap-2 text-sm font-medium text-ink">
                  <span className="h-2 w-2 rounded-full bg-unsure" />
                  {t.agentAskTitle}
                </div>
                <div className="text-xs text-ink-2">{agentSession.pending_ask.tool_call.name}</div>
                <p className="text-sm leading-6 text-ink">{agentSession.pending_ask.reason}</p>
                <div className="flex items-center gap-2 pt-2">
                  <Button
                    variant="primary"
                    size="sm"
                    disabled={running}
                    onClick={() => void handleSendMessage({ message: "Approved", approveAsk: true })}
                  >
                    {agentSession.pending_ask.ask_kind === "unpriced_triage"
                      ? t.agentAskUnpricedApprove(
                          agentSession.pending_ask.unpriced_max_photos ?? 20,
                        )
                      : agentSession.pending_ask.suggested_budget_usd
                        ? `${t.agentAskApprove} ($${agentSession.pending_ask.suggested_budget_usd.toFixed(2)})`
                        : t.agentAskApprove}
                  </Button>
                  <Button
                    variant="ghost"
                    size="sm"
                    disabled={running}
                    onClick={() => void handleSendMessage({ message: "Declined", approveAsk: false })}
                  >
                    {t.agentAskDecline}
                  </Button>
                </div>
              </section>
            )}

            {verifierReport && verifierSeverity && (
              <section className="fade-enter flex flex-col gap-2 rounded-[18px] bg-black/[0.04] p-4">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 text-sm font-medium text-ink">
                    <span
                      className={`h-2 w-2 rounded-full ${
                        verifierSeverity === "green"
                          ? "bg-keep"
                          : verifierSeverity === "yellow"
                            ? "bg-unsure"
                            : "bg-reject"
                      }`}
                    />
                    {t.agentVerifierCardTitle}
                  </div>
                  {verifierReport.layer2?.model_id && (
                    <span className="truncate text-xs text-ink-3">{verifierReport.layer2.model_id}</span>
                  )}
                </div>
                <div className="text-sm text-ink-2 tabular-nums">
                  {t.verifierLayer1Checks(
                    Number(verifierReport.exempt_count ?? 0),
                    Number(verifierReport.unconfirmed_burst_non_pick_count ?? 0),
                    Number(verifierReport.incomplete_atomic_pair_count ?? 0),
                  )}
                </div>
                {(verifierReport.flagged_photos?.length ?? 0) > 0 && (
                  <div className="text-sm text-mark">
                    {t.verifierFlaggedHeader(verifierReport.flagged_photos?.length ?? 0)}
                  </div>
                )}
                {agentSession?.latest_plan?.plan_id && (
                  <div className="flex items-center justify-between gap-2 pt-2">
                    <span className="text-sm font-medium text-ink tabular-nums">
                      {t.photoCount(agentSession.latest_plan.count)}
                    </span>
                    <Button
                      variant="mark"
                      size="sm"
                      loading={openingPlan}
                      onClick={() => void handleOpenApprovePlan(agentSession.latest_plan!.plan_id)}
                    >
                      {openingPlan ? t.agentOpeningPlan : t.agentGoApprove}
                    </Button>
                  </div>
                )}
              </section>
            )}

            {running && (
              <div className="fade-enter flex items-center gap-3 text-sm text-ink-2">
                <Spinner size="sm" aria-label={t.agentThinking} />
                <span>{t.agentThinking}</span>
              </div>
            )}

            {(error || agentSession?.error) && (
              <p className="text-sm text-mark">{error || agentSession?.error}</p>
            )}
          </div>
        </Modal.Body>

        <Modal.Footer>
          <div className="flex w-full flex-col gap-2.5">
          {/* Secondary guardrail row: collapsed by default into a lightweight pill */}
          {(displayedConstraints.length > 0 || !agentSession) && (
            <div className="flex flex-col gap-2">
              <div className="flex flex-wrap items-center gap-1.5" aria-label={t.agentConstraintsLabel}>
                {displayedConstraints.map((c) => (
                  <span
                    key={c}
                    className="inline-flex h-7 items-center gap-1 rounded-full bg-black/[0.06] pl-2.5 pr-1 text-xs font-medium text-ink"
                  >
                    <Lock size={12} strokeWidth={1.7} className="shrink-0 text-ink-2" aria-hidden="true" />
                    <span>{c}</span>
                    {!agentSession ? (
                      <button
                        type="button"
                        aria-label={`${t.uiDismiss} ${c}`}
                        onClick={() => setConstraints((prev) => prev.filter((item) => item !== c))}
                        className="flex h-5 w-5 items-center justify-center rounded-full text-ink-3 hover:bg-black/[0.08] hover:text-ink"
                      >
                        <X size={12} strokeWidth={1.6} />
                      </button>
                    ) : (
                      <span className="w-1.5" />
                    )}
                  </span>
                ))}

                {!agentSession && (
                  <button
                    type="button"
                    aria-expanded={constraintsOpen}
                    title={
                      lang === "zh-CN"
                        ? "可选：设置整个选片过程中 AI 绝不能违背的保护底线"
                        : "Optional: pin rules the agent must always respect across turns"
                    }
                    onClick={() => setConstraintsOpen((prev) => !prev)}
                    className="inline-flex h-7 items-center gap-1 rounded-full px-2.5 text-xs font-medium text-ink-2 transition-colors hover:bg-black/[0.05] hover:text-ink"
                  >
                    <Plus
                      size={13}
                      strokeWidth={1.8}
                      className={`transition-transform duration-150 ${constraintsOpen ? "rotate-45" : ""}`}
                    />
                    <span>
                      {constraintsOpen
                        ? lang === "zh-CN"
                          ? "收起保护规则"
                          : "Hide guardrails"
                        : lang === "zh-CN"
                          ? "添加保护规则（可选）"
                          : "Add guardrail (optional)"}
                    </span>
                  </button>
                )}
              </div>

              {!agentSession && constraintsOpen && (
                <div className="fade-enter flex flex-col gap-2 rounded-[16px] bg-black/[0.04] p-3">
                  <p className="text-xs text-ink-2">
                    {lang === "zh-CN"
                      ? "保护规则会在整个选片流程中全程生效，AI 不会删除符合条件的作品："
                      : "Pinned guardrails stay active across every step so the agent won't reject matching shots:"}
                  </p>
                  <div className="flex flex-wrap gap-1.5">
                    {RULE_PRESETS[lang]
                      .filter((preset) => !constraints.includes(preset))
                      .map((preset) => (
                        <button
                          key={preset}
                          type="button"
                          onClick={() => handleAddConstraint(preset)}
                          className="inline-flex items-center gap-1 rounded-full bg-paper/80 px-2.5 py-1 text-xs text-ink-2 transition-colors hover:bg-paper hover:text-ink"
                        >
                          <Plus size={11} strokeWidth={1.8} />
                          <span>{preset}</span>
                        </button>
                      ))}
                  </div>
                  <div className="flex items-center gap-2">
                    <GlisseInput
                      size="sm"
                      clearable
                      value={constraintInput}
                      onValueChange={setConstraintInput}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") {
                          e.preventDefault();
                          handleAddConstraint();
                        }
                      }}
                      placeholder={t.agentConstraintPlaceholder}
                      aria-label={t.agentConstraintsLabel}
                      style={{ maxWidth: "none", flex: 1 }}
                    />
                    <Button
                      variant="secondary"
                      size="sm"
                      disabled={!constraintInput.trim()}
                      onClick={() => handleAddConstraint()}
                    >
                      {t.agentConstraintAdd}
                    </Button>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Primary main composer — the single clear action bar */}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              void handleSendMessage();
            }}
            className="flex w-full items-center gap-2"
          >
            <GlisseInput
              size="lg"
              value={inputText}
              disabled={!selectedSessionId || running || agentRoleDisabled}
              onValueChange={setInputText}
              placeholder={t.agentInputPlaceholder}
              aria-label={t.agentInputPlaceholder}
              style={{ maxWidth: "none", flex: 1 }}
            />
            <IconButton
              type="submit"
              icon={Send}
              label={t.agentSend}
              variant="primary"
              loading={running}
              disabled={!selectedSessionId || agentRoleDisabled || !inputText.trim()}
            />
          </form>
          </div>
        </Modal.Footer>
      </Modal>

      {approvalDraft && (
        <QuarantineModal
          draft={approvalDraft}
          onClose={() => setApprovalDraft(null)}
          onApplied={() => {
            setApprovalDraft(null);
            void queryClient.invalidateQueries({ queryKey: ["sessions"] });
            void queryClient.invalidateQueries({ queryKey: ["session-summary"] });
            void queryClient.invalidateQueries({ queryKey: ["session-photos"] });
            void queryClient.invalidateQueries({ queryKey: ["plans"] });
            onPlanApplied?.();
          }}
        />
      )}
    </>
  );
}
