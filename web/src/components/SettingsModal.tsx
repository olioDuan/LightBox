import { useEffect, useState, type CSSProperties } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Input as GlisseInput, Modal, Select as GlisseSelect } from "glisse";
import { api, type McpClientId, type McpClientStatus, type McpSnippetResponse } from "../api";
import { useI18n, type Lang } from "../i18n";
import { Button, Loading, Tabs } from "./ui";
import { Check, Copy, Refresh } from "reicon-react";

interface SettingsModalProps {
  open: boolean;
  onClose: () => void;
}

type SettingsTab = "general" | "mcp";

function mcpStatusDot(status: McpClientStatus): string {
  if (status === "configured") return "bg-keep";
  if (status === "invalid_path" || status === "parse_error") return "bg-unsure";
  return "bg-ink-3";
}

export function SettingsModal({ open, onClose }: SettingsModalProps) {
  const { lang, setLang, t } = useI18n();
  const queryClient = useQueryClient();

  const [tab, setTab] = useState<SettingsTab>("general");

  // General form state
  const [sensitivity, setSensitivity] = useState<"conservative" | "standard">("conservative");
  const [modelProfile, setModelProfile] = useState<"local" | "balanced" | "best">("balanced");
  const [sessionBudget, setSessionBudget] = useState("0.50");
  const [monthlyBudget, setMonthlyBudget] = useState("10.00");
  const [saving, setSaving] = useState(false);
  const [saveNotice, setSaveNotice] = useState<string | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);

  // MCP panel state
  const [selectedClient, setSelectedClient] = useState<McpClientId>("claude_desktop");
  const [snippet, setSnippet] = useState<McpSnippetResponse | null>(null);
  const [snippetLoading, setSnippetLoading] = useState(false);
  const [snippetError, setSnippetError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  const settingsQ = useQuery({
    queryKey: ["settings"],
    queryFn: () => api.getSettings(),
    enabled: open,
  });

  const aiConnQ = useQuery({
    queryKey: ["ai-connection"],
    queryFn: () => api.getAiConnection(),
    enabled: open,
  });

  const mcpClientsQ = useQuery({
    queryKey: ["mcp-clients"],
    queryFn: () => api.getMcpClients(),
    enabled: open && tab === "mcp",
  });

  useEffect(() => {
    if (!settingsQ.data) return;
    setSensitivity(settingsQ.data.sensitivity);
    setModelProfile(settingsQ.data.model_profile);
    setSessionBudget(String(settingsQ.data.budget.session_budget_usd));
    setMonthlyBudget(String(settingsQ.data.budget.monthly_budget_usd));
  }, [settingsQ.data]);

  useEffect(() => {
    if (!open || tab !== "mcp") return;
    let cancelled = false;
    setSnippetLoading(true);
    setSnippetError(null);
    setCopied(false);
    void api
      .getMcpSnippet(selectedClient)
      .then((res) => {
        if (!cancelled) setSnippet(res);
      })
      .catch((err) => {
        if (!cancelled) setSnippetError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (!cancelled) setSnippetLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [open, tab, selectedClient]);

  const aiManaged = Boolean(aiConnQ.data?.configured || settingsQ.data?.ai);
  const aiStatus = aiConnQ.data?.status;
  const aiManagedDotClass =
    aiStatus === "connected"
      ? "bg-keep"
      : aiStatus === "error"
        ? "bg-reject"
        : aiStatus === "configured_unverified"
          ? "bg-unsure"
          : "bg-ink-3";
  const aiManagedLabel =
    aiStatus === "error"
      ? t.settingsProfileManagedByAiError
      : aiStatus === "configured_unverified"
        ? t.settingsProfileManagedByAiUnverified
        : t.settingsProfileManagedByAi;

  async function handleSaveGeneral() {
    setSaveError(null);
    setSaveNotice(null);
    const trimmedSession = sessionBudget.trim();
    const trimmedMonthly = monthlyBudget.trim();
    const parsedSession = trimmedSession === "" ? Number.NaN : Number(trimmedSession);
    const parsedMonthly = trimmedMonthly === "" ? Number.NaN : Number(trimmedMonthly);
    if (
      !Number.isFinite(parsedSession) ||
      parsedSession < 0 ||
      !Number.isFinite(parsedMonthly) ||
      parsedMonthly < 0
    ) {
      setSaveError(t.settingsBudgetInvalidError);
      return;
    }
    setSaving(true);
    try {
      const updated = await api.updateSettings({
        language: lang,
        sensitivity,
        ...(!aiManaged ? { model_profile: modelProfile } : {}),
        budget: {
          session_budget_usd: parsedSession,
          monthly_budget_usd: parsedMonthly,
        },
      });
      queryClient.setQueryData(["settings"], updated);
      void queryClient.invalidateQueries({ queryKey: ["llm-traces"] });
      setSaveNotice(t.settingsSavedNotice);
    } catch (err) {
      setSaveError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  }

  async function handleCopySnippet() {
    if (!snippet) return;
    try {
      await navigator.clipboard.writeText(snippet.snippet);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // fallback selection copy
      const ta = document.createElement("textarea");
      ta.value = snippet.snippet;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    }
  }

  const clients = mcpClientsQ.data?.clients ?? [];

  return (
    <Modal
      open={open}
      onOpenChange={(next) => {
        if (!next) onClose();
      }}
      size="lg"
      style={
        {
          "--lg-modal-width": "620px",
          "--lg-modal-height": "min(640px, 86vh)",
          "--lg-modal-radius": "26px",
        } as CSSProperties
      }
    >
      <Modal.Header>
        <Modal.Title>{t.settingsTitle}</Modal.Title>
        <Modal.Close />
      </Modal.Header>

      <Modal.Body className="space-y-6">
        <div className="flex justify-center">
          <Tabs
            variant="segmented"
            size="sm"
            ariaLabel={t.settingsTitle}
            value={tab}
            onChange={(next) => {
              setTab(next);
              setSaveNotice(null);
              setSaveError(null);
            }}
            items={[
              { id: "general", label: t.settingsTabGeneral },
              { id: "mcp", label: t.settingsTabMcp },
            ]}
          />
        </div>

        {tab === "general" ? (
          settingsQ.isLoading ? (
            <Loading label={t.loading} className="py-12" />
          ) : (
            <div className="flex flex-col gap-5">
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                <label className="flex flex-col gap-2 text-sm text-ink-2">
                  <span>{t.settingsLanguage}</span>
                  <GlisseSelect
                    size="lg"
                    aria-label={t.settingsLanguage}
                    value={lang}
                    onValueChange={(v) => setLang(v as Lang)}
                    items={[
                      { value: "zh-CN", label: "中文" },
                      { value: "en-US", label: "English" },
                    ]}
                    style={{ width: "100%" }}
                  />
                </label>

                <label className="flex flex-col gap-2 text-sm text-ink-2">
                  <span>{t.settingsSensitivity}</span>
                  <GlisseSelect
                    size="lg"
                    aria-label={t.settingsSensitivity}
                    value={sensitivity}
                    onValueChange={(v) => setSensitivity(v as "conservative" | "standard")}
                    items={[
                      { value: "conservative", label: t.settingsSensitivityConservative },
                      { value: "standard", label: t.settingsSensitivityStandard },
                    ]}
                    style={{ width: "100%" }}
                  />
                </label>
              </div>

              <label className="flex flex-col gap-2 text-sm text-ink-2">
                <span className="flex items-center justify-between gap-2">
                  <span>{t.settingsModelProfile}</span>
                  {aiManaged && (
                    <span className="inline-flex items-center gap-1.5 rounded-full bg-black/[0.06] px-2.5 py-0.5 text-xs font-medium text-ink">
                      <span className={`h-1.5 w-1.5 rounded-full ${aiManagedDotClass}`} />
                      {aiManagedLabel}
                    </span>
                  )}
                </span>
                <GlisseSelect
                  size="lg"
                  aria-label={t.settingsModelProfile}
                  value={modelProfile}
                  disabled={aiManaged}
                  onValueChange={(v) => setModelProfile(v as "local" | "balanced" | "best")}
                  items={[
                    { value: "local", label: t.settingsProfileLocal },
                    { value: "balanced", label: t.settingsProfileBalanced },
                    { value: "best", label: t.settingsProfileBest },
                  ]}
                  style={{ width: "100%" }}
                />
              </label>

              <div className="grid grid-cols-2 gap-4">
                <label className="flex flex-col gap-2 text-sm text-ink-2">
                  <span>{t.settingsSessionBudget}</span>
                  <GlisseInput
                    size="lg"
                    type="number"
                    min="0"
                    step="0.05"
                    value={sessionBudget}
                    onValueChange={setSessionBudget}
                    style={{ maxWidth: "none", width: "100%" }}
                  />
                </label>
                <label className="flex flex-col gap-2 text-sm text-ink-2">
                  <span>{t.settingsMonthlyBudget}</span>
                  <GlisseInput
                    size="lg"
                    type="number"
                    min="0"
                    step="0.5"
                    value={monthlyBudget}
                    onValueChange={setMonthlyBudget}
                    style={{ maxWidth: "none", width: "100%" }}
                  />
                </label>
              </div>

              {saveError && <p className="text-sm text-reject-ink">{saveError}</p>}
            </div>
          )
        ) : (
          <div className="flex flex-col gap-5">
            <div className="flex items-center justify-between gap-4">
              <p className="text-xs text-ink-3">{t.mcpScopeHint}</p>
              <Button
                variant="ghost"
                size="sm"
                icon={Refresh}
                loading={mcpClientsQ.isFetching}
                onClick={() => void mcpClientsQ.refetch()}
              >
                {t.mcpRefreshBtn}
              </Button>
            </div>

            {/* Client status list (flat rows, no nested borders) */}
            {mcpClientsQ.isLoading ? (
              <Loading label={t.loading} className="py-8" />
            ) : (
              <ul className="flex flex-col gap-1">
                {clients.map((c) => {
                  const active = selectedClient === c.client_id;
                  return (
                    <li key={c.client_id}>
                      <button
                        type="button"
                        onClick={() => setSelectedClient(c.client_id)}
                        className={`flex h-11 w-full items-center justify-between gap-4 rounded-xl px-4 text-left text-sm transition-colors ${
                          active
                            ? "bg-black/[0.07] font-medium text-ink"
                            : "text-ink-2 hover:bg-black/[0.04] hover:text-ink"
                        }`}
                      >
                        <span className="truncate">
                          {t.mcpClientNames[c.client_id] ?? c.client_id}
                        </span>
                        <span className="inline-flex shrink-0 items-center gap-2 text-xs text-ink-2">
                          <span className={`h-2 w-2 rounded-full ${mcpStatusDot(c.status)}`} />
                          <span>{t.mcpClientStatuses[c.status] ?? c.status}</span>
                        </span>
                      </button>
                    </li>
                  );
                })}
              </ul>
            )}

            {/* Selected client's native copy snippet */}
            {snippetLoading ? (
              <Loading label={t.loading} className="py-6" />
            ) : snippetError ? (
              <p className="text-sm text-reject-ink">{snippetError}</p>
            ) : snippet ? (
              <div className="flex flex-col gap-3 pt-1">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-sm font-medium text-ink">
                        {t.mcpClientNames[snippet.client_id] ?? snippet.client_id}
                      </span>
                      {snippet.restart_required && (
                        <span className="text-xs text-ink-3">· {t.mcpRestartBadge}</span>
                      )}
                    </div>
                    <p className="mt-0.5 truncate text-xs text-ink-3" title={snippet.config_path}>
                      {snippet.config_path}
                    </p>
                  </div>
                  <Button
                    variant="primary"
                    size="sm"
                    icon={copied ? Check : Copy}
                    onClick={() => void handleCopySnippet()}
                  >
                    {copied ? t.mcpCopiedBtn : t.mcpCopyBtn}
                  </Button>
                </div>

                <pre className="overflow-x-auto whitespace-pre rounded-[16px] bg-black/[0.04] p-4 font-mono text-xs leading-5 text-ink">
                  {snippet.snippet}
                </pre>
              </div>
            ) : null}
          </div>
        )}
      </Modal.Body>

      {tab === "general" && !settingsQ.isLoading && (
        <Modal.Footer>
          <div className="flex w-full items-center justify-between gap-4">
            <span className="text-sm text-keep-ink">{saveNotice ?? ""}</span>
            <Button
              variant="primary"
              loading={saving}
              onClick={() => void handleSaveGeneral()}
            >
              {saving ? t.aiSavingBtn : t.settingsSaveBtn}
            </Button>
          </div>
        </Modal.Footer>
      )}
    </Modal>
  );
}
