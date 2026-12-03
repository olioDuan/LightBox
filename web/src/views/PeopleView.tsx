import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type DragEvent,
  type FormEvent,
  type ReactNode,
} from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Checkbox,
  Glass,
  Input as GlisseInput,
  Modal,
  ScrollArea,
  Select as GlisseSelect,
  Sidebar,
  SidebarContent,
  SidebarGroup,
  SidebarGroupContent,
  SidebarGroupLabel,
  SidebarHeader,
  SidebarMenu,
  SidebarMenuBadge,
  SidebarMenuButton,
  SidebarMenuItem,
} from "glisse";
import {
  api,
  photoFaceCropUrl,
  photoImageUrl,
  type FaceSlot,
  type PeopleGroupsResponse,
  type PeoplePhotoItem,
  type SimilarFaceCandidate,
} from "../api";
import {
  Button,
  EmptyState,
  Icon,
  Loading,
  Menu,
  Notice,
  NoticeDock,
  Tabs,
  type MenuItem,
} from "../components/ui";
import { useI18n } from "../i18n";
import {
  ChevronDown,
  EyeOff,
  Export,
  Folder,
  Link,
  Scissor,
  Scan,
  Users,
} from "reicon-react";

/** Drop the parenthetical explanation some labels carry. */
function headline(label: string): string {
  return label.split(/\s*[（(]/)[0];
}

function Avatar({ src, label, size = 28 }: { src: string | null; label: string; size?: number }) {
  const [failed, setFailed] = useState(false);
  return src && !failed ? (
    <img
      src={src}
      alt=""
      onError={() => setFailed(true)}
      className="shrink-0 rounded-full bg-table object-cover"
      style={{ width: size, height: size }}
    />
  ) : (
    <span
      className="flex shrink-0 items-center justify-center rounded-full bg-table text-xs font-medium text-ink-2"
      style={{ width: size, height: size }}
    >
      {label.slice(0, 1)}
    </span>
  );
}

function FaceChip({
  label,
  tone,
  open,
  disabled,
  onToggle,
  onClose,
  menuItems,
  menuHeader,
}: {
  label: string;
  tone: "named" | "unnamed" | "ignored";
  open: boolean;
  disabled: boolean;
  onToggle: () => void;
  onClose: () => void;
  menuItems: MenuItem[];
  menuHeader: ReactNode;
}) {
  const ref = useRef<HTMLButtonElement | null>(null);
  return (
    <>
      <button
        ref={ref}
        type="button"
        disabled={disabled}
        aria-haspopup="menu"
        aria-expanded={open}
        onClick={(e) => {
          e.stopPropagation();
          onToggle();
        }}
        className={`inline-flex h-7 items-center gap-1 rounded-full pl-3 pr-2 text-xs transition-colors ${
          tone === "ignored"
            ? "cursor-default text-ink-3 line-through"
            : tone === "named"
              ? `font-medium text-ink ${open ? "bg-black/[0.1]" : "bg-black/[0.06] hover:bg-black/[0.1]"}`
              : `text-ink-2 ${open ? "bg-black/[0.1]" : "bg-black/[0.05] hover:bg-black/[0.09] hover:text-ink"}`
        }`}
      >
        <span className="max-w-[10rem] truncate">{label}</span>
        {tone !== "ignored" && <ChevronDown size={14} strokeWidth={1.6} className="text-ink-3" />}
      </button>
      {tone !== "ignored" && (
        <Menu
          anchorRef={ref}
          open={open}
          onClose={onClose}
          items={menuItems}
          header={menuHeader}
          width={256}
        />
      )}
    </>
  );
}

interface PeopleViewProps {
  onOpenReview: (sessionId: string) => void;
}

type ActiveSelection =
  | { kind: "person"; personId: string }
  | { kind: "cluster"; clusterId: string }
  | { kind: "group_photo" }
  | { kind: "no_face" };

type EntityRef = { kind: "person"; id: string } | { kind: "cluster"; id: string };

function entityKey(ref: EntityRef): string {
  return `${ref.kind}:${ref.id}`;
}

function parseEntityKey(key: string): EntityRef | null {
  const [kind, id] = key.split(":", 2);
  if ((kind === "person" || kind === "cluster") && id) {
    return { kind, id };
  }
  return null;
}

function ExportPeopleModal({
  data,
  sessionId,
  onClose,
  onSuccess,
}: {
  data: PeopleGroupsResponse;
  sessionId: string;
  onClose: () => void;
  onSuccess: (msg: string) => void;
}) {
  const { lang, t } = useI18n();
  const [targetDir, setTargetDir] = useState("");
  const [selectedKeys, setSelectedKeys] = useState<string[]>(() => {
    const keys: string[] = [];
    for (const p of data.people) {
      if (p.photo_count > 0) keys.push(p.group_key);
    }
    if (data.group_photo_total_count > 0) keys.push("group_photo");
    return keys;
  });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const exportableOptions: Array<{ key: string; label: string; count: number }> = [
    ...data.people
      .filter((p) => p.photo_count > 0)
      .map((p) => ({ key: p.group_key, label: p.name, count: p.photo_count })),
    ...(data.group_photo_total_count > 0
      ? [{ key: "group_photo", label: t.peopleGroupPhotos, count: data.group_photo_total_count }]
      : []),
    ...(data.unnamed_photos.length > 0
      ? [{ key: "unnamed", label: t.peopleUnnamed, count: data.unnamed_photos.length }]
      : []),
    ...(data.no_face_photos.length > 0
      ? [{ key: "no_face", label: t.peopleNoFace, count: data.no_face_photos.length }]
      : []),
  ];

  function toggleKey(key: string) {
    setSelectedKeys((prev) =>
      prev.includes(key) ? prev.filter((k) => k !== key) : [...prev, key],
    );
  }

  async function handlePickFolder() {
    setError(null);
    try {
      const res = await api.pickFolder();
      if (!res.canceled && res.path) {
        setTargetDir(res.path);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  async function handleExport(e: FormEvent) {
    e.preventDefault();
    if (!targetDir.trim() || selectedKeys.length === 0) return;
    setBusy(true);
    setError(null);
    try {
      const res = await api.exportPeopleGroups({
        target_dir: targetDir.trim(),
        session_id: sessionId || undefined,
        group_keys: selectedKeys,
        lang,
      });
      onSuccess(t.peopleExportDone(res.exported_photos, res.exported_files, res.target_dir));
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <Modal
      open
      onOpenChange={(next) => {
        if (!next && !busy) onClose();
      }}
      dismissible={!busy}
      size="lg"
      style={
        {
          "--lg-modal-width": "560px",
          "--lg-modal-radius": "26px",
        } as CSSProperties
      }
    >
      <Modal.Header>
        <Modal.Title title={t.peopleExportModalDesc}>{t.peopleExportModalTitle}</Modal.Title>
        {!busy && <Modal.Close />}
      </Modal.Header>

      <Modal.Body>
        <form id="export-people-form" onSubmit={(e) => void handleExport(e)} className="flex flex-col gap-6">
          <div className="flex gap-2">
            <GlisseInput
              size="lg"
              clearable
              value={targetDir}
              onValueChange={setTargetDir}
              placeholder={t.peopleExportTargetPlaceholder}
              aria-label={t.peopleExportTargetLabel}
              style={{ maxWidth: "none", flex: 1 }}
            />
            <Button variant="secondary" icon={Folder} onClick={() => void handlePickFolder()}>
              {t.peopleExportPickFolder}
            </Button>
          </div>

          <div
            role="group"
            aria-label={t.peopleExportSelectGroups}
            className="-mx-2 max-h-64 overflow-y-auto"
          >
            {exportableOptions.map((opt) => {
              const checked = selectedKeys.includes(opt.key);
              return (
                <label
                  key={opt.key}
                  className="flex h-11 cursor-pointer items-center justify-between gap-4 rounded-xl px-3 text-sm transition-colors hover:bg-black/[0.05]"
                >
                  <span className="flex min-w-0 items-center gap-3">
                    <Checkbox checked={checked} onCheckedChange={() => toggleKey(opt.key)} />
                    <span className={`truncate ${checked ? "font-medium text-ink" : "text-ink-2"}`}>
                      {opt.label}
                    </span>
                  </span>
                  <span className="shrink-0 text-ink-3 tabular-nums">{t.photoCount(opt.count)}</span>
                </label>
              );
            })}
          </div>

          {error && (
            <p className="text-sm text-mark">
              {t.errorPrefix}
              {error}
            </p>
          )}
        </form>
      </Modal.Body>

      <Modal.Footer title={t.peopleExportSafety}>
        <Button variant="ghost" disabled={busy} onClick={onClose}>
          {t.modalCancel}
        </Button>
        <Button
          type="submit"
          form="export-people-form"
          variant="primary"
          icon={Export}
          loading={busy}
          disabled={!targetDir.trim() || selectedKeys.length === 0}
        >
          {busy ? t.peopleExporting : t.peopleExportConfirm}
        </Button>
      </Modal.Footer>
    </Modal>
  );
}

export function PeopleView({ onOpenReview }: PeopleViewProps) {
  const { t } = useI18n();
  const queryClient = useQueryClient();

  const [sessionId, setSessionId] = useState("");
  const [groupPersonFilter, setGroupPersonFilter] = useState<string>("");
  const [groupHeadcountFilter, setGroupHeadcountFilter] = useState<number | "5+" | null>(null);
  const [selection, setSelection] = useState<ActiveSelection>({ kind: "group_photo" });

  const [nameInput, setNameInput] = useState("");
  const [mergeTarget, setMergeTarget] = useState("");
  const [batchMergeMode, setBatchMergeMode] = useState(false);
  const [batchSelectedKeys, setBatchSelectedKeys] = useState<string[]>([]);
  const [draggedKey, setDraggedKey] = useState<string | null>(null);
  const [dropHoverKey, setDropHoverKey] = useState<string | null>(null);
  const [activeFaceMenu, setActiveFaceMenu] = useState<{
    photoId: string;
    faceIdx: number;
  } | null>(null);

  const [indexing, setIndexing] = useState(false);
  const [mutating, setMutating] = useState(false);
  const [showExportModal, setShowExportModal] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [noticeCanUndo, setNoticeCanUndo] = useState(false);
  const [undoDepth, setUndoDepth] = useState(0);
  const prevSelectionsRef = useRef<ActiveSelection[]>([]);
  const [error, setError] = useState<string | null>(null);

  function showInfoNotice(msg: string, canUndo = false) {
    setNotice(msg);
    setNoticeCanUndo(canUndo);
  }

  function recordUndoStep(res: { undo_depth?: number }, prevSel: ActiveSelection) {
    prevSelectionsRef.current = [...prevSelectionsRef.current.slice(-19), prevSel];
    setUndoDepth(
      typeof res.undo_depth === "number" ? res.undo_depth : prevSelectionsRef.current.length,
    );
  }

  // Close inline face correction popover on Escape
  useEffect(() => {
    if (!activeFaceMenu) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setActiveFaceMenu(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [activeFaceMenu]);

  const sessionsQ = useQuery({
    queryKey: ["sessions"],
    queryFn: () => api.listSessions(),
  });
  const sessions = sessionsQ.data?.items ?? [];

  const peopleQ = useQuery({
    queryKey: ["people", sessionId, groupPersonFilter],
    queryFn: () =>
      api.listPeopleGroups({
        sessionId: sessionId || undefined,
        groupPersonId: groupPersonFilter || undefined,
      }),
  });
  const data = peopleQ.data;

  // Consistent 1-based numbering for unnamed faces (`人脸 1`, `人脸 2`, ...) across sidebar, dropdowns, and cards
  const clusterIndexById = useMemo(() => {
    const map = new Map<string, number>();
    (data?.unnamed_clusters ?? []).forEach((clu, idx) => {
      map.set(clu.cluster_id, idx + 1);
    });
    return map;
  }, [data?.unnamed_clusters]);

  const clusterById = useMemo(() => {
    const map = new Map<string, PeopleGroupsResponse["unnamed_clusters"][number]>();
    for (const clu of data?.unnamed_clusters ?? []) {
      map.set(clu.cluster_id, clu);
    }
    return map;
  }, [data?.unnamed_clusters]);

  const personById = useMemo(() => {
    const map = new Map<string, PeopleGroupsResponse["people"][number]>();
    for (const p of data?.people ?? []) {
      map.set(p.person_id, p);
    }
    return map;
  }, [data?.people]);

  function getEntityLabel(ref: EntityRef): string {
    if (ref.kind === "person") {
      return personById.get(ref.id)?.name ?? ref.id;
    }
    const idx = clusterIndexById.get(ref.id);
    return idx ? t.peopleClusterLabel(idx) : t.peopleUnnamedFace;
  }

  function getCandidateLabel(cand: SimilarFaceCandidate): string {
    if (cand.kind === "person") {
      return cand.name ?? personById.get(cand.target_id)?.name ?? cand.target_id;
    }
    const idx = clusterIndexById.get(cand.target_id);
    return idx ? t.peopleClusterLabel(idx) : t.peopleUnnamedFace;
  }

  async function refreshPeople() {
    await queryClient.invalidateQueries({ queryKey: ["people"] });
  }

  async function handleIndexPeople() {
    const targets = sessionId ? [sessionId] : sessions.map((s) => s.id);
    if (targets.length === 0) return;
    setIndexing(true);
    setError(null);
    setNotice(null);
    try {
      let totalFaces = 0;
      let totalNewly = 0;
      let lastClusters = 0;
      for (const sid of targets) {
        const res = await api.indexSessionPeople(sid);
        totalFaces += res.valid_face_count;
        totalNewly += res.newly_embedded_faces;
        lastClusters = res.unnamed_cluster_count;
      }
      showInfoNotice(t.peopleIndexDone(totalFaces, totalNewly, lastClusters), false);
      await refreshPeople();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setIndexing(false);
    }
  }

  async function handleUndo() {
    if (mutating || undoDepth <= 0) return;
    setMutating(true);
    setError(null);
    setActiveFaceMenu(null);
    try {
      const res = await api.undoPeopleLabel();
      setUndoDepth(res.remaining_undo_count);
      const prevSel = prevSelectionsRef.current.pop();
      if (prevSel) {
        setSelection(prevSel);
      }
      setMergeTarget("");
      setNameInput("");
      showInfoNotice(t.peopleUndoDone, res.remaining_undo_count > 0);
      await refreshPeople();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setMutating(false);
    }
  }

  const handleUndoRef = useRef(handleUndo);
  handleUndoRef.current = handleUndo;

  useEffect(() => {
    if (undoDepth <= 0) return;
    const onKey = (e: KeyboardEvent) => {
      if (!(e.metaKey || e.ctrlKey) || e.shiftKey || e.altKey) return;
      if (e.key.toLowerCase() !== "z") return;
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable)
      ) {
        return;
      }
      if (showExportModal) return;
      e.preventDefault();
      void handleUndoRef.current();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [showExportModal, undoDepth]);

  async function handleNameCluster(clusterId: string, e: FormEvent) {
    e.preventDefault();
    if (!nameInput.trim()) return;
    const prevSel = selection;
    setMutating(true);
    setError(null);
    setNotice(null);
    try {
      const clean = nameInput.trim();
      const res = (await api.labelPeople({
        action: "name",
        name: clean,
        cluster_id: clusterId,
      })) as { person?: { id?: string }; undo_depth?: number };
      recordUndoStep(res, prevSel);
      setNameInput("");
      showInfoNotice(t.peopleNameSuccess(clean), true);
      await refreshPeople();
      if (res.person?.id) {
        setSelection({ kind: "person", personId: res.person.id });
      } else {
        setSelection({ kind: "group_photo" });
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setMutating(false);
    }
  }

  async function handleRenamePerson(personId: string, e: FormEvent) {
    e.preventDefault();
    if (!nameInput.trim()) return;
    const prevSel = selection;
    setMutating(true);
    setError(null);
    setNotice(null);
    try {
      const clean = nameInput.trim();
      const res = await api.labelPeople({ action: "name", name: clean, person_id: personId });
      recordUndoStep(res, prevSel);
      setNameInput("");
      showInfoNotice(t.peopleNameSuccess(clean), true);
      await refreshPeople();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setMutating(false);
    }
  }

  async function performPairMerge(source: EntityRef, target: EntityRef) {
    if (source.kind === target.kind && source.id === target.id) return;
    const prevSel = selection;
    // Always preserve named person if one side is named and the other is an unnamed face
    let finalSource = source;
    let finalTarget = target;
    if (source.kind === "person" && target.kind === "cluster") {
      finalSource = target;
      finalTarget = source;
    }

    setMutating(true);
    setError(null);
    setNotice(null);
    setActiveFaceMenu(null);
    try {
      let res: { undo_depth?: number };
      if (finalTarget.kind === "person") {
        res = await api.labelPeople({
          action: "merge",
          source_person_id: finalSource.kind === "person" ? finalSource.id : undefined,
          source_cluster_id: finalSource.kind === "cluster" ? finalSource.id : undefined,
          target_person_id: finalTarget.id,
        });
        setSelection({ kind: "person", personId: finalTarget.id });
      } else {
        res = await api.labelPeople({
          action: "merge",
          source_cluster_id: finalSource.id,
          target_cluster_id: finalTarget.id,
        });
        setSelection({ kind: "cluster", clusterId: finalTarget.id });
      }
      recordUndoStep(res, prevSel);
      setMergeTarget("");
      showInfoNotice(t.peopleMergeSuccess, true);
      await refreshPeople();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setMutating(false);
    }
  }

  async function handleBatchMergeConfirm() {
    const refs = batchSelectedKeys
      .map(parseEntityKey)
      .filter((r): r is EntityRef => r !== null);
    if (refs.length < 2) return;
    const prevSel = selection;

    // Prefer the first named person as target so we keep their name; otherwise the first selected face
    const target = refs.find((r) => r.kind === "person") ?? refs[0];
    const sources = refs.filter((r) => !(r.kind === target.kind && r.id === target.id));
    const sourcePersonIds = sources.filter((r) => r.kind === "person").map((r) => r.id);
    const sourceClusterIds = sources.filter((r) => r.kind === "cluster").map((r) => r.id);

    setMutating(true);
    setError(null);
    setNotice(null);
    try {
      let res: { undo_depth?: number };
      if (target.kind === "person") {
        res = await api.labelPeople({
          action: "merge",
          source_person_ids: sourcePersonIds.length > 0 ? sourcePersonIds : undefined,
          source_cluster_ids: sourceClusterIds.length > 0 ? sourceClusterIds : undefined,
          target_person_id: target.id,
        });
        setSelection({ kind: "person", personId: target.id });
      } else {
        res = await api.labelPeople({
          action: "merge",
          source_cluster_ids: sourceClusterIds,
          target_cluster_id: target.id,
        });
        setSelection({ kind: "cluster", clusterId: target.id });
      }
      recordUndoStep(res, prevSel);
      setBatchSelectedKeys([]);
      setBatchMergeMode(false);
      showInfoNotice(t.peopleMergeSuccess, true);
      await refreshPeople();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setMutating(false);
    }
  }

  async function handleIgnoreCluster(clusterId: string) {
    const prevSel = selection;
    const clusterFaces = clusterById.get(clusterId)?.faces;
    setMutating(true);
    setError(null);
    setNotice(null);
    try {
      const res = await api.labelPeople({
        action: "ignore",
        cluster_id: clusterId,
        faces: clusterFaces && clusterFaces.length > 0 ? clusterFaces : undefined,
      });
      recordUndoStep(res, prevSel);
      showInfoNotice(t.peopleIgnoreSuccess, true);
      const remaining = (data?.unnamed_clusters ?? []).filter((c) => c.cluster_id !== clusterId);
      if (remaining.length > 0) {
        setSelection({ kind: "cluster", clusterId: remaining[0].cluster_id });
      } else {
        setSelection({ kind: "group_photo" });
      }
      await refreshPeople();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setMutating(false);
    }
  }

  async function handleIgnoreFace(contentFp: string, faceIdx: number) {
    const prevSel = selection;
    setMutating(true);
    setError(null);
    setNotice(null);
    setActiveFaceMenu(null);
    try {
      const res = await api.labelPeople({
        action: "ignore",
        faces: [{ content_fp: contentFp, face_idx: faceIdx }],
      });
      recordUndoStep(res, prevSel);
      showInfoNotice(t.peopleIgnoreSuccess, true);
      await refreshPeople();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setMutating(false);
    }
  }

  async function handleSplitFace(contentFp: string, faceIdx: number) {
    const prevSel = selection;
    setMutating(true);
    setError(null);
    setNotice(null);
    setActiveFaceMenu(null);
    try {
      const res = await api.labelPeople({
        action: "split",
        faces: [{ content_fp: contentFp, face_idx: faceIdx }],
      });
      recordUndoStep(res, prevSel);
      showInfoNotice(t.peopleFaceSplitSuccess, true);
      await refreshPeople();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setMutating(false);
    }
  }

  async function handleReassignFace(contentFp: string, faceIdx: number, target: EntityRef) {
    const prevSel = selection;
    setMutating(true);
    setError(null);
    setNotice(null);
    setActiveFaceMenu(null);
    try {
      const res = await api.labelPeople({
        action: "reassign",
        faces: [{ content_fp: contentFp, face_idx: faceIdx }],
        target_person_id: target.kind === "person" ? target.id : undefined,
        target_cluster_id: target.kind === "cluster" ? target.id : undefined,
      });
      recordUndoStep(res, prevSel);
      showInfoNotice(t.peopleFaceReassignSuccess(getEntityLabel(target)), true);
      await refreshPeople();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setMutating(false);
    }
  }

  function toggleBatchSelect(key: string) {
    setBatchSelectedKeys((prev) =>
      prev.includes(key) ? prev.filter((k) => k !== key) : [...prev, key],
    );
  }

  function handleEntityDragStart(e: DragEvent, ref: EntityRef) {
    const key = entityKey(ref);
    setDraggedKey(key);
    e.dataTransfer.effectAllowed = "move";
    e.dataTransfer.setData("text/plain", key);
  }

  function handleEntityDragOver(e: DragEvent, ref: EntityRef) {
    const targetKey = entityKey(ref);
    if (!draggedKey || draggedKey === targetKey) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = "move";
    if (dropHoverKey !== targetKey) {
      setDropHoverKey(targetKey);
    }
  }

  function handleEntityDrop(e: DragEvent, targetRef: EntityRef) {
    e.preventDefault();
    const raw = draggedKey ?? e.dataTransfer.getData("text/plain");
    setDraggedKey(null);
    setDropHoverKey(null);
    const sourceRef = raw ? parseEntityKey(raw) : null;
    if (!sourceRef) return;
    void performPairMerge(sourceRef, targetRef);
  }

  function handleEntityDragEnd() {
    setDraggedKey(null);
    setDropHoverKey(null);
  }

  // Distinct headcount filter options present in group photos (`2`, `3`, `4`, `5+`)
  const availableHeadcounts = useMemo(() => {
    const exact = new Set<number>();
    let hasFivePlus = false;
    for (const item of data?.group_photos ?? []) {
      if (item.valid_face_count >= 5) {
        hasFivePlus = true;
      } else if (item.valid_face_count >= 2) {
        exact.add(item.valid_face_count);
      }
    }
    const opts: Array<number | "5+"> = [...Array.from(exact).sort((a, b) => a - b)];
    if (hasFivePlus) opts.push("5+");
    return opts;
  }, [data?.group_photos]);

  // Resolve currently active group photos, title, and similar-face suggestions
  let activeTitle = t.peopleGroupPhotos;
  let activePhotos: PeoplePhotoItem[] = [];
  let activeSimilar: SimilarFaceCandidate[] = [];
  let activeEntityRef: EntityRef | null = null;

  const selectedPerson =
    selection.kind === "person" ? personById.get(selection.personId) : undefined;
  const selectedCluster =
    selection.kind === "cluster" ? clusterById.get(selection.clusterId) : undefined;
  const selectedClusterIdx =
    selectedCluster ? (clusterIndexById.get(selectedCluster.cluster_id) ?? 1) : -1;

  if (data) {
    if (selectedPerson) {
      activeTitle = selectedPerson.name;
      activePhotos = selectedPerson.photos;
      activeSimilar = selectedPerson.similar_candidates ?? [];
      activeEntityRef = { kind: "person", id: selectedPerson.person_id };
    } else if (selectedCluster) {
      activeTitle = t.peopleClusterLabel(selectedClusterIdx);
      activePhotos = selectedCluster.photos;
      activeSimilar = selectedCluster.similar_candidates ?? [];
      activeEntityRef = { kind: "cluster", id: selectedCluster.cluster_id };
    } else if (selection.kind === "no_face") {
      activeTitle = t.peopleNoFace;
      activePhotos = data.no_face_photos;
    } else {
      activeTitle = t.peopleGroupPhotos;
      activePhotos = data.group_photos.filter((item) => {
        if (groupHeadcountFilter === null) return true;
        if (groupHeadcountFilter === "5+") return item.valid_face_count >= 5;
        return item.valid_face_count === groupHeadcountFilter;
      });
    }
  }

  const totalMergeableEntities =
    (data?.people.length ?? 0) + (data?.unnamed_clusters.length ?? 0);

  function renderFaceLabel(f: FaceSlot): string {
    if (f.status === "ignored") return t.peopleIgnoredBadge;
    if (f.person_name) return f.person_name;
    if (f.cluster_id) {
      const idx = clusterIndexById.get(f.cluster_id);
      if (idx) return t.peopleClusterLabel(idx);
    }
    return t.peopleClusterLabel(f.face_idx + 1);
  }

  const renderEntityRow = (
    ref: EntityRef,
    label: string,
    count: number,
    avatar: string | null,
    active: boolean,
    onSelect: () => void,
  ) => {
    const key = entityKey(ref);
    const checked = batchSelectedKeys.includes(key);
    const isDropTarget = dropHoverKey === key;
    return (
      <SidebarMenuItem
        key={key}
        draggable={!batchMergeMode && !mutating}
        onDragStart={(e) => handleEntityDragStart(e, ref)}
        onDragOver={(e) => handleEntityDragOver(e, ref)}
        onDragLeave={() => {
          if (dropHoverKey === key) setDropHoverKey(null);
        }}
        onDrop={(e) => handleEntityDrop(e, ref)}
        onDragEnd={handleEntityDragEnd}
        className={`rounded-xl transition-shadow ${
          isDropTarget ? "shadow-[inset_0_0_0_2px_var(--lg-fill)]" : ""
        } ${draggedKey === key ? "opacity-40" : ""}`}
      >
        <SidebarMenuButton
          isActive={batchMergeMode ? checked : active}
          onClick={() => {
            if (batchMergeMode) {
              toggleBatchSelect(key);
              return;
            }
            onSelect();
          }}
          className={`h-10 ${batchMergeMode ? "" : "cursor-grab active:cursor-grabbing"}`}
        >
          {batchMergeMode && (
            <span
              onClick={(e) => e.stopPropagation()}
              className="inline-flex shrink-0 items-center"
            >
              <Checkbox checked={checked} onCheckedChange={() => toggleBatchSelect(key)} />
            </span>
          )}
          <Avatar src={avatar} label={label} size={24} />
          <span className="min-w-0 flex-1 truncate">
            {isDropTarget ? t.peopleDropToMerge(label) : label}
          </span>
        </SidebarMenuButton>
        <SidebarMenuBadge className="tabular-nums">{count}</SidebarMenuBadge>
      </SidebarMenuItem>
    );
  };

  const specialRow = (kind: "group_photo" | "no_face", label: string, count: number) => {
    const active = selection.kind === kind;
    return (
      <SidebarMenuItem key={kind}>
        <SidebarMenuButton
          isActive={active}
          onClick={() => {
            setSelection({ kind });
            setMergeTarget("");
            setActiveFaceMenu(null);
          }}
          className="h-10"
        >
          <Icon as={kind === "group_photo" ? Users : Scan} />
          <span className="min-w-0 flex-1 truncate">{label}</span>
        </SidebarMenuButton>
        <SidebarMenuBadge className="tabular-nums">{count}</SidebarMenuBadge>
      </SidebarMenuItem>
    );
  };

  const mergeOptions = (excludeKey: string) => [
    ...(data?.people ?? [])
      .filter((p) => `person:${p.person_id}` !== excludeKey)
      .map((p) => ({ value: `person:${p.person_id}`, label: p.name })),
    ...(data?.unnamed_clusters ?? [])
      .filter((c) => `cluster:${c.cluster_id}` !== excludeKey)
      .map((c) => {
        const num = clusterIndexById.get(c.cluster_id) ?? 1;
        return {
          value: `cluster:${c.cluster_id}`,
          label: `${t.peopleClusterLabel(num)} (${t.photoCount(c.photos.length)})`,
        };
      }),
  ];

  const renderMergeControl = (source: EntityRef) => (
    <div className="flex items-center gap-2">
      <GlisseSelect
        size="lg"
        aria-label={t.peopleMergePlaceholder}
        value={mergeTarget}
        onValueChange={setMergeTarget}
        items={[
          { value: "", label: t.peopleMergePlaceholder },
          ...mergeOptions(entityKey(source)),
        ]}
      />
      {mergeTarget && (
        <Button
          variant="secondary"
          icon={Link}
          loading={mutating}
          className="fade-enter"
          onClick={() => {
            const targetRef = parseEntityKey(mergeTarget);
            if (targetRef) void performPairMerge(source, targetRef);
          }}
        >
          {t.peopleMergeAction}
        </Button>
      )}
    </div>
  );

  return (
    <div className="mx-auto max-w-6xl px-6 pb-32 pt-8 sm:px-12">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <h1 className="text-lg font-semibold text-ink">{t.peopleTitle}</h1>
        <div className="flex flex-wrap items-center gap-2">
          <GlisseSelect
            size="lg"
            aria-label={t.searchAllSessions}
            value={sessionId}
            onValueChange={(v) => {
              setSessionId(v);
              setGroupHeadcountFilter(null);
            }}
            items={[
              { value: "", label: t.searchAllSessions },
              ...sessions.map((s) => ({ value: s.id, label: s.name })),
            ]}
          />
          <Button
            variant="secondary"
            icon={Scan}
            loading={indexing}
            disabled={sessions.length === 0}
            onClick={() => void handleIndexPeople()}
          >
            {indexing ? t.peopleIndexing : t.peopleIndexAction}
          </Button>
          <Button
            variant="primary"
            icon={Export}
            disabled={!data || data.total_kept_photos === 0}
            onClick={() => setShowExportModal(true)}
          >
            {t.peopleExportAction}
          </Button>
        </div>
      </div>

      <div className="mt-8 grid grid-cols-1 gap-8 lg:grid-cols-[260px_1fr] lg:items-start">
        {/* Glisse Liquid Glass Sidebar: people, unnamed clusters, special groups */}
        <div className="lg:sticky lg:top-4 lg:h-[calc(100vh-112px)]">
          <Sidebar
            collapsible="none"
            aria-label={t.peopleTitle}
            className="h-full w-full"
            style={
              {
                "--lg-sidebar-width": "256px",
                width: "100%",
                height: "100%",
              } as CSSProperties
            }
          >
            {totalMergeableEntities >= 2 && (
              <SidebarHeader>
                <div
                  className="flex flex-col gap-2"
                  title={batchMergeMode ? t.peopleBatchMergeHint : t.peopleDragHint}
                >
                  <Button
                    variant={batchMergeMode ? "secondary" : "ghost"}
                    size="sm"
                    icon={Link}
                    className="self-start"
                    onClick={() => {
                      setBatchMergeMode((m) => !m);
                      setBatchSelectedKeys([]);
                    }}
                  >
                    {batchMergeMode ? t.peopleBatchMergeCancel : t.peopleBatchMergeStart}
                  </Button>
                  {batchMergeMode && (
                    <Button
                      variant="primary"
                      size="sm"
                      loading={mutating}
                      disabled={batchSelectedKeys.length < 2}
                      onClick={() => void handleBatchMergeConfirm()}
                    >
                      {t.peopleBatchMergeConfirm(batchSelectedKeys.length)}
                    </Button>
                  )}
                </div>
              </SidebarHeader>
            )}

            <ScrollArea
              bar={totalMergeableEntities >= 2 ? (batchMergeMode ? 94 : 54) : undefined}
              className="min-h-0 flex-1"
            >
              <SidebarContent>
                {(data?.people.length ?? 0) > 0 && (
                  <SidebarGroup>
                    <SidebarGroupLabel>{t.peopleNamedSection}</SidebarGroupLabel>
                    <SidebarGroupContent>
                      <SidebarMenu>
                        {(data?.people ?? []).map((p) =>
                          renderEntityRow(
                            { kind: "person", id: p.person_id },
                            p.name,
                            p.photo_count,
                            p.cover_photo_id && p.cover_face_idx !== null
                              ? photoFaceCropUrl(p.cover_photo_id, p.cover_face_idx, 64)
                              : null,
                            !batchMergeMode &&
                              selection.kind === "person" &&
                              selection.personId === p.person_id,
                            () => {
                              setSelection({ kind: "person", personId: p.person_id });
                              setNameInput(p.name);
                              setMergeTarget("");
                              setActiveFaceMenu(null);
                            },
                          ),
                        )}
                      </SidebarMenu>
                    </SidebarGroupContent>
                  </SidebarGroup>
                )}

                {(data?.unnamed_clusters.length ?? 0) > 0 && (
                  <SidebarGroup>
                    <SidebarGroupLabel>{t.peopleClustersSection}</SidebarGroupLabel>
                    <SidebarGroupContent>
                      <SidebarMenu>
                        {(data?.unnamed_clusters ?? []).map((clu, idx) =>
                          renderEntityRow(
                            { kind: "cluster", id: clu.cluster_id },
                            t.peopleClusterLabel(idx + 1),
                            clu.photos.length,
                            photoFaceCropUrl(clu.cover_photo_id, clu.cover_face_idx, 64),
                            !batchMergeMode &&
                              selection.kind === "cluster" &&
                              selection.clusterId === clu.cluster_id,
                            () => {
                              setSelection({ kind: "cluster", clusterId: clu.cluster_id });
                              setNameInput("");
                              setMergeTarget("");
                              setActiveFaceMenu(null);
                            },
                          ),
                        )}
                      </SidebarMenu>
                    </SidebarGroupContent>
                  </SidebarGroup>
                )}

                <SidebarGroup>
                  <SidebarGroupLabel>{t.peopleSpecialSection}</SidebarGroupLabel>
                  <SidebarGroupContent>
                    <SidebarMenu>
                      {specialRow("group_photo", t.peopleGroupPhotos, data?.group_photo_total_count ?? 0)}
                      {specialRow("no_face", t.peopleNoFace, data?.no_face_photos.length ?? 0)}
                    </SidebarMenu>
                  </SidebarGroupContent>
                </SidebarGroup>
              </SidebarContent>
            </ScrollArea>
          </Sidebar>
        </div>

        {/* Main */}
        <section className="min-w-0">
          <div className="flex flex-col gap-5">
            <div className="flex items-baseline gap-4">
              <h2 className="truncate text-lg font-semibold text-ink">{activeTitle}</h2>
              <span className="shrink-0 text-sm text-ink-3 tabular-nums">
                {t.peopleFullCount(activePhotos.length)}
              </span>
            </div>

            {selection.kind === "group_photo" && (
              <div className="flex flex-col gap-3">
                {availableHeadcounts.length > 0 && (
                  <div>
                    <Tabs
                      variant="segmented"
                      size="sm"
                      ariaLabel={t.peopleGroupPhotos}
                      value={groupHeadcountFilter === null ? "all" : String(groupHeadcountFilter)}
                      items={[
                        { id: "all", label: t.peopleHeadcountAll },
                        ...availableHeadcounts.map((hc) => ({
                          id: String(hc),
                          label: hc === "5+" ? t.peopleHeadcountFilterMore : t.peopleHeadcountFilter(hc),
                        })),
                      ]}
                      onChange={(id) => {
                        if (id === "all") {
                          setGroupHeadcountFilter(null);
                          return;
                        }
                        const hc: number | "5+" = id === "5+" ? "5+" : Number(id);
                        setGroupHeadcountFilter(groupHeadcountFilter === hc ? null : hc);
                      }}
                    />
                  </div>
                )}
                {(data?.people.length ?? 0) > 0 && (
                  <Tabs
                    size="sm"
                    value={groupPersonFilter || "all"}
                    items={[
                      { id: "all", label: t.peopleFilterAllGroups },
                      ...(data?.people ?? []).map((p) => ({
                        id: p.person_id,
                        label: t.peopleFilterContains(p.name),
                        count: p.group_photo_count > 0 ? p.group_photo_count : undefined,
                      })),
                    ]}
                    onChange={(id) => {
                      if (id === "all") {
                        setGroupPersonFilter("");
                        return;
                      }
                      setGroupPersonFilter(groupPersonFilter === id ? "" : id);
                    }}
                  />
                )}
              </div>
            )}

            {selectedCluster && (
              <div className="flex flex-wrap items-center gap-2">
                <form
                  onSubmit={(e) => void handleNameCluster(selectedCluster.cluster_id, e)}
                  className="flex items-center gap-2"
                >
                  <GlisseInput
                    size="lg"
                    value={nameInput}
                    onValueChange={setNameInput}
                    placeholder={t.peopleNamePlaceholder}
                    aria-label={t.peopleNameAction}
                    style={{ width: 240 }}
                  />
                  <Button type="submit" variant="primary" loading={mutating} disabled={!nameInput.trim()}>
                    {t.peopleNameAction}
                  </Button>
                </form>
                {renderMergeControl({ kind: "cluster", id: selectedCluster.cluster_id })}
                <Button
                  variant="ghost"
                  icon={EyeOff}
                  disabled={mutating}
                  onClick={() => void handleIgnoreCluster(selectedCluster.cluster_id)}
                >
                  {headline(t.peopleIgnoreCluster)}
                </Button>
              </div>
            )}

            {selectedPerson && (
              <div className="flex flex-wrap items-center gap-2">
                <form
                  onSubmit={(e) => void handleRenamePerson(selectedPerson.person_id, e)}
                  className="flex items-center gap-2"
                >
                  <GlisseInput
                    size="lg"
                    value={nameInput}
                    onValueChange={setNameInput}
                    placeholder={t.peopleNamePlaceholder}
                    aria-label={t.peopleRenameAction}
                    style={{ width: 220 }}
                  />
                  {nameInput.trim() && nameInput.trim() !== selectedPerson.name && (
                    <Button type="submit" variant="secondary" loading={mutating} className="fade-enter">
                      {t.peopleRenameAction}
                    </Button>
                  )}
                </form>
                {totalMergeableEntities > 1 &&
                  renderMergeControl({ kind: "person", id: selectedPerson.person_id })}
              </div>
            )}

            {activeEntityRef && activeSimilar.length > 0 && (
              <div className="flex flex-col gap-4">
                <p className="text-sm font-medium text-ink" title={t.peopleSimilarTitle}>
                  {headline(t.peopleSimilarTitle)}
                </p>
                <div className="flex flex-wrap gap-x-8 gap-y-4">
                  {activeSimilar.map((cand) => {
                    const label = getCandidateLabel(cand);
                    const pct = Math.max(1, Math.min(99, Math.round(cand.similarity * 100)));
                    return (
                      <div key={`${cand.kind}:${cand.target_id}`} className="flex items-center gap-4">
                        <Avatar
                          size={40}
                          label={label}
                          src={
                            cand.cover_photo_id && cand.cover_face_idx !== null
                              ? photoFaceCropUrl(cand.cover_photo_id, cand.cover_face_idx, 64)
                              : null
                          }
                        />
                        <div className="min-w-0 text-sm">
                          <div className="font-medium text-ink">{label}</div>
                          <div className="text-ink-3 tabular-nums">
                            {t.photoCount(cand.photo_count)}
                            <span className="ml-2">{t.peopleSimilarScore(pct)}</span>
                          </div>
                        </div>
                        <Button
                          variant="secondary"
                          size="sm"
                          disabled={mutating}
                          onClick={() => {
                            if (!activeEntityRef) return;
                            const candRef: EntityRef = { kind: cand.kind, id: cand.target_id };
                            void performPairMerge(candRef, activeEntityRef);
                          }}
                        >
                          {t.peopleSimilarMergeBtn}
                        </Button>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>

          {/* Photo grid */}
          <div className="mt-12">
            {peopleQ.isLoading ? (
              <Loading label={t.loading} />
            ) : activePhotos.length === 0 ? (
              <EmptyState title={t.peopleEmptyGroup}>
                {sessions.length > 0 && (
                  <Button
                    variant="secondary"
                    icon={Scan}
                    disabled={indexing}
                    onClick={() => void handleIndexPeople()}
                  >
                    {indexing ? t.peopleIndexing : t.peopleIndexAction}
                  </Button>
                )}
              </EmptyState>
            ) : (
              <div className="grid grid-cols-1 gap-x-4 gap-y-8 sm:grid-cols-2 xl:grid-cols-3">
                {activePhotos.map((item) => (
                  <article key={item.photo_id} className="intent flex min-w-0 flex-col gap-2">
                    <div className="relative aspect-[4/3] w-full overflow-hidden rounded-tile bg-table">
                      <img
                        src={photoImageUrl(item.photo_id, "grid")}
                        alt={item.stem}
                        loading="lazy"
                        data-glisse-backdrop=""
                        className="h-full w-full object-cover"
                      />
                      {item.valid_face_count >= 2 && (
                        <Glass
                          variant="regular"
                          style={{ borderRadius: 999 }}
                          className="absolute left-2 top-2 px-2.5 py-1 text-xs font-medium text-ink tabular-nums"
                        >
                          {t.peopleHeadcountBadge(item.valid_face_count)}
                        </Glass>
                      )}
                      <Button
                        size="sm"
                        variant="secondary"
                        className="reveal absolute right-2 top-2"
                        onClick={() => onOpenReview(item.session_id)}
                      >
                        {t.searchOpenSession}
                      </Button>
                    </div>

                    <div className="min-w-0 px-1 text-sm">
                      <div className="truncate font-medium text-ink" title={item.stem}>
                        {item.stem}
                      </div>
                      <div className="truncate text-ink-3">{item.session_name}</div>
                    </div>

                    {item.faces.length > 0 && (
                      <div className="flex flex-wrap items-center gap-1">
                        {item.faces.map((f) => {
                          const menuOpen =
                            activeFaceMenu?.photoId === item.photo_id &&
                            activeFaceMenu?.faceIdx === f.face_idx;
                          const canSplit =
                            f.person_id !== null ||
                            (f.cluster_id !== null &&
                              (clusterById.get(f.cluster_id)?.face_count ?? 0) > 1);
                          const reassignTargets: MenuItem[] = [
                            ...(data?.people ?? [])
                              .filter((p) => p.person_id !== f.person_id)
                              .map((p) => ({
                                key: `person:${p.person_id}`,
                                label: p.name,
                                icon: (
                                  <Avatar
                                    size={20}
                                    label={p.name}
                                    src={
                                      p.cover_photo_id && p.cover_face_idx !== null
                                        ? photoFaceCropUrl(p.cover_photo_id, p.cover_face_idx, 64)
                                        : null
                                    }
                                  />
                                ),
                                disabled: mutating,
                                onSelect: () =>
                                  void handleReassignFace(f.content_fp, f.face_idx, {
                                    kind: "person",
                                    id: p.person_id,
                                  }),
                              })),
                            ...(data?.unnamed_clusters ?? [])
                              .filter((c) => c.cluster_id !== f.cluster_id)
                              .map((c) => {
                                const num = clusterIndexById.get(c.cluster_id) ?? 1;
                                return {
                                  key: `cluster:${c.cluster_id}`,
                                  label: t.peopleClusterLabel(num),
                                  icon: (
                                    <Avatar
                                      size={20}
                                      label={t.peopleClusterLabel(num)}
                                      src={photoFaceCropUrl(c.cover_photo_id, c.cover_face_idx, 64)}
                                    />
                                  ),
                                  disabled: mutating,
                                  onSelect: () =>
                                    void handleReassignFace(f.content_fp, f.face_idx, {
                                      kind: "cluster",
                                      id: c.cluster_id,
                                    }),
                                };
                              }),
                          ];
                          const menuItems: MenuItem[] = [
                            ...(canSplit
                              ? [
                                  {
                                    key: "split",
                                    label: headline(t.peopleFaceSplitAction),
                                    icon: <Icon as={Scissor} />,
                                    disabled: mutating,
                                    onSelect: () => void handleSplitFace(f.content_fp, f.face_idx),
                                  },
                                ]
                              : []),
                            ...(totalMergeableEntities > 1 && reassignTargets.length > 0
                              ? [
                                  {
                                    key: "reassign",
                                    label: t.peopleFaceReassignTitle,
                                    icon: <Icon as={Users} />,
                                    submenu: reassignTargets,
                                  },
                                ]
                              : []),
                            {
                              key: "ignore",
                              label: t.peopleIgnoreFace,
                              icon: <Icon as={EyeOff} />,
                              tone: "mark" as const,
                              groupStart: true,
                              disabled: mutating,
                              onSelect: () => void handleIgnoreFace(f.content_fp, f.face_idx),
                            },
                          ];
                          return (
                            <FaceChip
                              key={f.face_idx}
                              label={renderFaceLabel(f)}
                              tone={
                                f.status === "ignored" ? "ignored" : f.person_name ? "named" : "unnamed"
                              }
                              open={menuOpen}
                              disabled={mutating || f.status === "ignored"}
                              onToggle={() =>
                                setActiveFaceMenu(
                                  menuOpen ? null : { photoId: item.photo_id, faceIdx: f.face_idx },
                                )
                              }
                              onClose={() => setActiveFaceMenu(null)}
                              menuItems={menuItems}
                              menuHeader={
                                <div className="flex items-center gap-2">
                                  <Avatar
                                    size={32}
                                    label={renderFaceLabel(f)}
                                    src={photoFaceCropUrl(item.photo_id, f.face_idx, 64)}
                                  />
                                  <span className="truncate text-sm font-medium text-ink">
                                    {renderFaceLabel(f)}
                                  </span>
                                </div>
                              }
                            />
                          );
                        })}
                      </div>
                    )}
                  </article>
                ))}
              </div>
            )}
          </div>
        </section>
      </div>

      <NoticeDock>
        {notice && (
          <Notice
            onDismiss={() => setNotice(null)}
            dismissLabel={t.uiDismiss}
            actions={
              noticeCanUndo && undoDepth > 0
                ? [{ label: `${t.actionUndo} ⌘Z`, onClick: () => void handleUndo() }]
                : []
            }
          >
            {notice}
          </Notice>
        )}
        {(error || peopleQ.error) && (
          <Notice
            tone="error"
            onDismiss={error ? () => setError(null) : undefined}
            dismissLabel={t.uiDismiss}
          >
            {t.errorPrefix}
            {error ?? (peopleQ.error instanceof Error ? peopleQ.error.message : "")}
          </Notice>
        )}
      </NoticeDock>

      {showExportModal && data && (
        <ExportPeopleModal
          data={data}
          sessionId={sessionId}
          onClose={() => setShowExportModal(false)}
          onSuccess={(msg) => showInfoNotice(msg, false)}
        />
      )}
    </div>
  );
}
