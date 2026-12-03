# AGENTS.md — LightBox Repository Guide

Repository-level instructions for coding and multimodal agents (Claude Code, Cursor, Codex, etc.), paired with `skills/lightbox-cull/SKILL.md`.

## 1. Photo Culling Workflows (`skills/lightbox-cull/SKILL.md`)

Route photo-review requests by input source:

### Mode A — Direct Chat Photo Upload (Zero Install)
- **When**: The user attaches a small batch of photos directly in chat and asks to find blurry/bad shots, pick favorites, or compare burst frames.
- **Prerequisites**: None. Must work in any client supporting Skills + image input with no LightBox installed, no MCP configured, no local models downloaded, and no extra API key.
- **Behavior**: Do not ask the user to install LightBox or call `lightbox_scan_folder`. Inspect the uploaded images directly using `skills/lightbox-cull/references/culling_rubric.md` and match the user's intent:
  - Finding blurry or unusable shots: lead with **明显废片 / 模糊照片** (filename or `#N` + visual reason), then **拿不准的照片** (borderline or possible creative blur), then usable keepers.
  - Picking standout shots: lead with **推荐照片**, then **拿不准的照片**, and optionally note clear misses or burst duplicates.

### Mode B — Local Photo Folder (LightBox MCP)
- **When**: The user provides a local directory path or asks to scan a full shoot, handle RAW/HEIC/Live Photo pairs, detect bursts at scale, search locally, or quarantine/restore files.
- **Rules for local folder operations**:
  1. **Scan via MCP first**: Always call `lightbox_scan_folder` first for local directories. Do not write ad-hoc shell or Python scripts to walk photo folders or load an entire folder of images into context. *(Applies to local folders only — never blocks Mode A.)*
  2. **Read preferences first**: Before subjective culling on a local session, read `lightbox://memory/preferences`.
  3. **Respect context budget**: Shortlist across the full folder using scan metrics, search, and similarity, then visually verify up to 8 candidates in chat. If more candidates need visual checks, present the verified results and offer the tokenless `review_url`. For chat-only requests, keep the answer in chat and note what remains uncertain.
  4. **Never hard-delete or manually move photos**: Never run `rm` or `mv` on user photo directories. Always draft an immutable plan with `lightbox_create_plan`, obtain explicit human approval (MCP Elicitation, tokenless `approve_url` in Web UI, or interactive `lightbox approve <plan_id>`), execute via `lightbox_apply_plan`, and remember every move is reversible with `lightbox_restore_plan`.

## 2. Engineering Invariants (When Editing Code)

1. **Zero hard deletion**: Never call `os.remove`, `os.unlink`, `os.rmdir`, `os.rename`, `os.replace`, `shutil.rmtree`, `shutil.move`, `.unlink()`, `.rmdir()`, or `.rename()` outside whitelisted `SafeFS` / `cache_lru` / `config_io`. Enforced by `ruff` (`TID251`) and `scripts/check_no_delete.py`.
2. **Layer boundaries (`lightbox.services`)**: `lightbox.api`, `lightbox.cli`, and `lightbox.mcp` must not import `lightbox.store`, `lightbox.fs`, or `lightbox.core` directly. Enforced by `lint-imports`.
3. **Tokenless URLs**: Never embed authentication tokens in `review_url` or `approve_url` returned by MCP or CLI.
4. **Offline-ready core**: Deterministic scanning, review, Web UI, SafeFS quarantine/restore, and the test suite must pass completely offline with zero API keys.
