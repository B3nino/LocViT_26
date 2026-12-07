# Changelog

## 0.3.0 — 2026-12-07

- Removed all external app-specific profile templates and export restrictions; the
  trainer is now a fully standalone general-purpose YOLO detection & ONNX tool.
- Added offline Auto Background Eraser (`W`) and Freehand Keep-Draw (`L`) tools
  in Annotate, with adjustable sensitivity, `+ Keep` / `- Erase` brush refinement,
  selectable background fills (YOLO neutral gray, white, black, soft blur), tight
  automatic bounding-box fitting, and 1-click original background restoration.
- Streamlined the desktop UI with grouped Workflow/System sidebar navigation,
  auto-entry after startup checks pass, a unified single-panel annotation workspace,
  keyboard shortcuts, and plain-English import summaries.
- Added explicit input vs. output weight file labeling on Train and Export Weights
  with live path previews, plus a dedicated "Your Weight Files (.pt & .onnx)" panel
  in Jobs & Outputs with Reveal in Explorer, Copy Path, and Open in Live Test.

## 0.2.3 — 2026-11-18

- Fixed Windows preview-file access failures during video/model testing. Atomic
  JSON and JPEG updates and preview cleanup retry brief sharing locks. Persistent
  failures remain visible with preview-specific recovery guidance.
- Jobs excludes preview metadata from its job rows. Video-open/decode errors now
  identify file/codec problems and camera failures retain camera guidance.
- Library offers Details, Thumbnails and Large preview, remembered view selection,
  lazy thumbnails with bounded caching, image metadata and table scrollbars.
  Multi-selection and double-click annotation remain available in each view.

## 0.2.2 — 2026-11-17

- Default Random photos mode assigns finished images to the chosen percentages,
  including projects with one shared group or ungrouped images. It creates group
  names automatically, preserves original group names and records the random seed.
- Each preview reshuffles. Apply saves the preview exactly. Auto-fix now uses the
  current percentage targets in Random photos mode. Undo restores roles and names.
- Explicit Keep capture groups mode retains session-based allocation and repair.
  Exact normalized duplicates stay together in both modes. Frozen manifests record
  the split strategy and seed, with clearer guidance about session independence.

## 0.2.1 — 2026-11-17

- Per-image Done labeling slider, persisted review state and automatic return to
  editing when boxes change. Empty images retain explicit negative review.
- Coupled train/validation/test percentage sliders, equal-thirds targets,
  deterministic grouped split preview, apply and undo. Related sessions and exact
  normalized duplicates stay together, including transitive duplicate links.
- Auto-fix for conflicting splits using each related group's majority assignment,
  with actionable messages when too few independent capture sessions exist.
- Bulk capture-group assignment in Library, readable dataset validation results
  and hover help for new controls. Existing snapshots and projects stay compatible.

## 0.2.0 — 2026-11-16

- Button hover explanations and focus/F1 contextual help.
- Local PT/ONNX camera preview, still/video testing, box outlines, class/score
  filtering, NMS, FPS/timing, ONNX Runtime/OpenCV engines and capture cleanup.
- Explicit YOLO11/YOLOv8 family and n/s/m/l/x size choices, custom checkpoints,
  user-confirmed official weight downloads and architecture compatibility checks.
- Startup requirements gate, real library imports and CPU/CUDA probes; isolated
  CPU/CUDA package installation with visible worker logs.
- Windows bootstrap for missing Python/Tk/Pillow, Python 3.12 installation or
  official download guidance, with no unrequested dependency installation.
- Worker process-tree stop, preview cancellation before capture, and clearer
  failed environment-check reports. Existing project data format is unchanged.

Each delivered application update increments the displayed version and records
its changes here. Earlier releases are retained in the update backup folder.

## 0.1.0 — 2026-11-16

Initial Windows desktop object-detection prototype. Projects and source media,
multiple-object box annotation, strict YOLO/COCO box imports, grouped reviewed
snapshots, process-isolated GPU/CPU training, checkpoint-only ONNX conversion,
YOLO/ONNX/both outputs, host parity checks, output contract checks, job logs,
error reports, startup recovery and version tracking.

Limitations are documented in README.md. No published installer or auto-updater.

