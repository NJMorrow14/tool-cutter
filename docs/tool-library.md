# Tool library — per-tool capture (2026-10-13)

Nolan: "take pictures of each tool in the app one by one and they automatically outline. Users can use their
fingers to retrace incorrect portions of the outline and the algorithm will recalculate and correct. Those outlines
are then transferred to the website where they can be added to the toolboard and positioned."
Decisions (Nolan, 2026-10-13): photo only, thickness typed per tool, flat pockets; scale from the LiDAR depth +
plane fit (no markers); outlining and correction ON THE PHONE (Vision foreground mask + Core ML SAM 2.1 Small);
tools go into a LIBRARY per job/customer that the website lists and adds to any board.

## Storage (backend)
`backend/library/<job_id>/job.json` and `backend/library/<job_id>/<tool_id>/{tool.json, photo.jpg, thumb.jpg[, mask.png]}`
(`TC_LIBRARY_DIR` overrides; gitignored). Ids are 12 lowercase hex (`[0-9a-f]{12}`); the PHONE generates tool ids so
retries are idempotent (an upload with an existing id replaces that tool).

## ToolRecord (JSON, the one shape used by phone, server and website)
```
{
  "id": "0123456789ab", "job_id": "fedcba987654", "name": "Claw hammer",
  "thickness_mm": 28.0,                       // typed on the phone; may be null if skipped
  "polygon_mm": [[x, y], ...],                // mm, y-DOWN, NORMALISED so min x = min y = 0; closed ring without a repeated last point
  "area_mm2": 13200.5, "bbox_mm": [w, h],      // derived on the server from polygon_mm
  "captured_at": "2026-10-13T15:04:05Z",
  "source": "phone_photo",
  "scale": {"method": "lidar_plane", "mm_per_px": 0.21, "distance_mm": 412.0, "tilt_deg": 2.1, "plane_inliers": 0.93},
  "edited": true,                             // the person retraced at least one stroke
  "notes": "",
  "photo_url": "/api/library/tools/<id>/photo", "thumb_url": "/api/library/tools/<id>/thumb",
  "created": 1760367845.1, "updated": 1760367845.1
}
```
Server validation: >= 3 finite points, shapely-valid after buffer(0) (largest part kept), area >= 25 mm2,
thickness null or 0 < t <= 300, name <= 80 chars (default "Tool N").

## Routes (Flask, backend/app.py, `/api/library/...`, CORS already covers /api/*)
- `GET  /api/library/jobs`                       -> {jobs: [{id, name, created, updated, tool_count}]} newest first
- `POST /api/library/jobs` {name}                -> job, 201 (name required, <= 80 chars)
- `GET  /api/library/jobs/<job_id>`              -> job (+ tool_count)
- `PATCH /api/library/jobs/<job_id>` {name}      -> job
- `DELETE /api/library/jobs/<job_id>`            -> 204 (removes its tools too)
- `GET  /api/library/jobs/<job_id>/tools`        -> {tools: [ToolRecord]} newest first
- `POST /api/library/jobs/<job_id>/tools`        multipart: `tool` (JSON string: id?, name, thickness_mm, polygon_mm,
                                                   captured_at, scale, edited, notes), `photo` (JPEG, required),
                                                   `mask` (PNG, optional) -> ToolRecord, 201 (200 when replacing an id)
- `GET  /api/library/tools/<tool_id>`            -> ToolRecord
- `PATCH /api/library/tools/<tool_id>` JSON      (name, thickness_mm, polygon_mm, notes, job_id to move) -> ToolRecord
- `DELETE /api/library/tools/<tool_id>`          -> 204
- `GET  /api/library/tools/<tool_id>/photo`      -> image/jpeg (Cache-Control: no-store)
- `GET  /api/library/tools/<tool_id>/thumb`      -> image/jpeg, longest side 320 px, made at upload
Errors: `{"error": msg}` with 400 / 404 via ApiError (existing pattern).

## Website (apps/admin, Design insert)
"Tool library" section in the Tools panel: job picker (last choice remembered), tool rows with thumbnail, name,
w x h mm, thickness, "Add" / "Add all"; polls every 5 s while open so tools appear as the phone captures them.
Adding makes a `Tool` with `source: 'library'`, `session_id: ''`, `library_tool_id`, `polygon_mm` (as stored, origin
top-left), `offset_mm` from `placementOffset`, `measured_thickness_mm`, `pocket_style: 'flat'`, `image_url` = thumb_url.
Library tools survive a new scan/session like 'object' and 'shape' tools. `?job=<id>` opens Design insert with that job.

## Phone (ios/ToolCutter)
Capture tools one by one: aim (level gauge) -> shutter (full-res still + the live frame's LiDAR depth + intrinsics)
-> automatic outline (Vision foreground instance mask) -> finger retrace (one finger draws a correction stroke, two
fingers pan/zoom; the stroke replaces the nearest run of the outline and SAM 2 re-segments inside the stroke's
corridor; undo) -> name + thickness -> save (upload to the current job, or queue offline) -> next tool.
Scale: fit the resting plane to the depth outside the mask; project outline pixels through the still's intrinsics
onto that plane raised by the typed thickness; express in the plane's basis (mm, y-down) and normalise.
Models: `ios/ToolCutter/Models/SAM2_1Small{ImageEncoder,PromptEncoder,MaskDecoder}FLOAT16.mlpackage` (gitignored,
`ios/scripts/fetch_sam2_models.sh` downloads them from huggingface.co/apple/coreml-sam2.1-small, Apache-2.0).

## 2026-12-10: one toolset, no jobs in the UI
The phone and the website no longer show jobs. `GET /api/toolset` -> `{toolset, tools}` (every tool in the library,
newest first); `POST /api/toolset/tools` (multipart `tool` + `photo`, as above) saves into the default toolset
(`library/default.json`, created as "My toolset" or adopted from the fullest existing job). The job routes above still work.
`POST /api/holder` `{kind: "board" | "gridfinity", items: [{name, polygon_mm (PLACED on the holder, mm, y-down), depth_mm}],
clearance_mm, width_mm/height_mm | units: [cols, rows], magnets}` -> binary STL, numbers in the `X-Holder-Info` header.

## 2026-12-10: outlines can be fixed on the computer; plain shapes

- **Photo mapping.** The app now uploads `outline_px` (the outline in the uploaded photo's pixels, same points and
  order as `polygon_mm`). The server fits a homography from the pairs and stores it as `photo_to_mm` on the tool.
  Tools saved earlier have none: `GET /api/library/tools/<id>/outline` estimates one (mm-per-pixel is known, the
  position is found by sliding the outline over the photo's edges) and marks it `photo_to_mm_estimated`.
- **Editing.** `PATCH /api/library/tools/<id>` accepts `outline_px`; it goes through `photo_to_mm`, is re-normalised,
  and the mapping is shifted by the new origin. `POST .../segment` runs the server's SAM on the photo: `box` (the
  reliable prompt; a lone click only finds a part of a multi-part tool) and/or `points`.
- **Site.** "Edit outline" on a tool card opens `OutlineEditor`: drag redraws a stretch, Shift-drag boxes the tool
  for an automatic outline, click selects another tool, Include adds a part, Alt-click removes a part,
  wheel zooms and Space-drag pans.
- **Outline smoothing** is a view, not stored: `GET /api/toolset?smooth=<mm>` (`holder.smooth_outline`).
- **Shapes.** Rectangles and ovals live only in the Studio's saved state (`tf.studio.v1`), not in the library; they
  are sent to `/api/holder` as ordinary placed polygons.
- **A drawn line is a hint (website editor).** `POST /api/library/tools/<id>/refine {literal, stroke}`
  (`app.refine_with_stroke`): point pairs straddling the stroke prompt SAM ("this" just inside, "not this" just
  outside), its answer replaces the outline only inside a corridor around the stroke (2.2 % of the photo's long
  side), and only if its edge there runs along the stroke; otherwise the line stays as drawn. Same idea as the
  phone's `OutlineCorrection`.

## 2026-12-11: a printed pocket was too tight

- `holder.smooth_outline` now ALWAYS contains the traced outline (the blur had rounded corners off inside it):
  the trace is unioned back in and the seams closed. Smoothing may only add room. Tested.
- The app refuses the shutter while LiDAR reports the camera under `ToolCaptureModel.minCameraHeightMm` (500 mm);
  no reading never blocks. The site notes tools photographed closer than that (`MIN_CAMERA_MM` in `Studio.tsx`).
- **Paper test.** "Print paper test" beside Download STL prints the whole holder at 1:1 (tiled, 100 mm check bar):
  each pocket exactly as it will be cut, from `POST /api/holder?info=1` → `pockets[].outline_mm` (smoothing and fit
  clearance included; left out of the `X-Holder-Info` header, which would be too long).

## Capture and outline review

On iPhone, Add tool saves a LiDAR-scaled outline under the suggested name and returns to the camera.
Name & size opens an optional name, thickness and measured length. Without a reliable plane, Set size
opens this sheet and saving an estimate requires confirmation. The image and depth come from the same
AR frame when LiDAR is available. Every outline change invalidates any pending measurement and refits
the plane and thickness. One finger retraces with a magnifier. Include and Exclude use point prompts.
Pinch or pan with two fingers. The viewfinder button switches between the tool and full photo.

The iPhone camera crosshair stays at the center of the preview. The tilt arrow is separate. A new
capture tries the foreground instance under the crosshair first, then a center point in SAM 2.
If both miss, a nearby foreground patch can recover a gap between handles or jaws.

On both editors tap or click in Trace to pick a different tool. Pick tool first reveals the whole
photo. A selection starts with the new point alone. A small result such as a display or sticker
gets a second check with a region around that point. Include and Exclude still refine the current
tool. Undo restores the previous selection. On the web, Save outline updates the same tool record.
Check the name, thickness and measured size when changing tools. The moving white dashes follow
the orange outline and stay still with reduced motion enabled.

Length means the long side of the minimum-area enclosing rectangle. The optional length calibrates both
axes uniformly, preserving LiDAR tilt correction. The record's tool_size_mm contains length and width
before pocket smoothing. bbox_mm remains the axis-aligned bounding box used for placement.

The browser's outline response includes photo_to_mm and scale_method for the live size preview. PATCH
/api/library/tools/<id> accepts length_mm alone or with outline_px. When both are present the server
applies the outline first, then adjusts polygon_mm and photo_to_mm together and sets scale.method to
manual_length. The length field accepts values above 0 through 10,000 mm. Leave it blank to retain the
existing scale. Photographing a tool at an angle, shadows and changes in height along its body can still
affect the outline. Check critical fits with the 1:1 paper test before printing.
