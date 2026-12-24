# Advanced Weight Paint Bucket & Vertex Group Visualizer (Blender 5.3.1)

A complete, production-ready Blender 5.3.1 add-on engineered for multi-object character rigging, skeletal rigs, Titans, and segmented armor meshes.

- **Add-on File:** `advanced_weight_paint_bucket.py`
- **Target Version:** Blender **5.3.1** (Python 3.13, Vulkan / OpenGL / Metal GPU backends)
- **N-Panel Location:** `3D Viewport > Sidebar (N) > Advanced Weight Paint`
- **3D Toolbar Location:** `3D Viewport > Toolbar (T) > White Weight Bucket` (Object Mode & Weight Paint Mode)

---

## 1. Installation Guide (Blender 5.3.1)

1. Open **Blender 5.3.1**.
2. Go to **Edit > Preferences...** in the top menu bar.
3. Select the **Add-ons** tab on the left.
4. Click the **Add-ons Settings** dropdown arrow (`⌄`) in the top-right corner of the Preferences window and choose **Install from Disk...**.
5. Navigate to and select `advanced_weight_paint_bucket.py`, then click **Install from Disk**.
6. Verify that **Paint: Advanced Weight Paint Bucket & Vertex Group Visualizer** is checked/enabled.
7. Close Preferences, click inside the **3D Viewport**, and press **`N`** to open the right-hand Sidebar.
8. Click the **Advanced Weight Paint** tab.

---

## 2. Feature Usage Guide

### A. Selected Objects
- **Shift-select** or **Box-select** any number of separate mesh objects (e.g., chest armor, shoulder plates, forearms, hands, knees, boots, helmets).
- All selected mesh objects appear automatically in the **Selected Objects** list:
  - **`★` Icon:** Marks the currently active mesh object.
  - **Checkbox (`[x]`):** Include or exclude specific selected meshes from multi-object previews and weight operations without losing your viewport selection.
  - **Status Readout:**
    - `✓ <GroupName> (NNNv)` — Target vertex group exists and shows how many vertices have assigned weights.
    - `⚠ Missing Group` — Object has vertex groups, but does not contain the currently targeted group name.
    - `✖ No Groups` — Object has zero vertex groups.
    - `Hidden` — Mesh is currently hidden in the viewport.
- **Quick Controls:**
  - **Refresh Selection:** Manually rescans the active viewport selection.
  - **All / Active:** Include all selected meshes or isolate only the active mesh.
  - **Create Active Group on Missing Objects:** Appears automatically whenever any included object lacks the active vertex group—creates that vertex group across all missing objects in one undoable click.
  - Non-mesh objects (such as Armatures, Lights, or Cameras included in a box selection) are safely ignored and reported cleanly.

---

### B. Vertex Groups & Multi-Object Group Mapping
- Displays all vertex groups belonging to the active mesh object:
  - **Active Radio Indicator:** Highlights the currently selected vertex group.
  - **Weight Presence Badge:** Shows `NNNv` (number of non-zero weighted vertices), `0.0 (NNNv)` (vertices assigned explicit `0.0` weight), or `Empty` (no vertices assigned).
  - **Multi-Object Coverage (`[M/N]`):** When multiple meshes are selected, shows how many included objects share that group name.
  - **Lock Toggle:** Lock or unlock individual vertex groups to protect them from edits and weight normalization.
  - **`+` / `-` / `Refresh`:** Create a new vertex group (with an option to create it across all included selected meshes), delete the active group, or refresh the list.
- **Switching Groups:** Clicking any group immediately updates the active vertex group and refreshes the 3D weight preview across **all** selected objects simultaneously—never leaving stale weights from the previous group.
- **Multi-Object Group Mapping** (for meshes with different vertex group names):
  - **Match Active Group (+ Overrides):** Matches the active object's selected group name across all objects, while letting you assign per-object overrides for pieces with different group names.
  - **Per-Object Mapped Groups:** Explicitly pick any independent vertex group on each selected object using per-object search dropdowns; all objects preview and paint their respective mapped groups simultaneously.
  - **Each Object's Own Active Group:** Uses each object's own active vertex group independently.
  - **Auto-Match Names:** Fuzzy-matches naming conventions across rigs (for example, matching `Clavicle_L` to `DEF-Clavicle.L` or `mixamorig:LeftShoulder`) while respecting Left/Right symmetry suffixes.

---

### C. White Paint Bucket Tool
Modifies **real Blender vertex group weights** directly (never materials or textures).

#### Interactive 3D Viewport Mode
1. Click **White Fill Bucket (Click in 3D View)** in the **Paint Bucket** panel (or choose **White Weight Bucket** from the `T` Toolbar in Object or Weight Paint Mode).
2. Move your cursor over **any** included selected mesh object in the 3D Viewport:
   - A **translucent white highlight and bright white boundary** previews the exact connected island or region under your cursor.
   - A live cursor badge displays the target **Object**, resolved **Vertex Group**, **Vertex Count**, and **Fill Weight**.
3. **Controls while active:**
   - **Left-Click (`LMB`):** Fill the highlighted connected island or region with the selected weight value.
   - **`Shift + Left-Click`:** Reset the highlighted island or region directly to `0.0` (No influence / Blue).
   - **Keys `1` – `5`:** Snap fill weight presets (`1` = `0.0`, `2` = `0.25`, `3` = `0.50`, `4` = `0.75`, `5` = `1.0`).
   - **Middle Mouse / Scroll Wheel / `Alt` Navigation:** Orbit, pan, and zoom freely without exiting the tool.
   - **`Ctrl + Z` / `Ctrl + Shift + Z`:** Undo or redo individual bucket clicks directly while staying inside the tool.
   - **Right-Click (`RMB`) or `ESC`:** Exit interactive Paint Bucket mode.

#### Weight Controls & Fill Modes
- **Quick Preset Buttons:** `0.0` (No influence), `0.25` (Low), `0.50` (Medium), `0.75` (High), `1.0` (Full).
- **Weight Slider & Numeric Input:** Drag the continuous slider or type an exact decimal weight (`0.000` – `1.000`).
- **Click Fill Scopes:**
  - **Entire Mesh Island:** Flood-fills all topologically connected vertices reachable via mesh edges from the clicked face (ideal for rivets, armor plates, pistons, straps, and separated sub-meshes).
  - **Connected Region:**
    - *Selected Faces / Geometry:* Fills the connected patch of selected faces/vertices (from Edit Mode or Weight Paint Face/Vertex Masking; automatically falls back to sharp/seam/angle region if unmasked).
    - *Sharp / Seam / Angle:* Flood-fills connected faces stopping at sharp edges, UV seams, material boundaries, or face normal angles exceeding **Max Angle**.
    - *Similar Weight (2D Flood):* Flood-fills connected vertices whose current weight is within **±Tolerance** of the clicked surface, just like a 2D paint bucket.
- **Direct One-Click Buttons** (work across all included selected objects in Object Mode, Weight Paint Mode, and Multi-Object Edit Mode):
  - **Fill Connected Region**
  - **Fill Entire Mesh Island**
  - **Reset Selected Region to Zero**

---

### D. Live Multi-Object Weight Paint Preview
- Renders live, 3D-shaded weight distributions across **all included selected mesh objects simultaneously** without requiring Blender to put multiple objects into Weight Paint Mode and without altering any materials, textures, or mesh color attributes.
- **Color Visualization:**
  - **White:** Unassigned vertices (or objects missing the target vertex group) when *Unassigned Vertices as White* is enabled.
  - **Blue (`0.00`):** Assigned zero influence.
  - **Cyan (`~0.25`):** Low influence.
  - **Green (`~0.50`):** Medium influence.
  - **Yellow (`~0.75`):** High influence.
  - **Red (`1.00`):** Full influence.
- **Options:**
  - **Live Weight Preview ON/OFF** & **Refresh Preview**
  - **Show All Selected Objects:** Preview all included selected meshes together, or uncheck to isolate only the active object.
  - **Unassigned Vertices as White:** Clearly distinguish unassigned geometry (`White`) from explicit `0.0` weight assignments (`Blue`).
  - **Wireframe & 3D Legend:** Overlay clean topology edges and a compact color swatch legend in the bottom-left corner of the 3D Viewport.
  - **Opacity & 3D Shading:** Control overlay transparency and normal-based studio lighting.
  - **Weight Distribution Readout:** Displays total/assigned vertex counts, `Min / Avg / Max` weights, and exact vertex counts + percentages for every color band (`Red`, `Yellow`, `Green`, `Cyan`, `Blue`, `White`).

---

### E. Tools
- **Clear Selected Weights:** Unassigns vertex weights on selected geometry (in Edit/Mask mode) or across entire included objects (in Object Mode) from the target group (or all unlocked groups).
- **Normalize Weights:** Scales vertex weights across vertex groups on every included mesh so total deform influence per vertex equals `1.0`, respecting locked vertex groups and the optional **Lock Target Group** setting.
- **Remove Zero-Weight Assignments:** Strips vertex group entries at or below **Zero Threshold** (default `0.0001`), converting `0.0` Blue assignments back into clean unassigned (`White`) vertices for game engines and clean rig deformation.
- **Refresh All Data:** Rebuilds selection tracking, active vertex groups, group mappings, and 3D GPU preview caches.

---

## 3. Blender 5.3.1 Compatibility Notes

- **Strict Attribute Property Access:** Complies fully with Blender 5.x's removal of dict-style indexing on `bpy.props`-backed RNA properties.
- **Vulkan / Metal / OpenGL GPU Backend Compliant:** Custom `GPUShaderCreateInfo` shaders stay strictly within the 128-byte Vulkan minimum push-constant limit (`112 bytes` for surface weight shading, `96 bytes` for depth-biased 3D wireframes/highlights), compiling and rendering cleanly without push-constant overflow warnings on Blender 5.3.1's Vulkan backend.
- **Blender 5.x `blf` & Built-in Shaders:** Uses 2-argument `blf.size(font_id, size)` and modern `'UNIFORM_COLOR'` shaders.
- **Evaluated Depsgraph Support:** Both the 3D weight preview and the multi-object interactive bucket raycaster evaluate `obj.evaluated_get(depsgraph)`, ensuring posed Armature characters and Titans render and click-target accurately in posed positions.

---

## 4. Known Limitations & Technical Notes

1. **Blender Native Weight Paint Brush Limitation:** Blender's internal C++ Weight Paint brush system (`'WEIGHT_PAINT'` mode) natively allows only **one** active mesh object in Weight Paint Mode at a time. To overcome this limitation reliably without hacky mode-thrashing, this add-on implements a custom multi-object Python/BMesh weight engine and custom GPU viewport visualizer that previews and fills weights across **all** selected mesh objects simultaneously in Object Mode, Weight Paint Mode, and Edit Mode. When using Blender's freehand gradient/blur brush strokes, Blender still strokes only the single active Weight Paint mesh, while our live preview keeps all companion armor meshes visible alongside it.
2. **Generative Topology Modifiers (Mirror / Subdivision Surface):** The live preview displays evaluated modifier geometry (including mirrored/subdivided weights). When clicking on generated/mirrored geometry with the interactive Paint Bucket, the raycaster automatically maps the hit point back to the nearest base polygon on `obj.data` because Blender stores vertex groups on the base mesh prior to generative modifiers. Clicking on the base side of a `Mirror` modifier gives the most direct polygon correspondence.
3. **Viewport Overlays Toggle:** Just like Blender's built-in Weight Paint visualization, the 3D GPU preview and 2D legend respect the 3D Viewport's **Show Overlays** toggle (`space_data.overlay.show_overlays`) so toggling overlays off gives a clean, unobstructed view of materials/renders.
