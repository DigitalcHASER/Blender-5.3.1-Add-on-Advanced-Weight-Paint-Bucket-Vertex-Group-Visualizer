# SPDX-License-Identifier: GPL-3.0-or-later
# Advanced Weight Paint Bucket & Vertex Group Visualizer for Blender 5.3.1

bl_info = {
    "name": "Advanced Weight Paint Bucket & Vertex Group Visualizer",
    "author": "Advanced Weight Paint Tools",
    "version": (1, 0, 0),
    "blender": (5, 3, 1),
    "location": "View3D > Sidebar (N-Panel) > Advanced Weight Paint",
    "description": (
        "Multi-object live weight paint visualizer, vertex group browser, "
        "and white paint bucket tool for characters, rigs, Titans, and armor meshes"
    ),
    "doc_url": "",
    "category": "Paint",
}

from collections import deque
from dataclasses import dataclass
import math
import re
import bpy
import bmesh
import blf
import gpu
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import (
    Operator,
    Panel,
    PropertyGroup,
    UIList,
    WorkSpaceTool,
)
from bpy_extras import view3d_utils
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector


# ---------------------------------------------------------------------------
# Runtime State & Caches (kept strictly outside RNA properties for speed)
# ---------------------------------------------------------------------------

_SYNC_GUARD = False
_IN_DEPSGRAPH_HANDLER = False
_LAST_DEPSGRAPH_SIG = None
_LAST_SELECTION_SIG = None
_LAST_VG_SIG = None

# Keeps user uncheck choices across automatic selection refreshes
_EXCLUDED_OBJECT_NAMES: set[str] = set()

# Interactive modal Paint Bucket state
_BUCKET_MODAL_ACTIVE = False
_BUCKET_HOVER_INFO = {
    "valid": False,
    "mouse_x": 0,
    "mouse_y": 0,
    "area_ptr": 0,
    "obj_name": "",
    "vg_name": "",
    "vg_missing": False,
    "vert_count": 0,
    "mode_label": "",
    "status_note": "",
    "cache_key": None,
    "fill_batch": None,
    "line_batch": None,
    "matrix_world": Matrix.Identity(4),
}

_DRAW_HANDLE_3D = None
_DRAW_HANDLE_2D = None

_SHADER_CACHE: dict[str, gpu.types.GPUShader] = {}


@dataclass
class WeightDistributionStats:
    total_verts: int = 0
    assigned_verts: int = 0
    unassigned_white: int = 0
    zero_blue: int = 0
    low_cyan: int = 0
    med_green: int = 0
    high_yellow: int = 0
    full_red: int = 0
    min_weight: float = 0.0
    max_weight: float = 0.0
    avg_weight: float = 0.0


@dataclass
class ObjectPreviewCacheEntry:
    obj_name: str
    vg_name: str
    has_group: bool
    cache_key: tuple
    tri_batch: object
    wire_batch: object
    matrix_world: Matrix
    stats: WeightDistributionStats


_PREVIEW_CACHE: dict[int, ObjectPreviewCacheEntry] = {}
_AGGREGATE_STATS = WeightDistributionStats()
_ACTIVE_STATS = WeightDistributionStats()


# ---------------------------------------------------------------------------
# Viewport Redraw & Context Utilities
# ---------------------------------------------------------------------------

def tag_redraw_all_view3d(context=None) -> None:
    wm = getattr(context, "window_manager", None) or getattr(bpy.context, "window_manager", None)
    if wm is None:
        return
    for window in wm.windows:
        screen = window.screen
        if screen is None:
            continue
        for area in screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def get_scene(context=None):
    if context is not None and getattr(context, "scene", None) is not None:
        return context.scene
    return getattr(bpy.context, "scene", None)


def get_settings(context=None):
    scene = get_scene(context)
    if scene is None:
        return None
    return getattr(scene, "awp_settings", None)


def get_active_mesh_object(context=None):
    ctx = context or bpy.context
    view_layer = getattr(ctx, "view_layer", None)
    if view_layer is None:
        return None
    act = view_layer.objects.active
    if act is not None and act.type == 'MESH' and act.data is not None:
        return act
    return None


def is_object_usable_mesh(obj, view_layer=None) -> bool:
    if obj is None or obj.type != 'MESH' or obj.data is None:
        return False
    try:
        _ = obj.name
    except ReferenceError:
        return False
    if view_layer is not None:
        try:
            if obj.name not in view_layer.objects:
                return False
        except Exception:
            return False
    return True


def is_object_visible(obj, view_layer=None) -> bool:
    if not is_object_usable_mesh(obj, view_layer):
        return False
    try:
        if view_layer is not None:
            return bool(obj.visible_get(view_layer=view_layer))
        return not bool(obj.hide_get() or obj.hide_viewport)
    except Exception:
        return not bool(obj.hide_viewport)


def gather_selection_breakdown(context=None):
    """Return (mesh_objects, hidden_mesh_count, non_mesh_count) for the current selection."""
    ctx = context or bpy.context
    view_layer = getattr(ctx, "view_layer", None)
    raw_selected = list(getattr(ctx, "selected_objects", []) or [])
    active_obj = view_layer.objects.active if view_layer else None

    # Include active mesh object if it is in Weight Paint or Edit mode even if unselected flag occurred
    if (
        active_obj is not None
        and active_obj.type == 'MESH'
        and active_obj not in raw_selected
        and active_obj.mode in {'WEIGHT_PAINT', 'EDIT'}
    ):
        raw_selected.insert(0, active_obj)

    mesh_objs = []
    seen_ptrs = set()
    hidden_meshes = 0
    non_meshes = 0

    # Place active mesh object first for clarity
    ordered = []
    if active_obj is not None and active_obj in raw_selected:
        ordered.append(active_obj)
    for o in raw_selected:
        if o is not active_obj:
            ordered.append(o)

    for obj in ordered:
        if obj is None:
            continue
        ptr = obj.as_pointer()
        if ptr in seen_ptrs:
            continue
        seen_ptrs.add(ptr)
        if obj.type != 'MESH' or obj.data is None:
            non_meshes += 1
            continue
        if not is_object_visible(obj, view_layer):
            hidden_meshes += 1
            # Still list selected hidden meshes in UI with HIDDEN status so nothing is silently skipped
        mesh_objs.append(obj)

    return mesh_objs, hidden_meshes, non_meshes


def weight_influence_description(weight: float) -> str:
    if weight <= 0.0005:
        return "0.00 – No Influence (Blue)"
    if weight < 0.375:
        return f"{weight:.2f} – Low Influence (Cyan)"
    if weight < 0.625:
        return f"{weight:.2f} – Medium Influence (Green)"
    if weight < 0.9995:
        return f"{weight:.2f} – High Influence (Yellow)"
    return "1.00 – Full Influence (Red)"


# ---------------------------------------------------------------------------
# Multi-Object Group Mapping & Resolution
# ---------------------------------------------------------------------------

def normalize_group_token(name: str) -> str:
    """Normalize bone/group names for fuzzy matching across rigs (e.g. DEF-upper_arm.L -> upperarml)."""
    s = name.strip().lower()
    for prefix in ("def-", "def_", "org-", "org_", "mch-", "mch_", "bn_", "bone_", "bip01_", "mixamorig:"):
        if s.startswith(prefix):
            s = s[len(prefix):]
    # Standardize side tokens
    side = ""
    side_match = re.search(r"(?:[._\-\s])(l|r|left|right)$", s)
    if side_match:
        tok = side_match.group(1)
        side = "_l" if tok in ("l", "left") else "_r"
        s = s[: side_match.start()]
    s = re.sub(r"[^a-z0-9]+", "", s)
    return s + side


def find_best_matching_group(target_name: str, candidate_names: list[str]) -> str:
    if not target_name or not candidate_names:
        return ""
    if target_name in candidate_names:
        return target_name
    lower_target = target_name.lower()
    for c in candidate_names:
        if c.lower() == lower_target:
            return c
    norm_target = normalize_group_token(target_name)
    if not norm_target:
        return ""
    for c in candidate_names:
        if normalize_group_token(c) == norm_target:
            return c
    # Substring match respecting L/R symmetry suffix
    target_side = norm_target[-2:] if norm_target.endswith(("_l", "_r")) else ""
    best = ""
    best_score = 0
    for c in candidate_names:
        nc = normalize_group_token(c)
        c_side = nc[-2:] if nc.endswith(("_l", "_r")) else ""
        if target_side != c_side:
            continue
        base_t = norm_target[:-2] if target_side else norm_target
        base_c = nc[:-2] if c_side else nc
        if base_t and base_c and (base_t in base_c or base_c in base_t):
            score = min(len(base_t), len(base_c))
            if score > best_score:
                best_score = score
                best = c
    return best


def get_active_browser_group_name(settings, active_obj) -> str:
    if settings is not None:
        idx = settings.active_vg_list_index
        if 0 <= idx < len(settings.vertex_groups):
            return settings.vertex_groups[idx].name
    if active_obj is not None and active_obj.type == 'MESH':
        vg_act = active_obj.vertex_groups.active
        if vg_act is not None:
            return vg_act.name
    return ""


def lookup_saved_group_map(settings, source_key: str, obj_name: str) -> str:
    if settings is None or not source_key or not obj_name:
        return ""
    for entry in settings.group_map_memory:
        if entry.source_group == source_key and entry.obj_name == obj_name:
            return entry.target_group
    return ""


def store_saved_group_map(settings, source_key: str, obj_name: str, target_group: str) -> None:
    if settings is None or not source_key or not obj_name:
        return
    for idx, entry in enumerate(settings.group_map_memory):
        if entry.source_group == source_key and entry.obj_name == obj_name:
            if target_group:
                entry.target_group = target_group
            else:
                settings.group_map_memory.remove(idx)
            return
    if target_group:
        item = settings.group_map_memory.add()
        item.source_group = source_key
        item.obj_name = obj_name
        item.target_group = target_group


def resolve_object_target_group(settings, obj, active_obj=None, obj_item=None) -> tuple[str, bool]:
    """
    Resolve which vertex group name applies to `obj` under current settings.
    Returns `(resolved_group_name, exists_on_obj)`.
    """
    if not is_object_usable_mesh(obj):
        return ("", False)

    vgs = obj.vertex_groups
    if len(vgs) == 0:
        active_group_name = get_active_browser_group_name(settings, active_obj)
        return (active_group_name, False)

    mode = settings.mapping_mode if settings is not None else 'MATCH_NAME'
    active_group_name = get_active_browser_group_name(settings, active_obj)

    if mode == 'OBJECT_ACTIVE':
        if obj_item is not None and obj_item.mapped_group and obj_item.mapped_group in vgs:
            return (obj_item.mapped_group, True)
        act = vgs.active
        if act is not None:
            return (act.name, True)
        return ("", False)

    if mode == 'CUSTOM_MAP':
        override = ""
        if obj_item is not None and obj_item.mapped_group:
            override = obj_item.mapped_group
        if not override:
            override = lookup_saved_group_map(settings, "__CUSTOM__", obj.name)
        if override:
            return (override, override in vgs)
        if active_group_name and active_group_name in vgs:
            return (active_group_name, True)
        if vgs.active is not None:
            return (vgs.active.name, True)
        return (active_group_name, False)

    # Default: 'MATCH_NAME' (Match Active Group Name + Optional Per-Object Override)
    if obj is active_obj and active_group_name:
        return (active_group_name, active_group_name in vgs)

    override = ""
    if obj_item is not None and obj_item.mapped_group:
        override = obj_item.mapped_group
    elif active_group_name:
        override = lookup_saved_group_map(settings, active_group_name, obj.name)

    if override and override in vgs:
        return (override, True)

    if active_group_name:
        return (active_group_name, active_group_name in vgs)

    if vgs.active is not None:
        return (vgs.active.name, True)
    return ("", False)


def iter_included_target_objects(context, settings, only_visible: bool = True):
    """
    Yield `(obj, obj_item, target_vg_name, has_vg)` for included selected mesh objects.
    """
    view_layer = getattr(context, "view_layer", None)
    active_obj = get_active_mesh_object(context)

    if settings is not None and len(settings.selected_objects) > 0:
        for item in settings.selected_objects:
            if not item.include:
                continue
            obj = item.obj_ref
            if not is_object_usable_mesh(obj, view_layer):
                continue
            if only_visible and not is_object_visible(obj, view_layer):
                continue
            vg_name, has_vg = resolve_object_target_group(settings, obj, active_obj, item)
            yield obj, item, vg_name, has_vg
    else:
        meshes, _, _ = gather_selection_breakdown(context)
        for obj in meshes:
            if obj.name in _EXCLUDED_OBJECT_NAMES:
                continue
            if only_visible and not is_object_visible(obj, view_layer):
                continue
            vg_name, has_vg = resolve_object_target_group(settings, obj, active_obj, None)
            yield obj, None, vg_name, has_vg


# ---------------------------------------------------------------------------
# Fast Mesh & Vertex Weight Extraction / Modification
# ---------------------------------------------------------------------------

def compute_all_vertex_group_stats_single_pass(obj) -> dict[int, tuple[int, int, float]]:
    """
    Compute `{vg_index: (assigned_count, nonzero_count, max_weight)}` in a SINGLE pass
    over all vertices of `obj` (supports both Edit Mode and Object/Weight Paint Mode).
    """
    result: dict[int, list] = {vg.index: [0, 0, 0.0] for vg in obj.vertex_groups}
    if not result:
        return {}

    me = obj.data
    if obj.mode == 'EDIT':
        bm = bmesh.from_edit_mesh(me)
        dl = bm.verts.layers.deform.active
        if dl is not None:
            for v in bm.verts:
                dvert = v[dl]
                for g_idx, w in dvert.items():
                    entry = result.get(g_idx)
                    if entry is not None:
                        entry[0] += 1
                        if w > 1e-4:
                            entry[1] += 1
                        if w > entry[2]:
                            entry[2] = w
    else:
        for v in me.vertices:
            for g in v.groups:
                entry = result.get(g.group)
                if entry is not None:
                    w = g.weight
                    entry[0] += 1
                    if w > 1e-4:
                        entry[1] += 1
                    if w > entry[2]:
                        entry[2] = w

    return {k: (v[0], v[1], float(v[2])) for k, v in result.items()}


def extract_vertex_weights_and_stats(
    obj,
    vg_name: str,
    eval_mesh=None,
) -> tuple[np.ndarray, np.ndarray, WeightDistributionStats]:
    """
    Extract `(weights_f32, assigned_f32, stats)` for `obj` and `vg_name`.
    Handles Object Mode, Weight Paint Mode, Edit Mode (`bmesh`), and topology-changing
    modifiers (`eval_mesh` with vertex count differing from `obj.data`).
    """
    base_me = obj.data
    vg = obj.vertex_groups.get(vg_name) if vg_name else None

    use_eval_groups = (
        eval_mesh is not None
        and len(eval_mesh.vertices) != len(base_me.vertices)
    )
    target_vert_count = len(eval_mesh.vertices) if eval_mesh is not None else len(base_me.vertices)

    weights = np.zeros(target_vert_count, dtype=np.float32)
    assigned = np.zeros(target_vert_count, dtype=np.float32)

    if vg is not None and target_vert_count > 0:
        g_idx = vg.index
        if use_eval_groups:
            for i, v in enumerate(eval_mesh.vertices):
                for g in v.groups:
                    if g.group == g_idx:
                        weights[i] = min(max(g.weight, 0.0), 1.0)
                        assigned[i] = 1.0
                        break
        elif obj.mode == 'EDIT':
            bm = bmesh.from_edit_mesh(base_me)
            dl = bm.verts.layers.deform.active
            if dl is not None:
                for i, v in enumerate(bm.verts):
                    if i >= target_vert_count:
                        break
                    dv = v[dl]
                    if g_idx in dv:
                        weights[i] = min(max(dv[g_idx], 0.0), 1.0)
                        assigned[i] = 1.0
        else:
            vg_weight = vg.weight
            for i in range(target_vert_count):
                try:
                    w = vg_weight(i)
                    weights[i] = 0.0 if w < 0.0 else (1.0 if w > 1.0 else w)
                    assigned[i] = 1.0
                except RuntimeError:
                    pass

    stats = compute_stats_from_arrays(weights, assigned)
    return weights, assigned, stats


def compute_stats_from_arrays(weights: np.ndarray, assigned: np.ndarray) -> WeightDistributionStats:
    total = int(len(weights))
    if total == 0:
        return WeightDistributionStats()

    asg_mask = assigned > 0.5
    asg_count = int(np.count_nonzero(asg_mask))
    unasg_count = total - asg_count

    if asg_count == 0:
        return WeightDistributionStats(
            total_verts=total,
            assigned_verts=0,
            unassigned_white=unasg_count,
        )

    aw = weights[asg_mask]
    zero_c = int(np.count_nonzero(aw <= 0.0005))
    full_c = int(np.count_nonzero(aw >= 0.9995))
    low_c = int(np.count_nonzero((aw > 0.0005) & (aw < 0.375)))
    med_c = int(np.count_nonzero((aw >= 0.375) & (aw < 0.625)))
    high_c = int(np.count_nonzero((aw >= 0.625) & (aw < 0.9995)))

    return WeightDistributionStats(
        total_verts=total,
        assigned_verts=asg_count,
        unassigned_white=unasg_count,
        zero_blue=zero_c,
        low_cyan=low_c,
        med_green=med_c,
        high_yellow=high_c,
        full_red=full_c,
        min_weight=float(np.min(aw)),
        max_weight=float(np.max(aw)),
        avg_weight=float(np.mean(aw)),
    )


# ---------------------------------------------------------------------------
# Connected Mesh Island & Region Flood-Fill Algorithms
# ---------------------------------------------------------------------------

def acquire_bmesh(obj) -> tuple[bmesh.types.BMesh, bool]:
    """Return `(bm, is_edit_mesh)`. Caller must call `release_bmesh(obj, bm, is_edit_mesh, modified)`."""
    if obj.mode == 'EDIT':
        bm = bmesh.from_edit_mesh(obj.data)
        return bm, True
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    return bm, False


def release_bmesh(obj, bm: bmesh.types.BMesh, is_edit_mesh: bool, modified: bool = False) -> None:
    if is_edit_mesh:
        if modified:
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
            obj.data.update_tag()
    else:
        if modified:
            bm.to_mesh(obj.data)
            obj.data.update()
        bm.free()


def flood_connected_island_from_verts(bm: bmesh.types.BMesh, seed_vert_indices: list[int]) -> list[int]:
    """Return sorted vertex indices of all connected mesh islands containing `seed_vert_indices`."""
    bm.verts.ensure_lookup_table()
    n_verts = len(bm.verts)
    visited = set()
    queue = deque()

    for vi in seed_vert_indices:
        if 0 <= vi < n_verts and vi not in visited:
            visited.add(vi)
            queue.append(bm.verts[vi])

    while queue:
        v = queue.popleft()
        for e in v.link_edges:
            other = e.other_vert(v)
            oi = other.index
            if oi not in visited:
                visited.add(oi)
                queue.append(other)

    return sorted(visited)


def has_partial_or_masked_selection(
    obj,
    bm: bmesh.types.BMesh,
    respect_object_mode_edit_sel: bool = False,
) -> tuple[bool, str]:
    """
    Determine whether `obj` has a visible/active sub-mesh selection boundary.
    In Edit Mode, uses Edit Mode face/vertex selection.
    In Weight Paint Mode, uses Face/Vertex Paint Mask (`use_paint_mask` / `use_paint_mask_vertex`).
    In Object Mode, ignores invisible leftover Edit Mode selections unless `respect_object_mode_edit_sel` is True.
    Returns `(has_mask, mask_domain)` where `mask_domain` is `'FACE'`, `'VERT'`, `'EMPTY_EDIT'`, or `'NONE'`.
    """
    me = obj.data
    if obj.mode == 'EDIT':
        sel_faces = sum(1 for f in bm.faces if f.select)
        if sel_faces > 0:
            return True, 'FACE'
        sel_verts = sum(1 for v in bm.verts if v.select)
        if sel_verts > 0:
            return True, 'VERT'
        return True, 'EMPTY_EDIT'

    if me.use_paint_mask:
        return True, 'FACE'
    if me.use_paint_mask_vertex:
        return True, 'VERT'

    if respect_object_mode_edit_sel:
        total_faces = len(bm.faces)
        if total_faces > 0:
            sel_faces = sum(1 for f in bm.faces if f.select)
            if 0 < sel_faces < total_faces:
                return True, 'FACE'

        total_verts = len(bm.verts)
        if total_verts > 0:
            sel_verts = sum(1 for v in bm.verts if v.select)
            if 0 < sel_verts < total_verts:
                return True, 'VERT'

    return False, 'NONE'


def flood_region_from_hit_face(
    obj,
    bm: bmesh.types.BMesh,
    hit_face_idx: int,
    fill_mode: str,
    boundary_mode: str,
    angle_limit_deg: float,
    vg_index: int,
    weight_tolerance: float,
) -> tuple[list[int], set[int], str]:
    """
    Compute `(vert_indices, face_indices, status_note)` for an interactive Paint Bucket click/hover.
    """
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    if hit_face_idx < 0 or hit_face_idx >= len(bm.faces):
        return [], set(), "Invalid polygon"

    seed_face = bm.faces[hit_face_idx]

    # 1. Entire Connected Mesh Island
    if fill_mode == 'ISLAND':
        vert_ids = flood_connected_island_from_verts(bm, [v.index for v in seed_face.verts])
        vset = set(vert_ids)
        face_ids = {f.index for f in bm.faces if any(v.index in vset for v in f.verts)}
        return vert_ids, face_ids, "Island"

    # 2. Connected Region Mode
    if boundary_mode == 'SELECTION':
        has_mask, domain = has_partial_or_masked_selection(
            obj, bm, respect_object_mode_edit_sel=True
        )
        if domain == 'EMPTY_EDIT':
            return [], set(), "No faces/vertices selected in Edit Mode"

        if has_mask and domain == 'FACE':
            if not seed_face.select:
                return [], set(), "Outside selected face region"
            visited_faces = {seed_face.index}
            q = deque([seed_face])
            while q:
                f = q.popleft()
                for e in f.edges:
                    for lf in e.link_faces:
                        if lf.index not in visited_faces and lf.select:
                            visited_faces.add(lf.index)
                            q.append(lf)
            vert_ids = sorted({v.index for fi in visited_faces for v in bm.faces[fi].verts})
            return vert_ids, visited_faces, "Selected Face Region"

        if has_mask and domain == 'VERT':
            seed_sel = [v for v in seed_face.verts if v.select]
            if not seed_sel:
                return [], set(), "Outside selected vertex region"
            visited_verts = {v.index for v in seed_sel}
            q = deque(seed_sel)
            while q:
                v = q.popleft()
                for e in v.link_edges:
                    ov = e.other_vert(v)
                    if ov.index not in visited_verts and ov.select:
                        visited_verts.add(ov.index)
                        q.append(ov)
            face_ids = {f.index for f in bm.faces if all(v.index in visited_verts for v in f.verts)}
            return sorted(visited_verts), face_ids, "Selected Vertex Region"

        # No partial selection active on this mesh -> fall back to Sharp/Seam/Angle panel flood
        boundary_mode = 'SHARP_SEAM'

    if boundary_mode == 'SHARP_SEAM':
        cos_limit = math.cos(math.radians(angle_limit_deg))
        visited_faces = {seed_face.index}
        q = deque([seed_face])
        while q:
            f = q.popleft()
            fn = f.normal
            f_mat = f.material_index
            for e in f.edges:
                if not e.smooth or e.seam:
                    continue
                for lf in e.link_faces:
                    if lf.index in visited_faces:
                        continue
                    if lf.material_index != f_mat:
                        continue
                    if fn.length_squared > 1e-12 and lf.normal.length_squared > 1e-12:
                        if fn.dot(lf.normal) < cos_limit:
                            continue
                    visited_faces.add(lf.index)
                    q.append(lf)
        vert_ids = sorted({v.index for fi in visited_faces for v in bm.faces[fi].verts})
        return vert_ids, visited_faces, f"Bounded Region ({angle_limit_deg:.0f}°)"

    # 'WEIGHT_SIMILAR': 2D-bucket style weight similarity flood fill
    dl = bm.verts.layers.deform.active
    def read_v_state(bm_v):
        if dl is None or vg_index < 0:
            return (False, 0.0)
        dv = bm_v[dl]
        if vg_index in dv:
            return (True, float(dv[vg_index]))
        return (False, 0.0)

    seed_states = [read_v_state(v) for v in seed_face.verts]
    seed_assigned = any(s[0] for s in seed_states)
    if seed_assigned:
        asg_vals = [s[1] for s in seed_states if s[0]]
        ref_weight = sum(asg_vals) / len(asg_vals)
    else:
        ref_weight = 0.0

    tol = max(weight_tolerance, 1e-5)
    visited_verts = set()
    q = deque()
    for v in seed_face.verts:
        visited_verts.add(v.index)
        q.append(v)

    while q:
        v = q.popleft()
        for e in v.link_edges:
            ov = e.other_vert(v)
            if ov.index in visited_verts:
                continue
            ov_asg, ov_w = read_v_state(ov)
            if not seed_assigned:
                matches = (not ov_asg) or (ov_w <= tol)
            else:
                effective_w = ov_w if ov_asg else 0.0
                matches = abs(effective_w - ref_weight) <= tol
            if matches:
                visited_verts.add(ov.index)
                q.append(ov)

    face_ids = {f.index for f in bm.faces if all(v.index in visited_verts for v in f.verts)}
    return sorted(visited_verts), face_ids, f"Similar Weight (±{weight_tolerance:.2f})"


def collect_direct_target_vertices(obj, scope: str) -> list[int]:
    """
    Collect target vertex indices on `obj` for direct N-Panel operations:
    - `scope == 'REGION'`: selected faces/vertices in Edit Mode, Paint Mask, or partial selection;
      if in Object/unmasked mode with no partial selection, all vertices of the object.
    - `scope == 'ISLAND'`: expands any selected faces/vertices (in Edit/Mask/partial selection)
      to their entire connected mesh island(s); otherwise all islands (all vertices) of the object.
    """
    bm, is_edit = acquire_bmesh(obj)
    try:
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        total_v = len(bm.verts)
        if total_v == 0:
            return []

        has_mask, domain = has_partial_or_masked_selection(obj, bm)
        if domain == 'EMPTY_EDIT':
            return []

        if has_mask and domain == 'FACE':
            seed_verts = sorted({v.index for f in bm.faces if f.select for v in f.verts})
        elif has_mask and domain == 'VERT':
            seed_verts = [v.index for v in bm.verts if v.select]
        else:
            return list(range(total_v))

        if not seed_verts:
            return []

        if scope == 'ISLAND':
            return flood_connected_island_from_verts(bm, seed_verts)
        return seed_verts
    finally:
        release_bmesh(obj, bm, is_edit, modified=False)


# ---------------------------------------------------------------------------
# Direct Vertex Group Weight Operations (Object, Weight Paint, & Edit Modes)
# ---------------------------------------------------------------------------

def assign_weights_to_object(
    obj,
    vg_name: str,
    vert_indices: list[int],
    weight_value: float,
    blend_mode: str = 'REPLACE',
    auto_create: bool = False,
) -> tuple[bool, int, str]:
    """
    Assign `weight_value` to `vert_indices` in `vg_name` on `obj`.
    Works safely in Object Mode, Weight Paint Mode, and Edit Mode without switching modes.
    Returns `(success, modified_vert_count, message)`.
    """
    if not is_object_usable_mesh(obj):
        return False, 0, "Invalid mesh object"
    if not vg_name:
        return False, 0, f"{obj.name}: No target vertex group selected"

    vg = obj.vertex_groups.get(vg_name)
    if vg is None:
        if auto_create:
            vg = obj.vertex_groups.new(name=vg_name)
        else:
            return False, 0, f"{obj.name}: Missing vertex group '{vg_name}'"

    if vg.lock_weight:
        return False, 0, f"{obj.name}: Vertex group '{vg.name}' is locked"

    if not vert_indices:
        return False, 0, f"{obj.name}: No target vertices in region"

    w_clamped = min(max(float(weight_value), 0.0), 1.0)
    g_idx = vg.index

    if obj.mode == 'EDIT':
        bm = bmesh.from_edit_mesh(obj.data)
        dl = bm.verts.layers.deform.verify()
        bm.verts.ensure_lookup_table()
        n_verts = len(bm.verts)
        count = 0
        for vi in vert_indices:
            if 0 <= vi < n_verts:
                dv = bm.verts[vi][dl]
                old_w = dv[g_idx] if g_idx in dv else 0.0
                if blend_mode == 'ADD':
                    dv[g_idx] = min(1.0, old_w + w_clamped)
                elif blend_mode == 'SUBTRACT':
                    dv[g_idx] = max(0.0, old_w - w_clamped)
                else:
                    dv[g_idx] = w_clamped
                count += 1
        bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        obj.data.update_tag()
    else:
        n_verts = len(obj.data.vertices)
        valid_indices = [int(vi) for vi in vert_indices if 0 <= vi < n_verts]
        if not valid_indices:
            return False, 0, f"{obj.name}: No valid vertex indices"
        op_mode = blend_mode if blend_mode in {'REPLACE', 'ADD', 'SUBTRACT'} else 'REPLACE'
        vg.add(valid_indices, w_clamped, op_mode)
        count = len(valid_indices)
        obj.data.update()

    # Ensure active_index tracks the modified group so native Weight Paint stays in sync
    if obj.vertex_groups.active_index != g_idx:
        obj.vertex_groups.active_index = g_idx

    return True, count, f"{obj.name} -> {vg.name}: {count} verts"


def clear_weights_on_object(
    obj,
    vg_name: str,
    vert_indices: list[int],
    all_unlocked: bool = False,
) -> tuple[bool, int]:
    """Remove vertex group weight assignments on `vert_indices` for `vg_name` (or all unlocked groups)."""
    if not is_object_usable_mesh(obj) or not vert_indices:
        return False, 0
    if len(obj.vertex_groups) == 0:
        return False, 0

    if all_unlocked:
        target_groups = [vg for vg in obj.vertex_groups if not vg.lock_weight]
    else:
        vg = obj.vertex_groups.get(vg_name) if vg_name else None
        if vg is None or vg.lock_weight:
            return False, 0
        target_groups = [vg]

    if not target_groups:
        return False, 0

    target_indices_set = {vg.index for vg in target_groups}

    if obj.mode == 'EDIT':
        bm = bmesh.from_edit_mesh(obj.data)
        dl = bm.verts.layers.deform.active
        if dl is None:
            return True, 0
        bm.verts.ensure_lookup_table()
        n_verts = len(bm.verts)
        removed = 0
        for vi in vert_indices:
            if 0 <= vi < n_verts:
                dv = bm.verts[vi][dl]
                for gi in list(dv.keys()):
                    if gi in target_indices_set:
                        del dv[gi]
                        removed += 1
        if removed > 0:
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
            obj.data.update_tag()
        return True, removed

    n_verts = len(obj.data.vertices)
    valid_verts = [int(vi) for vi in vert_indices if 0 <= vi < n_verts]
    if not valid_verts:
        return False, 0
    for vg in target_groups:
        vg.remove(valid_verts)
    obj.data.update()
    return True, len(valid_verts)


def normalize_weights_on_object(
    obj,
    target_vg_name: str,
    vert_indices: list[int],
    lock_target_group: bool = False,
) -> tuple[bool, int]:
    """
    Normalize vertex weights across all vertex groups on `obj` for `vert_indices`,
    respecting `vg.lock_weight` and optional `lock_target_group`.
    """
    if not is_object_usable_mesh(obj) or len(obj.vertex_groups) == 0 or not vert_indices:
        return False, 0

    locked_indices = {vg.index for vg in obj.vertex_groups if vg.lock_weight}
    if lock_target_group and target_vg_name:
        tvg = obj.vertex_groups.get(target_vg_name)
        if tvg is not None:
            locked_indices.add(tvg.index)

    valid_group_indices = {vg.index for vg in obj.vertex_groups}

    bm, is_edit = acquire_bmesh(obj)
    normalized_count = 0
    try:
        dl = bm.verts.layers.deform.active
        if dl is None:
            return True, 0
        bm.verts.ensure_lookup_table()
        n_verts = len(bm.verts)

        for vi in vert_indices:
            if not (0 <= vi < n_verts):
                continue
            dv = bm.verts[vi][dl]
            items = [(gi, w) for gi, w in dv.items() if gi in valid_group_indices]
            if not items:
                continue

            locked_sum = sum(max(0.0, w) for gi, w in items if gi in locked_indices)
            unlocked_items = [(gi, max(0.0, w)) for gi, w in items if gi not in locked_indices]
            if not unlocked_items:
                continue

            unlocked_sum = sum(w for _, w in unlocked_items)
            remaining = max(0.0, 1.0 - locked_sum)

            if locked_sum >= 1.0:
                for gi, _ in unlocked_items:
                    dv[gi] = 0.0
                normalized_count += 1
            elif unlocked_sum > 1e-8:
                scale = remaining / unlocked_sum
                for gi, w in unlocked_items:
                    dv[gi] = min(1.0, max(0.0, w * scale))
                normalized_count += 1

        release_bmesh(obj, bm, is_edit, modified=(normalized_count > 0))
    except Exception:
        release_bmesh(obj, bm, is_edit, modified=False)
        raise

    return True, normalized_count


def remove_zero_weights_on_object(
    obj,
    target_vg_name: str,
    threshold: float = 0.0001,
    all_unlocked: bool = False,
) -> tuple[bool, int]:
    """
    Remove vertex group assignments with weight `<= threshold` so zero-weight vertices
    become truly unassigned.
    """
    if not is_object_usable_mesh(obj) or len(obj.vertex_groups) == 0:
        return False, 0

    if all_unlocked:
        allowed_groups = {vg.index for vg in obj.vertex_groups if not vg.lock_weight}
    else:
        tvg = obj.vertex_groups.get(target_vg_name) if target_vg_name else None
        if tvg is None or tvg.lock_weight:
            return False, 0
        allowed_groups = {tvg.index}

    if not allowed_groups:
        return False, 0

    bm, is_edit = acquire_bmesh(obj)
    removed_entries = 0
    try:
        dl = bm.verts.layers.deform.active
        if dl is None:
            release_bmesh(obj, bm, is_edit, modified=False)
            return True, 0

        for v in bm.verts:
            dv = v[dl]
            to_del = [gi for gi, w in dv.items() if gi in allowed_groups and w <= threshold]
            for gi in to_del:
                del dv[gi]
                removed_entries += 1

        release_bmesh(obj, bm, is_edit, modified=(removed_entries > 0))
    except Exception:
        release_bmesh(obj, bm, is_edit, modified=False)
        raise

    return True, removed_entries


# ---------------------------------------------------------------------------
# Multi-Object 3D Viewport Raycasting (Supports Deformed & Posed Meshes)
# ---------------------------------------------------------------------------

def raycast_selected_meshes(context, settings, region, rv3d, mouse_xy: tuple[float, float]):
    """
    Raycast from 2D viewport coordinates `mouse_xy` against all included visible selected mesh objects.
    Uses evaluated depsgraph geometry so Armature-posed characters and Titans hit accurately,
    then maps back to base `obj.data` polygon index.
    Returns `(hit_obj, hit_item, base_face_idx, world_hit_loc)` or `(None, None, -1, None)`.
    """
    view_vec = view3d_utils.region_2d_to_vector_3d(region, rv3d, mouse_xy)
    ray_origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, mouse_xy)

    space = getattr(context, "space_data", None)
    clip_end = getattr(space, "clip_end", 10000.0) if space else 10000.0
    ray_target = ray_origin + view_vec * min(max(clip_end, 100.0), 100000.0)

    depsgraph = context.evaluated_depsgraph_get()

    best_obj = None
    best_item = None
    best_face = -1
    best_loc = None
    best_dist_sq = float("inf")

    for obj, item, _, _ in iter_included_target_objects(context, settings, only_visible=True):
        obj_eval = obj.evaluated_get(depsgraph)
        mat_world = obj_eval.matrix_world
        inv_mat = mat_world.inverted_safe()

        local_origin = inv_mat @ ray_origin
        local_target = inv_mat @ ray_target
        local_dir = local_target - local_origin
        if local_dir.length_squared < 1e-16:
            continue

        try:
            hit, loc_local, _, face_idx = obj_eval.ray_cast(local_origin, local_dir)
        except Exception:
            hit = False
            loc_local = None
            face_idx = -1

        if not hit or face_idx < 0:
            continue

        world_loc = mat_world @ loc_local
        dist_sq = (world_loc - ray_origin).length_squared
        if dist_sq >= best_dist_sq:
            continue

        # Map evaluated face index back to base mesh face index safely
        base_face_idx = face_idx
        me_eval = None
        try:
            me_eval = obj_eval.to_mesh()
            if len(me_eval.polygons) != len(obj.data.polygons):
                # Generative modifier active (e.g., Subdivision or Mirror): map via base ray_cast or closest_point
                base_inv = obj.matrix_world.inverted_safe()
                b_orig = base_inv @ ray_origin
                b_dir = (base_inv @ ray_target) - b_orig
                b_hit, _, _, b_face = obj.ray_cast(b_orig, b_dir)
                if b_hit and b_face >= 0:
                    base_face_idx = b_face
                else:
                    ok_cp, _, _, cp_face = obj.closest_point_on_mesh(base_inv @ world_loc)
                    if ok_cp and cp_face >= 0:
                        base_face_idx = cp_face
                    else:
                        continue
        finally:
            if me_eval is not None:
                obj_eval.to_mesh_clear()

        if 0 <= base_face_idx < len(obj.data.polygons):
            best_dist_sq = dist_sq
            best_obj = obj
            best_item = item
            best_face = base_face_idx
            best_loc = world_loc

    return best_obj, best_item, best_face, best_loc


# ---------------------------------------------------------------------------
# Custom Vulkan / OpenGL / Metal GPU Shaders & Live Multi-Object Preview
# ---------------------------------------------------------------------------

def get_weight_surface_shader() -> gpu.types.GPUShader:
    """
    Compile or return cached 112-byte push-constant GPU shader (Vulkan maxPushConstantsSize <= 128B safe).
    Interpolates scalar weight across triangles in the fragment shader for true Blue->Cyan->Green->Yellow->Red
    rainbow gradients + neutral White for unassigned geometry, shaded with 3D surface normals.
    """
    sh = _SHADER_CACHE.get("weight_surface")
    if sh is not None:
        return sh

    vert_out = gpu.types.GPUStageInterfaceInfo("awp_weight_surface_iface")
    vert_out.smooth('VEC3', "v_normal")
    vert_out.smooth('FLOAT', "v_weight")
    vert_out.smooth('FLOAT', "v_assigned")

    info = gpu.types.GPUShaderCreateInfo()
    info.push_constant('MAT4', "u_mvp")        # 64 bytes
    info.push_constant('VEC4', "u_view_dir")   # 16 bytes (object-space camera vector)
    info.push_constant('VEC4', "u_key_dir")    # 16 bytes (object-space key light vector)
    info.push_constant('VEC4', "u_params")     # 16 bytes: (opacity, unassigned_white, shading, depth_bias)
    info.vertex_in(0, 'VEC3', "pos")
    info.vertex_in(1, 'VEC3', "nor")
    info.vertex_in(2, 'FLOAT', "weight")
    info.vertex_in(3, 'FLOAT', "assigned")
    info.vertex_out(vert_out)
    info.fragment_out(0, 'VEC4', "fragColor")

    info.vertex_source(
        """
        void main() {
            vec4 clip = u_mvp * vec4(pos, 1.0);
            clip.z -= u_params.w * clip.w;
            gl_Position = clip;
            v_normal = nor;
            v_weight = weight;
            v_assigned = assigned;
        }
        """
    )

    info.fragment_source(
        """
        vec3 awp_weight_ramp(float w) {
            w = clamp(w, 0.0, 1.0);
            if (w <= 0.25) {
                return mix(vec3(0.02, 0.08, 0.98), vec3(0.0, 0.95, 1.0), w * 4.0);
            } else if (w <= 0.50) {
                return mix(vec3(0.0, 0.95, 1.0), vec3(0.05, 0.95, 0.08), (w - 0.25) * 4.0);
            } else if (w <= 0.75) {
                return mix(vec3(0.05, 0.95, 0.08), vec3(1.0, 0.94, 0.0), (w - 0.50) * 4.0);
            } else {
                return mix(vec3(1.0, 0.94, 0.0), vec3(0.98, 0.05, 0.03), (w - 0.75) * 4.0);
            }
        }

        void main() {
            vec3 base_col;
            if (u_params.y > 0.5 && v_assigned < 0.999) {
                vec3 w_col = awp_weight_ramp(v_weight);
                vec3 white_neutral = vec3(0.95, 0.95, 0.97);
                base_col = mix(white_neutral, w_col, clamp(v_assigned, 0.0, 1.0));
            } else {
                base_col = awp_weight_ramp(v_weight);
            }

            vec3 n = length(v_normal) > 1e-5 ? normalize(v_normal) : vec3(0.0, 0.0, 1.0);
            if (!gl_FrontFacing) {
                n = -n;
            }
            vec3 vdir = length(u_view_dir.xyz) > 1e-5 ? normalize(u_view_dir.xyz) : vec3(0.0, 0.0, 1.0);
            vec3 kdir = length(u_key_dir.xyz) > 1e-5 ? normalize(u_key_dir.xyz) : vec3(0.3, 0.4, 0.85);

            float head = abs(dot(n, vdir));
            float key = max(dot(n, kdir), 0.0);
            float lighting = mix(1.0, 0.28 + 0.48 * head + 0.30 * key, u_params.z);

            fragColor = vec4(clamp(base_col * lighting, 0.0, 1.0), u_params.x);
        }
        """
    )

    sh = gpu.shader.create_from_info(info)
    _SHADER_CACHE["weight_surface"] = sh
    return sh


def get_depth_biased_3d_shader() -> gpu.types.GPUShader:
    """96-byte push-constant 3D uniform-color shader with controllable clip-space depth bias."""
    sh = _SHADER_CACHE.get("depth_uniform_3d")
    if sh is not None:
        return sh

    info = gpu.types.GPUShaderCreateInfo()
    info.push_constant('MAT4', "u_mvp")      # 64 bytes
    info.push_constant('VEC4', "u_color")    # 16 bytes
    info.push_constant('VEC4', "u_params")   # 16 bytes: (depth_bias, 0, 0, 0)
    info.vertex_in(0, 'VEC3', "pos")
    info.fragment_out(0, 'VEC4', "fragColor")

    info.vertex_source(
        """
        void main() {
            vec4 clip = u_mvp * vec4(pos, 1.0);
            clip.z -= u_params.x * clip.w;
            gl_Position = clip;
        }
        """
    )
    info.fragment_source(
        """
        void main() {
            fragColor = u_color;
        }
        """
    )

    sh = gpu.shader.create_from_info(info)
    _SHADER_CACHE["depth_uniform_3d"] = sh
    return sh


class PreviewManager:
    """Manages cached GPU batches and live weight distribution stats across multiple selected objects."""

    @staticmethod
    def clear_all() -> None:
        global _AGGREGATE_STATS, _ACTIVE_STATS
        _PREVIEW_CACHE.clear()
        _AGGREGATE_STATS = WeightDistributionStats()
        _ACTIVE_STATS = WeightDistributionStats()
        PreviewManager.clear_hover()

    @staticmethod
    def clear_hover() -> None:
        _BUCKET_HOVER_INFO["valid"] = False
        _BUCKET_HOVER_INFO["cache_key"] = None
        _BUCKET_HOVER_INFO["fill_batch"] = None
        _BUCKET_HOVER_INFO["line_batch"] = None
        _BUCKET_HOVER_INFO["status_note"] = ""

    @staticmethod
    def invalidate_object(obj) -> None:
        if obj is None:
            return
        _PREVIEW_CACHE.pop(obj.as_pointer(), None)
        if _BUCKET_HOVER_INFO.get("obj_name") == obj.name:
            PreviewManager.clear_hover()

    @staticmethod
    def build_entry_for_object(
        obj,
        vg_name: str,
        has_group: bool,
        depsgraph,
        need_wireframe: bool,
    ) -> ObjectPreviewCacheEntry | None:
        if not is_object_usable_mesh(obj):
            return None

        surface_shader = get_weight_surface_shader()
        line_shader = get_depth_biased_3d_shader()

        obj_eval = obj.evaluated_get(depsgraph)
        me_eval = None
        try:
            me_eval = obj_eval.to_mesh()
            if me_eval is None or len(me_eval.vertices) == 0:
                return None

            me_eval.calc_loop_triangles()
            n_verts = len(me_eval.vertices)
            n_tris = len(me_eval.loop_triangles)
            n_loops = len(me_eval.loops)

            weights, assigned, stats = extract_vertex_weights_and_stats(
                obj,
                vg_name if has_group else "",
                eval_mesh=me_eval,
            )

            if n_tris == 0:
                return ObjectPreviewCacheEntry(
                    obj_name=obj.name,
                    vg_name=vg_name,
                    has_group=has_group,
                    cache_key=(obj.name, vg_name, has_group, need_wireframe),
                    tri_batch=None,
                    wire_batch=None,
                    matrix_world=obj_eval.matrix_world.copy(),
                    stats=stats,
                )

            coords = np.empty(n_verts * 3, dtype=np.float32)
            me_eval.vertices.foreach_get("co", coords)
            coords = coords.reshape((n_verts, 3))

            tri_verts = np.empty(n_tris * 3, dtype=np.int32)
            me_eval.loop_triangles.foreach_get("vertices", tri_verts)

            tri_loops = np.empty(n_tris * 3, dtype=np.int32)
            me_eval.loop_triangles.foreach_get("loops", tri_loops)

            cnors = np.empty(n_loops * 3, dtype=np.float32)
            me_eval.corner_normals.foreach_get("vector", cnors)
            cnors = cnors.reshape((n_loops, 3))

            pos_exp = np.ascontiguousarray(coords[tri_verts])
            nor_exp = np.ascontiguousarray(cnors[tri_loops])
            w_exp = np.ascontiguousarray(weights[tri_verts])
            a_exp = np.ascontiguousarray(assigned[tri_verts])

            tri_batch = batch_for_shader(
                surface_shader,
                'TRIS',
                {
                    "pos": pos_exp,
                    "nor": nor_exp,
                    "weight": w_exp,
                    "assigned": a_exp,
                },
            )

            wire_batch = None
            n_edges = len(me_eval.edges)
            if need_wireframe and n_edges > 0:
                edge_verts = np.empty(n_edges * 2, dtype=np.int32)
                me_eval.edges.foreach_get("vertices", edge_verts)
                edge_verts = edge_verts.reshape((n_edges, 2))
                wire_batch = batch_for_shader(
                    line_shader,
                    'LINES',
                    {"pos": coords},
                    indices=edge_verts,
                )

            return ObjectPreviewCacheEntry(
                obj_name=obj.name,
                vg_name=vg_name,
                has_group=has_group,
                cache_key=(obj.name, vg_name, has_group, need_wireframe),
                tri_batch=tri_batch,
                wire_batch=wire_batch,
                matrix_world=obj_eval.matrix_world.copy(),
                stats=stats,
            )
        finally:
            if me_eval is not None:
                obj_eval.to_mesh_clear()

    @staticmethod
    def ensure_caches_and_stats(context) -> list[ObjectPreviewCacheEntry]:
        global _AGGREGATE_STATS, _ACTIVE_STATS

        settings = get_settings(context)
        if settings is None:
            return []

        active_obj = get_active_mesh_object(context)
        depsgraph = context.evaluated_depsgraph_get()
        need_wire = bool(settings.preview_wireframe)

        targets = []
        for obj, item, vg_name, has_vg in iter_included_target_objects(context, settings, only_visible=True):
            if not settings.preview_all_selected and active_obj is not None and obj is not active_obj:
                continue
            targets.append((obj, vg_name, has_vg))

        valid_ptrs = set()
        entries = []

        agg = WeightDistributionStats()
        act_stats = WeightDistributionStats()
        w_weighted_sum = 0.0

        for obj, vg_name, has_vg in targets:
            ptr = obj.as_pointer()
            valid_ptrs.add(ptr)
            key = (obj.name, vg_name, has_vg, need_wire)
            entry = _PREVIEW_CACHE.get(ptr)

            if entry is None or entry.cache_key != key:
                entry = PreviewManager.build_entry_for_object(
                    obj,
                    vg_name,
                    has_vg,
                    depsgraph,
                    need_wire,
                )
                if entry is not None:
                    _PREVIEW_CACHE[ptr] = entry
            else:
                # Keep world matrix fresh for object transforms
                entry.matrix_world = obj.evaluated_get(depsgraph).matrix_world.copy()

            if entry is None:
                continue

            entries.append(entry)
            st = entry.stats
            if obj is active_obj:
                act_stats = st

            if agg.assigned_verts == 0 and st.assigned_verts > 0:
                agg.min_weight = st.min_weight
                agg.max_weight = st.max_weight
            elif st.assigned_verts > 0:
                agg.min_weight = min(agg.min_weight, st.min_weight)
                agg.max_weight = max(agg.max_weight, st.max_weight)

            agg.total_verts += st.total_verts
            agg.assigned_verts += st.assigned_verts
            agg.unassigned_white += st.unassigned_white
            agg.zero_blue += st.zero_blue
            agg.low_cyan += st.low_cyan
            agg.med_green += st.med_green
            agg.high_yellow += st.high_yellow
            agg.full_red += st.full_red
            w_weighted_sum += st.avg_weight * st.assigned_verts

        if agg.assigned_verts > 0:
            agg.avg_weight = w_weighted_sum / agg.assigned_verts

        # Purge stale entries from deselected objects
        for old_ptr in list(_PREVIEW_CACHE.keys()):
            if old_ptr not in valid_ptrs:
                _PREVIEW_CACHE.pop(old_ptr, None)

        _AGGREGATE_STATS = agg
        _ACTIVE_STATS = act_stats if (active_obj is not None and act_stats.total_verts > 0) else agg
        return entries

    @staticmethod
    def build_hover_highlight_batches(context, obj, vert_indices: list[int], face_indices: set[int]) -> None:
        if not is_object_usable_mesh(obj) or not vert_indices:
            _BUCKET_HOVER_INFO["fill_batch"] = None
            _BUCKET_HOVER_INFO["line_batch"] = None
            return

        line_shader = get_depth_biased_3d_shader()
        depsgraph = context.evaluated_depsgraph_get()
        obj_eval = obj.evaluated_get(depsgraph)
        me_eval = None
        try:
            me_eval = obj_eval.to_mesh()
            if me_eval is None or len(me_eval.vertices) != len(obj.data.vertices):
                # Fallback to rest mesh if topology modifier changes vertex indexing
                if me_eval is not None:
                    obj_eval.to_mesh_clear()
                    me_eval = None
                target_me = obj.data
                _BUCKET_HOVER_INFO["matrix_world"] = obj.matrix_world.copy()
            else:
                target_me = me_eval
                _BUCKET_HOVER_INFO["matrix_world"] = obj_eval.matrix_world.copy()

            target_me.calc_loop_triangles()
            n_verts = len(target_me.vertices)
            coords = np.empty(n_verts * 3, dtype=np.float32)
            target_me.vertices.foreach_get("co", coords)
            coords = coords.reshape((n_verts, 3))

            n_tris = len(target_me.loop_triangles)
            if n_tris > 0:
                tri_verts = np.empty(n_tris * 3, dtype=np.int32)
                target_me.loop_triangles.foreach_get("vertices", tri_verts)
                tri_verts = tri_verts.reshape((n_tris, 3))

                if face_indices:
                    tri_polys = np.empty(n_tris, dtype=np.int32)
                    target_me.loop_triangles.foreach_get("polygon_index", tri_polys)
                    face_arr = np.fromiter(face_indices, dtype=np.int32, count=len(face_indices))
                    mask = np.isin(tri_polys, face_arr)
                else:
                    v_arr = np.array(vert_indices, dtype=np.int32)
                    mask = np.all(np.isin(tri_verts, v_arr), axis=1)

                sel_tris = np.ascontiguousarray(tri_verts[mask])
                if len(sel_tris) > 0:
                    _BUCKET_HOVER_INFO["fill_batch"] = batch_for_shader(
                        line_shader,
                        'TRIS',
                        {"pos": coords},
                        indices=sel_tris,
                    )
                else:
                    _BUCKET_HOVER_INFO["fill_batch"] = None

            n_edges = len(target_me.edges)
            if n_edges > 0:
                edge_verts = np.empty(n_edges * 2, dtype=np.int32)
                target_me.edges.foreach_get("vertices", edge_verts)
                edge_verts = edge_verts.reshape((n_edges, 2))
                v_arr = np.array(vert_indices, dtype=np.int32)
                e_mask = np.all(np.isin(edge_verts, v_arr), axis=1)
                sel_edges = np.ascontiguousarray(edge_verts[e_mask])
                if len(sel_edges) > 0:
                    _BUCKET_HOVER_INFO["line_batch"] = batch_for_shader(
                        line_shader,
                        'LINES',
                        {"pos": coords},
                        indices=sel_edges,
                    )
                else:
                    _BUCKET_HOVER_INFO["line_batch"] = None
        finally:
            if me_eval is not None:
                obj_eval.to_mesh_clear()


# ---------------------------------------------------------------------------
# 3D Viewport Draw Callbacks (POST_VIEW 3D Meshes & POST_PIXEL 2D HUD)
# ---------------------------------------------------------------------------

def draw_callback_3d() -> None:
    context = bpy.context
    settings = get_settings(context)
    if settings is None:
        return

    space = getattr(context, "space_data", None)
    rv3d = getattr(context, "region_data", None)
    if space is None or space.type != 'VIEW_3D' or rv3d is None:
        return
    if hasattr(space, "overlay") and not space.overlay.show_overlays:
        return

    need_preview = bool(settings.preview_enabled)
    need_hover = bool(_BUCKET_MODAL_ACTIVE and _BUCKET_HOVER_INFO.get("valid"))
    if not need_preview and not need_hover:
        return

    proj_mat = gpu.matrix.get_projection_matrix()
    view_mat = gpu.matrix.get_model_view_matrix()
    vp_mat = proj_mat @ view_mat

    # World-space camera forward & upper-right studio headlight vectors
    view_inv = rv3d.view_matrix.inverted_safe()
    world_cam_dir = (view_inv.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
    world_key_dir = (view_inv.to_3x3() @ Vector((0.38, 0.48, 0.79))).normalized()

    prev_depth_test = gpu.state.depth_test_get()
    prev_depth_mask = gpu.state.depth_mask_get()
    prev_blend = gpu.state.blend_get()
    prev_line_width = gpu.state.line_width_get()

    try:
        if need_preview:
            entries = PreviewManager.ensure_caches_and_stats(context)
            if entries:
                shader = get_weight_surface_shader()
                opacity = float(settings.preview_opacity)
                unassigned_w = 1.0 if settings.preview_unassigned_white else 0.0
                shading_s = float(settings.preview_shading)

                gpu.state.depth_test_set('LESS_EQUAL')
                if opacity >= 0.999:
                    gpu.state.blend_set('NONE')
                    gpu.state.depth_mask_set(True)
                else:
                    gpu.state.blend_set('ALPHA')
                    gpu.state.depth_mask_set(False)

                shader.bind()
                for entry in entries:
                    if entry.tri_batch is None:
                        continue
                    mw = entry.matrix_world
                    mvp = vp_mat @ mw
                    rot_inv = mw.to_3x3().inverted_safe()
                    local_view = (rot_inv @ world_cam_dir).normalized()
                    local_key = (rot_inv @ world_key_dir).normalized()

                    shader.uniform_float("u_mvp", mvp)
                    shader.uniform_float("u_view_dir", (local_view.x, local_view.y, local_view.z, 0.0))
                    shader.uniform_float("u_key_dir", (local_key.x, local_key.y, local_key.z, 0.0))
                    shader.uniform_float("u_params", (opacity, unassigned_w, shading_s, 0.00004))
                    entry.tri_batch.draw(shader)

                if settings.preview_wireframe:
                    line_shader = get_depth_biased_3d_shader()
                    gpu.state.blend_set('ALPHA')
                    gpu.state.depth_mask_set(False)
                    gpu.state.line_width_set(1.0)
                    line_shader.bind()
                    line_shader.uniform_float("u_color", (0.06, 0.07, 0.09, 0.42))
                    line_shader.uniform_float("u_params", (0.00010, 0.0, 0.0, 0.0))
                    for entry in entries:
                        if entry.wire_batch is not None:
                            line_shader.uniform_float("u_mvp", vp_mat @ entry.matrix_world)
                            entry.wire_batch.draw(line_shader)

        # Draw White Paint Bucket hovered region highlight
        if need_hover:
            fill_b = _BUCKET_HOVER_INFO.get("fill_batch")
            line_b = _BUCKET_HOVER_INFO.get("line_batch")
            if fill_b is not None or line_b is not None:
                line_shader = get_depth_biased_3d_shader()
                mvp = vp_mat @ _BUCKET_HOVER_INFO["matrix_world"]
                gpu.state.depth_test_set('LESS_EQUAL')
                gpu.state.blend_set('ALPHA')
                gpu.state.depth_mask_set(False)
                line_shader.bind()
                line_shader.uniform_float("u_mvp", mvp)

                if fill_b is not None:
                    line_shader.uniform_float("u_color", (1.0, 1.0, 1.0, 0.28))
                    line_shader.uniform_float("u_params", (0.00014, 0.0, 0.0, 0.0))
                    fill_b.draw(line_shader)

                if line_b is not None:
                    gpu.state.line_width_set(2.0)
                    line_shader.uniform_float("u_color", (1.0, 1.0, 1.0, 0.92))
                    line_shader.uniform_float("u_params", (0.00020, 0.0, 0.0, 0.0))
                    line_b.draw(line_shader)
    finally:
        gpu.state.depth_test_set(prev_depth_test)
        gpu.state.depth_mask_set(prev_depth_mask)
        gpu.state.blend_set(prev_blend)
        gpu.state.line_width_set(prev_line_width)


def _draw_2d_rect(shader, x: float, y: float, w: float, h: float, color: tuple) -> None:
    verts = ((x, y), (x + w, y), (x + w, y + h), (x, y + h))
    indices = ((0, 1, 2), (0, 2, 3))
    batch = batch_for_shader(shader, 'TRIS', {"pos": verts}, indices=indices)
    shader.uniform_float("color", color)
    batch.draw(shader)


def _draw_2d_circle(shader, cx: float, cy: float, radius: float, color: tuple, segments: int = 28) -> None:
    pts = [
        (cx + math.cos(2.0 * math.pi * i / segments) * radius,
         cy + math.sin(2.0 * math.pi * i / segments) * radius)
        for i in range(segments)
    ]
    lines = [(i, (i + 1) % segments) for i in range(segments)]
    batch = batch_for_shader(shader, 'LINES', {"pos": pts}, indices=lines)
    shader.uniform_float("color", color)
    batch.draw(shader)


def draw_callback_2d() -> None:
    context = bpy.context
    settings = get_settings(context)
    if settings is None:
        return

    space = getattr(context, "space_data", None)
    region = getattr(context, "region", None)
    if space is None or space.type != 'VIEW_3D' or region is None:
        return
    if hasattr(space, "overlay") and not space.overlay.show_overlays:
        return

    show_legend = bool(settings.preview_enabled and settings.preview_hud_legend and len(_PREVIEW_CACHE) > 0)
    show_bucket_hud = bool(_BUCKET_MODAL_ACTIVE)
    if not show_legend and not show_bucket_hud:
        return

    sh2d = gpu.shader.from_builtin('UNIFORM_COLOR')
    prev_blend = gpu.state.blend_get()
    prev_lw = gpu.state.line_width_get()
    gpu.state.blend_set('ALPHA')

    try:
        # 1. Viewport Weight Color Legend Bar
        if show_legend:
            x0 = 18.0
            y0 = 18.0
            active_obj = get_active_mesh_object(context)
            vg_label = get_active_browser_group_name(settings, active_obj) or "(No Active Group)"
            obj_count = len(_PREVIEW_CACHE)
            header_txt = f"Weight Preview: {vg_label}  [{obj_count} Mesh{'es' if obj_count != 1 else ''}]"

            swatches = [
                ("0.0", (0.04, 0.12, 0.98, 1.0)),
                ("0.25", (0.0, 0.92, 1.0, 1.0)),
                ("0.50", (0.08, 0.92, 0.12, 1.0)),
                ("0.75", (1.0, 0.92, 0.04, 1.0)),
                ("1.0", (0.98, 0.08, 0.05, 1.0)),
            ]
            if settings.preview_unassigned_white:
                swatches.insert(0, ("Unassigned", (0.95, 0.95, 0.97, 1.0)))

            box_w = 365.0 if settings.preview_unassigned_white else 300.0
            box_h = 48.0

            sh2d.bind()
            _draw_2d_rect(sh2d, x0, y0, box_w, box_h, (0.08, 0.09, 0.11, 0.80))

            sx = x0 + 10.0
            for label, col in swatches:
                _draw_2d_rect(sh2d, sx, y0 + 8.0, 14.0, 12.0, col)
                sx += 58.0 if label == "Unassigned" else 52.0

            font_id = 0
            blf.size(font_id, 11.0)
            blf.color(font_id, 0.95, 0.96, 0.98, 1.0)
            blf.position(font_id, x0 + 10.0, y0 + 30.0, 0.0)
            blf.draw(font_id, header_txt)

            blf.size(font_id, 10.0)
            blf.color(font_id, 0.82, 0.85, 0.90, 1.0)
            sx = x0 + 10.0
            for label, _ in swatches:
                blf.position(font_id, sx + 17.0, y0 + 10.0, 0.0)
                blf.draw(font_id, label)
                sx += 58.0 if label == "Unassigned" else 52.0

        # 2. Interactive White Paint Bucket Cursor Ring & Tooltip
        if show_bucket_hud:
            area = getattr(context, "area", None)
            if area is not None and area.as_pointer() == _BUCKET_HOVER_INFO.get("area_ptr"):
                mx = float(_BUCKET_HOVER_INFO["mouse_x"])
                my = float(_BUCKET_HOVER_INFO["mouse_y"])

                sh2d.bind()
                gpu.state.line_width_set(2.0)
                _draw_2d_circle(sh2d, mx, my, 14.0, (1.0, 1.0, 1.0, 0.95))
                gpu.state.line_width_set(1.0)
                _draw_2d_circle(sh2d, mx, my, 16.0, (0.05, 0.05, 0.05, 0.70))

                w_val = settings.weight_value
                if _BUCKET_HOVER_INFO.get("valid"):
                    oname = _BUCKET_HOVER_INFO["obj_name"]
                    gname = _BUCKET_HOVER_INFO["vg_name"] or "(None)"
                    vcnt = _BUCKET_HOVER_INFO["vert_count"]
                    mlab = _BUCKET_HOVER_INFO["mode_label"]
                    if _BUCKET_HOVER_INFO.get("vg_missing") and not settings.auto_create_missing_on_fill:
                        line1 = f"White Bucket [{w_val:.2f}] | {oname}"
                        line2 = f"Missing Group '{gname}' (Enable Auto-Create or Map Group)"
                        badge_col = (0.35, 0.12, 0.10, 0.88)
                    else:
                        line1 = f"White Bucket [{w_val:.2f}] -> {oname} : {gname}"
                        line2 = f"{vcnt} verts ({mlab})  |  LMB Fill  •  Shift+LMB 0.0  •  RMB/ESC Exit"
                        badge_col = (0.10, 0.12, 0.15, 0.88)
                else:
                    note = _BUCKET_HOVER_INFO.get("status_note") or "Hover over an included selected mesh"
                    line1 = f"White Paint Bucket [{w_val:.2f}] ({settings.bucket_fill_mode.title()})"
                    line2 = f"{note}  |  1-5 Presets  •  RMB/ESC Exit"
                    badge_col = (0.10, 0.11, 0.13, 0.82)

                font_id = 0
                blf.size(font_id, 11.0)
                w1, _ = blf.dimensions(font_id, line1)
                blf.size(font_id, 10.0)
                w2, _ = blf.dimensions(font_id, line2)
                bw = max(w1, w2) + 20.0
                bh = 40.0
                bx = min(mx + 22.0, max(10.0, region.width - bw - 10.0))
                by = max(12.0, min(my - 20.0, region.height - bh - 12.0))

                sh2d.bind()
                _draw_2d_rect(sh2d, bx, by, bw, bh, badge_col)
                _draw_2d_rect(sh2d, bx, by, 4.0, bh, (1.0, 1.0, 1.0, 0.95))

                blf.size(font_id, 11.0)
                blf.color(font_id, 1.0, 1.0, 1.0, 1.0)
                blf.position(font_id, bx + 11.0, by + 23.0, 0.0)
                blf.draw(font_id, line1)

                blf.size(font_id, 10.0)
                blf.color(font_id, 0.82, 0.86, 0.92, 1.0)
                blf.position(font_id, bx + 11.0, by + 8.0, 0.0)
                blf.draw(font_id, line2)
    finally:
        gpu.state.blend_set(prev_blend)
        gpu.state.line_width_set(prev_lw)


def ensure_draw_handlers_registered() -> None:
    global _DRAW_HANDLE_3D, _DRAW_HANDLE_2D
    if _DRAW_HANDLE_3D is None:
        _DRAW_HANDLE_3D = bpy.types.SpaceView3D.draw_handler_add(
            draw_callback_3d, (), 'WINDOW', 'POST_VIEW'
        )
    if _DRAW_HANDLE_2D is None:
        _DRAW_HANDLE_2D = bpy.types.SpaceView3D.draw_handler_add(
            draw_callback_2d, (), 'WINDOW', 'POST_PIXEL'
        )


def remove_draw_handlers() -> None:
    global _DRAW_HANDLE_3D, _DRAW_HANDLE_2D
    if _DRAW_HANDLE_3D is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(_DRAW_HANDLE_3D, 'WINDOW')
        except Exception:
            pass
        _DRAW_HANDLE_3D = None
    if _DRAW_HANDLE_2D is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(_DRAW_HANDLE_2D, 'WINDOW')
        except Exception:
            pass
        _DRAW_HANDLE_2D = None


# ---------------------------------------------------------------------------
# Data Synchronization (Selected Objects, Vertex Groups, & Preview State)
# ---------------------------------------------------------------------------

def refresh_object_statuses(context) -> None:
    """Refresh resolved group names, missing-group flags, and weighted vertex counts on `selected_objects`."""
    global _SYNC_GUARD
    settings = get_settings(context)
    if settings is None:
        return

    view_layer = getattr(context, "view_layer", None)
    active_obj = get_active_mesh_object(context)

    was_guarded = _SYNC_GUARD
    _SYNC_GUARD = True
    try:
        for item in settings.selected_objects:
            obj = item.obj_ref
            if not is_object_usable_mesh(obj, view_layer):
                item.status = 'EXCLUDED'
                item.resolved_group = ""
                item.weighted_verts = 0
                continue

            item.obj_name = obj.name
            item.is_active = (obj is active_obj)
            item.vg_count = len(obj.vertex_groups)
            item.total_verts = len(obj.data.vertices)

            if not item.include:
                item.status = 'EXCLUDED'
                item.resolved_group = ""
                item.weighted_verts = 0
                continue

            if not is_object_visible(obj, view_layer):
                item.status = 'HIDDEN'
                vg_name, _ = resolve_object_target_group(settings, obj, active_obj, item)
                item.resolved_group = vg_name
                item.weighted_verts = 0
                continue

            if len(obj.vertex_groups) == 0:
                item.status = 'NO_GROUPS'
                item.resolved_group = ""
                item.weighted_verts = 0
                continue

            vg_name, has_vg = resolve_object_target_group(settings, obj, active_obj, item)
            item.resolved_group = vg_name
            if not vg_name or not has_vg:
                item.status = 'MISSING_GROUP'
                item.weighted_verts = 0
            else:
                item.status = 'OK'
                # Sync object's own active vertex group index so native Weight Paint stays aligned
                vg = obj.vertex_groups.get(vg_name)
                if vg is not None:
                    if obj.vertex_groups.active_index != vg.index:
                        obj.vertex_groups.active_index = vg.index
                    # Count assigned vertices cleanly
                    _, asg, _ = extract_vertex_weights_and_stats(obj, vg_name)
                    item.weighted_verts = int(np.count_nonzero(asg > 0.5))

        # Update shared_obj_count across active object's vertex group browser list
        included_objs = [
            it.obj_ref
            for it in settings.selected_objects
            if it.include and is_object_usable_mesh(it.obj_ref, view_layer)
        ]
        for vg_item in settings.vertex_groups:
            vg_item.shared_obj_count = sum(1 for o in included_objs if vg_item.name in o.vertex_groups)
    finally:
        _SYNC_GUARD = was_guarded


def sync_vertex_group_list(context, invalidate_preview: bool = True) -> None:
    """Populate `settings.vertex_groups` from the active mesh object with single-pass weight stats."""
    global _SYNC_GUARD, _LAST_VG_SIG
    settings = get_settings(context)
    if settings is None:
        return

    active_obj = get_active_mesh_object(context)

    was_guarded = _SYNC_GUARD
    _SYNC_GUARD = True
    try:
        settings.vertex_groups.clear()
        if active_obj is None or len(active_obj.vertex_groups) == 0:
            settings.active_vg_list_index = -1
            _LAST_VG_SIG = (active_obj.as_pointer() if active_obj else 0, (), -1)
        else:
            group_stats = compute_all_vertex_group_stats_single_pass(active_obj)
            view_layer = getattr(context, "view_layer", None)
            included_objs = [
                it.obj_ref
                for it in settings.selected_objects
                if it.include and is_object_usable_mesh(it.obj_ref, view_layer)
            ]

            for vg in active_obj.vertex_groups:
                asg_cnt, nz_cnt, max_w = group_stats.get(vg.index, (0, 0, 0.0))
                row = settings.vertex_groups.add()
                row.name = vg.name
                row.vg_index = vg.index
                row.assigned_count = asg_cnt
                row.nonzero_count = nz_cnt
                row.has_weights = (asg_cnt > 0)
                row.max_weight = max_w
                row.is_locked = vg.lock_weight
                row.shared_obj_count = sum(1 for o in included_objs if vg.name in o.vertex_groups)

            act_idx = active_obj.vertex_groups.active_index
            if 0 <= act_idx < len(settings.vertex_groups):
                settings.active_vg_list_index = act_idx
            else:
                settings.active_vg_list_index = 0
                active_obj.vertex_groups.active_index = 0

            _LAST_VG_SIG = (
                active_obj.as_pointer(),
                tuple((vg.name, vg.lock_weight) for vg in active_obj.vertex_groups),
                active_obj.vertex_groups.active_index,
            )
    finally:
        _SYNC_GUARD = was_guarded

    refresh_object_statuses(context)
    if invalidate_preview:
        PreviewManager.clear_all()
        if settings.preview_enabled and not _IN_DEPSGRAPH_HANDLER:
            PreviewManager.ensure_caches_and_stats(context)
        tag_redraw_all_view3d(context)


def sync_selected_objects_list(context, invalidate_preview: bool = True) -> None:
    """Populate `settings.selected_objects` from the current Blender viewport selection."""
    global _SYNC_GUARD, _LAST_SELECTION_SIG
    settings = get_settings(context)
    if settings is None:
        return

    mesh_objs, hidden_cnt, non_mesh_cnt = gather_selection_breakdown(context)
    active_obj = get_active_mesh_object(context)
    active_vg_name = get_active_browser_group_name(settings, active_obj)

    # Prune exclusions for objects no longer in selection so re-selecting later starts fresh if desired
    current_names = {o.name for o in mesh_objs}
    _EXCLUDED_OBJECT_NAMES.intersection_update(current_names)

    # Preserve existing inline mapped_group overrides
    prev_mappings = {
        it.obj_ref.name: it.mapped_group
        for it in settings.selected_objects
        if it.obj_ref is not None and it.mapped_group
    }

    was_guarded = _SYNC_GUARD
    _SYNC_GUARD = True
    try:
        settings.selected_objects.clear()
        settings.hidden_selected_count = hidden_cnt
        settings.non_mesh_selected_count = non_mesh_cnt

        for idx, obj in enumerate(mesh_objs):
            row = settings.selected_objects.add()
            row.obj_ref = obj
            row.obj_name = obj.name
            row.include = (obj.name not in _EXCLUDED_OBJECT_NAMES)
            row.is_active = (obj is active_obj)
            row.vg_count = len(obj.vertex_groups)
            row.total_verts = len(obj.data.vertices)

            saved_map = prev_mappings.get(obj.name, "")
            if not saved_map:
                key = "__CUSTOM__" if settings.mapping_mode == 'CUSTOM_MAP' else active_vg_name
                saved_map = lookup_saved_group_map(settings, key, obj.name)
            if saved_map and saved_map in obj.vertex_groups:
                row.mapped_group = saved_map

            if obj is active_obj:
                settings.active_object_list_index = idx

        if settings.active_object_list_index >= len(settings.selected_objects):
            settings.active_object_list_index = max(0, len(settings.selected_objects) - 1)

        _LAST_SELECTION_SIG = (
            active_obj.as_pointer() if active_obj else 0,
            tuple((o.as_pointer(), o.hide_get(), o.hide_viewport) for o in mesh_objs),
            hidden_cnt,
            non_mesh_cnt,
        )
    finally:
        _SYNC_GUARD = was_guarded

    sync_vertex_group_list(context, invalidate_preview=invalidate_preview)


def sync_all(context) -> None:
    PreviewManager.clear_all()
    sync_selected_objects_list(context, invalidate_preview=True)
    tag_redraw_all_view3d(context)


def refresh_after_weight_edit(context, modified_objects: list) -> None:
    """Refresh group stats, object stats, and GPU batches immediately after modifying weights."""
    for obj in modified_objects:
        PreviewManager.invalidate_object(obj)
    sync_vertex_group_list(context, invalidate_preview=False)
    settings = get_settings(context)
    if settings is not None and settings.preview_enabled:
        PreviewManager.ensure_caches_and_stats(context)
    tag_redraw_all_view3d(context)


# ---------------------------------------------------------------------------
# Property Update Callbacks
# ---------------------------------------------------------------------------

def on_active_vg_list_index_changed(self, context) -> None:
    global _SYNC_GUARD, _LAST_VG_SIG
    if _SYNC_GUARD:
        return

    active_obj = get_active_mesh_object(context)
    idx = self.active_vg_list_index
    if active_obj is not None and 0 <= idx < len(self.vertex_groups):
        vg_name = self.vertex_groups[idx].name
        vg = active_obj.vertex_groups.get(vg_name)
        if vg is not None and active_obj.vertex_groups.active_index != vg.index:
            active_obj.vertex_groups.active_index = vg.index
            active_obj.data.update_tag()

        # Restore any saved per-object overrides for the newly chosen active group
        if self.mapping_mode == 'MATCH_NAME':
            _SYNC_GUARD = True
            try:
                for item in self.selected_objects:
                    if item.obj_ref is not None and item.obj_ref is not active_obj:
                        saved = lookup_saved_group_map(self, vg_name, item.obj_ref.name)
                        item.mapped_group = saved if (saved and saved in item.obj_ref.vertex_groups) else ""
            finally:
                _SYNC_GUARD = False

        _LAST_VG_SIG = (
            active_obj.as_pointer(),
            tuple((g.name, g.lock_weight) for g in active_obj.vertex_groups),
            active_obj.vertex_groups.active_index,
        )

    # Immediately discard previous group's GPU preview so stale weights NEVER remain visible
    PreviewManager.clear_all()
    refresh_object_statuses(context)
    if self.preview_enabled:
        PreviewManager.ensure_caches_and_stats(context)
    tag_redraw_all_view3d(context)


def on_object_include_updated(self, context) -> None:
    if _SYNC_GUARD:
        return
    if self.obj_ref is not None:
        if self.include:
            _EXCLUDED_OBJECT_NAMES.discard(self.obj_ref.name)
        else:
            _EXCLUDED_OBJECT_NAMES.add(self.obj_ref.name)
    PreviewManager.clear_all()
    refresh_object_statuses(context)
    settings = get_settings(context)
    if settings is not None and settings.preview_enabled:
        PreviewManager.ensure_caches_and_stats(context)
    tag_redraw_all_view3d(context)


def on_object_mapping_updated(self, context) -> None:
    if _SYNC_GUARD:
        return
    settings = get_settings(context)
    if settings is None:
        return
    active_obj = get_active_mesh_object(context)
    if self.obj_ref is not None:
        key = (
            "__CUSTOM__"
            if settings.mapping_mode == 'CUSTOM_MAP'
            else get_active_browser_group_name(settings, active_obj)
        )
        if key:
            store_saved_group_map(settings, key, self.obj_ref.name, self.mapped_group)
        PreviewManager.invalidate_object(self.obj_ref)

    refresh_object_statuses(context)
    if settings.preview_enabled:
        PreviewManager.ensure_caches_and_stats(context)
    tag_redraw_all_view3d(context)


def on_mapping_mode_changed(self, context) -> None:
    global _SYNC_GUARD
    if _SYNC_GUARD:
        return
    active_obj = get_active_mesh_object(context)
    active_vg = get_active_browser_group_name(self, active_obj)
    _SYNC_GUARD = True
    try:
        for item in self.selected_objects:
            obj = item.obj_ref
            if not is_object_usable_mesh(obj):
                continue
            if self.mapping_mode == 'CUSTOM_MAP':
                saved = lookup_saved_group_map(self, "__CUSTOM__", obj.name)
                if saved and saved in obj.vertex_groups:
                    item.mapped_group = saved
                elif not item.mapped_group and obj.vertex_groups.active is not None:
                    item.mapped_group = obj.vertex_groups.active.name
            elif self.mapping_mode == 'MATCH_NAME':
                saved = lookup_saved_group_map(self, active_vg, obj.name) if active_vg else ""
                item.mapped_group = saved if (saved and saved in obj.vertex_groups) else ""
            else:
                item.mapped_group = ""
    finally:
        _SYNC_GUARD = False

    PreviewManager.clear_all()
    refresh_object_statuses(context)
    if self.preview_enabled:
        PreviewManager.ensure_caches_and_stats(context)
    tag_redraw_all_view3d(context)


def on_preview_toggled(self, context) -> None:
    if _SYNC_GUARD:
        return
    ensure_draw_handlers_registered()
    PreviewManager.clear_all()
    if self.preview_enabled:
        PreviewManager.ensure_caches_and_stats(context)
    tag_redraw_all_view3d(context)


def on_preview_setting_changed(self, context) -> None:
    if _SYNC_GUARD:
        return
    PreviewManager.clear_all()
    if self.preview_enabled:
        PreviewManager.ensure_caches_and_stats(context)
    tag_redraw_all_view3d(context)


def on_weight_value_changed(self, context) -> None:
    if _SYNC_GUARD:
        return
    # Sync with Blender's native unified weight paint brush weight so tools feel unified
    ts = getattr(context, "tool_settings", None)
    if ts is not None and hasattr(ts, "unified_paint_settings"):
        try:
            if hasattr(ts, "vertex_group_weight"):
                ts.vertex_group_weight = self.weight_value
        except Exception:
            pass
    tag_redraw_all_view3d(context)


# ---------------------------------------------------------------------------
# App Handlers (Depsgraph, Undo, Redo, File Load)
# ---------------------------------------------------------------------------

@persistent
def awp_depsgraph_update_handler(scene, depsgraph) -> None:
    global _LAST_SELECTION_SIG, _LAST_VG_SIG, _IN_DEPSGRAPH_HANDLER
    if _SYNC_GUARD or _IN_DEPSGRAPH_HANDLER:
        return

    _IN_DEPSGRAPH_HANDLER = True
    try:
        ctx = bpy.context
        settings = getattr(scene, "awp_settings", None)
        if settings is None:
            return

        mesh_objs, hidden_cnt, non_mesh_cnt = gather_selection_breakdown(ctx)
        active_obj = get_active_mesh_object(ctx)

        sel_sig = (
            active_obj.as_pointer() if active_obj else 0,
            tuple((o.as_pointer(), o.hide_get(), o.hide_viewport) for o in mesh_objs),
            hidden_cnt,
            non_mesh_cnt,
        )

        if sel_sig != _LAST_SELECTION_SIG:
            sync_selected_objects_list(ctx, invalidate_preview=True)
            return

        vg_sig = (
            active_obj.as_pointer() if active_obj else 0,
            tuple((vg.name, vg.lock_weight) for vg in active_obj.vertex_groups) if active_obj else (),
            active_obj.vertex_groups.active_index if active_obj else -1,
        )
        if vg_sig != _LAST_VG_SIG:
            sync_vertex_group_list(ctx, invalidate_preview=True)
            return

        # Check if any selected mesh geometry or armature pose updated (e.g. native Weight Paint brush stroke!)
        if not depsgraph.updates:
            return

        selected_mesh_names = {o.name for o in mesh_objs}
        selected_data_names = {o.data.name for o in mesh_objs if o.data is not None}

        geom_changed_objs = []
        pose_changed = False

        for upd in depsgraph.updates:
            uid = upd.id
            if isinstance(uid, bpy.types.Mesh) and uid.name in selected_data_names:
                if upd.is_updated_geometry:
                    for o in mesh_objs:
                        if o.data and o.data.name == uid.name and o not in geom_changed_objs:
                            geom_changed_objs.append(o)
            elif isinstance(uid, bpy.types.Object):
                if uid.name in selected_mesh_names and upd.is_updated_geometry:
                    for o in mesh_objs:
                        if o.name == uid.name and o not in geom_changed_objs:
                            geom_changed_objs.append(o)
                elif uid.type == 'ARMATURE' and (upd.is_updated_geometry or upd.is_updated_transform):
                    pose_changed = True

        if geom_changed_objs:
            for o in geom_changed_objs:
                PreviewManager.invalidate_object(o)
            if active_obj in geom_changed_objs:
                sync_vertex_group_list(ctx, invalidate_preview=False)
            else:
                refresh_object_statuses(ctx)
            tag_redraw_all_view3d(ctx)
        elif pose_changed and settings.preview_enabled:
            PreviewManager.clear_all()
            tag_redraw_all_view3d(ctx)
    finally:
        _IN_DEPSGRAPH_HANDLER = False


@persistent
def awp_undo_redo_handler(scene, *_args) -> None:
    global _LAST_SELECTION_SIG, _LAST_VG_SIG
    _LAST_SELECTION_SIG = None
    _LAST_VG_SIG = None
    PreviewManager.clear_all()
    ctx = bpy.context
    if getattr(ctx, "scene", None) is not None:
        sync_selected_objects_list(ctx, invalidate_preview=True)


@persistent
def awp_load_post_handler(*_args) -> None:
    global _LAST_SELECTION_SIG, _LAST_VG_SIG, _BUCKET_MODAL_ACTIVE
    _LAST_SELECTION_SIG = None
    _LAST_VG_SIG = None
    _BUCKET_MODAL_ACTIVE = False
    _EXCLUDED_OBJECT_NAMES.clear()
    PreviewManager.clear_all()
    ensure_draw_handlers_registered()
    ctx = bpy.context
    if getattr(ctx, "scene", None) is not None:
        sync_selected_objects_list(ctx, invalidate_preview=True)


def _initial_sync_timer():
    ctx = bpy.context
    if getattr(ctx, "scene", None) is not None and getattr(ctx, "view_layer", None) is not None:
        sync_all(ctx)
    return None


# ---------------------------------------------------------------------------
# RNA PropertyGroups
# ---------------------------------------------------------------------------

class AWP_PG_ObjectItem(PropertyGroup):
    obj_ref: PointerProperty(
        name="Object",
        type=bpy.types.Object,
    )
    obj_name: StringProperty(name="Object Name", default="")
    include: BoolProperty(
        name="Include Object",
        description="Include this mesh object in multi-object weight preview and weight operations",
        default=True,
        update=on_object_include_updated,
    )
    is_active: BoolProperty(name="Is Active", default=False)
    vg_count: IntProperty(name="Group Count", default=0)
    total_verts: IntProperty(name="Total Vertices", default=0)
    weighted_verts: IntProperty(name="Weighted Vertices", default=0)
    mapped_group: StringProperty(
        name="Mapped Vertex Group",
        description="Target vertex group override on this specific mesh object",
        default="",
        update=on_object_mapping_updated,
    )
    resolved_group: StringProperty(name="Resolved Group", default="")
    status: EnumProperty(
        name="Status",
        items=[
            ('OK', "Ready", "Target vertex group exists on this object"),
            ('NO_GROUPS', "No Groups", "Object has no vertex groups"),
            ('MISSING_GROUP', "Missing Group", "Target vertex group is missing on this object"),
            ('HIDDEN', "Hidden", "Object is currently hidden in viewport"),
            ('EXCLUDED', "Excluded", "Object is excluded from operations"),
        ],
        default='OK',
    )


class AWP_PG_VertexGroupItem(PropertyGroup):
    name: StringProperty(name="Group Name", default="")
    vg_index: IntProperty(name="Index", default=0)
    has_weights: BoolProperty(name="Has Assigned Weights", default=False)
    assigned_count: IntProperty(name="Assigned Vertices", default=0)
    nonzero_count: IntProperty(name="Non-Zero Vertices", default=0)
    max_weight: FloatProperty(name="Max Weight", default=0.0)
    shared_obj_count: IntProperty(name="Objects With Group", default=0)
    is_locked: BoolProperty(name="Locked", default=False)


class AWP_PG_GroupMapMemory(PropertyGroup):
    source_group: StringProperty(default="")
    obj_name: StringProperty(default="")
    target_group: StringProperty(default="")


class AWP_PG_Settings(PropertyGroup):
    # A. Selected Objects
    selected_objects: CollectionProperty(type=AWP_PG_ObjectItem)
    active_object_list_index: IntProperty(name="Selected Mesh", default=0)
    non_mesh_selected_count: IntProperty(default=0)
    hidden_selected_count: IntProperty(default=0)

    # B. Vertex Groups & Multi-Object Group Mapping
    vertex_groups: CollectionProperty(type=AWP_PG_VertexGroupItem)
    active_vg_list_index: IntProperty(
        name="Active Vertex Group",
        default=-1,
        update=on_active_vg_list_index_changed,
    )
    group_map_memory: CollectionProperty(type=AWP_PG_GroupMapMemory)

    mapping_mode: EnumProperty(
        name="Multi-Object Group Mode",
        description="How target vertex groups are chosen across multiple selected mesh objects",
        items=[
            (
                'MATCH_NAME',
                "Match Active Group (+ Overrides)",
                "Use the active object's selected vertex group name on all objects, with optional per-object overrides",
            ),
            (
                'CUSTOM_MAP',
                "Per-Object Mapped Groups",
                "Explicitly map each selected object to its own vertex group name simultaneously",
            ),
            (
                'OBJECT_ACTIVE',
                "Each Object's Own Active Group",
                "Use each selected object's own active vertex group independently",
            ),
        ],
        default='MATCH_NAME',
        update=on_mapping_mode_changed,
    )
    show_group_mapping: BoolProperty(
        name="Multi-Object Group Mapping",
        description="Show per-object vertex group mapping controls for objects with different group names",
        default=False,
    )

    # C. White Paint Bucket
    weight_value: FloatProperty(
        name="Weight",
        description="Vertex weight value to assign (0.0 = No influence, 1.0 = Full influence)",
        default=1.0,
        min=0.0,
        max=1.0,
        soft_min=0.0,
        soft_max=1.0,
        step=5,
        precision=3,
        subtype='NONE',
        update=on_weight_value_changed,
    )
    bucket_fill_mode: EnumProperty(
        name="Bucket Scope",
        description="Geometry scope filled when clicking in the 3D Viewport with the White Paint Bucket",
        items=[
            (
                'ISLAND',
                "Entire Mesh Island",
                "Fill the entire connected topological mesh island under the cursor",
            ),
            (
                'REGION',
                "Connected Region",
                "Fill a connected region defined by selected faces/geometry, sharp boundaries, or similar weight",
            ),
        ],
        default='ISLAND',
    )
    region_boundary_mode: EnumProperty(
        name="Region Definition",
        description="How Connected Region boundaries are determined",
        items=[
            (
                'SELECTION',
                "Selected Faces / Geometry",
                "Fill connected selected faces or vertices under cursor (falls back to Sharp/Seam panel if unmasked)",
            ),
            (
                'SHARP_SEAM',
                "Sharp / Seam / Angle",
                "Flood-fill connected faces bounded by sharp edges, UV seams, materials, or face normal angle",
            ),
            (
                'WEIGHT_SIMILAR',
                "Similar Weight (2D Flood)",
                "Flood-fill connected vertices whose current weight is within tolerance of the clicked surface",
            ),
        ],
        default='SELECTION',
    )
    region_angle_limit: FloatProperty(
        name="Max Angle",
        description="Maximum angle in degrees between adjacent faces when flood-filling by Sharp / Seam / Angle",
        default=45.0,
        min=1.0,
        max=180.0,
        precision=1,
    )
    weight_tolerance: FloatProperty(
        name="Tolerance",
        description="Weight similarity tolerance when flood-filling by Similar Weight",
        default=0.10,
        min=0.0,
        max=1.0,
        precision=3,
    )
    bucket_blend_mode: EnumProperty(
        name="Blend",
        description="How filled weight combines with existing vertex group weights",
        items=[
            ('REPLACE', "Replace", "Set vertex weights to the exact target weight value"),
            ('ADD', "Add", "Add target weight value to existing weights (clamped to 1.0)"),
            ('SUBTRACT', "Subtract", "Subtract target weight value from existing weights (clamped to 0.0)"),
        ],
        default='REPLACE',
    )
    auto_create_missing_on_fill: BoolProperty(
        name="Auto-Create Missing Group on Fill",
        description="Automatically create the target vertex group on selected objects that do not have it yet when filling",
        default=False,
    )

    # D. Live Multi-Object Weight Preview
    preview_enabled: BoolProperty(
        name="Enable Weight Preview",
        description="Display live 3D weight paint visualization on selected mesh objects",
        default=True,
        update=on_preview_toggled,
    )
    preview_all_selected: BoolProperty(
        name="Show All Selected Objects",
        description="Simultaneously preview weights across all included selected mesh objects instead of only the active object",
        default=True,
        update=on_preview_setting_changed,
    )
    preview_unassigned_white: BoolProperty(
        name="Unassigned as White",
        description="Display vertices without weight assignment (and missing groups) in neutral White, distinguishing them from 0.0 Blue",
        default=True,
        update=on_preview_setting_changed,
    )
    preview_wireframe: BoolProperty(
        name="Show Wireframe",
        description="Overlay subtle mesh wireframe edges on top of the weight preview",
        default=False,
        update=on_preview_setting_changed,
    )
    preview_hud_legend: BoolProperty(
        name="Viewport Color Legend",
        description="Display a compact color legend and active group readout in the 3D Viewport",
        default=True,
        update=on_preview_setting_changed,
    )
    preview_opacity: FloatProperty(
        name="Opacity",
        description="Opacity of the 3D weight distribution preview",
        default=1.0,
        min=0.15,
        max=1.0,
        precision=2,
        subtype='FACTOR',
        update=on_preview_setting_changed,
    )
    preview_shading: FloatProperty(
        name="3D Shading",
        description="Strength of 3D surface normal lighting on the weight preview",
        default=0.78,
        min=0.0,
        max=1.0,
        precision=2,
        subtype='FACTOR',
        update=on_preview_setting_changed,
    )

    # E. Weight Tools Options
    zero_weight_threshold: FloatProperty(
        name="Zero Threshold",
        description="Remove vertex group assignments with weights at or below this threshold",
        default=0.0001,
        min=0.0,
        max=0.25,
        precision=4,
    )
    clean_all_groups: BoolProperty(
        name="All Unlocked Groups",
        description="Apply Clear / Remove Zero-Weight operations across all unlocked vertex groups instead of only the target group",
        default=False,
    )
    normalize_lock_active: BoolProperty(
        name="Lock Target Group",
        description="Keep the target vertex group's weights fixed while normalizing remaining unlocked groups",
        default=False,
    )


# ---------------------------------------------------------------------------
# Operators – Section A & B (Selection, Vertex Groups, Mapping)
# ---------------------------------------------------------------------------

class AWP_OT_RefreshSelection(Operator):
    bl_idname = "awp.refresh_selection"
    bl_label = "Refresh Selection"
    bl_description = "Rescan the current 3D Viewport selection and update multi-object vertex group statuses"

    def execute(self, context):
        sync_selected_objects_list(context, invalidate_preview=True)
        settings = get_settings(context)
        n = len(settings.selected_objects) if settings else 0
        self.report({'INFO'}, f"Refreshed selection: {n} mesh object(s)")
        return {'FINISHED'}


class AWP_OT_SetSelectionInclude(Operator):
    bl_idname = "awp.set_selection_include"
    bl_label = "Set Included Objects"
    bl_description = "Include all selected mesh objects or isolate only the active mesh object"

    mode: EnumProperty(
        items=[
            ('ALL', "Include All", "Include all selected mesh objects"),
            ('ACTIVE_ONLY', "Active Only", "Include only the active mesh object"),
        ],
        default='ALL',
    )

    def execute(self, context):
        global _SYNC_GUARD
        settings = get_settings(context)
        if settings is None:
            return {'CANCELLED'}
        active_obj = get_active_mesh_object(context)

        _SYNC_GUARD = True
        try:
            for item in settings.selected_objects:
                if self.mode == 'ALL':
                    item.include = True
                    if item.obj_ref is not None:
                        _EXCLUDED_OBJECT_NAMES.discard(item.obj_ref.name)
                else:
                    inc = (item.obj_ref is active_obj)
                    item.include = inc
                    if item.obj_ref is not None:
                        if inc:
                            _EXCLUDED_OBJECT_NAMES.discard(item.obj_ref.name)
                        else:
                            _EXCLUDED_OBJECT_NAMES.add(item.obj_ref.name)
        finally:
            _SYNC_GUARD = False

        PreviewManager.clear_all()
        refresh_object_statuses(context)
        if settings.preview_enabled:
            PreviewManager.ensure_caches_and_stats(context)
        tag_redraw_all_view3d(context)
        return {'FINISHED'}


class AWP_OT_CreateMissingGroups(Operator):
    bl_idname = "awp.create_missing_groups"
    bl_label = "Create Missing Group on Selected"
    bl_description = "Create the active vertex group on included selected mesh objects where it is currently missing"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        settings = get_settings(context)
        active_obj = get_active_mesh_object(context)
        if settings is None:
            return {'CANCELLED'}

        vg_name = get_active_browser_group_name(settings, active_obj)
        if not vg_name:
            self.report({'WARNING'}, "Select or create a vertex group on the active mesh first")
            return {'CANCELLED'}

        created = 0
        for obj, item, resolved_name, has_vg in iter_included_target_objects(context, settings, only_visible=False):
            target = resolved_name or vg_name
            if target and target not in obj.vertex_groups:
                new_vg = obj.vertex_groups.new(name=target)
                obj.vertex_groups.active_index = new_vg.index
                created += 1

        sync_vertex_group_list(context, invalidate_preview=True)
        self.report({'INFO'}, f"Created vertex group '{vg_name}' on {created} object(s)")
        return {'FINISHED'}


class AWP_OT_RefreshVertexGroups(Operator):
    bl_idname = "awp.refresh_vertex_groups"
    bl_label = "Refresh Vertex Groups"
    bl_description = "Reload the active object's vertex group list, weight indicators, and viewport preview"

    def execute(self, context):
        sync_vertex_group_list(context, invalidate_preview=True)
        settings = get_settings(context)
        n = len(settings.vertex_groups) if settings else 0
        self.report({'INFO'}, f"Refreshed {n} vertex group(s)")
        return {'FINISHED'}


class AWP_OT_AddVertexGroup(Operator):
    bl_idname = "awp.add_vertex_group"
    bl_label = "New Vertex Group"
    bl_description = "Add a new vertex group to the active mesh (and optionally to all included selected meshes)"
    bl_options = {'REGISTER', 'UNDO'}

    group_name: StringProperty(name="Group Name", default="Group")
    add_to_all_included: BoolProperty(
        name="Create on All Included Meshes",
        default=True,
        description="Also create this vertex group on all included selected mesh objects",
    )

    def invoke(self, context, event):
        active_obj = get_active_mesh_object(context)
        if active_obj is None:
            self.report({'WARNING'}, "Select an active mesh object first")
            return {'CANCELLED'}
        base = "Group"
        idx = len(active_obj.vertex_groups) + 1
        candidate = f"{base}_{idx:02d}"
        while candidate in active_obj.vertex_groups:
            idx += 1
            candidate = f"{base}_{idx:02d}"
        self.group_name = candidate
        if context.window is not None:
            return context.window_manager.invoke_props_dialog(self, width=300)
        return self.execute(context)

    def execute(self, context):
        settings = get_settings(context)
        active_obj = get_active_mesh_object(context)
        if active_obj is None:
            self.report({'WARNING'}, "No active mesh object")
            return {'CANCELLED'}

        gname = self.group_name.strip() or "Group"
        vg = active_obj.vertex_groups.get(gname) or active_obj.vertex_groups.new(name=gname)
        active_obj.vertex_groups.active_index = vg.index

        count = 1
        if self.add_to_all_included and settings is not None:
            for obj, _, _, _ in iter_included_target_objects(context, settings, only_visible=False):
                if obj is not active_obj and gname not in obj.vertex_groups:
                    nvg = obj.vertex_groups.new(name=gname)
                    obj.vertex_groups.active_index = nvg.index
                    count += 1

        sync_vertex_group_list(context, invalidate_preview=True)
        self.report({'INFO'}, f"Added vertex group '{gname}' ({count} object(s))")
        return {'FINISHED'}


class AWP_OT_RemoveVertexGroup(Operator):
    bl_idname = "awp.remove_vertex_group"
    bl_label = "Remove Active Vertex Group"
    bl_description = "Delete the currently selected vertex group from the active mesh object"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = get_active_mesh_object(context)
        return obj is not None and obj.vertex_groups.active is not None

    def execute(self, context):
        active_obj = get_active_mesh_object(context)
        if active_obj is None or active_obj.vertex_groups.active is None:
            return {'CANCELLED'}
        if active_obj.mode == 'EDIT':
            self.report({'WARNING'}, "Switch out of Edit Mode to delete a vertex group structure")
            return {'CANCELLED'}
        removed_name = active_obj.vertex_groups.active.name
        active_obj.vertex_groups.remove(active_obj.vertex_groups.active)
        sync_vertex_group_list(context, invalidate_preview=True)
        self.report({'INFO'}, f"Removed vertex group '{removed_name}' from {active_obj.name}")
        return {'FINISHED'}


class AWP_OT_ToggleGroupLock(Operator):
    bl_idname = "awp.toggle_group_lock"
    bl_label = "Toggle Vertex Group Lock"
    bl_description = "Lock or unlock this vertex group to protect its weights during editing and normalization"
    bl_options = {'REGISTER', 'UNDO'}

    vg_name: StringProperty(default="")

    def execute(self, context):
        active_obj = get_active_mesh_object(context)
        if active_obj is None or not self.vg_name:
            return {'CANCELLED'}
        vg = active_obj.vertex_groups.get(self.vg_name)
        if vg is None:
            return {'CANCELLED'}
        vg.lock_weight = not vg.lock_weight
        sync_vertex_group_list(context, invalidate_preview=False)
        return {'FINISHED'}


class AWP_OT_AutoMapGroups(Operator):
    bl_idname = "awp.auto_map_groups"
    bl_label = "Auto-Match Similar Group Names"
    bl_description = (
        "Automatically match differently formatted vertex group names across selected objects "
        "(e.g. 'DEF-UpperArm.L' <-> 'UpperArm_L')"
    )
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        global _SYNC_GUARD
        settings = get_settings(context)
        active_obj = get_active_mesh_object(context)
        if settings is None:
            return {'CANCELLED'}

        target_name = get_active_browser_group_name(settings, active_obj)
        if not target_name:
            self.report({'WARNING'}, "Select a vertex group on the active mesh first")
            return {'CANCELLED'}

        matched = 0
        key = "__CUSTOM__" if settings.mapping_mode == 'CUSTOM_MAP' else target_name

        _SYNC_GUARD = True
        try:
            for item in settings.selected_objects:
                obj = item.obj_ref
                if not item.include or not is_object_usable_mesh(obj) or len(obj.vertex_groups) == 0:
                    continue
                if obj is active_obj and settings.mapping_mode == 'MATCH_NAME':
                    continue
                candidates = [vg.name for vg in obj.vertex_groups]
                if target_name in candidates and settings.mapping_mode == 'MATCH_NAME':
                    item.mapped_group = ""
                    store_saved_group_map(settings, key, obj.name, "")
                    matched += 1
                    continue
                best = find_best_matching_group(target_name, candidates)
                if best:
                    item.mapped_group = best
                    store_saved_group_map(settings, key, obj.name, best)
                    matched += 1
        finally:
            _SYNC_GUARD = False

        PreviewManager.clear_all()
        refresh_object_statuses(context)
        if settings.preview_enabled:
            PreviewManager.ensure_caches_and_stats(context)
        tag_redraw_all_view3d(context)
        self.report({'INFO'}, f"Auto-matched '{target_name}' on {matched} object(s)")
        return {'FINISHED'}


class AWP_OT_ClearGroupMappings(Operator):
    bl_idname = "awp.clear_group_mappings"
    bl_label = "Clear Group Overrides"
    bl_description = "Clear custom per-object vertex group mapping overrides"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        global _SYNC_GUARD
        settings = get_settings(context)
        if settings is None:
            return {'CANCELLED'}

        _SYNC_GUARD = True
        try:
            settings.group_map_memory.clear()
            for item in settings.selected_objects:
                item.mapped_group = ""
        finally:
            _SYNC_GUARD = False

        PreviewManager.clear_all()
        refresh_object_statuses(context)
        if settings.preview_enabled:
            PreviewManager.ensure_caches_and_stats(context)
        tag_redraw_all_view3d(context)
        self.report({'INFO'}, "Cleared multi-object vertex group overrides")
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# Operators – Section C (White Paint Bucket & Direct Region / Island Fill)
# ---------------------------------------------------------------------------

class AWP_OT_SetWeightPreset(Operator):
    bl_idname = "awp.set_weight_preset"
    bl_label = "Set Weight Preset"
    bl_description = "Set the Paint Bucket fill weight to a standard influence preset"

    value: FloatProperty(default=1.0, min=0.0, max=1.0)

    def execute(self, context):
        settings = get_settings(context)
        if settings is None:
            return {'CANCELLED'}
        settings.weight_value = self.value
        return {'FINISHED'}


class AWP_OT_PaintBucketModal(Operator):
    """Interactive 3D Viewport White Paint Bucket tool for multi-object connected regions & mesh islands."""

    bl_idname = "awp.paint_bucket_modal"
    bl_label = "White Paint Bucket"
    bl_description = (
        "Interactive White Paint Bucket: hover and Left-Click any connected mesh island or region "
        "across selected objects to fill real vertex group weights (Right-Click or ESC to exit)"
    )
    bl_options = {'REGISTER'}

    _hover_vert_indices: list[int] = []

    @classmethod
    def poll(cls, context):
        return context.area is None or context.area.type == 'VIEW_3D' or get_settings(context) is not None

    def _update_hover(self, context, event) -> None:
        settings = get_settings(context)
        if settings is None:
            PreviewManager.clear_hover()
            return

        area = context.area
        region = None
        rv3d = None
        if area is not None and area.type == 'VIEW_3D':
            for reg in area.regions:
                if reg.type == 'WINDOW':
                    mx = event.mouse_x - reg.x
                    my = event.mouse_y - reg.y
                    if 0 <= mx <= reg.width and 0 <= my <= reg.height:
                        region = reg
                        rv3d = area.spaces.active.region_3d
                        break

        if region is None or rv3d is None:
            # Locate whichever VIEW_3D region currently contains the cursor
            for win in context.window_manager.windows:
                for ar in win.screen.areas:
                    if ar.type != 'VIEW_3D':
                        continue
                    for reg in ar.regions:
                        if reg.type == 'WINDOW':
                            mx = event.mouse_x - reg.x
                            my = event.mouse_y - reg.y
                            if 0 <= mx <= reg.width and 0 <= my <= reg.height:
                                area = ar
                                region = reg
                                rv3d = ar.spaces.active.region_3d
                                break

        if region is None or rv3d is None or area is None:
            PreviewManager.clear_hover()
            return

        local_xy = (event.mouse_x - region.x, event.mouse_y - region.y)
        _BUCKET_HOVER_INFO["mouse_x"] = local_xy[0]
        _BUCKET_HOVER_INFO["mouse_y"] = local_xy[1]
        _BUCKET_HOVER_INFO["area_ptr"] = area.as_pointer()

        hit_obj, hit_item, hit_face_idx, _ = raycast_selected_meshes(
            context, settings, region, rv3d, local_xy
        )
        if hit_obj is None or hit_face_idx < 0:
            self._hover_vert_indices = []
            _BUCKET_HOVER_INFO["valid"] = False
            _BUCKET_HOVER_INFO["cache_key"] = None
            _BUCKET_HOVER_INFO["fill_batch"] = None
            _BUCKET_HOVER_INFO["line_batch"] = None
            _BUCKET_HOVER_INFO["status_note"] = "Hover over an included selected mesh"
            return

        active_obj = get_active_mesh_object(context)
        vg_name, has_vg = resolve_object_target_group(settings, hit_obj, active_obj, hit_item)
        vg = hit_obj.vertex_groups.get(vg_name) if (vg_name and has_vg) else None
        vg_idx = vg.index if vg is not None else -1

        hover_key = (
            hit_obj.name,
            hit_face_idx,
            settings.bucket_fill_mode,
            settings.region_boundary_mode,
            round(settings.region_angle_limit, 2),
            round(settings.weight_tolerance, 4),
            vg_name,
            has_vg,
        )

        if _BUCKET_HOVER_INFO.get("cache_key") != hover_key:
            bm, is_edit = acquire_bmesh(hit_obj)
            try:
                vert_ids, face_ids, mode_label = flood_region_from_hit_face(
                    hit_obj,
                    bm,
                    hit_face_idx,
                    settings.bucket_fill_mode,
                    settings.region_boundary_mode,
                    settings.region_angle_limit,
                    vg_idx,
                    settings.weight_tolerance,
                )
            finally:
                release_bmesh(hit_obj, bm, is_edit, modified=False)

            self._hover_vert_indices = vert_ids
            _BUCKET_HOVER_INFO["cache_key"] = hover_key

            if not vert_ids:
                _BUCKET_HOVER_INFO["valid"] = False
                _BUCKET_HOVER_INFO["fill_batch"] = None
                _BUCKET_HOVER_INFO["line_batch"] = None
                _BUCKET_HOVER_INFO["status_note"] = mode_label
                return

            _BUCKET_HOVER_INFO["valid"] = True
            _BUCKET_HOVER_INFO["obj_name"] = hit_obj.name
            _BUCKET_HOVER_INFO["vg_name"] = vg_name
            _BUCKET_HOVER_INFO["vg_missing"] = not has_vg
            _BUCKET_HOVER_INFO["vert_count"] = len(vert_ids)
            _BUCKET_HOVER_INFO["mode_label"] = mode_label
            PreviewManager.build_hover_highlight_batches(context, hit_obj, vert_ids, face_ids)

        _BUCKET_HOVER_INFO["hit_obj"] = hit_obj
        _BUCKET_HOVER_INFO["hit_item"] = hit_item

    def _perform_click_fill(self, context, reset_zero: bool = False) -> bool:
        settings = get_settings(context)
        if settings is None or not _BUCKET_HOVER_INFO.get("valid"):
            return False

        hit_obj = _BUCKET_HOVER_INFO.get("hit_obj")
        if not is_object_usable_mesh(hit_obj) or not self._hover_vert_indices:
            return False

        vg_name = _BUCKET_HOVER_INFO.get("vg_name", "")
        if not vg_name:
            self.report({'WARNING'}, f"{hit_obj.name}: Select or create a target vertex group first")
            return False

        target_w = 0.0 if reset_zero else settings.weight_value
        blend = 'REPLACE' if reset_zero else settings.bucket_blend_mode

        ok, cnt, msg = assign_weights_to_object(
            hit_obj,
            vg_name,
            self._hover_vert_indices,
            target_w,
            blend_mode=blend,
            auto_create=settings.auto_create_missing_on_fill,
        )
        if not ok:
            self.report({'WARNING'}, msg)
            return False

        # Record explicit Blender undo step per bucket fill click
        if context.window is not None:
            try:
                bpy.ops.ed.undo_push(message=f"Paint Bucket Fill {target_w:.2f} ({hit_obj.name})")
            except Exception:
                pass

        _BUCKET_HOVER_INFO["cache_key"] = None
        refresh_after_weight_edit(context, [hit_obj])
        return True

    def invoke(self, context, event):
        global _BUCKET_MODAL_ACTIVE
        if _BUCKET_MODAL_ACTIVE:
            # Clicking button while active exits the modal cleanly
            _BUCKET_MODAL_ACTIVE = False
            PreviewManager.clear_hover()
            tag_redraw_all_view3d(context)
            return {'FINISHED'}

        settings = get_settings(context)
        if settings is None:
            return {'CANCELLED'}

        ensure_draw_handlers_registered()
        sync_selected_objects_list(context, invalidate_preview=False)
        if len(settings.selected_objects) == 0:
            self.report({'WARNING'}, "Select at least one mesh object before activating the White Paint Bucket")
            return {'CANCELLED'}

        # Record baseline undo state before interactive painting starts
        if context.window is not None:
            try:
                bpy.ops.ed.undo_push(message="Start White Paint Bucket")
            except Exception:
                pass

        _BUCKET_MODAL_ACTIVE = True
        self._hover_vert_indices = []
        if context.window is not None:
            context.window.cursor_modal_set('PAINT_CROSS')

        self._update_hover(context, event)
        context.window_manager.modal_handler_add(self)
        tag_redraw_all_view3d(context)
        return {'RUNNING_MODAL'}

    def _finish(self, context):
        global _BUCKET_MODAL_ACTIVE
        _BUCKET_MODAL_ACTIVE = False
        self._hover_vert_indices = []
        PreviewManager.clear_hover()
        if context.window is not None:
            context.window.cursor_modal_restore()
            for area in context.screen.areas:
                if area.type == 'VIEW_3D':
                    area.header_text_set(None)
        tag_redraw_all_view3d(context)

    def modal(self, context, event):
        global _BUCKET_MODAL_ACTIVE
        if not _BUCKET_MODAL_ACTIVE:
            self._finish(context)
            return {'FINISHED'}

        settings = get_settings(context)
        if settings is None:
            self._finish(context)
            return {'CANCELLED'}

        # Exit keys
        if event.type in {'RIGHTMOUSE', 'ESC'} and event.value == 'PRESS':
            self._finish(context)
            return {'FINISHED'}

        # Support Ctrl+Z / Ctrl+Shift+Z Undo & Redo without dropping out of the Paint Bucket!
        if event.type == 'Z' and event.value == 'PRESS' and event.ctrl:
            try:
                if event.shift:
                    bpy.ops.ed.redo()
                else:
                    bpy.ops.ed.undo()
                PreviewManager.clear_all()
                sync_selected_objects_list(context, invalidate_preview=True)
            except Exception:
                pass
            return {'RUNNING_MODAL'}

        # Quick weight presets 1..5 while painting
        preset_map = {
            'ONE': 0.0,
            'TWO': 0.25,
            'THREE': 0.50,
            'FOUR': 0.75,
            'FIVE': 1.0,
        }
        if (
            event.type in preset_map
            and event.value == 'PRESS'
            and not event.ctrl
            and not event.alt
            and not event.shift
        ):
            settings.weight_value = preset_map[event.type]
            tag_redraw_all_view3d(context)
            return {'RUNNING_MODAL'}

        # Pass through 3D Viewport navigation (Middle Mouse, Wheel Zoom, Alt+Mouse, Trackpad, N-panel clicks)
        if event.type in {'MIDDLEMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE', 'TRACKPADPAN', 'TRACKPADZOOM', 'N'}:
            return {'PASS_THROUGH'}
        if event.alt and event.type in {'LEFTMOUSE', 'MIDDLEMOUSE', 'RIGHTMOUSE'}:
            return {'PASS_THROUGH'}

        # Pass clicks outside the VIEW_3D WINDOW region (e.g. adjusting N-Panel sliders while bucket is active!)
        in_view3d_window = False
        for ar in context.screen.areas:
            if ar.type == 'VIEW_3D':
                for reg in ar.regions:
                    if reg.type == 'WINDOW':
                        if reg.x <= event.mouse_x <= reg.x + reg.width and reg.y <= event.mouse_y <= reg.y + reg.height:
                            in_view3d_window = True
                            break
        if not in_view3d_window:
            if event.type == 'MOUSEMOVE':
                PreviewManager.clear_hover()
                tag_redraw_all_view3d(context)
            return {'PASS_THROUGH'}

        if event.type == 'MOUSEMOVE':
            self._update_hover(context, event)
            tag_redraw_all_view3d(context)
            return {'RUNNING_MODAL'}

        if event.type == 'LEFTMOUSE' and event.value == 'PRESS':
            self._update_hover(context, event)
            if _BUCKET_HOVER_INFO.get("valid"):
                # Shift+LMB resets hovered region/island directly to 0.0
                self._perform_click_fill(context, reset_zero=event.shift)
                self._update_hover(context, event)
                tag_redraw_all_view3d(context)
                return {'RUNNING_MODAL'}
            if _BUCKET_HOVER_INFO.get("status_note"):
                self.report({'INFO'}, _BUCKET_HOVER_INFO["status_note"])
            return {'RUNNING_MODAL'}

        return {'RUNNING_MODAL'}


def _execute_multi_object_direct_fill(operator: Operator, context, scope: str, override_weight: float | None = None):
    settings = get_settings(context)
    if settings is None:
        return {'CANCELLED'}

    target_w = settings.weight_value if override_weight is None else override_weight
    blend = 'REPLACE' if override_weight is not None else settings.bucket_blend_mode

    modified_objs = []
    total_verts_filled = 0
    skipped_notes = []
    processed_pairs = set()

    for obj, item, vg_name, has_vg in iter_included_target_objects(context, settings, only_visible=True):
        if not vg_name:
            skipped_notes.append(f"{obj.name} (no group selected)")
            continue
        if not has_vg and not settings.auto_create_missing_on_fill:
            skipped_notes.append(f"{obj.name} (missing '{vg_name}')")
            continue

        # Deduplicate linked mesh datablocks targeting the exact same group index
        vg_existing = obj.vertex_groups.get(vg_name)
        dedup_key = (obj.data.as_pointer(), vg_existing.index if vg_existing else vg_name)
        if dedup_key in processed_pairs:
            continue

        vert_indices = collect_direct_target_vertices(obj, scope=scope)
        if not vert_indices:
            skipped_notes.append(f"{obj.name} (no selected geometry)")
            continue

        ok, cnt, msg = assign_weights_to_object(
            obj,
            vg_name,
            vert_indices,
            target_w,
            blend_mode=blend,
            auto_create=settings.auto_create_missing_on_fill,
        )
        if ok:
            processed_pairs.add(dedup_key)
            modified_objs.append(obj)
            total_verts_filled += cnt
        else:
            skipped_notes.append(msg)

    if modified_objs:
        refresh_after_weight_edit(context, modified_objs)
        msg = f"Filled {total_verts_filled} vertices with weight {target_w:.3f} across {len(modified_objs)} object(s)"
        if skipped_notes:
            msg += f" | Skipped: {'; '.join(skipped_notes[:3])}"
        operator.report({'INFO'}, msg)
        return {'FINISHED'}

    warn = "; ".join(skipped_notes[:3]) if skipped_notes else "No included mesh objects with a valid target vertex group"
    operator.report({'WARNING'}, f"Nothing filled: {warn}")
    return {'CANCELLED'}


class AWP_OT_FillConnectedRegion(Operator):
    bl_idname = "awp.fill_connected_region"
    bl_label = "Fill Connected Region"
    bl_description = (
        "Fill selected geometry regions across all included selected mesh objects "
        "with the current Paint Bucket weight value"
    )
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        return _execute_multi_object_direct_fill(self, context, scope='REGION', override_weight=None)


class AWP_OT_FillMeshIsland(Operator):
    bl_idname = "awp.fill_mesh_island"
    bl_label = "Fill Entire Mesh Island"
    bl_description = (
        "Fill entire connected mesh island(s) across all included selected mesh objects "
        "with the current Paint Bucket weight value"
    )
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        return _execute_multi_object_direct_fill(self, context, scope='ISLAND', override_weight=None)


class AWP_OT_ResetRegionZero(Operator):
    bl_idname = "awp.reset_region_zero"
    bl_label = "Reset Selected Region to Zero"
    bl_description = "Set the selected region's vertex weights to 0.0 (No influence / Blue) across included mesh objects"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        return _execute_multi_object_direct_fill(self, context, scope='REGION', override_weight=0.0)


# ---------------------------------------------------------------------------
# Operators – Section D & E (Preview & Weight Maintenance Tools)
# ---------------------------------------------------------------------------

class AWP_OT_RefreshPreview(Operator):
    bl_idname = "awp.refresh_preview"
    bl_label = "Refresh Preview"
    bl_description = "Rebuild multi-object 3D weight preview batches and weight distribution statistics"

    def execute(self, context):
        ensure_draw_handlers_registered()
        PreviewManager.clear_all()
        refresh_object_statuses(context)
        settings = get_settings(context)
        if settings is not None and settings.preview_enabled:
            entries = PreviewManager.ensure_caches_and_stats(context)
            tag_redraw_all_view3d(context)
            self.report({'INFO'}, f"Refreshed weight preview for {len(entries)} mesh object(s)")
        else:
            tag_redraw_all_view3d(context)
            self.report({'INFO'}, "Preview caches cleared (Preview is currently disabled)")
        return {'FINISHED'}


class AWP_OT_ClearSelectedWeights(Operator):
    bl_idname = "awp.clear_selected_weights"
    bl_label = "Clear Selected Weights"
    bl_description = (
        "Remove vertex weight assignments on selected geometry (or entire included meshes) "
        "from the target vertex group (or all unlocked groups)"
    )
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        settings = get_settings(context)
        if settings is None:
            return {'CANCELLED'}

        modified_objs = []
        cleared_total = 0
        for obj, _, vg_name, has_vg in iter_included_target_objects(context, settings, only_visible=True):
            if not settings.clean_all_groups and (not vg_name or not has_vg):
                continue
            verts = collect_direct_target_vertices(obj, scope='REGION')
            if not verts:
                continue
            ok, cnt = clear_weights_on_object(
                obj, vg_name, verts, all_unlocked=settings.clean_all_groups
            )
            if ok:
                modified_objs.append(obj)
                cleared_total += cnt

        if modified_objs:
            refresh_after_weight_edit(context, modified_objs)
            self.report(
                {'INFO'},
                f"Cleared weights on {cleared_total} vertices across {len(modified_objs)} object(s)",
            )
            return {'FINISHED'}

        self.report({'WARNING'}, "No matching vertex weights found to clear on included objects")
        return {'CANCELLED'}


class AWP_OT_NormalizeWeights(Operator):
    bl_idname = "awp.normalize_weights"
    bl_label = "Normalize Weights"
    bl_description = (
        "Normalize vertex weights across all vertex groups on included selected mesh objects "
        "so each vertex's total deform influence sums to 1.0 (respecting locked groups)"
    )
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        settings = get_settings(context)
        if settings is None:
            return {'CANCELLED'}

        modified_objs = []
        norm_verts = 0
        processed_meshes = set()

        for obj, _, vg_name, _ in iter_included_target_objects(context, settings, only_visible=True):
            if len(obj.vertex_groups) == 0:
                continue
            m_ptr = obj.data.as_pointer()
            if m_ptr in processed_meshes:
                continue
            verts = collect_direct_target_vertices(obj, scope='REGION')
            if not verts:
                continue
            ok, cnt = normalize_weights_on_object(
                obj,
                vg_name,
                verts,
                lock_target_group=settings.normalize_lock_active,
            )
            if ok:
                processed_meshes.add(m_ptr)
                modified_objs.append(obj)
                norm_verts += cnt

        if modified_objs:
            refresh_after_weight_edit(context, modified_objs)
            self.report(
                {'INFO'},
                f"Normalized {norm_verts} vertices across {len(modified_objs)} object(s)",
            )
            return {'FINISHED'}

        self.report({'WARNING'}, "No assigned vertex weights found to normalize")
        return {'CANCELLED'}


class AWP_OT_RemoveZeroWeights(Operator):
    bl_idname = "awp.remove_zero_weights"
    bl_label = "Remove Zero-Weight Assignments"
    bl_description = (
        "Strip zero-weight (<= threshold) vertex assignments from included selected mesh objects "
        "to keep vertex groups clean and unassigned"
    )
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        settings = get_settings(context)
        if settings is None:
            return {'CANCELLED'}

        modified_objs = []
        removed_total = 0
        processed_keys = set()

        for obj, _, vg_name, has_vg in iter_included_target_objects(context, settings, only_visible=True):
            if not settings.clean_all_groups and (not vg_name or not has_vg):
                continue
            key = (obj.data.as_pointer(), "__ALL__" if settings.clean_all_groups else vg_name)
            if key in processed_keys:
                continue
            ok, cnt = remove_zero_weights_on_object(
                obj,
                vg_name,
                threshold=settings.zero_weight_threshold,
                all_unlocked=settings.clean_all_groups,
            )
            if ok:
                processed_keys.add(key)
                modified_objs.append(obj)
                removed_total += cnt

        if modified_objs:
            refresh_after_weight_edit(context, modified_objs)
            self.report(
                {'INFO'},
                f"Removed {removed_total} zero-weight assignment(s) across {len(modified_objs)} object(s)",
            )
            return {'FINISHED'}

        self.report({'WARNING'}, "No eligible vertex groups found on included objects")
        return {'CANCELLED'}


class AWP_OT_RefreshAllData(Operator):
    bl_idname = "awp.refresh_all_data"
    bl_label = "Refresh All Data"
    bl_description = "Resynchronize selected objects, active vertex groups, group mappings, and 3D viewport previews"

    def execute(self, context):
        ensure_draw_handlers_registered()
        sync_all(context)
        settings = get_settings(context)
        n_obj = len(settings.selected_objects) if settings else 0
        n_vg = len(settings.vertex_groups) if settings else 0
        self.report({'INFO'}, f"Refreshed all data: {n_obj} object(s), {n_vg} active vertex group(s)")
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# 3D Viewport Toolbar WorkSpaceTools (Object Mode & Weight Paint Mode)
# ---------------------------------------------------------------------------

class AWP_WT_ObjectPaintBucketTool(WorkSpaceTool):
    bl_space_type = 'VIEW_3D'
    bl_context_mode = 'OBJECT'
    bl_idname = "awp.object_weight_bucket_tool"
    bl_label = "White Weight Bucket"
    bl_description = "Click connected mesh islands or regions across selected objects to fill vertex group weights"
    bl_icon = "brush.paint_texture.fill"
    bl_widget = None
    bl_keymap = (
        ("awp.paint_bucket_modal", {"type": 'LEFTMOUSE', "value": 'PRESS'}, None),
    )

    def draw_settings(context, layout, tool):
        settings = get_settings(context)
        if settings is None:
            return
        layout.prop(settings, "weight_value", slider=True, text="Weight")
        layout.prop(settings, "bucket_fill_mode", text="Scope")
        layout.prop(settings, "preview_enabled", text="Preview", toggle=True)


class AWP_WT_WeightPaintBucketTool(WorkSpaceTool):
    bl_space_type = 'VIEW_3D'
    bl_context_mode = 'PAINT_WEIGHT'
    bl_idname = "awp.wpaint_weight_bucket_tool"
    bl_label = "White Weight Bucket"
    bl_description = "Click connected mesh islands or regions across selected objects to fill vertex group weights"
    bl_icon = "brush.paint_texture.fill"
    bl_widget = None
    bl_keymap = (
        ("awp.paint_bucket_modal", {"type": 'LEFTMOUSE', "value": 'PRESS'}, None),
    )

    def draw_settings(context, layout, tool):
        settings = get_settings(context)
        if settings is None:
            return
        layout.prop(settings, "weight_value", slider=True, text="Weight")
        layout.prop(settings, "bucket_fill_mode", text="Scope")
        layout.prop(settings, "preview_enabled", text="Preview", toggle=True)


# ---------------------------------------------------------------------------
# UILists (Selected Objects & Vertex Group Browser)
# ---------------------------------------------------------------------------

class AWP_UL_SelectedObjects(UIList):
    """Displays selected mesh objects, inclusion toggles, and target vertex group health."""

    def draw_item(
        self,
        context,
        layout,
        data,
        item,
        icon,
        active_data,
        active_propname,
        index,
        flt_flag,
    ):
        if self.layout_type in {'DEFAULT', 'COMPACT'}:
            row = layout.row(align=True)
            row.prop(item, "include", text="")

            name_sub = row.row(align=True)
            name_sub.enabled = item.include
            obj_icon = 'OUTLINER_OB_MESH' if item.is_active else 'MESH_DATA'
            prefix = "★ " if item.is_active else ""
            name_sub.label(text=f"{prefix}{item.obj_name}", icon=obj_icon)

            status_sub = row.row(align=True)
            status_sub.alignment = 'RIGHT'
            if not item.include:
                status_sub.label(text="Excluded", icon='HIDE_ON')
            elif item.status == 'HIDDEN':
                status_sub.label(text="Hidden", icon='HIDE_ON')
            elif item.status == 'NO_GROUPS':
                status_sub.alert = True
                status_sub.label(text="No Groups", icon='ERROR')
            elif item.status == 'MISSING_GROUP':
                status_sub.alert = True
                status_sub.label(text="Missing Group", icon='WARNING_LARGE')
            else:
                g_txt = f"{item.resolved_group} ({item.weighted_verts}v)"
                status_sub.label(text=g_txt, icon='CHECKMARK')
        elif self.layout_type == 'GRID':
            layout.alignment = 'CENTER'
            layout.label(text=item.obj_name, icon='MESH_DATA')


class AWP_UL_VertexGroups(UIList):
    """Displays the active mesh's vertex groups with active indicator, weight presence, and lock state."""

    def draw_item(
        self,
        context,
        layout,
        data,
        item,
        icon,
        active_data,
        active_propname,
        index,
        flt_flag,
    ):
        is_current = (index == getattr(active_data, active_propname, -1))
        if self.layout_type in {'DEFAULT', 'COMPACT'}:
            row = layout.row(align=True)
            act_icon = 'RADIOBUT_ON' if is_current else 'RADIOBUT_OFF'
            row.label(text=item.name, icon=act_icon)

            info = row.row(align=True)
            info.alignment = 'RIGHT'

            if item.has_weights:
                if item.nonzero_count > 0:
                    w_text = f"{item.nonzero_count}v"
                    w_icon = 'WPAINT_HLT'
                else:
                    w_text = f"0.0 ({item.assigned_count}v)"
                    w_icon = 'COLOR'
                info.label(text=w_text, icon=w_icon)
            else:
                sub_empty = info.row(align=True)
                sub_empty.enabled = False
                sub_empty.label(text="Empty")

            total_inc = sum(1 for o in data.selected_objects if o.include)
            if total_inc > 1:
                sub_cnt = info.row(align=True)
                sub_cnt.enabled = (item.shared_obj_count > 0)
                sub_cnt.label(text=f"[{item.shared_obj_count}/{total_inc}]")

            lock_icon = 'LOCKED' if item.is_locked else 'UNLOCKED'
            op = row.operator("awp.toggle_group_lock", text="", icon=lock_icon, emboss=False)
            op.vg_name = item.name
        elif self.layout_type == 'GRID':
            layout.alignment = 'CENTER'
            layout.label(text=item.name, icon='GROUP_VERTEX')


# ---------------------------------------------------------------------------
# N-Panel Interface ("Advanced Weight Paint")
# ---------------------------------------------------------------------------

class AWP_PT_MainPanel(Panel):
    bl_label = "Advanced Weight Paint"
    bl_idname = "VIEW3D_PT_awp_main"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Advanced Weight Paint"

    def draw(self, context):
        layout = self.layout
        settings = get_settings(context)
        if settings is None:
            layout.label(text="Settings unavailable", icon='ERROR')
            return

        active_obj = get_active_mesh_object(context)
        total_sel = len(settings.selected_objects)
        inc_sel = sum(1 for it in settings.selected_objects if it.include)
        vg_name = get_active_browser_group_name(settings, active_obj)

        row = layout.row(align=True)
        row.label(
            text=f"Meshes: {inc_sel}/{total_sel} Included",
            icon='OUTLINER_OB_MESH',
        )
        sub = row.row(align=True)
        sub.alignment = 'RIGHT'
        sub.label(
            text=f"Group: {vg_name or 'None'}",
            icon='GROUP_VERTEX',
        )


class AWP_PT_SelectedObjects(Panel):
    bl_label = "Selected Objects"
    bl_idname = "VIEW3D_PT_awp_selected_objects"
    bl_parent_id = "VIEW3D_PT_awp_main"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Advanced Weight Paint"

    def draw(self, context):
        layout = self.layout
        settings = get_settings(context)
        if settings is None:
            return

        total = len(settings.selected_objects)
        if total == 0:
            box = layout.box()
            box.label(text="No mesh objects selected.", icon='INFO')
            if settings.non_mesh_selected_count > 0:
                box.label(
                    text=f"({settings.non_mesh_selected_count} non-mesh object(s) ignored)",
                    icon='OBJECT_DATA',
                )
            layout.operator("awp.refresh_selection", icon='FILE_REFRESH')
            return

        layout.template_list(
            "AWP_UL_SelectedObjects",
            "",
            settings,
            "selected_objects",
            settings,
            "active_object_list_index",
            rows=min(max(total, 3), 6),
        )

        ctrl = layout.row(align=True)
        ctrl.operator("awp.refresh_selection", text="Refresh Selection", icon='FILE_REFRESH')
        op_all = ctrl.operator("awp.set_selection_include", text="All", icon='CHECKBOX_HLT')
        op_all.mode = 'ALL'
        op_act = ctrl.operator("awp.set_selection_include", text="Active", icon='OUTLINER_OB_MESH')
        op_act.mode = 'ACTIVE_ONLY'

        # Diagnostics for non-mesh, hidden, no-groups, or missing target vertex groups
        no_group_objs = [it.obj_name for it in settings.selected_objects if it.include and it.status == 'NO_GROUPS']
        missing_objs = [it.obj_name for it in settings.selected_objects if it.include and it.status == 'MISSING_GROUP']

        if settings.non_mesh_selected_count > 0 or settings.hidden_selected_count > 0:
            note_row = layout.row(align=True)
            notes = []
            if settings.non_mesh_selected_count > 0:
                notes.append(f"{settings.non_mesh_selected_count} non-mesh skipped")
            if settings.hidden_selected_count > 0:
                notes.append(f"{settings.hidden_selected_count} hidden mesh")
            note_row.label(text=" • ".join(notes), icon='INFO')

        if no_group_objs or missing_objs:
            warn_box = layout.box()
            if no_group_objs:
                r = warn_box.row()
                r.alert = True
                sample = ", ".join(no_group_objs[:3]) + ("..." if len(no_group_objs) > 3 else "")
                r.label(text=f"No Vertex Groups ({len(no_group_objs)}): {sample}", icon='ERROR')
            if missing_objs:
                r = warn_box.row()
                r.alert = True
                sample = ", ".join(missing_objs[:3]) + ("..." if len(missing_objs) > 3 else "")
                r.label(text=f"Missing Target Group ({len(missing_objs)}): {sample}", icon='WARNING_LARGE')

            active_obj = get_active_mesh_object(context)
            if get_active_browser_group_name(settings, active_obj):
                warn_box.operator(
                    "awp.create_missing_groups",
                    text="Create Active Group on Missing Objects",
                    icon='ADD',
                )


class AWP_PT_VertexGroups(Panel):
    bl_label = "Vertex Groups"
    bl_idname = "VIEW3D_PT_awp_vertex_groups"
    bl_parent_id = "VIEW3D_PT_awp_main"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Advanced Weight Paint"

    def draw(self, context):
        layout = self.layout
        settings = get_settings(context)
        if settings is None:
            return

        active_obj = get_active_mesh_object(context)
        if active_obj is None:
            box = layout.box()
            box.label(text="Select an active mesh object to browse groups.", icon='INFO')
            layout.operator("awp.refresh_vertex_groups", text="Refresh List", icon='FILE_REFRESH')
            return

        hdr = layout.row(align=True)
        hdr.label(
            text=f"Active Mesh: {active_obj.name} ({len(settings.vertex_groups)} groups)",
            icon='GROUP_VERTEX',
        )

        row = layout.row()
        row.template_list(
            "AWP_UL_VertexGroups",
            "",
            settings,
            "vertex_groups",
            settings,
            "active_vg_list_index",
            rows=6,
        )

        side = row.column(align=True)
        side.operator("awp.add_vertex_group", text="", icon='ADD')
        side.operator("awp.remove_vertex_group", text="", icon='REMOVE')
        side.separator()
        side.operator("awp.refresh_vertex_groups", text="", icon='FILE_REFRESH')

        if len(settings.vertex_groups) == 0:
            empty_box = layout.box()
            empty_box.label(text="Active mesh has no vertex groups.", icon='WARNING_LARGE')
            empty_box.operator("awp.add_vertex_group", text="Create First Vertex Group", icon='ADD')

        # Multi-Object Group Mapping Section
        map_box = layout.box()
        map_hdr = map_box.row(align=True)
        map_hdr.prop(
            settings,
            "show_group_mapping",
            icon='LINKED' if settings.show_group_mapping else 'UNLINKED',
            text="Multi-Object Group Mapping",
            toggle=True,
        )
        map_box.prop(settings, "mapping_mode", text="Mode")

        if settings.show_group_mapping or settings.mapping_mode == 'CUSTOM_MAP':
            act_row = map_box.row(align=True)
            act_row.operator("awp.auto_map_groups", text="Auto-Match Names", icon='SYNTAX_OFF')
            act_row.operator("awp.clear_group_mappings", text="Reset", icon='LOOP_BACK')

            col = map_box.column(align=True)
            shown = 0
            for item in settings.selected_objects:
                obj = item.obj_ref
                if not item.include or not is_object_usable_mesh(obj):
                    continue
                shown += 1
                r = col.row(align=True)
                split = r.split(factor=0.44, align=True)
                split.label(
                    text=item.obj_name,
                    icon='OUTLINER_OB_MESH' if item.is_active else 'MESH_DATA',
                )
                if len(obj.vertex_groups) == 0:
                    sub = split.row(align=True)
                    sub.alert = True
                    sub.label(text="No Groups on Mesh", icon='ERROR')
                elif obj is active_obj and settings.mapping_mode == 'MATCH_NAME':
                    vg_act = get_active_browser_group_name(settings, active_obj)
                    split.label(text=f"{vg_act or '(None)'} [Active]", icon='RADIOBUT_ON')
                else:
                    split.prop_search(
                        item,
                        "mapped_group",
                        obj,
                        "vertex_groups",
                        text="",
                        icon='GROUP_VERTEX',
                    )
            if shown == 0:
                col.label(text="No included mesh objects.", icon='INFO')


class AWP_PT_PaintBucket(Panel):
    bl_label = "Paint Bucket"
    bl_idname = "VIEW3D_PT_awp_paint_bucket"
    bl_parent_id = "VIEW3D_PT_awp_main"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Advanced Weight Paint"

    def draw(self, context):
        layout = self.layout
        settings = get_settings(context)
        if settings is None:
            return

        # Interactive White Paint Bucket Tool Launcher
        hero = layout.row(align=True)
        hero.scale_y = 1.45
        if _BUCKET_MODAL_ACTIVE:
            hero.operator(
                "awp.paint_bucket_modal",
                text="White Paint Bucket Active (Click / ESC)",
                icon='BRUSH_DATA',
                depress=True,
            )
        else:
            hero.operator(
                "awp.paint_bucket_modal",
                text="White Fill Bucket (Click in 3D View)",
                icon='BRUSH_DATA',
            )

        # Weight Presets (0.0, 0.25, 0.50, 0.75, 1.0)
        preset_col = layout.column(align=True)
        preset_row = preset_col.row(align=True)
        for val, label in (
            (0.0, "0.0"),
            (0.25, "0.25"),
            (0.50, "0.50"),
            (0.75, "0.75"),
            (1.0, "1.0"),
        ):
            is_match = abs(settings.weight_value - val) < 0.002
            op = preset_row.operator(
                "awp.set_weight_preset",
                text=label,
                depress=is_match,
            )
            op.value = val

        # Weight Value Slider + Separate Numeric Weight Input
        w_box = layout.box()
        w_box.label(
            text=f"Influence: {weight_influence_description(settings.weight_value)}",
            icon='COLOR',
        )
        w_box.prop(settings, "weight_value", slider=True, text="Weight Slider")
        w_box.prop(settings, "weight_value", slider=False, text="Numeric Input")

        # Bucket Scope & Region Options
        opt_box = layout.box()
        opt_box.prop(settings, "bucket_fill_mode", text="Click Fill")
        if settings.bucket_fill_mode == 'REGION':
            opt_box.prop(settings, "region_boundary_mode", text="Boundary")
            if settings.region_boundary_mode == 'SHARP_SEAM':
                opt_box.prop(settings, "region_angle_limit", slider=True)
            elif settings.region_boundary_mode == 'WEIGHT_SIMILAR':
                opt_box.prop(settings, "weight_tolerance", slider=True)

        opt_box.prop(settings, "bucket_blend_mode", text="Blend")
        opt_box.prop(settings, "auto_create_missing_on_fill")

        # Direct Immediate Fill Operations
        act_col = layout.column(align=True)
        act_col.scale_y = 1.15
        act_col.operator("awp.fill_connected_region", text="Fill Connected Region", icon='FACESEL')
        act_col.operator("awp.fill_mesh_island", text="Fill Entire Mesh Island", icon='MESH_ICOSPHERE')
        act_col.operator("awp.reset_region_zero", text="Reset Selected Region to Zero", icon='LOOP_BACK')


class AWP_PT_Preview(Panel):
    bl_label = "Preview"
    bl_idname = "VIEW3D_PT_awp_preview"
    bl_parent_id = "VIEW3D_PT_awp_main"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Advanced Weight Paint"

    def draw(self, context):
        layout = self.layout
        settings = get_settings(context)
        if settings is None:
            return

        top = layout.row(align=True)
        top.scale_y = 1.25
        top.prop(
            settings,
            "preview_enabled",
            text="Live Weight Preview ON" if settings.preview_enabled else "Enable Weight Preview",
            icon='HIDE_OFF' if settings.preview_enabled else 'HIDE_ON',
            toggle=True,
        )
        top.operator("awp.refresh_preview", text="", icon='FILE_REFRESH')

        opts = layout.column(align=True)
        opts.prop(settings, "preview_all_selected", text="Show All Selected Objects")
        opts.prop(settings, "preview_unassigned_white", text="Unassigned Vertices as White")
        row_toggles = opts.row(align=True)
        row_toggles.prop(settings, "preview_wireframe", text="Wireframe", toggle=True)
        row_toggles.prop(settings, "preview_hud_legend", text="3D Legend", toggle=True)

        sliders = layout.row(align=True)
        sliders.prop(settings, "preview_opacity", slider=True)
        sliders.prop(settings, "preview_shading", slider=True)

        layout.operator("awp.refresh_preview", text="Refresh Preview", icon='FILE_REFRESH')

        # Current Vertex Group & Weight Distribution Readout
        dist_box = layout.box()
        active_obj = get_active_mesh_object(context)
        vg_name = get_active_browser_group_name(settings, active_obj)
        previewed_cnt = len(_PREVIEW_CACHE)

        dist_box.label(
            text=f"Target Group: {vg_name or '(None)'}  ({previewed_cnt} Object{'s' if previewed_cnt != 1 else ''})",
            icon='GROUP_VERTEX',
        )

        st = _AGGREGATE_STATS if settings.preview_all_selected else _ACTIVE_STATS
        if st.total_verts == 0:
            dist_box.label(text="No previewed geometry.", icon='INFO')
            return

        def pct(n: int) -> str:
            return f"{(100.0 * n / st.total_verts):4.1f}%"

        grid = dist_box.column(align=True)
        grid.label(text=f"Total Vertices: {st.total_verts:,}  (Assigned: {st.assigned_verts:,})")
        if st.assigned_verts > 0:
            grid.label(
                text=f"Range: Min {st.min_weight:.2f}  •  Avg {st.avg_weight:.2f}  •  Max {st.max_weight:.2f}"
            )
        grid.separator()
        grid.label(text=f"Red (1.0 Full): {st.full_red:,} ({pct(st.full_red)})")
        grid.label(text=f"Yellow (High): {st.high_yellow:,} ({pct(st.high_yellow)})")
        grid.label(text=f"Green (Medium): {st.med_green:,} ({pct(st.med_green)})")
        grid.label(text=f"Cyan (Low): {st.low_cyan:,} ({pct(st.low_cyan)})")
        grid.label(text=f"Blue (0.0 Zero): {st.zero_blue:,} ({pct(st.zero_blue)})")
        grid.label(text=f"White (Unassigned): {st.unassigned_white:,} ({pct(st.unassigned_white)})")


class AWP_PT_Tools(Panel):
    bl_label = "Tools"
    bl_idname = "VIEW3D_PT_awp_tools"
    bl_parent_id = "VIEW3D_PT_awp_main"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Advanced Weight Paint"

    def draw(self, context):
        layout = self.layout
        settings = get_settings(context)
        if settings is None:
            return

        col = layout.column(align=True)
        col.scale_y = 1.15
        col.operator("awp.clear_selected_weights", text="Clear Selected Weights", icon='X')
        col.operator("awp.normalize_weights", text="Normalize Weights", icon='NORMALIZE_FCURVES')
        col.operator("awp.remove_zero_weights", text="Remove Zero-Weight Assignments", icon='TRASH')

        opt = layout.box()
        opt.prop(settings, "normalize_lock_active")
        opt.prop(settings, "clean_all_groups")
        opt.prop(settings, "zero_weight_threshold")

        layout.separator()
        refresh_row = layout.row(align=True)
        refresh_row.scale_y = 1.2
        refresh_row.operator("awp.refresh_all_data", text="Refresh All Data", icon='FILE_REFRESH')


# ---------------------------------------------------------------------------
# Registration & Unregistration
# ---------------------------------------------------------------------------

CLASSES = (
    AWP_PG_ObjectItem,
    AWP_PG_VertexGroupItem,
    AWP_PG_GroupMapMemory,
    AWP_PG_Settings,
    AWP_OT_RefreshSelection,
    AWP_OT_SetSelectionInclude,
    AWP_OT_CreateMissingGroups,
    AWP_OT_RefreshVertexGroups,
    AWP_OT_AddVertexGroup,
    AWP_OT_RemoveVertexGroup,
    AWP_OT_ToggleGroupLock,
    AWP_OT_AutoMapGroups,
    AWP_OT_ClearGroupMappings,
    AWP_OT_SetWeightPreset,
    AWP_OT_PaintBucketModal,
    AWP_OT_FillConnectedRegion,
    AWP_OT_FillMeshIsland,
    AWP_OT_ResetRegionZero,
    AWP_OT_RefreshPreview,
    AWP_OT_ClearSelectedWeights,
    AWP_OT_NormalizeWeights,
    AWP_OT_RemoveZeroWeights,
    AWP_OT_RefreshAllData,
    AWP_UL_SelectedObjects,
    AWP_UL_VertexGroups,
    AWP_PT_MainPanel,
    AWP_PT_SelectedObjects,
    AWP_PT_VertexGroups,
    AWP_PT_PaintBucket,
    AWP_PT_Preview,
    AWP_PT_Tools,
)

WORKSPACE_TOOLS = (
    AWP_WT_ObjectPaintBucketTool,
    AWP_WT_WeightPaintBucketTool,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)

    bpy.types.Scene.awp_settings = PointerProperty(type=AWP_PG_Settings)

    for tool_cls in WORKSPACE_TOOLS:
        try:
            bpy.utils.register_tool(tool_cls, separator=True, group=False)
        except Exception:
            pass

    if awp_depsgraph_update_handler not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(awp_depsgraph_update_handler)
    if awp_undo_redo_handler not in bpy.app.handlers.undo_post:
        bpy.app.handlers.undo_post.append(awp_undo_redo_handler)
    if awp_undo_redo_handler not in bpy.app.handlers.redo_post:
        bpy.app.handlers.redo_post.append(awp_undo_redo_handler)
    if awp_load_post_handler not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(awp_load_post_handler)

    ensure_draw_handlers_registered()
    bpy.app.timers.register(_initial_sync_timer, first_interval=0.05)


def unregister():
    global _BUCKET_MODAL_ACTIVE, _LAST_SELECTION_SIG, _LAST_VG_SIG
    _BUCKET_MODAL_ACTIVE = False
    _LAST_SELECTION_SIG = None
    _LAST_VG_SIG = None

    if bpy.app.timers.is_registered(_initial_sync_timer):
        bpy.app.timers.unregister(_initial_sync_timer)

    remove_draw_handlers()
    PreviewManager.clear_all()
    _SHADER_CACHE.clear()
    _EXCLUDED_OBJECT_NAMES.clear()

    if awp_depsgraph_update_handler in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(awp_depsgraph_update_handler)
    if awp_undo_redo_handler in bpy.app.handlers.undo_post:
        bpy.app.handlers.undo_post.remove(awp_undo_redo_handler)
    if awp_undo_redo_handler in bpy.app.handlers.redo_post:
        bpy.app.handlers.redo_post.remove(awp_undo_redo_handler)
    if awp_load_post_handler in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(awp_load_post_handler)

    for tool_cls in reversed(WORKSPACE_TOOLS):
        try:
            bpy.utils.unregister_tool(tool_cls)
        except Exception:
            pass

    if hasattr(bpy.types.Scene, "awp_settings"):
        del bpy.types.Scene.awp_settings

    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
