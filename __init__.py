# This file is part of Robust Weight Transfer for Blender.
#
# Copyright (C) 2025 sentfromspacevr
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 2 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
#
# Attribution: Developed by sentfromspacevr (https://github.com/sentfromspacevr)

bl_info = {
    "name": "Robust Weight Transfer",
    "author": "sentfromspacevr",
    "version": (1, 2, 0),
    "blender": (2, 93, 0),
    "doc_url": "https://jinxxy.com/SentFromSpaceVR/robust-weight-transfer",
    "location": "View3D > Sidebar > SENT Tab",
    "category": "Object",
}

import os
import functools
import bpy
import bmesh
import numpy as np
import webbrowser
import math
import bpy.utils.previews

from . import weighttransfer, util
from .native_backend import NativeCallError
from .weighttransfer import (find_matches_closest_surface, inpaint, limit_mask,
                             smooth_weights, diagnose_inpainting, NativeError)


SELECT_REJECTED_PARTS_LABEL = "Select Rejected Loose Parts"


def inpainting_error_message(error, object_name, *, standalone=False, selecting=False):
    name = f'‘{object_name}’'
    if isinstance(error, NativeCallError):
        if error.detail.startswith('Unanchored inpainting region has no matched vertices'):
            if standalone:
                return f'The inpaint mask covers an entire part of {name}.'
            return (f'Failed weight inpainting on {object_name}: This usually happens on loose parts, '
                    'where vertices are not finding a match on the source mesh. '
                    f'Use {SELECT_REJECTED_PARTS_LABEL} to solve the issue.')
        if error.detail == 'Point-cloud Laplacian requires at least 31 vertices (30 neighbors)':
            return f'{name} needs at least 31 vertices to fill in weights in Point mode. Try Surface mode.'
        if error.detail == 'Mesh Laplacian requires triangles':
            return f'{name} has no faces. Try Point mode.'
    if selecting:
        return f'Couldn’t select areas with no matches on {name}.'
    return f'Couldn’t fill in weights on {name}.'


def inpaint_object(obj, verts, triangles, weights, matched, point_mode, *, standalone=False):
    try:
        return inpaint(verts, triangles, weights, matched, point_mode)
    except (NativeError, ValueError) as exc:
        raise ValueError(inpainting_error_message(exc, obj.name, standalone=standalone)) from exc


def numerical_operator(fn):
    @functools.wraps(fn)
    def execute(self, context):
        was_edit = context.mode == 'EDIT_MESH'
        try:
            if not weighttransfer.available():
                raise NativeError(weighttransfer.load_error)
            return fn(self, context)
        except (NativeError, ValueError) as exc:
            if was_edit and context.mode != 'EDIT_MESH':
                bpy.ops.object.mode_set(mode='EDIT')
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
    return execute


class RobustWeightTransfer(bpy.types.Operator):
    """Transfer Skin Weights Robust"""
    bl_idname = "object.skin_weight_transfer"
    bl_label = "Robust Weight Transfer"
    bl_options = {'REGISTER', 'UNDO'}
    
    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if not weighttransfer.available(): return False
        if context.mode != 'OBJECT' and context.mode != 'PAINT_WEIGHT': return False
        
        scene_settings: SceneSettingsGroup = context.scene.robust_weight_transfer_settings
        if not scene_settings.source_object: return False
        if not scene_settings.apply_to_selected and scene_settings.source_object == context.active_object: return False
        if scene_settings.group_selection == 'DEFORM_POSE_BONES':
            armature_mods = [mod for mod in scene_settings.source_object.modifiers if mod.type == "ARMATURE"]
            if len(armature_mods) != 1: return False # no armature modifier or more than one
            if not armature_mods[0].object: return False

            
        objs = lambda x: [obj for obj in x if obj != scene_settings.source_object and isinstance(obj.data, bpy.types.Mesh)]
        if scene_settings.apply_to_selected:
            target_objs = objs(context.selected_objects)
        else:
            if not context.object: return False
            target_objs = objs([context.object])
            
        if len(target_objs) == 0: return False
        if scene_settings.use_deformed_target and any(util.has_modifier(obj, *util.TOPOLOGY_MODS) for obj in target_objs): return False
        
        if not scene_settings.apply_to_selected:
            obj = target_objs[0]
            object_settings: ObjectSettingsGroup = obj.robust_weight_transfer_settings
            mask = object_settings.vertex_group
            if len(mask) > 0 and mask not in obj.vertex_groups: return False
            inpaint = object_settings.inpaint_group
            if len(inpaint) > 0 and  inpaint not in obj.vertex_groups: return False
        return True


    @numerical_operator
    def execute(self, context: bpy.types.Context):
        scene_settings: SceneSettingsGroup = context.scene.robust_weight_transfer_settings
        
        source_obj: bpy.types.Object = scene_settings.source_object
        if source_obj.type != 'MESH':
            self.report({'ERROR'}, f'Source object {source_obj.name} is not a mesh')
            return {'CANCELLED'}
        if not source_obj.vertex_groups:
            self.report({'ERROR'}, f'The source mesh ‘{source_obj.name}’ has no vertex groups to copy weights from.')
            return {'CANCELLED'}
    
        if scene_settings.apply_to_selected:
            target_objs = [obj for obj in context.selected_objects if obj != source_obj and isinstance(obj.data, bpy.types.Mesh)]
        else:
            target_objs = [context.object]
        
        depsgraph = context.evaluated_depsgraph_get()
        if scene_settings.use_deformed_source:
            source_obj = source_obj.evaluated_get(depsgraph)
        
        weights_all = [] # (num_objs, (num_vertices, num_weights))
        source_verts, source_triangles, source_normals = util.get_obj_arrs_world(source_obj)
        deform_only = scene_settings.group_selection == 'DEFORM_POSE_BONES'
        source_vertex_groups = source_obj.vertex_groups
        source_group_names = {group.name for group in source_vertex_groups}
        is_deform = [util.is_vertex_group_deform_bone(source_obj, g.name) for g in source_vertex_groups]
        source_weights = util.get_groups_arr(source_obj, is_deform if deform_only else None) # (num_verts, )
        for obj in target_objs:
            object_settings: ObjectSettingsGroup = obj.robust_weight_transfer_settings
            verts, triangles, normals = util.get_target_arrs_world(obj, obj.evaluated_get(depsgraph) if scene_settings.use_deformed_target else obj)
            angle = min(180.0, math.degrees(scene_settings.max_normal_angle_difference))
            matched_verts, weights = find_matches_closest_surface(
                source_verts, source_triangles, source_normals, verts, normals,
                source_weights, scene_settings.max_distance**2, angle,
                scene_settings.flip_vertex_normal)
            if not scene_settings.apply_to_selected:
                if util.is_group_valid(obj.vertex_groups, object_settings.inpaint_group):
                    inpaint_mask = util.get_group_arr(obj, object_settings.inpaint_group)
                    inpaint_mask_bin = inpaint_mask > object_settings.inpaint_threshold
                    if object_settings.inpaint_group_invert:
                        inpaint_mask_bin = ~inpaint_mask_bin
                    matched_verts = np.logical_and(matched_verts, ~inpaint_mask_bin)
            
            
            if scene_settings.draw_matched:
                res = util.draw_debug_vertex_colors(obj, matched_verts)
                if not res:
                    self.report({'ERROR'}, f'{obj.name} has too many vertex colors. Delete one or deactive Visualize Rejected Weights.')
                    return {'CANCELLED'}

                
            weights = inpaint_object(obj, verts, triangles, weights, matched_verts,
                                     scene_settings.inpaint_mode == 'POINT')
            
            edges = util.get_mesh_edges(obj.data)
            if scene_settings.smoothing_enable:
                weights = smooth_weights(verts, weights, matched_verts, edges, scene_settings.smoothing_repeat, scene_settings.smoothing_factor, scene_settings.max_distance)
            
            if scene_settings.enforce_four_bone_limit:
                weights[weights <= 0.0001] = 0
                mask = limit_mask(weights, edges, limit_num=scene_settings.num_limit_groups)
                weights = (1 - mask) * weights
                weights[weights <= 0.0001] = 0
            
            weights_all.append(weights)
        for obj, weights in zip(target_objs, weights_all):
            object_settings = obj.robust_weight_transfer_settings
            weight_counts = np.count_nonzero(weights, axis=0)
            for group, w_count in zip(source_vertex_groups, weight_counts):
                if w_count > 0:
                    if group.name not in obj.vertex_groups:
                        obj.vertex_groups.new(name=group.name)
            
            transfer_mask = None
            if not scene_settings.apply_to_selected and util.is_group_valid(obj.vertex_groups, object_settings.vertex_group):
                transfer_mask = util.get_group_arr(obj, object_settings.vertex_group)
                if object_settings.vertex_group_invert:
                    transfer_mask = 1 - transfer_mask
                current_weights = {group.name: w  for group, w in zip(obj.vertex_groups, util.get_groups_arr(obj).T)}
                
            for i, w in enumerate(weights.T):
                w_count = weight_counts[i]
                if w_count == 0: continue
                
                source_group = source_vertex_groups[i]
                target_group = obj.vertex_groups[source_group.name]
                
                if target_group.lock_weight:
                    continue
                if deform_only and not is_deform[i]:
                    continue
                
                if transfer_mask is not None:
                    current_weight = current_weights[source_group.name]
                    w = (1 - transfer_mask) * current_weight + transfer_mask * w
                    
                for j, wv in enumerate(w):
                    if wv >= 0.00001:
                        target_group.add([int(j)], float(wv), 'REPLACE')
                ind = np.where(w < 0.00001)[0].tolist()
                target_group.remove(ind)

            protected_names = source_group_names | {object_settings.vertex_group, object_settings.inpaint_group}
            target_only_groups = util.target_only_deform_groups(obj, protected_names)
            if target_only_groups and transfer_mask is None:
                all_indices = list(range(len(obj.data.vertices)))
                for group in target_only_groups:
                    group.remove(all_indices)
            elif target_only_groups:
                affected = np.flatnonzero(transfer_mask)
                keep_fraction = 1 - transfer_mask[affected]
                for group in target_only_groups:
                    remaining = current_weights[group.name][affected] * keep_fraction
                    keep = remaining >= 0.00001
                    for j, weight in zip(affected[keep], remaining[keep]):
                        group.add([int(j)], float(weight), 'REPLACE')
                    group.remove(affected[~keep].tolist())
        
        if scene_settings.draw_matched:
            if isinstance(context.space_data, bpy.types.SpaceView3D):
                view: bpy.types.SpaceView3D = context.space_data
                view.shading.type = 'SOLID'
                view.shading.color_type = 'VERTEX'
        if scene_settings.apply_to_selected:
            self.report({'INFO'}, f'Weights transfered from {source_obj.name} to selected objects')
        else:
            self.report({'INFO'}, f'Weights transfered from {source_obj.name} to {context.object.name}')
        return {'FINISHED'}
    

class SelectNonMatched(bpy.types.Operator):
    """Select unanchored regions of the active inpainting graph."""
    bl_idname = "object.select_non_matched"
    bl_label = SELECT_REJECTED_PARTS_LABEL
    bl_description = "Select regions of the active inpainting graph with no matched vertices; unanchored regions do not necessarily cause solver failure"
    bl_options = {'REGISTER', 'UNDO'}
    
    @classmethod
    def poll(cls, context):
        if not weighttransfer.available(): return False
        scene_settings: SceneSettingsGroup = context.scene.robust_weight_transfer_settings
        if context.mode != 'EDIT_MESH': return False
        if not context.active_object: return False
        if not scene_settings.source_object: return False
        if scene_settings.source_object == context.active_object: return False
        if scene_settings.use_deformed_target and util.has_modifier(context.active_object, *util.TOPOLOGY_MODS): return False
        return True

    @numerical_operator
    def execute(self, context):
        bpy.ops.object.mode_set(mode='OBJECT')     
        scene_settings: SceneSettingsGroup = context.scene.robust_weight_transfer_settings
        source_obj: bpy.types.Object = scene_settings.source_object
        
        depsgraph = context.evaluated_depsgraph_get()
        if scene_settings.use_deformed_source:
            source_obj = source_obj.evaluated_get(depsgraph)
        
        source_verts, source_triangles, source_normals = util.get_obj_arrs_world(source_obj)
        
        
        obj = context.active_object
        verts, triangles, normals = util.get_target_arrs_world(obj, obj.evaluated_get(depsgraph) if scene_settings.use_deformed_target else obj)
        angle = min(180.0, math.degrees(scene_settings.max_normal_angle_difference))
        matched_verts, _ = find_matches_closest_surface(
            source_verts, source_triangles, source_normals, verts, normals,
            None, scene_settings.max_distance**2, angle, scene_settings.flip_vertex_normal)
        
        if not scene_settings.apply_to_selected:
            object_settings: ObjectSettingsGroup = obj.robust_weight_transfer_settings
            has_inpaint = len(object_settings.inpaint_group) > 0 and object_settings.inpaint_group in obj.vertex_groups
            if has_inpaint:
                inpaint_mask = util.get_group_arr(obj, object_settings.inpaint_group)
                inpaint_mask_bin = inpaint_mask > object_settings.inpaint_threshold
                if object_settings.inpaint_group_invert:
                    inpaint_mask_bin = ~inpaint_mask_bin
                matched_verts = np.logical_and(matched_verts, ~inpaint_mask_bin)
        
        try:
            labels, selects = diagnose_inpainting(verts, triangles, matched_verts,
                                                  scene_settings.inpaint_mode == 'POINT')
        except (NativeError, ValueError) as exc:
            raise ValueError(inpainting_error_message(exc, obj.name, selecting=True)) from exc

        bpy.ops.object.mode_set(mode='EDIT')
        mesh = bmesh.from_edit_mesh(obj.data)
        mesh.verts.ensure_lookup_table()
        for i, x in enumerate(selects):
            mesh.verts[i].select_set(bool(x))
        mesh.select_flush(True)
        mesh.select_flush(False)
        bmesh.update_edit_mesh(obj.data, destructive=False)
        self.report({'INFO'}, f'Selected {int(np.count_nonzero(selects))} vertices in {int(len(np.unique(labels[selects])))} unanchored inpainting regions. These do not necessarily imply solver failure.')

        return {'FINISHED'}
    
class Inpaint(bpy.types.Operator):
    """Inpaint"""
    bl_idname = "object.rwt_inpaint"
    bl_label = "Inpaint"
    bl_description = "Inpaint active object using the inpaint mask"
    bl_options = {'REGISTER', 'UNDO'}
    
    @classmethod
    def poll(cls, context):
        if not weighttransfer.available(): return False
        scene_settings: SceneSettingsGroup = context.scene.robust_weight_transfer_settings
        if not context.active_object: return False
        object_settings: ObjectSettingsGroup = context.active_object.robust_weight_transfer_settings
        if len(object_settings.inpaint_group) == 0 or object_settings.inpaint_group not in context.active_object.vertex_groups: return False
        
        if scene_settings.use_deformed_target and util.has_modifier(context.active_object, *util.TOPOLOGY_MODS): return False
        return True

    @numerical_operator
    def execute(self, context):
        scene_settings: SceneSettingsGroup = context.scene.robust_weight_transfer_settings
        obj = context.active_object
        object_settings: ObjectSettingsGroup = obj.robust_weight_transfer_settings
        
        depsgraph = context.evaluated_depsgraph_get()
        verts, triangles, normals = util.get_target_arrs_world(obj, obj.evaluated_get(depsgraph) if scene_settings.use_deformed_target else obj)
        is_deform = [util.is_vertex_group_deform_bone(obj, g.name) for g in obj.vertex_groups]
        weights = util.get_groups_arr(obj, is_deform)

        inpaint_mask = util.get_group_arr(obj, object_settings.inpaint_group)
        inpaint_mask_bin = inpaint_mask > object_settings.inpaint_threshold
        if object_settings.inpaint_group_invert:
            inpaint_mask_bin = ~inpaint_mask_bin
        weights = inpaint_object(obj, verts, triangles, weights, ~inpaint_mask_bin,
                                 scene_settings.inpaint_mode == 'POINT', standalone=True)

        for i, w in enumerate(weights.T):
            group = obj.vertex_groups[i]
            if group.lock_weight: continue
            
            if not is_deform[i]: continue
            
            w_count = np.count_nonzero(w)
            if w_count == 0: continue

            for j, wv in enumerate(w):
                if wv >= 0.00001:
                    group.add([int(j)], float(wv), 'REPLACE')
        
            ind = np.where(w < 0.00001)[0].tolist()
            group.remove(ind)  
        self.report({'INFO'}, f'Weights inpainted.')
        return {'FINISHED'}
        

class ObjectSettingsGroup(bpy.types.PropertyGroup):
    vertex_group: bpy.props.StringProperty(name='Mask Vertex Group')
    vertex_group_invert: bpy.props.BoolProperty(name='Invert')
    inpaint_group: bpy.props.StringProperty(name='Inpaint Vertex Group')
    inpaint_group_invert: bpy.props.BoolProperty(name='Invert Inpaint')
    inpaint_threshold: bpy.props.FloatProperty(name='Inpaint Binary Threshold', default=0.5, min=0, max=1)
    
def update_enforce_four_bone_limit(self, context):
    """Ensure the correct group selection and enforce constraints."""
    if self.enforce_four_bone_limit:
        self.group_selection = 'DEFORM_POSE_BONES'
    
class SceneSettingsGroup(bpy.types.PropertyGroup):
    source_object: bpy.props.PointerProperty(name='Source', type=bpy.types.Object, poll=lambda self, obj: obj.type == 'MESH')
    shape_key_mix: bpy.props.BoolProperty(name='Use Shape Key Mix', description='Uses the Shape of the Shape Key Mix to transfer the weights', default=True)
    max_distance: bpy.props.FloatProperty(
        name='Max Distance',
        description='Maximum allowed distance between source and destination vertex',
        default=0.05,
        min=0,
        unit='LENGTH',
        subtype='DISTANCE')
    max_normal_angle_difference: bpy.props.FloatProperty(
        name='Max Normal Difference',
        description='Maximum allowed vertex normal difference between source and destination vertex',
        default=math.radians(30),
        min=0,
        max=math.pi,
        precision=3,
        step=100,
        unit='ROTATION',
        subtype='ANGLE')
    flip_vertex_normal: bpy.props.BoolProperty(
        name='Flip Vertex Normal',
        description='Allow vertex normal flipped at 180° between source and destination vertex',
        default=True)
    smoothing_factor: bpy.props.FloatProperty(
        name='Smoothing factor',
        description='Smoothing factor used in the smoothing pass.',
        default=0.2,
        min=0,
        max=1,
        step=10)
    smoothing_repeat: bpy.props.IntProperty(
        name='Smoothing repeat',
        description='Amount of iterations of smoothing used in the smoothing pass',
        default=4,
        min=0)
    apply_to_selected: bpy.props.BoolProperty(
        name='Apply to all Selected Objects',
        description='Weight transfers the from the source object to all selected objects')
    use_modifier: bpy.props.BoolProperty(name='Use Modifier', description='Uses the Shape resulting from the source objects modifier stack', default=True)
    use_deformed_source: bpy.props.BoolProperty(name='Use Deformed Source', description='Uses the Shape resulting from the source object\'s modifier stack and shape keys', default=True)
    use_deformed_target: bpy.props.BoolProperty(name='Use Deformed Target', description='Uses the Shape resulting from the target object\'s modifier stack and shape keys', default=True)
    draw_matched: bpy.props.BoolProperty(
        name='Visualize Rejected Weights',
        description='Draws rejected weights as a pink to the vertex color layer "RBT Matched". After each transfer it will set the vertex color layer to active and change the Viewport Shading to Solid, with Color set to Attribute')
    enforce_four_bone_limit: bpy.props.BoolProperty(
        name='Limit Groups per Vertex',
        description='Limit a vertex to being influenced to a specific amount of groups. This is useful when a mesh will be exported to game engines like Unity, that normally only support 4 bones per vertex',
        default=True,
        update=update_enforce_four_bone_limit)
    group_selection: bpy.props.EnumProperty(
        name='Group Type',
        description='Select what subset of Vertex Group\'s should be transferred',
        items=[
            ('ALL_GROUPS', 'All Groups', 'Transfer all groups'),
            ('DEFORM_POSE_BONES', 'Deform Pose Bones', 'Only transfer deform pose bones, used by the Armature')
        ],
        default='DEFORM_POSE_BONES')
    inpaint_mode: bpy.props.EnumProperty(
        name='Mode',
        description='Choose the Inpaint Mode',
        items=[
            ('POINT', 'Point', 'Object is remeshed internally. Weights can "flow" outside a mesh/loose part and more robust' ),
            ('SURFACE', 'Surface', 'Mesh is used as is. Weights "flow" only inside a mesh/loose part. More likely to fail compared to "Point"')
        ],
        default='POINT')
    smoothing_enable: bpy.props.BoolProperty(
        name='Enable Smoothing',
        description='Smooths weights in the area where weights got inpainted',
        default=False)
    smooth_limit_debug: bpy.props.BoolProperty(
        name='Limited vertices to Vertex Group',
        description='Visualize the vertices that got limited by writing to the "Limited" vertex group',
        default=False)
    num_limit_groups: bpy.props.IntProperty(
        name="Max groups per vertex",
        description="Amount of groups a vertex should be limited to. For VRChat/Unity keep it at 4.",
        min=1,
        default=4
    )


class RobustWeightTransferPanel(bpy.types.Panel):
    """Creates a Panel in the Object properties window"""
    bl_label = "Robust Weight Transfer"
    bl_idname = "OBJECT_PT_robust_weight_transfer_panel"
    bl_space_type = 'VIEW_3D'   # Defines the space type where the panel is located
    bl_region_type = 'UI'       # Specifies that the panel is drawn in the UI region
    bl_category = 'SENT'      # The name of the tab the panel will be in
    bl_options = set()

    def draw(self, context): 
        layout = self.layout

        if not weighttransfer.available():
            box = layout.box()
            box.label(text="Native numerical library unavailable", icon='ERROR')
            # Blender labels do not wrap automatically.
            import textwrap
            for line in textwrap.wrap(weighttransfer.load_error or "Unknown loading error", 65):
                box.label(text=line)
            return

        active_obj = context.object
        if not context.object:
            layout.label(text='No active object selected.')
            return
        
        props = active_obj.robust_weight_transfer_settings
        settings = context.scene.robust_weight_transfer_settings
        
        # Object field for source
        row = layout.row(align=True)
        row.prop(settings, "source_object")
        row.prop(settings, "use_deformed_source",toggle=True, text="", icon='SHAPEKEY_DATA')
        row.prop(settings, "use_deformed_source",toggle=True, text="", icon='MODIFIER')
        
        # Vertex group field
        row = layout.row()
        row.label(text='Transfer Mask')
        row = row.row(align=True)
        row.prop_search(props, "vertex_group", active_obj, "vertex_groups", text='')
        row.prop (props , "vertex_group_invert",text="", toggle=True, icon='ARROW_LEFTRIGHT')
        row.enabled = not settings.apply_to_selected
        
        objs = lambda x: [obj for obj in x if obj != settings.source_object and isinstance(obj.data, bpy.types.Mesh)]
        if settings.apply_to_selected:
            target_objs = objs(context.selected_objects)
        else:
            target_objs = objs([context.object])
        if (len(target_objs) > 0
                and settings.use_deformed_target
                and any(util.has_modifier(obj, *util.TOPOLOGY_MODS) for obj in target_objs)):
            objs_str = ', '.join(obj.name for obj in target_objs)
            col = layout.column(align=True)
            col.label(text=f'Error: {objs_str}', icon='ERROR')
            col.label(text='  Topology altering Modifier!', icon='SHAPEKEY_DATA')
            col.label(text='  Deactivate Use Deformed Target or apply/delete modifier.', icon='MODIFIER')
            
        source_obj = settings.source_object
        if source_obj:
            armature_mods = [mod for mod in source_obj.modifiers if mod.type == "ARMATURE"]
            if len(armature_mods) == 0:
                col = layout.column(align=True)
                col.label(text=f'Subset is set to Deform Pose Bones,', icon='ERROR')
                col.label(text=f'but {source_obj.name} has no Armature Modifier')
            elif len(armature_mods) == 1:
                if not armature_mods[0].object:
                    col = layout.column(align=True)
                    col.label(text=f'Subset is set to Deform Pose Bones,', icon='ERROR')
                    col.label(text=f'but {source_obj.name} has an empty Armature Modifier object')
            else:
                col = layout.column(align=True)
                col.label(text=f'Subset is set to Deform Pose Bones,', icon='ERROR')
                col.label(text=f'but {source_obj.name} has multiple Armature Modifiers')
            
        row = layout.row(align=True)
        row.prop(settings, 'apply_to_selected', text='', icon='RESTRICT_SELECT_OFF')
        row.operator("object.skin_weight_transfer", text="Transfer Weights")
        row.prop(settings, "use_deformed_target",toggle=True, text="", icon='SHAPEKEY_DATA')
        row.prop(settings, "use_deformed_target",toggle=True, text="", icon='MODIFIER')
        
        layout.separator(factor=1)
        
        col = layout.column()
        col.label(text='Inpaint Mask')
        row = col.row(align=True)
        row.prop_search(props, "inpaint_group", active_obj, 'vertex_groups', text='')
        row.prop(props , "inpaint_group_invert",text="", toggle=True, icon='ARROW_LEFTRIGHT')
        row.prop(props, 'inpaint_threshold', text="")
        row.enabled = not settings.apply_to_selected

        
class SettingsPanel(bpy.types.Panel):
    bl_idname = 'OBJECT_PT_robust_weight_transfer_settings_panel'
    bl_label = 'Settings'
    bl_space_type = 'VIEW_3D'   # Defines the space type where the panel is located
    bl_region_type = 'UI'       # Specifies that the panel is drawn in the UI region
    bl_category = 'SENT'      # The name of the tab the panel will be in
    bl_parent_id = 'OBJECT_PT_robust_weight_transfer_panel'
    bl_options = {'DEFAULT_CLOSED'}
    
    def draw(self, context):
        layout = self.layout
        settings = context.scene.robust_weight_transfer_settings
        layout.operator('object.rbt_reset_scene_settings', icon='LOOP_BACK', text='Reset to Defaults')
        layout.prop(settings, 'inpaint_mode')
        layout.prop(settings, 'draw_matched')
        row = layout.row()
        row.enabled = not settings.enforce_four_bone_limit
        row.prop(settings, 'group_selection', text='Subset')


class VertexMappingPanel(bpy.types.Panel):
    bl_label = "Vertex Mapping"
    bl_idname = "OBJECT_PT_vertex_mapping"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'SENT'
    bl_parent_id = 'OBJECT_PT_robust_weight_transfer_settings_panel'

    def draw(self, context):
        layout = self.layout
        settings = context.scene.robust_weight_transfer_settings
        layout.prop(settings, "max_distance")
        layout.prop(settings, "max_normal_angle_difference")
        layout.prop(settings, "flip_vertex_normal", text='Allow Flipped Vertex Normals')


class SmoothingPanel(bpy.types.Panel):
    bl_label = "Smoothing"
    bl_idname = "OBJECT_PT_smoothing"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'SENT'
    bl_parent_id = 'OBJECT_PT_robust_weight_transfer_settings_panel'

    def draw(self, context):
        layout = self.layout
        settings = context.scene.robust_weight_transfer_settings
        layout.enabled = settings.smoothing_enable
        layout.prop(settings, 'smoothing_repeat')
        layout.prop(settings, 'smoothing_factor')
        
    def draw_header(self, context: bpy.types.Context):
        settings = context.scene.robust_weight_transfer_settings
        col = self.layout.column(align=True)
        col.prop(settings, 'smoothing_enable', text='')

class LimitGroupsPanel(bpy.types.Panel):
    bl_label = "Limit Vertex Groups"
    bl_idname = "OBJECT_PT_limit_groups"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'SENT'
    bl_parent_id = 'OBJECT_PT_robust_weight_transfer_settings_panel'

    def draw(self, context):
        layout = self.layout
        settings = context.scene.robust_weight_transfer_settings
        layout.enabled = settings.enforce_four_bone_limit
        layout.prop(settings, 'num_limit_groups')
        
    def draw_header(self, context: bpy.types.Context):
        settings = context.scene.robust_weight_transfer_settings
        col = self.layout.column(align=True)
        col.prop(settings, 'enforce_four_bone_limit', text='')


class ResetSceneSettings(bpy.types.Operator):
    """Reset all settings to their default values"""
    bl_idname = "object.rbt_reset_scene_settings"
    bl_label = "Reset Robust Weight Transfer to Default Settings"

    def execute(self, context):
        settings = context.scene.robust_weight_transfer_settings
        for prop_name, prop in settings.bl_rna.properties.items():
            if prop.is_readonly or prop_name in {'rna_type', 'name'}:
                continue
            if hasattr(prop, 'default'):
                setattr(settings, prop_name, prop.default)
            else:
                setattr(settings, prop_name, None)
        return {'FINISHED'}


class UtilitiesPanel(bpy.types.Panel):
    bl_idname = 'OBJECT_PT_robust_weight_utilities_settings_panel'
    bl_label = 'Utilities'
    bl_space_type = 'VIEW_3D'   # Defines the space type where the panel is located
    bl_region_type = 'UI'       # Specifies that the panel is drawn in the UI region
    bl_category = 'SENT'      # The name of the tab the panel will be in
    bl_parent_id = 'OBJECT_PT_robust_weight_transfer_panel'
    bl_options = {'DEFAULT_CLOSED'}
    
    def draw(self, context):
        layout = self.layout
        settings = context.scene.robust_weight_transfer_settings
        layout.operator('object.select_non_matched')
        row = layout.row(align=True)
        row.operator('object.smooth_limit_weights')
        row.prop(settings, 'smooth_limit_debug', text='', icon='GROUP_VERTEX')
        layout.operator('object.rwt_inpaint')
    

class SmoothLimit(bpy.types.Operator):
    """Limit weights of to a specific amount"""
    bl_idname = "object.smooth_limit_weights"
    bl_label = "Smoothed Limit Vertex Groups"
    bl_description = "Limits the amount weights per vertex of the active object"
    bl_options = {'REGISTER', 'UNDO'}
    
    @classmethod
    def poll(cls, context):
        if not weighttransfer.available(): return False
        if not context.active_object: return False
        if context.mode != 'OBJECT' and context.mode != 'PAINT_WEIGHT': return False
        if context.active_object.type != 'MESH': return False
        
        return True
    
    @numerical_operator
    def execute(self, context):
        scene_settings = context.scene.robust_weight_transfer_settings
        obj = context.active_object
        is_deform = [util.is_vertex_group_deform_bone(obj, g.name) for g in obj.vertex_groups]
        W = util.get_groups_arr(obj, is_deform)
        edges = util.get_mesh_edges(obj.data)
        mask = limit_mask(W, edges, limit_num=scene_settings.num_limit_groups)
        W = (1 - mask) * W
        util.write_weights(obj, W[:, is_deform], [group.name for i, group in enumerate(obj.vertex_groups) if is_deform[i]], 0.0001)
        if scene_settings.smooth_limit_debug:
            limited = np.max(mask, axis=1)
            util.write_weights(obj, limited[:, np.newaxis], ['Limited'])
        return {'FINISHED'}

class SentFromSpacePanel(bpy.types.Panel):
    """Creates a Panel in the Object properties window"""
    bl_label = "Sent From Space (@sentfromspacevr)"
    bl_idname = "VIEW3D_PT_sent_from_space_panel"
    bl_space_type = 'VIEW_3D'   # Defines the space type where the panel is located
    bl_region_type = 'UI'       # Specifies that the panel is drawn in the UI region
    bl_category = 'SENT'      # The name of the tab the panel will be in
    bl_options = set()
    bl_order = 1000
    version = 0
    registered_panel  = False
    pcoll = None
    
    class OpenThirdOperator(bpy.types.Operator):
        """Open Third in the web browser"""
        bl_idname = "wm.open_third"
        bl_label = "third3d.com"

        def execute(self, context):
            webbrowser.open("https://third3d.com/")
            return {'FINISHED'}

    # Operator to open Jinxxy
    class OpenJinxxyOperator(bpy.types.Operator):
        """Open Jinxxy in the web browser"""
        bl_idname = "wm.open_gumroad"
        bl_label = "Jinxxy"

        def execute(self, context):
            webbrowser.open("https://jinxxy.com/SentFromSpaceVR/robust-weight-transfer")
            return {'FINISHED'}
        
    # Operator to open Discord
    class OpenDiscordOperator(bpy.types.Operator):
        """Open Discord in the web browser"""
        bl_idname = "wm.open_discord"
        bl_label = "Discord"

        def execute(self, context):
            webbrowser.open("https://discord.gg/Fdy5RpunY4")
            return {'FINISHED'}

    # Operator to open Twitter
    class OpenTwitterOperator(bpy.types.Operator):
        """Open Twitter in the web browser"""
        bl_idname = "wm.open_twitter"
        bl_label = "Twitter"

        def execute(self, context):
            webbrowser.open("https://twitter.com/sentfromspacevr")
            return {'FINISHED'}

    # Operator to open GitHub
    class OpenGitHubOperator(bpy.types.Operator):
        """Open GitHub in the web browser"""
        bl_idname = "wm.open_github"
        bl_label = "GitHub"

        def execute(self, context):
            webbrowser.open("https://github.com/sentfromspacevr")
            return {'FINISHED'}
        
    @classmethod
    def _register(cls):
        cls.registered_panel = True
        bpy.utils.register_class(cls.OpenThirdOperator)
        bpy.utils.register_class(cls.OpenJinxxyOperator)
        bpy.utils.register_class(cls.OpenDiscordOperator)
        bpy.utils.register_class(cls.OpenTwitterOperator)
        bpy.utils.register_class(cls.OpenGitHubOperator)
        bpy.utils.register_class(cls)

        logo_path = os.path.join(os.path.dirname(__file__), "third-logo-icon.png")
        
        pcoll = bpy.utils.previews.new()
        pcoll.load("third_logo", logo_path, "IMAGE")
        cls.pcoll = pcoll
        
    
    @classmethod
    def _unregister(cls):
        if cls.registered_panel:
            cls.registered_panel = False
            bpy.utils.unregister_class(cls.OpenThirdOperator)
            bpy.utils.unregister_class(cls.OpenJinxxyOperator)
            bpy.utils.unregister_class(cls.OpenDiscordOperator)
            bpy.utils.unregister_class(cls.OpenTwitterOperator)
            bpy.utils.unregister_class(cls.OpenGitHubOperator)
            bpy.utils.unregister_class(cls)
            bpy.utils.previews.remove(cls.pcoll)
    
        
    def draw(self, context):
        layout = self.layout
        layout.operator("wm.open_third", text="third3d.com   ", icon_value=self.__class__.pcoll["third_logo"].icon_id)
        col = layout.column(align=True)
        row = col.row(align=True)
        row.operator("wm.open_discord", text="Discord")
        row.operator("wm.open_gumroad", text="Jinxxy")
        row = col.row(align=True)
        row.operator("wm.open_twitter", text="Twitter")
        row.operator("wm.open_github", text="GitHub")
    

CLASSES = (
    ObjectSettingsGroup, SceneSettingsGroup, RobustWeightTransfer,
    RobustWeightTransferPanel, SettingsPanel, VertexMappingPanel,
    LimitGroupsPanel, SmoothingPanel, SelectNonMatched, ResetSceneSettings,
    UtilitiesPanel, SmoothLimit, Inpaint,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Object.robust_weight_transfer_settings = bpy.props.PointerProperty(type=ObjectSettingsGroup)
    bpy.types.Scene.robust_weight_transfer_settings = bpy.props.PointerProperty(type=SceneSettingsGroup)
    if 'VIEW3D_PT_sent_from_space_panel' in dir(bpy.types):
        if SentFromSpacePanel.version > bpy.types.VIEW3D_PT_sent_from_space_panel.version:
            bpy.types.VIEW3D_PT_sent_from_space_panel.unregister()
            SentFromSpacePanel._register()
    else:
        SentFromSpacePanel._register()


def unregister():
    del bpy.types.Object.robust_weight_transfer_settings
    del bpy.types.Scene.robust_weight_transfer_settings
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
    SentFromSpacePanel._unregister()


if __name__ == "__main__":
    register()
