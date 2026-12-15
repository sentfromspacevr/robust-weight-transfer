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

import numpy as np
import bpy
from . import blender_adapter


def get_obj_arrs_world(object: bpy.types.Object):
    mesh: bpy.types.Mesh = object.data
    mesh.calc_loop_triangles()

    vertices = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    indices = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
    normals = np.empty((len(mesh.vertices), 3), dtype=np.float32)

    mesh.vertices.foreach_get("co", vertices.reshape(-1))
    mesh.loop_triangles.foreach_get("vertices", indices.reshape(-1))
    blender_adapter.vertex_normals(mesh, normals)
    
    world_matrix = np.array(object.matrix_world)
    ones = np.ones((vertices.shape[0], 1))
    
    vertices_4d = np.hstack((vertices, ones))
    world_vertices_4d = (world_matrix @ vertices_4d.T).T
    world_vertices_4d = np.ascontiguousarray(world_vertices_4d, dtype=np.float32)
    world_vertices = world_vertices_4d[:,:3] / world_vertices_4d[:, 3][:, np.newaxis]
    
    world_normals = (np.linalg.inv(world_matrix[:3, :3]).T @ normals.T).T
    world_normals = np.ascontiguousarray(world_normals, dtype=np.float32)
    
    return world_vertices, indices, world_normals


def get_group_arr(obj: bpy.types.Object, group_name):
    mesh: bpy.types.Mesh = obj.data
    if not isinstance(mesh, bpy.types.Mesh): return
    group_index = obj.vertex_groups[group_name].index
    arr = np.zeros(len(mesh.vertices), dtype=np.float32)
    for i, v in enumerate(mesh.vertices):
        for g in v.groups:
            if g.group == group_index:
                arr[i] = g.weight
    return arr


def get_groups_arr(obj: bpy.types.Object, include_groups: list[bool]=None):
    mesh: bpy.types.Mesh = obj.data
    if not isinstance(mesh, bpy.types.Mesh): return

    arr = np.zeros((len(mesh.vertices), len(obj.vertex_groups)), dtype=np.float32)
    for i, v in enumerate(mesh.vertices):
        current_vertex = arr[i]
        for g in v.groups:
            if g.group >= arr.shape[1]:
                print(f"WARNING: group index {g.group} out of bounds ({arr.shape[1]} vertex groups) for vertex {i}")
                continue
            if include_groups and include_groups[g.group]:
                current_vertex[g.group] = g.weight
            elif not include_groups:
                current_vertex[g.group] = g.weight
    return arr


def draw_debug_vertex_colors(obj, matched):
    if not isinstance(obj.data, bpy.types.Mesh):
        return False
    return blender_adapter.draw_matched(obj.data, matched)


def get_target_arrs_world(original, evaluated):
    blender_adapter.validate_vertex_mapping(original, evaluated)
    return get_obj_arrs_world(evaluated)


TOPOLOGY_MODS = {
    'ARRAY',
    'BEVEL',
    'BOOLEAN',
    'BUILD',
    'DECIMATE',
    'EDGE_SPLIT',
    'MASK',
    'MIRROR',
    'MULTIRES',
    'REMESH',
    'SCREW',
    'SKIN',
    'SOLIDIFY',
    'SUBSURF',
    'TRIANGULATE',
    'WELD',
    'WIREFRAME'
}


def has_modifier(obj: bpy.types.Object, *mod_types):
    if obj and obj.type == 'MESH' and obj.modifiers:
        return any(mod.type in mod_types for mod in obj.modifiers)
    return False


# TODO: source object required to have armature modifier
# throw exceptions
def is_vertex_group_deform_bone(obj, group_name):
    armature_mod = None
    for mod in obj.modifiers:
        if mod.type == 'ARMATURE':
            armature_mod = mod
            break

    if not armature_mod or not armature_mod.object or armature_mod.object.type != 'ARMATURE':
        return False

    armature_obj = armature_mod.object
    bone = armature_obj.data.bones.get(group_name)

    if bone and bone.use_deform:
        return True

    return False


def target_only_deform_groups(obj, protected_names):
    deform_names = set()
    for modifier in obj.modifiers:
        if modifier.type == 'ARMATURE' and modifier.object and modifier.use_vertex_groups:
            deform_names.update(bone.name for bone in modifier.object.data.bones if bone.use_deform)
            protected_names = protected_names | {modifier.vertex_group}
    return [group for group in obj.vertex_groups
            if group.name in deform_names and group.name not in protected_names and not group.lock_weight]


def get_mesh_edges(mesh: bpy.types.Mesh):
    edges = np.empty((len(mesh.edges), 2), dtype=np.int32)
    mesh.edges.foreach_get("vertices", edges.reshape(-1))
    return edges


def write_weights(obj, weights, names, threshold=0):
    groups = obj.vertex_groups
    for name, w in zip(names, weights.T):
        created = False
        if name not in groups:
            created = True
            obj.vertex_groups.new(name=name)

        group = obj.vertex_groups[name]
        if group.lock_weight:
            continue
            
        for j, wv in enumerate(w):
            if wv >= threshold:
                group.add([int(j)], float(wv), 'REPLACE')
        if not created:
            ind = np.where(w < threshold)[0].tolist()
            group.remove(ind)
            
            
def is_group_valid(vertex_groups, group_name):
    return len(group_name) > 0 and group_name in vertex_groups
