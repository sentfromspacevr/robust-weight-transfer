"""Small feature-detected adapter for Blender 2.93 and newer."""
import numpy as np


def vertex_normals(mesh, out):
    if hasattr(mesh, 'calc_normals'):
        mesh.calc_normals()
    normals = getattr(mesh, 'vertex_normals', None)
    if normals is not None and len(normals) == len(mesh.vertices):
        normals.foreach_get('vector', out.reshape(-1))
    else:
        mesh.vertices.foreach_get('normal', out.reshape(-1))


def draw_matched(mesh, matched):
    if len(matched) != len(mesh.vertices):
        raise ValueError('Evaluated vertex count differs from the original mesh')
    attributes = getattr(mesh, 'color_attributes', None)
    if attributes is not None:
        layer = attributes.get('RBT Matched')
        if layer is None:
            layer = attributes.new(name='RBT Matched', type='BYTE_COLOR', domain='CORNER')
        if layer.domain == 'POINT':
            indices = np.arange(len(mesh.vertices), dtype=np.int64)
        elif layer.domain == 'CORNER':
            indices = np.empty(len(mesh.loops), dtype=np.int64)
            mesh.loops.foreach_get('vertex_index', indices)
        else:
            raise ValueError('RBT Matched color attribute must use Point or Face Corner domain')
    else:
        layer = mesh.vertex_colors.get('RBT Matched')
        if layer is None:
            layer = mesh.vertex_colors.new(name='RBT Matched')
        if layer is None:
            return False
        indices = np.empty(len(mesh.loops), dtype=np.int64)
        mesh.loops.foreach_get('vertex_index', indices)
    colors = np.ones((len(indices), 4), dtype=np.float32)
    colors[~np.asarray(matched, dtype=bool)[indices]] = [234/255, 0, 1, 1]
    layer.data.foreach_set('color', colors.reshape(-1))
    if attributes is not None:
        attributes.active_color = layer
    else:
        mesh.vertex_colors.active = layer
    mesh.update()
    return True


def validate_vertex_mapping(original, evaluated):
    if len(original.data.vertices) != len(evaluated.data.vertices):
        raise ValueError('%s: evaluated vertex count differs from original (%d vs %d)' %
                         (original.name, len(evaluated.data.vertices), len(original.data.vertices)))
