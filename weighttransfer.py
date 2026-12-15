# This file is part of Robust Weight Transfer for Blender.
#
# Portions of this code are based on:
#   RobustSkinWeightsTransferCode (https://github.com/rin-23/RobustSkinWeightsTransferCode/blob/main/src/utils.py)
#   by Rinat Abdrashitov, used under the MIT License (see below).
#
# Changes were made to make the code compatible with Blender's data structures
# and to improve performance and robustness.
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
#
# ---- Original MIT License Notice Follows ----
#
# The following portions of this file are based on work by Rinat Abdrashitov and are licensed under the MIT License:
#
# Copyright (c) 2024 Rinat Abdrashitov
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import numpy as np

if __package__:
    from .native_backend import NativeError, NativeLibrary, array
else:  # Standalone development and ctypes regression tests.
    from native_backend import NativeError, NativeLibrary, array

_backend = None
load_error = None
try:
    _backend = NativeLibrary()
except NativeError as exc:
    load_error = str(exc)


def available():
    return _backend is not None


def _call(name, *args):
    if _backend is None:
        raise NativeError(load_error or 'Native numerical library is unavailable')
    _backend.call(name, *args)


def _geometry(verts, triangles):
    return (array(verts, np.float32, (None, 3), 'vertices'),
            array(triangles, np.int32, (None, 3), 'triangles'))


def find_matches_closest_surface(source_verts, source_triangles, source_normals,
                                 target_verts, target_normals, source_weights,
                                 distance_squared, angle_degrees, flip_vertex_normal):
    """Return a match mask and interpolated weights, with zeros on rejected rows.

    Pass None for source_weights to compute the match mask alone.
    """
    v, f = _geometry(source_verts, source_triangles)
    sn = array(source_normals, np.float32, v.shape, 'source normals')
    p = array(target_verts, np.float32, (None, 3), 'target vertices')
    tn = array(target_normals, np.float32, p.shape, 'target normals')
    matched = np.empty(len(p), dtype=np.uint8)
    w = result = None
    groups = 0
    if source_weights is not None:
        w = array(source_weights, np.float32, (len(v), None), 'source weights')
        groups = w.shape[1]
        if groups == 0:
            raise ValueError('Weight transfer requires at least one source weight group')
        result = np.empty((len(p), groups), dtype=np.float32)
    _call('match', v, len(v), f, len(f), sn, p, len(p), tn, w, groups,
          float(distance_squared), float(angle_degrees), int(bool(flip_vertex_normal)),
          matched, result)
    return matched.view(bool), result


def inpaint(verts, triangles, weights, matched, point_cloud):
    v, f = _geometry(verts, triangles)
    w = array(weights, np.float32, (len(v), None), 'weights')
    m = array(matched, np.uint8, (len(v),), 'matched')
    result = np.empty_like(w)
    _call('inpaint', v, len(v), f, len(f), w, w.shape[1], m, int(bool(point_cloud)), result)
    return result


def diagnose_inpainting(verts, triangles, matched, point_cloud):
    v, f = _geometry(verts, triangles)
    m = array(matched, np.uint8, (len(v),), 'matched')
    labels = np.empty(len(v), dtype=np.int32)
    unanchored = np.empty(len(v), dtype=np.uint8)
    _call('diagnose', v, len(v), f, len(f), m, int(bool(point_cloud)), labels, unanchored)
    return labels, unanchored.view(bool)


def limit_mask(weights, edges, dilation_repeat=5, limit_num=4):
    w = array(weights, np.float32, (None, None), 'weights')
    if not isinstance(limit_num, (int, np.integer)) or limit_num < 1:
        raise ValueError('limit_num must be a positive integer')
    edges = array(edges, np.int32, (None, 2), 'edges')
    result = np.empty_like(w)
    _call('limit_mask', w, len(w), w.shape[1], edges, len(edges),
          min(int(limit_num), max(1, w.shape[1])), _iterations(dilation_repeat), result)
    return result


def _iterations(value):
    if not isinstance(value, (int, np.integer)) or not 0 <= value <= 1000000:
        raise ValueError('iterations must be an integer in [0, 1000000]')
    return int(value)


def smooth_weights(verts, weights, matched, edges, num_smooth_iter_steps,
                   smooth_alpha, distance_threshold):
    v = array(verts, np.float32, (None, 3), 'vertices')
    w = array(weights, np.float32, (len(v), None), 'weights')
    m = array(matched, np.uint8, (len(v),), 'matched')
    edges = array(edges, np.int32, (None, 2), 'edges')
    result = np.empty_like(w)
    _call('smooth', v, len(v), edges, len(edges), w, w.shape[1], m,
          _iterations(num_smooth_iter_steps), float(smooth_alpha),
          float(distance_threshold), result)
    return result
