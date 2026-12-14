"""3D host shots for the 'Then & Now Economics' videos (16:9), adapted from talk3d/scene.py (PR #5).

Two simple 3D presenters (round white heads with drawn-on faces, thin black stick limbs, Theo in a shirt and tie,
Mia in a dress) talk inside the detailed glossy mall atrium. Only the frames that show the hosts are rendered,
and only every other one (the video shows each rendered frame twice, a common animation look), so an 8-minute
video stays within a couple of CPU-days split across many free GitHub runners.

    python econ/scene3d.py --timeline out/econ/timeline.json --out out/econ/frames --frames-file shard_03.json
    python econ/scene3d.py --timeline out/econ/timeline.json --out /tmp/look --still 100 400 --scale 40
"""
import argparse
import json
import math
import os
import random
import sys

import bpy
import bmesh
from mathutils import Quaternion, Vector

FPS = 25
RNG = random.Random(11)


# ======================================================================= small helpers
def smooth(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def lerp(a, b, t):
    return a + (b - a) * t


def vlerp(a, b, t):
    return Vector(a).lerp(Vector(b), t)


def link(o, parent=None, coll=None):
    (coll or bpy.context.scene.collection).objects.link(o)
    if parent is not None:
        o.parent = parent  # matrix_parent_inverse stays identity: location is in the parent's space
    return o


def empty(name, loc=(0, 0, 0), parent=None):
    o = bpy.data.objects.new(name, None)
    o.location = loc
    return link(o, parent)


def mesh_obj(name, bm, mats, parent=None, smooth_shade=True, subsurf=0):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    if smooth_shade:
        for p in me.polygons:
            p.use_smooth = True
    o = bpy.data.objects.new(name, me)
    for m in mats:
        o.data.materials.append(m)
    if subsurf:
        s = o.modifiers.new("sub", "SUBSURF")
        s.levels = s.render_levels = subsurf
    return link(o, parent)


def ellipsoid(name, size, mat, parent=None, loc=(0, 0, 0), seg=32, outline=0.0):
    """size = half-extents (x, y, z) in metres, baked into the mesh."""
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=seg // 2, radius=1.0)
    bmesh.ops.scale(bm, vec=size, verts=bm.verts)
    o = mesh_obj(name, bm, [mat], parent)
    o.location = loc
    if outline:
        add_outline(o, outline)
    return o


def box(name, size, mat, parent=None, loc=(0, 0, 0), bevel=0.0, smooth_shade=False):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(size[0] * 2, size[1] * 2, size[2] * 2), verts=bm.verts)
    o = mesh_obj(name, bm, [mat], parent, smooth_shade=smooth_shade)
    o.location = loc
    if bevel:
        b = o.modifiers.new("bev", "BEVEL")
        b.width = bevel
        b.segments = 3
        b.limit_method = "NONE"
    return o


def cylinder(name, r1, r2, depth, mat, parent=None, loc=(0, 0, 0), rot=(0, 0, 0), verts=40, caps=True):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=caps, segments=verts, radius1=r1, radius2=r2, depth=depth)
    o = mesh_obj(name, bm, [mat], parent)
    o.location = loc
    o.rotation_euler = rot
    return o


def stick(name, pts, radius, mat, parent=None, order=3):
    """A smooth 'noodle' (NURBS through the end points, pulled by the middle ones), e.g. an arm or a leg."""
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    cu.bevel_resolution = 4
    cu.resolution_u = 12
    cu.use_fill_caps = True
    sp = cu.splines.new("NURBS")
    sp.points.add(len(pts) - 1)
    for p, c in zip(sp.points, pts):
        p.co = (*c, 1.0)
    sp.order_u = min(order, len(pts))
    sp.use_endpoint_u = True
    o = bpy.data.objects.new(name, cu)
    o.data.materials.append(mat)
    return link(o, parent)


def set_stick(o, pts):
    for p, c in zip(o.data.splines[0].points, pts):
        p.co = (*c, 1.0)


# ======================================================================= materials
def principled(name, color, rough=0.5, spec=0.3, emit=0.0, coat=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Specular IOR Level"].default_value = spec
    if emit:
        b.inputs["Emission Color"].default_value = (*color, 1)
        b.inputs["Emission Strength"].default_value = emit
    if coat:
        b.inputs["Coat Weight"].default_value = coat
        b.inputs["Coat Roughness"].default_value = 0.08
    return m


def emission(name, color, strength=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1)
    em.inputs["Strength"].default_value = strength
    nt.links.new(em.outputs[0], out.inputs[0])
    return m


def nodes(m):
    nt = m.node_tree
    return nt, nt.nodes["Principled BSDF"]


def fabric(name, color, scale=180.0):
    """Cloth: soft sheen and a fine woven bump."""
    m = principled(name, color, rough=0.8, spec=0.2)
    nt, b = nodes(m)
    b.inputs["Sheen Weight"].default_value = 0.5
    tex = nt.nodes.new("ShaderNodeTexWave")
    tex.inputs["Scale"].default_value = scale
    tex.wave_type = "BANDS"
    tex.bands_direction = "DIAGONAL"
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.08
    nt.links.new(tex.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    return m


def hair_mat(name, color, light, ref, scale=90.0):
    """Strands: lighter and darker bands running down the hair (in the head's space, so all pieces line up)."""
    m = principled(name, color, rough=0.45, spec=0.5)
    nt, b = nodes(m)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.object = ref
    # strands fan out from the crown: stripes on the angle around the head's vertical axis
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 9.0
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    warp = nt.nodes.new("ShaderNodeVectorMath")
    warp.operation = "MULTIPLY_ADD"
    warp.inputs[1].default_value = (0.04, 0.04, 0.0)
    nt.links.new(noise.outputs["Color"], warp.inputs[0])
    nt.links.new(tc.outputs["Object"], warp.inputs[2])
    grad = nt.nodes.new("ShaderNodeTexGradient")
    grad.gradient_type = "RADIAL"
    nt.links.new(warp.outputs[0], grad.inputs["Vector"])
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = scale * 3.0
    nt.links.new(grad.outputs["Fac"], mul.inputs[0])
    sine = nt.nodes.new("ShaderNodeMath")
    sine.operation = "SINE"
    nt.links.new(mul.outputs[0], sine.inputs[0])
    wave = nt.nodes.new("ShaderNodeMapRange")
    wave.inputs["From Min"].default_value = -1.0
    nt.links.new(sine.outputs[0], wave.inputs["Value"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*color, 1)
    ramp.color_ramp.elements[1].color = (*light, 1)
    nt.links.new(wave.outputs["Result"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.12
    nt.links.new(wave.outputs["Result"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    return m


def curl_mat(name, color, light):
    """Tight curls: a bumpy cellular surface with lighter tips."""
    m = principled(name, color, rough=0.55, spec=0.35)
    nt, b = nodes(m)
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.feature = "DISTANCE_TO_EDGE"
    vor.inputs["Scale"].default_value = 70.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*color, 1)
    ramp.color_ramp.elements[1].color = (*light, 1)
    nt.links.new(vor.outputs["Distance"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.5
    nt.links.new(vor.outputs["Distance"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    return m


_OUTLINE = None


def outline_mat():
    """Inverted-hull ink line, seen only by the camera (so it never casts shadows or shows in reflections)."""
    global _OUTLINE
    if _OUTLINE:
        return _OUTLINE
    m = bpy.data.materials.new("ink")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    ink = nt.nodes.new("ShaderNodeEmission")
    ink.inputs["Color"].default_value = (0.005, 0.005, 0.005, 1)
    clear = nt.nodes.new("ShaderNodeBsdfTransparent")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    lp = nt.nodes.new("ShaderNodeLightPath")
    mix1 = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(geo.outputs["Backfacing"], mix1.inputs[0])
    nt.links.new(ink.outputs[0], mix1.inputs[1])
    nt.links.new(clear.outputs[0], mix1.inputs[2])
    mix2 = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix2.inputs[0])
    nt.links.new(clear.outputs[0], mix2.inputs[1])
    nt.links.new(mix1.outputs[0], mix2.inputs[2])
    nt.links.new(mix2.outputs[0], out.inputs[0])
    _OUTLINE = m
    return m


def add_outline(o, width):
    o.data.materials.append(outline_mat())
    s = o.modifiers.new("ink", "SOLIDIFY")
    s.thickness = width
    s.offset = 1.0
    s.use_flip_normals = True
    s.use_rim = False
    s.material_offset = len(o.data.materials) - 1


# ======================================================================= the mall
PASTELS = [(0.95, 0.45, 0.55), (0.35, 0.65, 0.95), (0.98, 0.78, 0.3), (0.45, 0.85, 0.6), (0.7, 0.5, 0.95),
           (1.0, 0.6, 0.35), (0.3, 0.8, 0.85), (0.95, 0.4, 0.8)]
SIGNS = [(0.85, 0.08, 0.15), (0.05, 0.45, 0.25), (0.45, 0.1, 0.6), (0.05, 0.25, 0.6), (0.95, 0.45, 0.02),
         (0.02, 0.45, 0.5), (0.75, 0.05, 0.4), (0.1, 0.1, 0.12)]


def sock(node_sockets, name, kind="RGBA"):
    """Mix nodes have several sockets with the same name (float, vector, colour): pick the right one."""
    for x in node_sockets:
        if x.name == name and x.type == kind and x.enabled:
            return x
    raise KeyError(name)


def floor_mat():
    """Polished cream tiles, with a long runner of diamond tiles down the middle of the hall."""
    m = principled("floor", (0.85, 0.8, 0.7), rough=0.08, spec=0.6)
    nt, b = nodes(m)
    L = nt.links
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    L.new(tc.outputs["Object"], sep.inputs[0])
    # outer floor: 1.2 m tiles with thin grout, a touch of marble noise
    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.0
    brick.inputs["Scale"].default_value = 1.0
    brick.inputs["Brick Width"].default_value = 1.2
    brick.inputs["Row Height"].default_value = 1.2
    brick.inputs["Mortar Size"].default_value = 0.012
    brick.inputs["Color1"].default_value = (0.86, 0.82, 0.74, 1)
    brick.inputs["Color2"].default_value = (0.8, 0.76, 0.68, 1)
    brick.inputs["Mortar"].default_value = (0.55, 0.52, 0.48, 1)
    L.new(tc.outputs["Object"], brick.inputs["Vector"])
    # runner: diamonds (a checker on 45-degree coordinates) in white and warm gray
    rot = nt.nodes.new("ShaderNodeVectorRotate")
    rot.rotation_type = "Z_AXIS"
    rot.inputs["Angle"].default_value = math.radians(45)
    L.new(tc.outputs["Object"], rot.inputs["Vector"])
    chk = nt.nodes.new("ShaderNodeTexChecker")
    chk.inputs["Scale"].default_value = 2.4
    chk.inputs["Color1"].default_value = (0.92, 0.9, 0.86, 1)
    chk.inputs["Color2"].default_value = (0.62, 0.56, 0.48, 1)
    L.new(rot.outputs["Vector"], chk.inputs["Vector"])
    # the runner is |x| < 0.9 m, with darker borders at 0.9-1.05 m
    ab = nt.nodes.new("ShaderNodeMath")
    ab.operation = "ABSOLUTE"
    L.new(sep.outputs["X"], ab.inputs[0])
    in_run = nt.nodes.new("ShaderNodeMath")
    in_run.operation = "LESS_THAN"
    in_run.inputs[1].default_value = 0.9
    L.new(ab.outputs[0], in_run.inputs[0])
    in_band = nt.nodes.new("ShaderNodeMath")
    in_band.operation = "LESS_THAN"
    in_band.inputs[1].default_value = 1.05
    L.new(ab.outputs[0], in_band.inputs[0])
    mix_run = nt.nodes.new("ShaderNodeMix")
    mix_run.data_type = "RGBA"
    L.new(in_run.outputs[0], mix_run.inputs["Factor"])
    band = nt.nodes.new("ShaderNodeMix")
    band.data_type = "RGBA"
    L.new(in_band.outputs[0], band.inputs["Factor"])
    L.new(brick.outputs["Color"], sock(band.inputs, "A"))
    sock(band.inputs, "B").default_value = (0.35, 0.3, 0.26, 1)
    L.new(sock(band.outputs, "Result"), sock(mix_run.inputs, "A"))
    L.new(chk.outputs["Color"], sock(mix_run.inputs, "B"))
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.0
    noise.inputs["Detail"].default_value = 8.0
    ov = nt.nodes.new("ShaderNodeMix")
    ov.data_type = "RGBA"
    ov.blend_type = "OVERLAY"
    ov.inputs["Factor"].default_value = 0.12
    L.new(sock(mix_run.outputs, "Result"), sock(ov.inputs, "A"))
    L.new(noise.outputs["Color"], sock(ov.inputs, "B"))
    L.new(sock(ov.outputs, "Result"), b.inputs["Base Color"])
    # grout lines are rougher, so reflections break up at the tile edges
    L.new(brick.outputs["Fac"], b.inputs["Roughness"])
    return m


def shop(side, y, z, width, coll_parent):
    """One storefront on the wall at x = side * 7.4, facing the hall."""
    x = side * 7.4
    face = -side  # direction towards the hall
    white = M["white"]
    # pilasters and the frame above the window
    for dy in (-width / 2 + 0.12, width / 2 - 0.12):
        box("pil", (0.18, 0.12, 1.75), white, coll_parent, (x + face * 0.15, y + dy, z + 1.75), bevel=0.02)
    sign_col = RNG.choice(SIGNS)
    sign = box("sign", (0.08, width / 2 - 0.25, 0.28), principled("sign", sign_col, rough=0.35, emit=0.35),
               coll_parent, (x + face * 0.2, y, z + 3.05), bevel=0.02)
    # a simple light-coloured logo shape on the sign (no lettering)
    logo = RNG.choice(["dot", "bar", "dots"])
    lm = emission("logo", (1.0, 0.95, 0.85), 1.6)
    if logo == "dot":
        cylinder("logo", 0.17, 0.17, 0.02, lm, coll_parent, (x + face * 0.29, y - width * 0.25, z + 3.05),
                 rot=(0, math.radians(90), 0))
    elif logo == "bar":
        box("logo", (0.01, width * 0.22, 0.06), lm, coll_parent, (x + face * 0.29, y, z + 3.05))
    else:
        for k in range(3):
            cylinder("logo", 0.07, 0.07, 0.02, lm, coll_parent, (x + face * 0.29, y - 0.4 + k * 0.4, z + 3.05),
                     rot=(0, math.radians(90), 0))
    # bright shop interior seen through the window
    tint = RNG.choice(PASTELS)
    inside = principled("inside", tuple(0.75 + 0.25 * c for c in tint), rough=0.6, emit=0.9)
    box("back", (0.02, width / 2 - 0.3, 1.3), inside, coll_parent, (x + side * 0.4, y, z + 1.4))
    # shelves with goods
    shelf_m = M["white"]
    for k in range(3):
        sz = z + 0.6 + k * 0.75
        box("shelf", (0.12, width / 2 - 0.35, 0.02), shelf_m, coll_parent, (x + side * 0.25, y, sz))
        n = RNG.randint(4, 8)
        for i in range(n):
            gy = y - width / 2 + 0.55 + i * (width - 1.1) / max(1, n - 1)
            gc = RNG.choice(PASTELS + SIGNS)
            h = RNG.uniform(0.12, 0.3)
            box("good", (0.08, RNG.uniform(0.08, 0.16), h / 2), M_goods(gc), coll_parent,
                (x + side * 0.25, gy, sz + 0.02 + h / 2), bevel=0.01)
    # a mannequin-ish display or a stand in some windows
    if RNG.random() < 0.5:
        cylinder("stand", 0.25, 0.25, 0.5, M["white"], coll_parent, (x + face * 0.05, y + RNG.uniform(-0.8, 0.8), z + 0.25))
    # glass front (a faint reflective pane)
    glass = M["shopglass"]
    box("glass", (0.01, width / 2 - 0.3, 1.45), glass, coll_parent, (x + face * 0.05, y, z + 1.45))


_GOODS = {}


def M_goods(c):
    if c not in _GOODS:
        _GOODS[c] = principled("goods", c, rough=0.4, emit=0.15)
    return _GOODS[c]


def palm(loc, parent, height=4.5, fronds=11, seed=0):
    rng = random.Random(seed)
    trunk_m = M["trunk"]
    leaf_m = M["leaf"]
    root = empty("palm", loc, parent)
    # planter
    cylinder("pot", 0.65, 0.55, 0.7, M["white"], root, (0, 0, 0.35))
    cylinder("soil", 0.6, 0.6, 0.05, M["soil"], root, (0, 0, 0.68))
    for i in range(7):
        a = i / 7 * math.tau
        ellipsoid("bush", (0.22, 0.22, 0.16), M["bush"], root, (0.4 * math.cos(a), 0.4 * math.sin(a), 0.75))
    # trunk: stacked rings, slightly leaning
    n = 14
    lean = Vector((rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15), 0))
    top = Vector((0, 0, 0.7))
    for i in range(n):
        t = i / n
        p = Vector((0, 0, 0.7 + t * height)) + lean * t * t
        r = lerp(0.2, 0.13, t)
        cylinder("ring", r, r * 0.88, height / n * 1.05, trunk_m, root, p + Vector((0, 0, height / n / 2)), verts=24)
        top = p + Vector((0, 0, height / n))
    # fronds: long leaves fanning out and drooping (a bend modifier curls each one down)
    for i in range(fronds):
        a = i / fronds * math.tau + rng.uniform(-0.2, 0.2)
        piv = empty("fpiv", top, root)
        piv.rotation_euler = (0, 0, a)
        leaf = leaf_mesh(1.9 + rng.uniform(-0.3, 0.3), leaf_m)
        link(leaf, piv)
        leaf.rotation_euler = (math.radians(rng.uniform(-35, 5)), 0, 0)
    for i in range(5):  # a few young leaves pointing up
        a = i / 5 * math.tau
        piv = empty("fpiv", top, root)
        piv.rotation_euler = (0, 0, a)
        leaf = leaf_mesh(1.2, leaf_m)
        link(leaf, piv)
        leaf.rotation_euler = (math.radians(-60), 0, 0)
    return root


def leaf_mesh(length, mat):
    """A frond: a central rib with leaflets, built as one bent strip along +Y."""
    bm = bmesh.new()
    segs = 16
    prev = None
    for i in range(segs + 1):
        t = i / segs
        y = t * length
        w = 0.32 * math.sin(math.pi * min(1, t * 1.15)) + 0.02
        droop = -0.55 * (t ** 2) * length / 2
        row = [bm.verts.new((-w, y, droop + 0.03 * math.sin(t * 40))), bm.verts.new((0, y, droop + 0.04)),
               bm.verts.new((w, y, droop + 0.03 * math.sin(t * 40 + 1)))]
        if prev:
            bm.faces.new((prev[0], prev[1], row[1], row[0]))
            bm.faces.new((prev[1], prev[2], row[2], row[1]))
        prev = row
    me = bpy.data.meshes.new("leaf")
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    o = bpy.data.objects.new("leaf", me)
    o.data.materials.append(mat)
    return o


def leaf_material():
    """Green frond with leaflet slits cut out by a wave pattern across the leaf."""
    m = principled("leaf", (0.12, 0.45, 0.1), rough=0.5, spec=0.4)
    nt, b = nodes(m)
    b.inputs["Subsurface Weight"].default_value = 0.2
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs[0])
    # leaflet stripes run diagonally away from the rib
    absx = nt.nodes.new("ShaderNodeMath")
    absx.operation = "ABSOLUTE"
    nt.links.new(sep.outputs["X"], absx.inputs[0])
    add = nt.nodes.new("ShaderNodeMath")
    add.operation = "ADD"
    nt.links.new(sep.outputs["Y"], add.inputs[0])
    nt.links.new(absx.outputs[0], add.inputs[1])
    sine = nt.nodes.new("ShaderNodeMath")
    sine.operation = "SINE"
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = 60.0
    nt.links.new(add.outputs[0], mul.inputs[0])
    nt.links.new(mul.outputs[0], sine.inputs[0])
    gt = nt.nodes.new("ShaderNodeMath")
    gt.operation = "GREATER_THAN"
    gt.inputs[1].default_value = -0.55
    nt.links.new(sine.outputs[0], gt.inputs[0])
    rib = nt.nodes.new("ShaderNodeMath")
    rib.operation = "LESS_THAN"
    rib.inputs[1].default_value = 0.025
    nt.links.new(absx.outputs[0], rib.inputs[0])
    keep = nt.nodes.new("ShaderNodeMath")
    keep.operation = "MAXIMUM"
    nt.links.new(gt.outputs[0], keep.inputs[0])
    nt.links.new(rib.outputs[0], keep.inputs[1])
    nt.links.new(keep.outputs[0], b.inputs["Alpha"])
    return m


def build_mall():
    root = empty("mall")
    L = 64.0
    # floor
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=1.0)
    bmesh.ops.scale(bm, vec=(7.5, L / 2, 1), verts=bm.verts)
    fl = mesh_obj("floor", bm, [floor_mat()], root, smooth_shade=False)
    fl.location = (0, L / 2 - 6, 0)
    # side walls behind the shops
    for side in (-1, 1):
        box("wall", (0.1, L / 2, 6.0), M["wall"], root, (side * 7.6, L / 2 - 6, 6.0))
    # far end: a big bright entrance
    box("endwall", (7.5, 0.1, 6.0), M["wall"], root, (0, L - 6, 6.0))
    box("door", (2.6, 0.05, 2.0), emission("outside", (1.0, 0.98, 0.92), 3.0), root, (0, L - 6.12, 2.0))
    # back wall behind the camera (shows in reflections only)
    box("backwall", (7.5, 0.1, 6.0), M["wall"], root, (0, -6.5, 6.0))
    # upper level: a gallery slab on each side with a glass railing
    for side in (-1, 1):
        box("slab", (1.7, L / 2, 0.16), M["white"], root, (side * 5.7, L / 2 - 6, 4.45), bevel=0.03)
        box("rail", (0.03, L / 2, 0.03), M["chrome"], root, (side * 4.05, L / 2 - 6, 5.5))
        box("railglass", (0.01, L / 2, 0.45), M["railglass"], root, (side * 4.05, L / 2 - 6, 5.05))
        box("upceil", (1.7, L / 2, 0.08), M["white"], root, (side * 5.7, L / 2 - 6, 8.3))
        # downlights under the gallery
        for y in range(-2, int(L) - 8, 3):
            cylinder("dl", 0.12, 0.12, 0.02, emission("dl", (1, 0.95, 0.85), 6.0), root, (side * 5.6, y, 4.28))
    # columns along the hall, with bases and capitals
    for side in (-1, 1):
        for y in range(-2, int(L) - 8, 5):
            cylinder("col", 0.32, 0.32, 8.2, M["white"], root, (side * 3.4, y, 4.1), verts=48)
            cylinder("base", 0.45, 0.42, 0.35, M["white"], root, (side * 3.4, y, 0.175), verts=48)
            cylinder("cap", 0.38, 0.5, 0.35, M["white"], root, (side * 3.4, y, 8.0), verts=48)
    # glass barrel roof over the hall: a half cylinder of sky with white arches and long beams
    R = 3.6
    bm = bmesh.new()
    segs_a, segs_y = 32, 1
    rows = []
    for i in range(segs_a + 1):
        a = math.pi * i / segs_a
        rows.append([bm.verts.new((R * math.cos(a), y, 8.3 + R * math.sin(a))) for y in (-6, L - 6)])
    for i in range(segs_a):
        bm.faces.new((rows[i][0], rows[i][1], rows[i + 1][1], rows[i + 1][0]))
    mesh_obj("sky", bm, [emission("skyglass", (0.55, 0.75, 1.0), 1.1)], root, smooth_shade=True)
    arch_m = M["white"]
    for y in range(-6, int(L) - 6, 2):
        cu = bpy.data.curves.new("arch", "CURVE")
        cu.dimensions = "3D"
        cu.bevel_depth = 0.05
        sp = cu.splines.new("POLY")
        sp.points.add(24)
        for k, p in enumerate(sp.points):
            a = math.pi * k / 24
            p.co = ((R - 0.06) * math.cos(a), y, 8.3 + (R - 0.06) * math.sin(a), 1)
        o = bpy.data.objects.new("arch", cu)
        o.data.materials.append(arch_m)
        link(o, root)
    for k in range(1, 8):
        a = math.pi * k / 8
        box("beam", (0.035, L / 2, 0.035), arch_m, root, ((R - 0.1) * math.cos(a), L / 2 - 6, 8.3 + (R - 0.1) * math.sin(a)))
    box("eave", (3.7, L / 2, 0.1), M["white"], root, (0, L / 2 - 6, 8.25))  # thin frame at the roof's foot
    # shops on two levels
    for side in (-1, 1):
        for y in range(0, int(L) - 10, 5):
            shop(side, y + 1.5, 0.0, 4.6, root)
            shop(side, y + 1.5, 4.55, 4.6, root)
    # hanging banners from the roof (plain colours with a white circle, no text)
    for i, y in enumerate((9, 19, 31)):
        for side in (-1, 1):
            col = SIGNS[(i * 2 + (side > 0)) % len(SIGNS)]
            b = box("banner", (0.01, 0.42, 1.05), principled("banner", col, rough=0.6, emit=0.2), root,
                    (side * 2.7, y, 6.9))
            cylinder("bdot", 0.2, 0.2, 0.025, emission("bdot", (1, 1, 1), 1.5), root,
                     (side * 2.7 - side * 0.02, y, 6.75), rot=(0, math.radians(90), 0))
            box("bwire", (0.004, 0.004, 0.6), M["chrome"], root, (side * 2.7, y, 8.55))
    # palms in planters down the middle and beside columns
    for k, (x, y) in enumerate([(0, 9.0), (0, 21.5), (0, 34.0), (-2.1, 14.0), (2.1, 27.0)]):
        palm((x, y, 0), root, height=lerp(4.6, 5.4, (k % 3) / 2), seed=k)
    # benches and planters with round bushes along the runner
    for y, side in ((5.5, 1), (12.5, -1), (17.5, 1), (24.0, -1)):
        bx = side * 2.1
        box("bench", (0.25, 0.9, 0.04), M["wood"], root, (bx, y, 0.45), bevel=0.01)
        for dy in (-0.7, 0.7):
            box("leg", (0.2, 0.03, 0.22), M["chrome"], root, (bx, y + dy, 0.22))
    for y in (3.5, 15.5, 28.5):
        for side in (-1, 1):
            cylinder("planter", 0.35, 0.3, 0.55, M["white"], root, (side * 2.4, y, 0.275))
            ellipsoid("ball", (0.38, 0.38, 0.38), M["bush"], root, (side * 2.4, y, 0.85))
    return root


# ======================================================================= characters
class Char:
    """A simple cartoon kid: round white head with drawn-on eyes, a body, black stick limbs."""

    def __init__(self, name, loc, facing_deg, outfit, _unused=None, scale=1.0, face=True, ink=True):
        self.name = name
        self.scale = scale
        self.root = empty(name, loc)
        self.root.rotation_euler = (0, 0, math.radians(facing_deg))
        self.root.scale = (scale, scale, scale)
        self.base_yaw = math.radians(facing_deg)
        self.loc = Vector(loc)
        ink_w = 0.006 if ink else 0.0
        black = M["limb"]
        # legs and shoes (on the root)
        self.legs = []
        for s in (-1, 1):
            leg = stick(f"{name}_leg", [(s * 0.055, 0, 0.5), (s * 0.06, -0.005, 0.27), (s * 0.06, 0, 0.06)], 0.013,
                        black, self.root)
            self.legs.append(leg)
            ellipsoid(f"{name}_shoe", (0.04, 0.068, 0.032), M[outfit.get("shoes", "shoe")], self.root,
                      (s * 0.062, -0.025, 0.032), outline=ink_w * 0.7)
        # body pivot at the hips: sways and breathes
        self.body = empty(f"{name}_body", (0, 0, 0.5), self.root)
        cloth = outfit["mat"]
        if outfit["kind"] == "dress":
            dress = cylinder(f"{name}_dress", 0.21, 0.085, 0.46, cloth, self.body, (0, 0, 0.13), verts=64)
            dress.scale = (1, 0.8, 1)
            bev = dress.modifiers.new("bev", "BEVEL")
            bev.width = 0.02
            bev.segments = 3
            if ink_w:
                add_outline(dress, ink_w * 1.4)
            belt = cylinder(f"{name}_belt", 0.15, 0.15, 0.03, outfit["trim"], self.body, (0, 0, 0.2), verts=48)
            belt.scale = (1, 0.84, 1)
        else:
            shirt = box(f"{name}_shirt", (0.145, 0.105, 0.18), cloth, self.body, (0, 0, 0.17), smooth_shade=True)
            b = shirt.modifiers.new("bev", "BEVEL")
            b.width = 0.06
            b.segments = 4
            sub = shirt.modifiers.new("sub", "SUBSURF")
            sub.levels = sub.render_levels = 2
            if ink_w:
                add_outline(shirt, ink_w * 1.4)
            if outfit.get("tie"):  # collar points and a tie
                for s2 in (-1, 1):
                    cp = box(f"{name}_collar", (0.03, 0.006, 0.016), cloth, self.body, (s2 * 0.028, -0.1, 0.335))
                    cp.rotation_euler = (0.3, 0, -s2 * 0.6)
                ellipsoid(f"{name}_knot", (0.017, 0.01, 0.016), outfit["tie"], self.body, (0, -0.108, 0.322), seg=16)
                tie = box(f"{name}_tie", (0.021, 0.006, 0.075), outfit["tie"], self.body, (0, -0.11, 0.235),
                          smooth_shade=True)
                tb = tie.modifiers.new("bev", "BEVEL")
                tb.width = 0.006
            for k in range(4 if not outfit.get("tie") else 0):  # buttons down the front
                ellipsoid(f"{name}_btn", (0.012, 0.006, 0.012), M["button"], self.body, (0, -0.108, 0.3 - k * 0.075),
                          seg=16)
            box(f"{name}_pocket", (0.035, 0.004, 0.03), outfit["trim"], self.body, (0.075, -0.107, 0.27))
        # neck
        cylinder(f"{name}_neck", 0.013, 0.013, 0.06, black, self.body, (0, 0, 0.37), verts=12)
        # head pivot at the top of the neck: nods, tilts and turns
        self.head_piv = empty(f"{name}_headpiv", (0, 0, 0.38), self.body)
        self.R = 0.2
        self.head = ellipsoid(f"{name}_head", (self.R, self.R * 0.96, self.R), M["skin"], self.head_piv,
                              (0, 0, 0.19), seg=64, outline=ink_w * 1.3)
        self.hc = Vector((0, 0, 0))  # features are placed in the head's own space
        hair(self, ink_w)
        # arms (on the body pivot) and mitten hands
        self.arms, self.hands = [], []
        for s in (-1, 1):
            arm = stick(f"{name}_arm", [(s * 0.14, 0, 0.29), (s * 0.23, 0, 0.1), (s * 0.21, -0.02, -0.08)], 0.011,
                        black, self.body)
            self.arms.append(arm)
            hand = ellipsoid(f"{name}_hand", (0.026, 0.017, 0.038), black, self.body, seg=20)
            ellipsoid(f"{name}_thumb", (0.009, 0.009, 0.018), black, hand, (-s * 0.022, -0.006, 0.012), seg=12)
            self.hands.append(hand)
        self.face = None
        if face:
            self.build_face(ink_w)

    # ---------------------------------------------------------------- face
    def surf(self, az, el, r=None):
        r = self.R if r is None else r
        az, el = math.radians(az), math.radians(el)
        d = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el) * 0.96, math.sin(el)))
        return self.hc + d * r, d.normalized()

    def put(self, o, az, el, r=None, roll=0.0):
        p, d = self.surf(az, el, r)
        o.location = p
        q = (-d).to_track_quat("Y", "Z")
        if roll:
            q = q @ Quaternion((0, 1, 0), roll)
        o.rotation_mode = "QUATERNION"
        o.rotation_quaternion = q

    def build_face(self, ink_w):
        n = self.name
        self.face = {}
        f = self.face
        f["eyes"] = [ellipsoid(f"{n}_eye", (0.055, 0.018, 0.066), M["eyewhite"], self.head, seg=32,
                               outline=ink_w * 1.6 or 0.006) for _ in (0, 1)]
        f["pupils"] = [ellipsoid(f"{n}_pupil", (0.027, 0.01, 0.033), M["pupil"], self.head, seg=24) for _ in (0, 1)]
        f["shine"] = [ellipsoid(f"{n}_shine", (0.007, 0.004, 0.007), M["shine"], self.head, seg=12) for _ in (0, 1)]
        f["brows"] = [ellipsoid(f"{n}_brow", (0.036, 0.007, 0.008), M["pupil"], self.head, seg=16) for _ in (0, 1)]
        f["mouth"] = ellipsoid(f"{n}_mouth", (0.034, 0.012, 0.022), M["mouth"], self.head, seg=32,
                               outline=ink_w * 1.4 or 0.005)
        f["tongue"] = ellipsoid(f"{n}_tongue", (0.02, 0.008, 0.012), M["tongue"], self.head, seg=16)
        f["cheeks"] = [ellipsoid(f"{n}_cheek", (0.026, 0.004, 0.015), M["blush"], self.head, seg=16) for _ in (0, 1)]
        for k, s in enumerate((-1, 1)):
            self.put(f["cheeks"][k], s * 40, -12, self.R + 0.001)

    def pose_face(self, look_az, look_el, blink, emo, mouth_open):
        """look_*: degrees the pupils shift; blink 0..1 (1 = shut); emo: dict of expression values."""
        f = self.face
        if not f:
            return
        eye_open = max(0.06, (1 - blink) * emo["eye"])
        for k, s in enumerate((-1, 1)):
            az, el = s * 21, 6
            e = f["eyes"][k]
            self.put(e, az, el, self.R - 0.006)
            e.scale = (emo["eyew"], 1, eye_open)
            pz = 1.0 if eye_open > 0.3 else 0.0
            pa, pe = az + look_az * 0.5, el + look_el * 0.5 - (1 - eye_open) * 3
            p = f["pupils"][k]
            self.put(p, pa, pe, self.R + 0.006)
            p.scale = (emo["pupil"], 1, emo["pupil"] * min(1, eye_open * 1.4) * pz + 1e-4)
            sh = f["shine"][k]
            self.put(sh, pa - 2.2, pe + 2.8, self.R + 0.013)
            sh.scale = (pz, pz, pz)
            b = f["brows"][k]
            self.put(b, s * 21, 17 + emo["brow_up"] * 120 + (eye_open - 1) * 4, self.R + 0.004,
                     roll=-s * math.radians(emo["brow_tilt"]))
        mo = f["mouth"]
        self.put(mo, 0, -19 - mouth_open * 2.5, self.R - 0.002)
        o = max(0.0, min(1.0, mouth_open * 0.9 + emo["smile"] * 0.15))
        mo.scale = (emo["mouth_w"] * (1 - 0.15 * o), 1, 0.12 + o * 0.95)
        t = f["tongue"]
        self.put(t, 0, -21.5 - mouth_open * 3.0, self.R + 0.0)
        ts = 1.0 if o > 0.35 else 1e-4
        t.scale = (ts * (0.6 + o * 0.4), ts, ts * o)


def hair(c, ink_w):
    """Each style is a few shapes around the head: a cap behind the hairline plus extras."""
    style, (col, light) = c.hair_style, c.hair_colors
    h = c.head
    m = hair_mat(f"{c.name}_hair", col, light, h) if style != "curly" else curl_mat(f"{c.name}_hair", col, light)
    if style == "curly":
        # a cloud of curls over the top and back of the head
        rng = random.Random(len(c.name))
        ellipsoid(f"{c.name}_cap", (0.205, 0.2, 0.2), m, h, (0, 0.025, 0.035), seg=32)
        for i in range(80):
            while True:
                v = Vector((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1))).normalized()
                # keep the face clear: no curls in front below 32 degrees of elevation
                el = math.degrees(math.asin(v.z))
                if v.y > -0.25 or el > 32:
                    break
            r = rng.uniform(0.05, 0.065)
            ellipsoid(f"{c.name}_curl", (r, r, r * 0.9), m, h, tuple(v * (c.R + 0.022) + Vector((0, 0.01, 0.02))),
                      seg=16)
    elif style == "bun":
        ellipsoid(f"{c.name}_cap", (0.207, 0.2, 0.205), m, h, (0, 0.028, 0.028), seg=48, outline=ink_w)
        ellipsoid(f"{c.name}_bun", (0.085, 0.08, 0.08), m, h, (0.0, 0.1, 0.22), seg=32, outline=ink_w)
        sweep = ellipsoid(f"{c.name}_sweep", (0.13, 0.045, 0.07), m, h, seg=32, outline=ink_w)
        c.put(sweep, 28, 33, c.R + 0.012)
        sweep.rotation_quaternion = sweep.rotation_quaternion @ Quaternion((0, 1, 0), math.radians(-22))
    elif style == "long":
        ellipsoid(f"{c.name}_cap", (0.212, 0.205, 0.21), m, h, (0, 0.025, 0.03), seg=48, outline=ink_w)
        back = ellipsoid(f"{c.name}_back", (0.22, 0.08, 0.26), m, h, (0, 0.11, -0.12), seg=48, outline=ink_w)
        for s in (-1, 1):  # side curtains framing the face
            side = ellipsoid(f"{c.name}_side", (0.06, 0.12, 0.24), m, h, (s * 0.175, 0.02, -0.1), seg=32,
                             outline=ink_w)
            side.rotation_euler = (math.radians(8), 0, math.radians(-s * 8))
        bang = ellipsoid(f"{c.name}_bang", (0.15, 0.05, 0.075), m, h, seg=32, outline=ink_w)
        c.put(bang, -24, 34, c.R + 0.01)
        bang.rotation_quaternion = bang.rotation_quaternion @ Quaternion((0, 1, 0), math.radians(18))
    elif style == "short":
        ellipsoid(f"{c.name}_cap", (0.207, 0.203, 0.2), m, h, (0, 0.03, 0.045), seg=48, outline=ink_w)
        top = ellipsoid(f"{c.name}_top", (0.16, 0.11, 0.06), m, h, seg=32, outline=ink_w)
        c.put(top, -14, 50, c.R + 0.02)
        top.rotation_quaternion = top.rotation_quaternion @ Quaternion((0, 1, 0), math.radians(12))
        for s in (-1, 1):  # sideburns
            sb = ellipsoid(f"{c.name}_sb", (0.02, 0.05, 0.06), m, h, (s * 0.192, 0.035, -0.005), seg=16)
    elif style == "bald":
        pass


EMOTIONS = {
    # eye: open-ness, eyew: eye width, pupil: pupil size, brow_up: raise, brow_tilt: + = worried, - = cross,
    # smile: keeps the mouth a little open, mouth_w: mouth width
    "neutral": dict(eye=1.0, eyew=1.0, pupil=1.0, brow_up=0.0, brow_tilt=0.0, smile=0.0, mouth_w=1.0),
    "happy": dict(eye=0.78, eyew=1.02, pupil=1.0, brow_up=0.03, brow_tilt=-4.0, smile=0.55, mouth_w=1.15),
    "excited": dict(eye=1.12, eyew=1.05, pupil=1.05, brow_up=0.06, brow_tilt=-6.0, smile=0.7, mouth_w=1.25),
    "surprised": dict(eye=1.22, eyew=1.08, pupil=0.72, brow_up=0.09, brow_tilt=0.0, smile=0.25, mouth_w=0.75),
    "sad": dict(eye=0.82, eyew=0.98, pupil=1.0, brow_up=0.02, brow_tilt=18.0, smile=0.0, mouth_w=0.8),
    "thinking": dict(eye=0.85, eyew=1.0, pupil=0.95, brow_up=0.03, brow_tilt=9.0, smile=0.0, mouth_w=0.85),
}


def emo_at(track, f, ramp=7):
    """track: [(frame, emotion)], sorted. Blends into each new expression over `ramp` frames."""
    cur = EMOTIONS["neutral"]
    prev = cur
    start = -999
    for fr, e in track:
        if fr <= f:
            prev, cur, start = cur, EMOTIONS[e], fr
    t = smooth((f - start) / ramp)
    return {k: lerp(prev[k], cur[k], t) for k in cur}


# ======================================================================= world setup
def make_materials():
    global M
    M = {
        "white": principled("white", (0.86, 0.86, 0.84), rough=0.35, spec=0.4),
        "wall": principled("wall", (0.82, 0.8, 0.76), rough=0.7),
        "chrome": principled("chrome", (0.8, 0.8, 0.82), rough=0.15, spec=1.0),
        "wood": principled("wood", (0.45, 0.28, 0.14), rough=0.5),
        "trunk": principled("trunk", (0.38, 0.27, 0.16), rough=0.85),
        "soil": principled("soil", (0.15, 0.09, 0.05), rough=1.0),
        "bush": principled("bush", (0.1, 0.38, 0.08), rough=0.7),
        "leaf": leaf_material(),
        "skin": principled("skin", (0.92, 0.92, 0.92), rough=0.55, spec=0.25),
        "limb": principled("limb", (0.015, 0.015, 0.015), rough=0.4, spec=0.4),
        "eyewhite": principled("eyewhite", (0.97, 0.97, 0.97), rough=0.3, spec=0.3),
        "pupil": principled("pupil", (0.01, 0.01, 0.01), rough=0.15, spec=0.6),
        "shine": emission("shine", (1, 1, 1), 4.0),
        "mouth": principled("mouth", (0.1, 0.01, 0.015), rough=0.6),
        "tongue": principled("tongue", (0.85, 0.3, 0.35), rough=0.5),
        "blush": principled("blush", (1.0, 0.5, 0.55), rough=0.7),
        "button": principled("button", (0.95, 0.95, 0.92), rough=0.3),
        "shoe": principled("shoe", (0.08, 0.06, 0.05), rough=0.35, spec=0.6),
        "shoe_pink": principled("shoe_pink", (0.85, 0.35, 0.45), rough=0.4, spec=0.5),
    }
    glass = bpy.data.materials.new("shopglass")
    glass.use_nodes = True
    nt = glass.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    gl = nt.nodes.new("ShaderNodeBsdfGlossy")
    gl.inputs["Roughness"].default_value = 0.02
    mix = nt.nodes.new("ShaderNodeMixShader")
    fr = nt.nodes.new("ShaderNodeFresnel")
    fr.inputs["IOR"].default_value = 1.5
    nt.links.new(fr.outputs[0], mix.inputs[0])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(gl.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs[0])
    M["shopglass"] = glass
    rg = glass.copy()
    rg.name = "railglass"
    rg.node_tree.nodes["Transparent BSDF"].inputs[0].default_value = (0.85, 0.95, 0.95, 1)
    M["railglass"] = rg


def setup_render(samples, scale, threads):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    cy = sc.cycles
    cy.device = "CPU"
    cy.samples = samples
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.05
    cy.use_denoising = True
    try:
        cy.denoiser = "OPENIMAGEDENOISE"
    except TypeError:
        pass
    cy.max_bounces = 6
    cy.diffuse_bounces = 2
    cy.glossy_bounces = 2
    cy.transmission_bounces = 2
    cy.transparent_max_bounces = 12
    cy.caustics_reflective = False
    cy.caustics_refractive = False
    cy.blur_glossy = 1.0
    cy.sample_clamp_indirect = 6.0
    sc.render.use_persistent_data = True
    if threads:
        sc.render.threads_mode = "FIXED"
        sc.render.threads = threads
    sc.render.resolution_x = 1920
    sc.render.resolution_y = 1080
    sc.render.resolution_percentage = scale
    sc.render.film_transparent = False
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Punchy"
    sc.view_settings.exposure = 0.0
    sc.render.fps = FPS


def setup_lights():
    w = bpy.data.worlds.new("world")
    bpy.context.scene.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.75, 0.85, 1.0, 1)
    bg.inputs["Strength"].default_value = 0.2
    # skylight through the glass roof
    sky = bpy.data.lights.new("roof", "AREA")
    sky.shape = "RECTANGLE"
    sky.size, sky.size_y = 6.0, 60.0
    sky.energy = 1800
    sky.color = (0.92, 0.96, 1.0)
    o = bpy.data.objects.new("roof", sky)
    o.location = (0, 24, 8.1)
    link(o)
    # sun for soft shadows under the characters
    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy = 1.6
    sun.angle = math.radians(12)
    sun.color = (1.0, 0.96, 0.88)
    o = bpy.data.objects.new("sun", sun)
    o.rotation_euler = (math.radians(28), math.radians(-14), math.radians(20))
    link(o)
    # soft key light from the camera side, so the faces read clean and white
    key = bpy.data.lights.new("key", "AREA")
    key.size = 2.5
    key.energy = 90
    key.color = (1.0, 0.97, 0.92)
    o = bpy.data.objects.new("key", key)
    o.location = (0.8, -3.2, 2.4)
    o.rotation_euler = Vector((0, 3.2, -1.4)).to_track_quat("-Z", "Y").to_euler()
    link(o)
    # gallery downlight wash on the shopfronts
    for side in (-1, 1):
        li = bpy.data.lights.new("gal", "AREA")
        li.shape = "RECTANGLE"
        li.size, li.size_y = 1.5, 50
        li.energy = 700
        li.color = (1.0, 0.93, 0.82)
        o = bpy.data.objects.new("gal", li)
        o.location = (side * 5.6, 20, 4.2)
        link(o)


# ======================================================================= the episode
def load_timeline(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def blink_curve(f, seed):
    """Blinks every 2.5-4.5 s, each 5 frames long."""
    rng = random.Random(seed)
    t = rng.randint(10, 40)
    while t < f + 6:
        if 0 <= f - t < 5:
            return (0.55, 1.0, 1.0, 0.7, 0.25)[f - t]
        t += rng.randint(62, 112)
    return 0.0


class Episode:
    def __init__(self, tl):
        self.tl = tl
        self.fps = tl.get("fps", FPS)
        self.frames = tl["frames"]
        self.lines = tl["lines"]
        self.mouth = tl["mouth"]
        cast = tl["cast"]
        self.cast = {}
        for i, (key, c) in enumerate(cast.items()):
            outfit = dict(c["outfit"])
            outfit["mat"] = fabric(f"{key}_cloth", tuple(outfit["color"]))
            outfit["trim"] = principled(f"{key}_trim", tuple(outfit.get("trim_color", (0.3, 0.2, 0.1))), rough=0.6)
            if outfit.get("tie_color"):
                outfit["tie"] = principled(f"{key}_tie", tuple(outfit["tie_color"]), rough=0.45, spec=0.4)
            ch = Char.__new__(Char)
            ch.hair_style = c["hair"]["style"]
            ch.hair_colors = (tuple(c["hair"]["color"]), tuple(c["hair"]["light"]))
            Char.__init__(ch, key, tuple(c["pos"]), c["facing"], outfit, None, scale=c.get("scale", 1.0))
            ch.side = 1 if c["pos"][0] > 0 else -1
            ch.seed = i * 17 + 3
            self.cast[key] = ch
        # expression tracks: the speaker takes the line's emotion; the listener its reaction
        self.emo = {k: [(0, self.tl.get("start_emotion", {}).get(k, "neutral"))] for k in self.cast}
        for ln in self.lines:
            self.emo[ln["who"]].append((ln["start"] - 3, ln.get("emotion", "neutral")))
            if ln.get("react"):
                for k in self.cast:
                    if k != ln["who"]:
                        self.emo[k].append((ln["start"] + 8, ln["react"]))
        if self.tl.get("end_emotion") and self.lines:
            for k in self.cast:
                self.emo[k].append((self.lines[-1]["end"] + 4, self.tl["end_emotion"]))
        for k in self.emo:
            self.emo[k].sort()

    def speaking(self, who, f):
        """0..1 'in a line' amount for gestures (eases in and out), and the line itself."""
        for i, ln in enumerate(self.lines):
            if ln["who"] == who and ln["start"] - 8 <= f <= ln["end"] + 10:
                a = smooth((f - ln["start"] + 8) / 10) * smooth((ln["end"] + 10 - f) / 12)
                return a, i, ln
        return 0.0, -1, None

    def pose(self, f):
        t = f / self.fps
        keys = list(self.cast)
        for k, c in self.cast.items():
            other = self.cast[keys[1] if k == keys[0] else keys[0]]
            talk, li, ln = self.speaking(k, f)
            m = self.mouth[k][f] if f < len(self.mouth[k]) else 0.0
            emo = emo_at(self.emo[k], f)
            excite = 1.0 if ln and ln.get("emotion") in ("excited", "surprised") else 0.0
            # body: breathing, a small sway while talking, a little bounce on excited lines
            ph = c.seed
            c.body.location.z = 0.5 + 0.004 * math.sin(t * 2.2 + ph) + talk * excite * 0.012 * abs(math.sin(t * 7))
            c.body.rotation_euler = (math.radians(talk * 2.5 * math.sin(t * 2.1 + ph)), 0,
                                     math.radians(talk * 4 * math.sin(t * 1.7 + ph)))
            # head: turn towards the other kid, nod with speech, tilt when listening
            to_other = (other.loc - c.loc)
            want = -math.atan2(-to_other.x, to_other.y)
            turn = (want - c.base_yaw)
            shot = [s for s in self.tl.get("shots", []) if s["start"] <= f][-1:] or [{}]
            in_close = shot[0].get("kind") == "close" and shot[0].get("who") == k
            look_cam = (bool(ln and ln.get("look_camera")) and talk > 0.5) or (in_close and f > shot[0]["start"] + 12)
            head_turn = turn * (0.35 if not look_cam else -0.1)
            nod = talk * (math.radians(5) * math.sin(t * 6.5 + ph) * min(1, m * 2 + 0.3))
            tilt = math.radians(5) * math.sin(t * 0.9 + ph) + (1 - talk) * math.radians(4) * c.side
            c.head_piv.rotation_euler = (nod - math.radians(emo["brow_tilt"] * 0.12), tilt, head_turn)
            # arms: hang at rest; the speaker raises the arm on the camera side and moves it with the words
            for s_i, s in enumerate((-1, 1)):
                rest_el = (s * 0.23, 0.0, 0.1)
                rest_wr = (s * 0.215 + 0.01 * math.sin(t * 1.3 + s), -0.02, -0.08)
                g_side = -c.side  # the arm nearer the middle of the frame
                lift = talk * (1.0 if s == g_side else 0.35 * excite)
                if ln is not None and li % 2 == 1 and s == g_side:
                    lift *= 0.85
                wob = 0.03 * math.sin(t * 9 + s) * min(1, m * 1.5)
                g_el = (s * 0.25, -0.05, 0.06)
                g_wr = (s * (0.17 - 0.04 * excite), -0.16, 0.16 + 0.1 * excite + wob)
                el = vlerp(rest_el, g_el, lift)
                wr = vlerp(rest_wr, g_wr, lift)
                sh = Vector((s * 0.14, 0, 0.29))
                set_stick(c.arms[s_i], [sh, el, wr])
                h = c.hands[s_i]
                d = (wr - el).normalized()
                h.location = wr + d * 0.03
                h.rotation_mode = "QUATERNION"
                h.rotation_quaternion = d.to_track_quat("Z", "Y")
            # face: eyes on the other kid (or on the camera for asides), blinks, expression, lip sync
            look_az = 0.0 if look_cam else max(-14, min(14, -math.degrees(head_turn) * 0.0 + c.side * -12))
            blink = blink_curve(f, c.seed)
            c.pose_face(look_az, -7.0, blink, emo, m)
        for b in getattr(self, "extras", []):
            b.animate(t)


class Walker:
    """A distant shopper: same build, simpler face, drifting slowly along the hall."""

    def __init__(self, i, rng):
        col = rng.choice(PASTELS + SIGNS)
        outfit = {"kind": rng.choice(["dress", "shirt"]), "mat": principled(f"w{i}", col, rough=0.7),
                  "trim": principled(f"wt{i}", (0.2, 0.15, 0.1)), "shoes": "shoe"}
        self.x = rng.choice([-1, 1]) * rng.uniform(1.0, 2.8)
        self.y0 = rng.uniform(9, 34)
        self.speed = rng.choice([-1, 1]) * rng.uniform(0.25, 0.5)
        ch = Char.__new__(Char)
        ch.hair_style = rng.choice(["curly", "bun", "long", "bald"])
        hc = rng.choice([(0.03, 0.02, 0.015), (0.2, 0.1, 0.04), (0.45, 0.28, 0.1)])
        ch.hair_colors = (hc, tuple(min(1, v * 2.5 + 0.05) for v in hc))
        Char.__init__(ch, f"walker{i}", (self.x, self.y0, 0), 180 if self.speed > 0 else 0, outfit, None,
                      scale=rng.uniform(1.0, 1.35), face=False, ink=False)
        self.c = ch
        self.ph = rng.uniform(0, 6)

    def animate(self, t):
        c = self.c
        y = self.y0 + self.speed * t
        c.root.location = (self.x, y, 0.012 * abs(math.sin(t * 6 + self.ph)))
        sw = 0.08 * math.sin(t * 6 + self.ph)
        for s_i, s in enumerate((-1, 1)):
            set_stick(c.legs[s_i], [(s * 0.055, 0, 0.5), (s * 0.06, -sw * s, 0.27), (s * 0.06, -sw * s * 1.6, 0.06)])
            wr = Vector((s * 0.21, sw * s * 1.5, -0.08))
            set_stick(c.arms[s_i], [(s * 0.14, 0, 0.29), (s * 0.23, sw * s * 0.6, 0.1), wr])
            c.hands[s_i].location = wr + Vector((0, 0, -0.03))


# ======================================================================= cameras
def camera_for(ep, f):
    """16:9 framing. wide: both hosts knees-up with the mall around them; two: tighter two-shot;
    close: a slow push-in to the speaker, placed off-centre so the mall shows beside them."""
    shots = ep.tl.get("shots", [{"start": 0, "kind": "wide"}])
    cur = shots[0]
    for s in shots:
        if s["start"] <= f:
            cur = s
    hosts = list(ep.cast.values())
    S = hosts[0].scale
    mid = (hosts[0].loc + hosts[1].loc) / 2
    eye = 1.1 * S
    drift = (f - cur["start"]) / ep.fps
    if cur["kind"] in ("wide", "two"):
        if cur["kind"] == "wide":
            loc, aim, lens = Vector((mid.x, -3.3, eye + 0.05)), Vector((mid.x, 2.0, 0.78 * S)), 30.0
        else:
            loc, aim, lens = Vector((mid.x + 0.25, -2.7, eye + 0.05)), Vector((mid.x, 2.0, 0.92 * S)), 34.0
        # a slow sideways drift keeps the shot alive
        return loc + Vector((0.05 * math.sin(drift * 0.35), 0.018 * drift, 0)), aim, lens
    who = ep.cast[cur["who"]]
    head = who.loc + Vector((0, 0, 1.06 * S))
    k = smooth((f - cur["start"]) / (ep.fps * cur.get("push", 1.2)))
    w_loc, w_aim, w_lens = Vector((mid.x, -3.3, eye + 0.05)), Vector((mid.x, 2.0, 0.78 * S)), 30.0
    c_loc = Vector((lerp(mid.x, head.x, 0.55) - who.side * 0.15, -2.45, head.z + 0.02))
    c_aim = head + Vector((-who.side * 0.36, 1.5, -0.1))
    return w_loc.lerp(c_loc, k), w_aim.lerp(c_aim, k), lerp(w_lens, 40.0, k)


def make_camera():
    cam = bpy.data.cameras.new("cam")
    cam.sensor_fit = "HORIZONTAL"
    cam.sensor_width = 36.0
    cam.dof.use_dof = True
    cam.dof.aperture_fstop = 4.0
    o = bpy.data.objects.new("cam", cam)
    link(o)
    bpy.context.scene.camera = o
    return o


def place_camera(cam, ep, f):
    loc, aim, lens = camera_for(ep, f)
    cam.location = loc
    cam.rotation_euler = (aim - loc).to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = lens
    hosts = list(ep.cast.values())
    S = hosts[0].scale
    cam.data.dof.focus_distance = max(0.5, ((hosts[0].loc + hosts[1].loc) / 2 + Vector((0, 0, 1.0 * S)) - loc).length)


# ======================================================================= hosts
CAST = {
    "A": {"pos": [-0.5, 0, 0], "facing": 22, "scale": 1.32,
          "hair": {"style": "short", "color": [0.05, 0.03, 0.015], "light": [0.14, 0.09, 0.05]},
          "outfit": {"kind": "shirt", "color": [0.55, 0.68, 0.86], "trim_color": [0.3, 0.4, 0.6], "shoes": "shoe",
                     "tie_color": [0.45, 0.04, 0.06]}},
    "B": {"pos": [0.5, 0, 0], "facing": -22, "scale": 1.32,
          "hair": {"style": "bun", "color": [0.2, 0.08, 0.03], "light": [0.42, 0.2, 0.08]},
          "outfit": {"kind": "dress", "color": [0.1, 0.36, 0.42], "trim_color": [0.75, 0.6, 0.3], "shoes": "shoe"}},
}


# ======================================================================= main
def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeline", required=True)
    ap.add_argument("--out", default="out/econ/frames")
    ap.add_argument("--shard", default="0/1", help="k/n: render every n-th frame starting at k")
    ap.add_argument("--still", type=int, nargs="*", help="render only these frames")
    ap.add_argument("--frames-file", help="JSON list of frames to render")
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--scale", type=int, default=100, help="resolution percent of 1920x1080")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--blend", help="also save the built scene as a .blend file")
    a = ap.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    tl = load_timeline(a.timeline)
    tl["cast"] = {k: dict(CAST[k], **tl.get("cast", {}).get(k, {})) for k in CAST}
    make_materials()
    setup_render(a.samples, a.scale, a.threads)
    setup_lights()
    build_mall()
    ep = Episode(tl)
    rng = random.Random(5)
    ep.extras = [Walker(i, rng) for i in range(9)]
    cam = make_camera()
    if a.blend:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.blend))

    if a.still:
        frames = a.still
    elif a.frames_file:
        with open(a.frames_file) as fh:
            frames = json.load(fh)
    else:
        k, n = (int(v) for v in a.shard.split("/"))
        frames = list(range(k, ep.frames, n))
    os.makedirs(a.out, exist_ok=True)
    sc = bpy.context.scene
    import time
    for f in frames:
        t0 = time.time()
        sc.frame_set(f)
        ep.pose(f)
        place_camera(cam, ep, f)
        bpy.context.view_layer.update()
        sc.render.filepath = os.path.abspath(os.path.join(a.out, f"f{f:04d}.png"))
        bpy.ops.render.render(write_still=True)
        print(f"frame {f} done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
