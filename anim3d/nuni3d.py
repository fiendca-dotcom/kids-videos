"""Nuni 3D - a free, code-only 3D animation test for the Nuni & Friends channel.

Builds Nuni (the teal baby owl), two original friends (Pip the lavender bunny and Bo the bear cub) and a
sunny park entirely from Blender primitives, animates a short vertical clip and renders it with Cycles on
the CPU. No AI video service, no paid API, no on-screen text.

Story (10 s, two shots): Bo waves hello, Pip hops in pushing a ball, Pip taps it to Nuni, Nuni bumps it
up to Bo, Bo catches it and all three jump for joy.

    pip install bpy==5.3.1            # Blender as a Python module (needs Python 3.13)
    python anim3d/nuni3d.py --out out/nuni3d --start 1 --end 250 --samples 24
    python anim3d/nuni3d.py --out out/nuni3d --still 60 180 --scale 25   # a few frames, for a quick look

Frames are written as PNG; anim3d/assemble.py joins them into an MP4 with music.
"""
import argparse
import math
import os
import random
import sys

import bpy
from mathutils import Vector

FPS = 25
CLIP_FRAMES = 250  # 10 s
CUT = 126          # camera cut between shot 1 and shot 2

# colours are linear (Blender), so they look darker here than on screen
TEAL = (0.07, 0.40, 0.48)
TEAL_DARK = (0.02, 0.15, 0.20)
CREAM = (0.90, 0.76, 0.56)
ORANGE = (1.0, 0.33, 0.02)
BROWN = (0.36, 0.18, 0.06)


# ----------------------------------------------------------------- helpers
def mat(name, color, rough=0.55, sheen=0.0, sss=0.0, emit=0.0, spec=0.4, coat=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Specular IOR Level"].default_value = spec
    if sheen:
        b.inputs["Sheen Weight"].default_value = sheen
        b.inputs["Sheen Roughness"].default_value = 0.35
        b.inputs["Sheen Tint"].default_value = (1, 1, 1, 1)
    if sss:
        b.inputs["Subsurface Weight"].default_value = sss
        b.inputs["Subsurface Radius"].default_value = (0.3, 0.2, 0.15)
        b.inputs["Subsurface Scale"].default_value = 0.05
    if coat:
        b.inputs["Coat Weight"].default_value = coat
        b.inputs["Coat Roughness"].default_value = 0.05
    if emit:
        b.inputs["Emission Color"].default_value = (*color, 1)
        b.inputs["Emission Strength"].default_value = emit
    return m


def fluffy(name, color, scale=60.0, strength=0.25):
    """Soft plush look: sheen + a fine noise bump, like a felt toy."""
    m = mat(name, color, rough=0.75, sheen=0.9, sss=0.15, spec=0.25)
    nt = m.node_tree
    tex = nt.nodes.new("ShaderNodeTexNoise")
    tex.inputs["Scale"].default_value = scale
    tex.inputs["Detail"].default_value = 6
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = strength
    bump.inputs["Distance"].default_value = 0.02
    nt.links.new(tex.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], nt.nodes["Principled BSDF"].inputs["Normal"])
    return m


def ball(name, loc, scale, material, parent=None, seg=48, subsurf=1):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=seg, ring_count=seg // 2, location=loc)
    o = bpy.context.object
    o.name = name
    o.scale = scale
    bpy.ops.object.shade_smooth()
    if subsurf:
        mod = o.modifiers.new("s", "SUBSURF")
        mod.levels = mod.render_levels = subsurf
    o.data.materials.append(material)
    if parent:
        keep(o, parent)
    return o


def cone(name, loc, r1, r2, depth, material, rot=(0, 0, 0), parent=None):
    bpy.ops.mesh.primitive_cone_add(vertices=48, radius1=r1, radius2=r2, depth=depth, location=loc, rotation=rot)
    o = bpy.context.object
    o.name = name
    bpy.ops.object.shade_smooth()
    mod = o.modifiers.new("s", "SUBSURF")
    mod.levels = mod.render_levels = 2
    o.data.materials.append(material)
    if parent:
        keep(o, parent)
    return o


def empty(name, loc, parent=None):
    o = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(o)
    o.location = loc
    if parent:
        keep(o, parent)
    return o


def keep(child, parent):
    """Parent without moving the child."""
    bpy.context.view_layer.update()  # matrix_world is stale right after setting .location
    mw = child.matrix_world.copy()
    child.parent = parent
    child.matrix_world = mw


def key(o, frame, **props):
    for k, v in props.items():
        setattr(o, k, v)
        o.keyframe_insert(k, frame=frame)


def fcurves(o):
    curves = []
    if o.animation_data and o.animation_data.action:
        act = o.animation_data.action
        for layer in getattr(act, "layers", []):  # Blender 4.4+ layered actions
            for strip in layer.strips:
                for bag in strip.channelbags:
                    curves += list(bag.fcurves)
        curves += list(getattr(act, "fcurves", []) or [])
    return curves


def smooth_all(o):
    for fc in fcurves(o):
        for kp in fc.keyframe_points:
            kp.interpolation = "BEZIER"
            kp.easing = "AUTO"


# ----------------------------------------------------------------- Nuni
def build_nuni():
    body_m = fluffy("nuni_teal", TEAL, scale=90, strength=0.18)
    belly_m = fluffy("nuni_cream", CREAM, scale=110, strength=0.15)
    beak_m = mat("beak", ORANGE, rough=0.35, sss=0.2, coat=0.3)
    iris_m = mat("iris", (0.55, 0.30, 0.10), rough=0.2, coat=1.0)
    pupil_m = mat("pupil", (0.01, 0.01, 0.01), rough=0.1, coat=1.0)
    white_m = mat("eyewhite", (0.97, 0.97, 0.95), rough=0.15, coat=1.0)
    shine_m = mat("shine", (1, 1, 1), emit=6.0)
    cheek_m = mat("cheek", (1.0, 0.55, 0.55), rough=0.8)

    root = empty("nuni", (0, 0, 0))           # moves around the world
    hop = empty("nuni_hop", (0, 0, 0), root)  # squash / stretch / hop height
    ball("body", (0, 0, 0.78), (0.78, 0.70, 0.80), body_m, hop)
    ball("belly", (0, -0.30, 0.70), (0.58, 0.42, 0.62), belly_m, hop)
    for s in (-1, 1):  # feet
        ball(f"foot{s}", (0.26 * s, -0.25, 0.06), (0.17, 0.24, 0.08), beak_m, hop)
        for t in (-1, 0, 1):
            ball(f"toe{s}{t}", (0.26 * s + 0.09 * t, -0.45, 0.06), (0.06, 0.09, 0.055), beak_m, hop, seg=24)

    head = empty("nuni_head", (0, 0, 1.45), hop)
    ball("head", (0, 0, 1.75), (0.92, 0.82, 0.78), body_m, head)
    ball("face", (0, -0.40, 1.72), (0.80, 0.45, 0.62), belly_m, head)
    eyes = []
    for s in (-1, 1):
        ex = 0.33 * s
        eye = empty(f"eye{s}", (ex, -0.80, 1.86), head)  # blink = squash this on z
        ball(f"eyewhite{s}", (ex, -0.74, 1.86), (0.32, 0.20, 0.34), white_m, eye)
        ball(f"iris{s}", (ex, -0.88, 1.85), (0.25, 0.09, 0.27), iris_m, eye)
        ball(f"pupil{s}", (ex, -0.945, 1.85), (0.16, 0.05, 0.18), pupil_m, eye)
        ball(f"shine{s}", (ex + 0.07, -1.0, 1.95), (0.055, 0.02, 0.055), shine_m, eye, seg=16, subsurf=0)
        ball(f"shine2{s}", (ex - 0.07, -1.0, 1.77), (0.028, 0.01, 0.028), shine_m, eye, seg=16, subsurf=0)
        eyes.append(eye)
        ball(f"cheek{s}", (0.56 * s, -0.66, 1.56), (0.13, 0.04, 0.08), cheek_m, head, seg=24)
        cone(f"tuft{s}", (0.62 * s, 0.0, 2.45), 0.22, 0.02, 0.45, body_m, rot=(0, -0.5 * s, 0), parent=head)
        brow = ball(f"brow{s}", (ex + 0.02 * s, -0.82, 2.25), (0.13, 0.03, 0.03), mat(f"brow{s}", TEAL_DARK, rough=0.8), head, seg=24)
        brow.rotation_euler = (0, -0.2 * s, 0)  # outer end up: a happy face
    cone("beak", (0, -0.92, 1.62), 0.11, 0.0, 0.28, beak_m, rot=(math.radians(100), 0, 0), parent=head)

    wings = []
    for s in (-1, 1):
        sh = empty(f"shoulder{s}", (0.62 * s, -0.05, 1.12), hop)
        w = ball(f"wing{s}", (0.78 * s, -0.05, 0.78), (0.20, 0.36, 0.48), body_m, sh)
        w.rotation_euler = (0, 0.25 * s, 0)
        for k in range(3):  # feather tips
            ball(f"feather{s}{k}", (0.82 * s, -0.20 + 0.14 * k, 0.38), (0.10, 0.10, 0.16), body_m, sh, seg=24)
        wings.append(sh)
    return root, hop, head, wings, eyes


# ----------------------------------------------------------------- world
def build_world(rng):
    world = bpy.data.worlds.new("sky")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes["Background"]
    sky = nt.nodes.new("ShaderNodeTexSky")
    try:
        sky.sky_type = "MULTIPLE_SCATTERING"
    except TypeError:
        sky.sky_type = "NISHITA"
    sky.sun_elevation = math.radians(38)
    sky.sun_rotation = math.radians(210)
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 0.25

    bpy.ops.object.light_add(type="SUN", location=(0, 0, 10), rotation=(math.radians(50), 0, math.radians(30)))
    sun = bpy.context.object
    sun.data.energy = 4.0
    sun.data.angle = math.radians(6)
    sun.data.color = (1.0, 0.95, 0.85)

    grass = fluffy("grass", (0.05, 0.30, 0.02), scale=300, strength=0.5)
    grass.node_tree.nodes["Principled BSDF"].inputs["Sheen Weight"].default_value = 0.4
    nt = grass.node_tree  # patchy light and dark greens, like a mown lawn
    patch = nt.nodes.new("ShaderNodeTexNoise")
    patch.inputs["Scale"].default_value = 1.2
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.03, 0.22, 0.015, 1)
    ramp.color_ramp.elements[1].color = (0.10, 0.38, 0.03, 1)
    nt.links.new(patch.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
    bpy.ops.mesh.primitive_plane_add(size=600, location=(0, 10, 0))
    g = bpy.context.object
    g.data.materials.append(grass)

    # little path
    bpy.ops.mesh.primitive_plane_add(size=1, location=(-2.6, 6, 0.005))
    p = bpy.context.object
    p.scale = (1.4, 14, 1)
    p.data.materials.append(mat("path", (0.60, 0.42, 0.22), rough=0.9))

    # fence at the back
    fence_m = mat("fence", (0.96, 0.96, 0.98), rough=0.5, coat=0.2)
    for i in range(-14, 15):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(i * 0.55, 7.5, 0.55))
        o = bpy.context.object
        o.scale = (0.16, 0.08, 1.1)
        o.data.materials.append(fence_m)
        bev = o.modifiers.new("b", "BEVEL")
        bev.width, bev.segments = 0.03, 3
    for z in (0.35, 0.8):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 7.45, z))
        o = bpy.context.object
        o.scale = (16, 0.06, 0.1)
        o.data.materials.append(fence_m)

    # round trees and bushes
    leaf = [fluffy(f"leaf{k}", c, scale=40, strength=0.6) for k, c in
            enumerate([(0.04, 0.25, 0.02), (0.08, 0.33, 0.03), (0.03, 0.18, 0.02)])]
    trunk_m = mat("trunk", (0.16, 0.07, 0.03), rough=0.8)
    for x, y, s in [(-5.5, 11, 1.4), (4.8, 12, 1.6), (9, 16, 1.8), (-10, 17, 1.7), (1.5, 18, 1.5)]:
        bpy.ops.mesh.primitive_cylinder_add(radius=0.25 * s, depth=3 * s, location=(x, y, 1.5 * s))
        bpy.context.object.data.materials.append(trunk_m)
        for k in range(7):
            ball("crown", (x + rng.uniform(-1, 1) * s, y + rng.uniform(-0.7, 0.7) * s, 3.4 * s + rng.uniform(-0.6, 0.9) * s),
                 (rng.uniform(1.0, 1.4) * s,) * 3, rng.choice(leaf), seg=24)
    for x, y in [(-3.8, 6.6), (3.2, 6.8), (6.5, 7), (-7, 7.2), (0.2, 7.0)]:
        for k in range(3):
            ball("bush", (x + rng.uniform(-0.5, 0.5), y + rng.uniform(-0.2, 0.2), 0.35), (0.6, 0.5, 0.5), rng.choice(leaf), seg=24)

    # flowers in the grass
    petal_cols = [(1.0, 0.35, 0.45), (1.0, 0.85, 0.2), (0.75, 0.45, 1.0), (1, 1, 1)]
    pm = [mat(f"petal{k}", c, rough=0.5, sss=0.3) for k, c in enumerate(petal_cols)]
    for k in range(70):
        x, y = rng.uniform(-6, 6), rng.uniform(-1, 7)
        if abs(x) < 1.6 and y < 2.5:
            continue
        ball("flower", (x, y, 0.07), (0.07, 0.07, 0.05), rng.choice(pm), seg=12, subsurf=0)

    # a red-and-yellow toy ball
    bm = mat("toyball", (0.95, 0.12, 0.12), rough=0.25, coat=0.8)
    toy = ball("toy", (5.0, 0.2, 0.35), (0.35, 0.35, 0.35), bm)
    bpy.ops.mesh.primitive_torus_add(major_radius=0.35, minor_radius=0.05, location=toy.location)
    stripe = bpy.context.object
    stripe.data.materials.append(mat("stripe", (1.0, 0.85, 0.15), rough=0.3, coat=0.8))
    keep(stripe, toy)
    return toy




# ----------------------------------------------------------------- friends
def make_eyes(prefix, parent, ex, y, z, k, iris_col):
    """Two big glossy cartoon eyes. k scales them against Nuni's. Returns the blink empties."""
    white_m = mat(f"{prefix}_white", (0.97, 0.97, 0.95), rough=0.15, coat=1.0)
    iris_m = mat(f"{prefix}_iris", iris_col, rough=0.2, coat=1.0)
    pupil_m = mat(f"{prefix}_pupil", (0.01, 0.01, 0.01), rough=0.1, coat=1.0)
    shine_m = mat(f"{prefix}_shine", (1, 1, 1), emit=6.0)
    eyes = []
    for s in (-1, 1):
        x = ex * s
        eye = empty(f"{prefix}_eye{s}", (x, y - 0.06 * k, z), parent)
        ball(f"{prefix}_ew{s}", (x, y, z), (0.32 * k, 0.20 * k, 0.34 * k), white_m, eye)
        ball(f"{prefix}_ir{s}", (x, y - 0.14 * k, z - 0.01 * k), (0.25 * k, 0.09 * k, 0.27 * k), iris_m, eye)
        ball(f"{prefix}_pu{s}", (x, y - 0.205 * k, z - 0.01 * k), (0.16 * k, 0.05 * k, 0.18 * k), pupil_m, eye)
        ball(f"{prefix}_sh{s}", (x + 0.07 * k, y - 0.26 * k, z + 0.09 * k), (0.055 * k, 0.02 * k, 0.055 * k), shine_m, eye, seg=16, subsurf=0)
        ball(f"{prefix}_sh2{s}", (x - 0.07 * k, y - 0.26 * k, z - 0.09 * k), (0.028 * k, 0.01 * k, 0.028 * k), shine_m, eye, seg=16, subsurf=0)
        eyes.append(eye)
    return eyes


def build_bunny():
    """Pip: a small lavender bunny with long floppy ears (an original friend for Nuni)."""
    fur = fluffy("pip_fur", (0.36, 0.20, 0.66), scale=90, strength=0.18)
    cream = fluffy("pip_cream", (0.95, 0.80, 0.82), scale=110, strength=0.15)
    pink = mat("pip_pink", (1.0, 0.35, 0.45), rough=0.4, sss=0.3, coat=0.3)
    root = empty("pip", (0, 0, 0))
    hop = empty("pip_hop", (0, 0, 0), root)
    ball("pip_body", (0, 0, 0.55), (0.55, 0.50, 0.60), fur, hop)
    ball("pip_belly", (0, -0.25, 0.50), (0.40, 0.30, 0.45), cream, hop)
    ball("pip_tail", (0, 0.50, 0.40), (0.18, 0.18, 0.18), cream, hop)
    for s in (-1, 1):
        ball(f"pip_foot{s}", (0.22 * s, -0.22, 0.07), (0.15, 0.28, 0.08), cream, hop)
    arms = []
    for s in (-1, 1):
        sh = empty(f"pip_sh{s}", (0.45 * s, -0.05, 0.85), hop)
        ball(f"pip_arm{s}", (0.50 * s, -0.10, 0.62), (0.13, 0.13, 0.24), fur, sh)
        arms.append(sh)
    head = empty("pip_head", (0, 0, 1.05), hop)
    ball("pip_headball", (0, 0, 1.35), (0.62, 0.56, 0.55), fur, head)
    ball("pip_muzzle", (0, -0.45, 1.22), (0.28, 0.17, 0.17), cream, head)
    ball("pip_nose", (0, -0.62, 1.32), (0.075, 0.05, 0.055), pink, head, seg=24)
    for s in (-1, 1):
        ball(f"pip_cheek{s}", (0.36 * s, -0.46, 1.20), (0.09, 0.03, 0.06), mat(f"pip_ck{s}", (1.0, 0.45, 0.55), rough=0.8), head, seg=24)
    eyes = make_eyes("pip", head, 0.22, -0.40, 1.47, 0.72, (0.10, 0.22, 0.55))
    ears = []
    for s in (-1, 1):
        e = empty(f"pip_earroot{s}", (0.20 * s, 0.0, 1.78), head)
        o = ball(f"pip_ear{s}", (0.24 * s, 0.02, 2.22), (0.13, 0.07, 0.48), fur, e)
        i = ball(f"pip_earin{s}", (0.24 * s, -0.045, 2.22), (0.08, 0.03, 0.36), pink, e)
        e.rotation_euler = (0, -0.18 * s, 0)
        ears.append(e)
    return root, hop, head, arms, ears, eyes


def build_bear():
    """Bo: a round honey-coloured bear cub (an original friend for Nuni)."""
    fur = fluffy("bo_fur", (0.42, 0.18, 0.05), scale=80, strength=0.2)
    cream = fluffy("bo_cream", (0.85, 0.60, 0.34), scale=110, strength=0.15)
    nose_m = mat("bo_nose", (0.03, 0.015, 0.01), rough=0.15, coat=1.0)
    root = empty("bo", (0, 0, 0))
    hop = empty("bo_hop", (0, 0, 0), root)
    ball("bo_body", (0, 0, 0.65), (0.62, 0.55, 0.68), fur, hop)
    ball("bo_belly", (0, -0.30, 0.60), (0.45, 0.30, 0.50), cream, hop)
    for s in (-1, 1):
        ball(f"bo_foot{s}", (0.28 * s, -0.22, 0.12), (0.20, 0.26, 0.14), fur, hop)
        ball(f"bo_pad{s}", (0.28 * s, -0.46, 0.13), (0.12, 0.04, 0.09), cream, hop, seg=24)
    arms = []
    for s in (-1, 1):
        sh = empty(f"bo_sh{s}", (0.55 * s, -0.05, 1.00), hop)
        ball(f"bo_arm{s}", (0.62 * s, -0.10, 0.66), (0.17, 0.17, 0.32), fur, sh)
        arms.append(sh)
    head = empty("bo_head", (0, 0, 1.20), hop)
    ball("bo_headball", (0, 0, 1.55), (0.66, 0.60, 0.60), fur, head)
    ball("bo_muzzle", (0, -0.50, 1.42), (0.30, 0.20, 0.20), cream, head)
    ball("bo_nose", (0, -0.69, 1.51), (0.09, 0.06, 0.065), nose_m, head, seg=24)
    for s in (-1, 1):
        ball(f"bo_ear{s}", (0.45 * s, 0.0, 2.05), (0.20, 0.10, 0.20), fur, head)
        ball(f"bo_earin{s}", (0.45 * s, -0.07, 2.04), (0.12, 0.05, 0.12), cream, head, seg=24)
        ball(f"bo_cheek{s}", (0.40 * s, -0.50, 1.40), (0.10, 0.03, 0.07), mat(f"bo_ck{s}", (1.0, 0.45, 0.45), rough=0.8), head, seg=24)
    eyes = make_eyes("bo", head, 0.24, -0.46, 1.70, 0.68, (0.22, 0.10, 0.03))
    return root, hop, head, arms, eyes


def build_butterfly(name, col):
    body_m = mat(f"{name}_body", (0.05, 0.03, 0.02), rough=0.5)
    wing_m = mat(f"{name}_wing", col, rough=0.4, sss=0.3, emit=0.4)
    root = empty(name, (0, 0, 0))
    ball(f"{name}_b", (0, 0, 0), (0.025, 0.09, 0.025), body_m, root, seg=16, subsurf=0)
    wings = []
    for s in (-1, 1):
        w = empty(f"{name}_w{s}", (0, 0, 0), root)
        ball(f"{name}_wa{s}", (0.10 * s, -0.03, 0), (0.10, 0.08, 0.008), wing_m, w, seg=24, subsurf=0)
        ball(f"{name}_wb{s}", (0.07 * s, 0.07, 0), (0.07, 0.06, 0.008), wing_m, w, seg=24, subsurf=0)
        wings.append(w)
    return root, wings


def build_details(rng):
    """Clouds, a bench with balloons, short grass blades and butterflies."""
    cloud_m = mat("cloud", (1, 1, 1), rough=1.0, spec=0.0, sss=0.3, emit=0.25)
    for cx, cy, cz, s in [(-30, 85, 24, 1.0), (10, 95, 30, 1.3), (40, 80, 20, 0.9), (-5, 70, 14, 0.7)]:
        for k in range(7):
            r = rng.uniform(3, 5.5) * s
            ball("cloud", (cx + rng.uniform(-8, 8) * s, cy + rng.uniform(-2, 2), cz + rng.uniform(-1.5, 2) * s),
                 (r * 1.3, r * 0.7, r), cloud_m, seg=24)

    wood = mat("bench_wood", (0.42, 0.16, 0.05), rough=0.6, coat=0.2)
    iron = mat("bench_iron", (0.05, 0.08, 0.06), rough=0.4)
    bench = empty("bench", (-2.9, 3.4, 0))
    for dz, dy, rx in [(0.55, -0.20, 0), (0.55, 0.0, 0), (0.55, 0.20, 0), (0.95, 0.33, 0.25), (1.20, 0.38, 0.25)]:
        bpy.ops.mesh.primitive_cube_add(size=1, location=(-2.9, 3.4 + dy, dz), rotation=(rx, 0, 0))
        o = bpy.context.object
        o.scale = (1.8, 0.17, 0.06)
        b = o.modifiers.new("b", "BEVEL")
        b.width, b.segments = 0.02, 2
        o.data.materials.append(wood)
        keep(o, bench)
    for x in (-0.8, 0.8):
        for y in (-0.2, 0.3):
            bpy.ops.mesh.primitive_cylinder_add(radius=0.05, depth=0.55, location=(-2.9 + x, 3.4 + y, 0.27))
            bpy.context.object.data.materials.append(iron)
            keep(bpy.context.object, bench)
    bench.rotation_euler = (0, 0, math.radians(12))

    string_m = mat("string", (0.9, 0.9, 0.9), rough=0.6)
    balloons = []
    for k, (col, dx, h) in enumerate([((0.9, 0.05, 0.08), -0.25, 2.3), ((1.0, 0.7, 0.05), 0.0, 2.6), ((0.08, 0.35, 0.95), 0.22, 2.2)]):
        e = empty(f"balloon{k}", (-2.0, 3.5, 0.6))
        bm = mat(f"balloon{k}", col, rough=0.15, sss=0.2, coat=1.0)
        ball(f"bal{k}", (-2.0 + dx, 3.5, 0.6 + h), (0.26, 0.26, 0.32), bm, e)
        cone(f"knot{k}", (-2.0 + dx, 3.5, 0.6 + h - 0.33), 0.04, 0.0, 0.07, bm, rot=(math.pi, 0, 0), parent=e)
        bpy.ops.mesh.primitive_cylinder_add(radius=0.006, depth=h - 0.35, vertices=8,
                                            location=(-2.0 + dx / 2, 3.5, 0.6 + (h - 0.35) / 2),
                                            rotation=(0, math.atan2(dx, h - 0.35), 0))
        bpy.context.object.data.materials.append(string_m)
        keep(bpy.context.object, e)
        balloons.append(e)

    # short grass blades over the area the cameras see, as hair strands (cheap in Cycles)
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, -0.5, 0.001))
    patch = bpy.context.object
    patch.name = "grass_blades"
    patch.scale = (12, 13, 1)
    bpy.ops.object.transform_apply(scale=True)
    blade_m = mat("blade", (0.06, 0.32, 0.03), rough=0.6, sss=0.2)
    patch.data.materials.append(blade_m)
    patch.hide_render = False
    mod = patch.modifiers.new("hair", "PARTICLE_SYSTEM")
    ps = mod.particle_system.settings
    ps.type = "HAIR"
    ps.count = 300000
    ps.hair_length = 0.075
    ps.use_advanced_hair = True
    ps.factor_random = 0.04
    ps.brownian_factor = 0.01
    ps.length_random = 0.6
    ps.root_radius = 0.6
    ps.tip_radius = 0.0
    ps.radius_scale = 0.02
    ps.material = 1
    ps.use_emit_random = True
    mod.particle_system.seed = 3
    patch.show_instancer_for_render = False

    flies = [build_butterfly("fly0", (1.0, 0.65, 0.05)), build_butterfly("fly1", (0.95, 0.35, 0.75))]
    return balloons, flies


# ----------------------------------------------------------------- faces
def _d_mouth_mesh(name, w, h, d):
    """A 'D'-shaped open mouth: the lower half of a flat ellipsoid, flat edge on top."""
    import bmesh
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=40, v_segments=20, radius=1.0)
    res = bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=(0, 0, 0),
                                 plane_no=(0, 0, 1), clear_outer=True)
    edges = [e for e in res["geom_cut"] if isinstance(e, bmesh.types.BMEdge)]
    bmesh.ops.edgeloop_fill(bm, edges=edges)
    for v in bm.verts:
        v.co.x *= w
        v.co.y *= d
        v.co.z *= h
    bm.to_mesh(me)
    bm.free()
    return me


def make_mouth(prefix, head, loc, w, h):
    """A cartoon mouth on the face. Animate the returned empty's scale: z 0.08 = closed smile, 1 = wide open;
    x below 1 makes a round 'oh'."""
    dark = mat(f"{prefix}_mouth", (0.12, 0.01, 0.02), rough=0.5)
    tongue_m = mat(f"{prefix}_tongue", (0.9, 0.18, 0.22), rough=0.4, sss=0.2)
    x, y, z = loc
    m = empty(f"{prefix}_mouth", loc, head)
    o = bpy.data.objects.new(f"{prefix}_mouthD", _d_mouth_mesh(f"{prefix}_mouthD", w, h, 0.035))
    bpy.context.collection.objects.link(o)
    o.location = loc
    o.data.materials.append(dark)
    keep(o, m)
    ball(f"{prefix}_tongue", (x, y - 0.012, z - h * 0.72), (w * 0.55, 0.03, h * 0.3), tongue_m, m, seg=24)
    # a thin smile line that shows when the mouth is closed (it stays hidden in the dark when open)
    bpy.ops.mesh.primitive_torus_add(major_radius=w * 0.95, minor_radius=0.011, major_segments=48, minor_segments=8,
                                     location=(0, 0, 0), rotation=(math.pi / 2, 0, 0))
    arc = bpy.context.object
    bpy.ops.object.transform_apply(rotation=True)
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(arc.data)
    bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=(0, 0, -0.02),
                           plane_no=(0, 0, 1), clear_outer=True)
    bm.to_mesh(arc.data)
    bm.free()
    arc.name = f"{prefix}_smile"
    arc.location = (x, y - 0.01, z + w * 0.55)
    arc.scale = (1, 1, 0.6)
    arc.data.materials.append(dark)
    keep(arc, head)
    return m


def make_brows(prefix, head, ex, y, z, size, col, existing=()):
    """Eyebrows on an empty, so they can be raised (surprise) or lowered (focus)."""
    b = empty(f"{prefix}_brows", (0, y, z), head)
    for o in existing:  # Nuni already has brows
        keep(o, b)
    if not existing:
        bm = mat(f"{prefix}_brow", col, rough=0.8)
        for s in (-1, 1):
            o = ball(f"{prefix}_brow{s}", (ex * s, y, z), (size, 0.025, size * 0.25), bm, b, seg=24)
            o.rotation_euler = (0, -0.2 * s, 0)
    b["rest"] = tuple(b.location)
    return b


def add_faces():
    """Mouths and movable brows for all three characters."""
    H = bpy.data.objects
    faces = {}
    faces["nuni"] = (make_mouth("nuni", H["nuni_head"], (0, -0.80, 1.45), 0.19, 0.16),
                     make_brows("nuni", H["nuni_head"], 0, -0.82, 2.25, 0, None, existing=(H["brow-1"], H["brow1"])))
    faces["pip"] = (make_mouth("pip", H["pip_head"], (0, -0.585, 1.15), 0.115, 0.10),
                    make_brows("pip", H["pip_head"], 0.22, -0.36, 1.78, 0.09, (0.12, 0.05, 0.25)))
    faces["bo"] = (make_mouth("bo", H["bo_head"], (0, -0.67, 1.335), 0.12, 0.10),
                   make_brows("bo", H["bo_head"], 0.24, -0.38, 1.98, 0.10, (0.12, 0.05, 0.015)))
    # a little tail so Nuni's back isn't plain when it spins
    tail_m = H["body"].data.materials[0]
    for k, dx in enumerate((-0.12, 0, 0.12)):
        ball(f"nuni_tail{k}", (dx, 0.72, 0.42 - abs(dx) * 0.4), (0.10, 0.16, 0.08), tail_m, H["nuni_hop"], seg=24)
    return faces


def expr(mouth, brows, f, open_=0.3, wide=1.0, brow=0.0):
    """Key one facial pose: mouth openness and width, brow height (+ is up)."""
    key(mouth, f, scale=(wide, 1, max(0.08, open_)))
    x, y, z = brows["rest"]
    key(brows, f, location=(x, y, z + brow))


def chatter(mouth, f0, f1, lo=0.25, hi=0.85, step=4):
    """Mouth opening and closing, like talking or laughing."""
    for k, f in enumerate(range(f0, f1 + 1, step)):
        key(mouth, f, scale=(1, 1, hi if k % 2 == 0 else lo))


# ----------------------------------------------------------------- animation
def hop_keys(hop, f0, h=0.75):
    """A cartoon hop that takes off at f0: crouch, stretch, air, squash on landing."""
    key(hop, f0 - 4, location=(0, 0, 0), scale=(1.12, 1.12, 0.82))
    key(hop, f0 + 2, location=(0, 0, 0), scale=(0.9, 0.9, 1.18))
    key(hop, f0 + 8, location=(0, 0, h), scale=(0.97, 0.97, 1.05))
    key(hop, f0 + 14, location=(0, 0, 0), scale=(1.15, 1.15, 0.80))
    key(hop, f0 + 19, location=(0, 0, 0), scale=(1, 1, 1))


def breathe(hop, hops, phase=0):
    for f in range(1 + phase, CLIP_FRAMES + 1, 12):
        if any(f0 - 8 <= f <= f0 + 24 for f0 in hops):
            continue
        s = 1 + 0.025 * math.sin(f / 12 * math.pi)
        key(hop, f, scale=(1 / math.sqrt(s), 1 / math.sqrt(s), s))
    key(hop, 1, location=(0, 0, 0))


def blinks(eyes, frames):
    for eye in eyes:
        key(eye, 1, scale=(1, 1, 1))
        for f in frames:
            key(eye, f - 2, scale=(1, 1, 1))
            key(eye, f, scale=(1, 1, 0.08))
            key(eye, f + 3, scale=(1, 1, 1))


# story beats (frames)
PIP_HOPS = (50, 66, 82)       # Pip hops in, pushing the ball
BALL_ROLL = 52
PIP_NUDGE = 134               # Pip taps the ball over to Nuni
NUNI_HOPS = (140, 158)        # a happy hop, then a hop that bumps the ball up to Bo
BALL_FLY = 160
BO_CATCH = 182
CHEER = (200, 222)            # everyone jumps for joy
NUNI_SPIN = 200

NUNI = (0, -0.15)            # Nuni in the middle, Bo left, Pip ends up right, spaced so nobody hides
BO = (-1.6, 0.45)
HOLD = (BO[0], BO[1] - 0.62, 0.92)   # where Bo holds the ball


def animate(nuni, pip, bo, toy, balloons, flies, faces):
    n_root, n_hop, n_head, n_wings, n_eyes = nuni
    p_root, p_hop, p_head, p_arms, p_ears, p_eyes = pip
    b_root, b_hop, b_head, b_arms, b_eyes = bo

    # ---- Nuni: stands in the middle, watches Bo wave, then Pip and the ball
    key(n_root, 1, location=(*NUNI, 0), rotation_euler=(0, 0, 0))
    key(n_head, 1, rotation_euler=(0, 0, math.radians(-10)))
    key(n_head, 22, rotation_euler=(0, 0.12, math.radians(-30)))   # looks at Bo waving
    key(n_head, 42, rotation_euler=(0, 0.10, math.radians(-26)))
    key(n_head, 58, rotation_euler=(0, -0.15, math.radians(28)))   # hears Pip coming
    key(n_head, 95, rotation_euler=(0, -0.20, math.radians(22)))
    key(n_head, 112, rotation_euler=(0, 0.05, math.radians(12)))   # looks down at the ball
    breathe(n_hop, (*NUNI_HOPS, *CHEER))
    for f0 in NUNI_HOPS:
        hop_keys(n_hop, f0, 0.55)
    key(n_head, 150, rotation_euler=(0, -0.10, math.radians(14)))
    key(n_head, 166, rotation_euler=(0, 0.10, math.radians(-15)))
    key(n_head, 178, rotation_euler=(0, 0.15, math.radians(-35)))  # follows the ball to Bo
    key(n_head, 195, rotation_euler=(0, 0.05, math.radians(-20)))
    hop_keys(n_hop, CHEER[0], 0.8)
    key(n_root, NUNI_SPIN - 2, rotation_euler=(0, 0, 0))
    key(n_root, NUNI_SPIN + 18, rotation_euler=(0, 0, math.radians(360)))  # a spin of joy
    key(n_head, 225, rotation_euler=(0, 0.12, 0))
    key(n_head, 245, rotation_euler=(0, -0.08, math.radians(-6)))
    for s, w in zip((-1, 1), n_wings):
        key(w, 1, rotation_euler=(0, 0, 0))
        for f in range(1, 150, 25):
            key(w, f, rotation_euler=(0, s * 0.06 * ((f // 25) % 2), 0))
        for f in range(150, 250, 4):
            up = (f // 4) % 2 == 0 and (154 <= f <= 172 or 196 <= f <= 236)
            key(w, f, rotation_euler=(0.2 if up else 0, s * (1.1 if up else 0.15), 0))
    blinks(n_eyes, (20, 92, 128))

    # ---- Pip: hops in from the right behind the ball, nudges it to Nuni, cheers
    key(p_root, 1, location=(3.85, 0.35, 0), rotation_euler=(0, 0, math.radians(-60)))
    xs = (3.1, 2.35, 1.6)
    for f0, x in zip(PIP_HOPS, xs):
        hop_keys(p_hop, f0, 0.5)
        key(p_root, f0 + 1, location=(x + 0.75, 0.35, 0))
        key(p_root, f0 + 14, location=(x, 0.35, 0))
    key(p_root, 100, rotation_euler=(0, 0, math.radians(-60)))
    key(p_root, 112, rotation_euler=(0, 0, math.radians(-28)))
    breathe(p_hop, (*PIP_HOPS, *CHEER), phase=5)
    for s, e in zip((-1, 1), p_ears):  # ears flop on every hop and wiggle now and then
        key(e, 1, rotation_euler=(0, -0.18 * s, 0))
        for f0 in (*PIP_HOPS, *CHEER):
            key(e, f0 + 4, rotation_euler=(0.5, -0.30 * s, 0))
            key(e, f0 + 12, rotation_euler=(-0.15, -0.12 * s, 0))
            key(e, f0 + 20, rotation_euler=(0, -0.18 * s, 0))
        key(e, 118, rotation_euler=(0, -0.18 * s, 0))
        key(e, 121, rotation_euler=(0, -0.45 * s, 0))
        key(e, 125, rotation_euler=(0, -0.18 * s, 0))
    key(p_head, 1, rotation_euler=(0, 0, 0))
    key(p_head, 100, rotation_euler=(0, 0, 0))
    key(p_head, 115, rotation_euler=(0, 0.15, math.radians(-10)))
    key(p_head, 178, rotation_euler=(0, 0.1, math.radians(-30)))
    key(p_head, 196, rotation_euler=(0, 0, 0))
    for s, a in zip((-1, 1), p_arms):
        key(a, 1, rotation_euler=(0, 0, 0))
        key(a, PIP_NUDGE - 6, rotation_euler=(0, 0, 0))
        key(a, PIP_NUDGE, rotation_euler=(-1.2 if s < 0 else 0, 0, 0))     # taps the ball
        key(a, PIP_NUDGE + 8, rotation_euler=(0, 0, 0))
        key(a, CHEER[0] - 2, rotation_euler=(0, 0, 0))
        key(a, CHEER[0] + 6, rotation_euler=(0, s * -2.4, 0))              # arms up
        key(a, CHEER[1] + 16, rotation_euler=(0, s * -2.2, 0))
        key(a, 248, rotation_euler=(0, s * -0.3, 0))
    for f0 in CHEER:
        hop_keys(p_hop, f0 + 4, 0.6)
    blinks(p_eyes, (40, 140, 172))

    # ---- Bo: waves hello, catches the ball, jumps with it
    key(b_root, 1, location=(BO[0], BO[1], 0), rotation_euler=(0, 0, math.radians(22)))
    key(b_root, 150, rotation_euler=(0, 0, math.radians(22)))
    key(b_root, 168, rotation_euler=(0, 0, 0))
    breathe(b_hop, CHEER, phase=9)
    for s, a in zip((-1, 1), b_arms):
        key(a, 1, rotation_euler=(0, 0, 0))
    wave = b_arms[0]  # the outer arm, so Nuni doesn't hide it
    key(wave, 6, rotation_euler=(0, 0, 0))
    for k, f in enumerate(range(12, 46, 5)):
        key(wave, f, rotation_euler=(0, 2.4 if k % 2 == 0 else 1.9, 0))
    key(wave, 54, rotation_euler=(0, 0, 0))
    for a in b_arms:
        key(a, 166, rotation_euler=(0, 0, 0))
        key(a, 176, rotation_euler=(-1.45, 0, 0))   # arms out to catch
        key(a, 240, rotation_euler=(-1.45, 0, 0))
        key(a, 250, rotation_euler=(-1.2, 0, 0))
    key(b_head, 1, rotation_euler=(0, 0.1, 0))
    key(b_head, 30, rotation_euler=(0, -0.12, 0))
    key(b_head, 150, rotation_euler=(0, 0, math.radians(8)))
    key(b_head, 170, rotation_euler=(0, 0.12, math.radians(15)))   # watches the ball come
    key(b_head, 190, rotation_euler=(0, 0, 0))
    for f0 in CHEER:
        hop_keys(b_hop, f0 + 8, 0.45)
    blinks(b_eyes, (62, 118, 150))

    # ---- the ball
    key(toy, 1, location=(4.5, -0.55, 0.35), rotation_euler=(0, 0, 0))
    key(toy, BALL_ROLL - 4, location=(3.4, -0.55, 0.35), rotation_euler=(0, 0, 0))
    key(toy, 100, location=(1.35, -0.55, 0.35), rotation_euler=(0, -5.9, 0))
    key(toy, PIP_NUDGE, location=(1.35, -0.55, 0.35), rotation_euler=(0, -5.9, 0))
    key(toy, 154, location=(0.45, -1.25, 0.35), rotation_euler=(2.0, -8.5, 0))
    key(toy, BALL_FLY, location=(0.42, -1.27, 0.38), rotation_euler=(2.0, -8.6, 0))
    key(toy, 171, location=(-0.95, -0.75, 2.5), rotation_euler=(3.0, -11.5, 0))   # up and over Nuni's head
    key(toy, BO_CATCH, location=HOLD, rotation_euler=(2.0, -15, 0))
    key(toy, BO_CATCH + 3, location=(HOLD[0], HOLD[1], HOLD[2] - 0.05), rotation_euler=(2.0, -15, 0))
    key(toy, BO_CATCH + 7, location=HOLD, rotation_euler=(2.0, -15, 0))
    for f0 in CHEER:  # rides along on Bo's jumps
        b = f0 + 8
        for df, dz in ((-4, -0.12), (2, 0.05), (8, 0.45), (14, -0.12), (19, 0)):
            key(toy, b + df, location=(HOLD[0], HOLD[1], HOLD[2] + dz), rotation_euler=(2.0, -15, 0))

    # ---- balloons bob, butterflies flutter across
    for k, e in enumerate(balloons):
        for f in range(1, CLIP_FRAMES + 1, 30):
            ph = f / 30 + k * 1.7
            key(e, f, rotation_euler=(0.05 * math.sin(ph), 0.06 * math.cos(ph * 1.3), 0.0))
    paths = [((-3.2, 2.2, 1.6), (3.4, 1.2, 2.4)), ((2.8, 2.6, 2.6), (-2.6, 1.8, 1.4))]
    for (root, wings), (a, b) in zip(flies, paths):
        for f in range(1, CLIP_FRAMES + 1, 10):
            t = (f - 1) / (CLIP_FRAMES - 1)
            p = [a[i] + (b[i] - a[i]) * t for i in range(3)]
            p[2] += 0.25 * math.sin(f / 9)
            p[1] += 0.3 * math.sin(f / 23)
            heading = math.atan2(b[1] - a[1], b[0] - a[0]) - math.pi / 2 + 0.3 * math.sin(f / 11)
            key(root, f, location=p, rotation_euler=(0.3, 0, heading))
        for s, w in zip((-1, 1), wings):
            for f in range(1, CLIP_FRAMES + 1, 2):
                up = (f // 2) % 2 == 0
                key(w, f, rotation_euler=(0, s * (-1.1 if up else 0.2), 0))

    expressions(faces, n_eyes, p_eyes, b_eyes)
    for o in bpy.data.objects:
        smooth_all(o)


def squint(eyes, f0, f1):
    """Happy eyes: half closed while laughing."""
    for eye in eyes:
        key(eye, f0 - 5, scale=(1, 1, 1))
        key(eye, f0, scale=(1.05, 1, 0.5))
        key(eye, f1, scale=(1.05, 1, 0.5))
        key(eye, f1 + 5, scale=(1, 1, 1))


def expressions(faces, n_eyes, p_eyes, b_eyes):
    nm, nb = faces["nuni"]
    pm, pb = faces["pip"]
    bm, bb = faces["bo"]
    # Nuni: smiles, says hi to Bo, "oh!" at Pip and the ball, cheers, laughs
    expr(nm, nb, 1, 0.1)
    expr(nm, nb, 14, 0.1)
    expr(nm, nb, 20, 0.7, brow=0.04)
    chatter(nm, 24, 40, 0.3, 0.7)
    expr(nm, nb, 46, 0.15)
    expr(nm, nb, 56, 0.15)
    expr(nm, nb, 62, 0.55, 0.6, brow=0.08)
    expr(nm, nb, 80, 0.55, 0.6, brow=0.08)
    expr(nm, nb, 90, 0.15)
    expr(nm, nb, 112, 0.2)
    expr(nm, nb, 136, 0.5, brow=0.03)
    expr(nm, nb, 150, 0.2, brow=-0.03)
    expr(nm, nb, 160, 0.7)
    expr(nm, nb, 168, 0.5, 0.65, brow=0.08)
    expr(nm, nb, 182, 0.5, 0.65, brow=0.08)
    expr(nm, nb, 188, 0.9, brow=0.05)
    chatter(nm, 193, 240, 0.55, 1.0, 5)
    expr(nm, nb, 246, 0.3)
    for eye in n_eyes:  # eyes go wide when Pip appears
        key(eye, 58, scale=(1, 1, 1))
        key(eye, 63, scale=(1.12, 1.12, 1.12))
        key(eye, 80, scale=(1.12, 1.12, 1.12))
        key(eye, 85, scale=(1, 1, 1))
    squint(n_eyes, 202, 238)

    # Pip: puffs while hopping, "hup!" on the nudge, laughs
    expr(pm, pb, 1, 0.1)
    chatter(pm, 50, 96, 0.2, 0.5, 8)
    expr(pm, pb, 102, 0.25)
    expr(pm, pb, 128, 0.15, brow=-0.03)
    expr(pm, pb, 134, 0.5, 0.7)
    expr(pm, pb, 142, 0.2)
    expr(pm, pb, 160, 0.3)
    expr(pm, pb, 168, 0.55, 0.65, brow=0.08)
    expr(pm, pb, 184, 0.9, brow=0.05)
    chatter(pm, 190, 240, 0.5, 1.0, 5)
    expr(pm, pb, 246, 0.3)
    squint(p_eyes, 200, 238)

    # Bo: says hello while waving, "oh, here it comes", "got it!", laughs
    expr(bm, bb, 1, 0.3)
    expr(bm, bb, 8, 0.7, brow=0.05)
    chatter(bm, 12, 44, 0.35, 0.85, 5)
    expr(bm, bb, 50, 0.2)
    expr(bm, bb, 150, 0.2)
    expr(bm, bb, 164, 0.45, 0.65, brow=0.08)
    expr(bm, bb, 178, 0.6, 0.7, brow=0.1)
    expr(bm, bb, 184, 0.9, brow=0.04)
    chatter(bm, 192, 240, 0.5, 1.0, 5)
    expr(bm, bb, 246, 0.35)
    squint(b_eyes, 204, 238)


def cameras():
    # the cameras aim at a point between the friends, so all three stay in the frame
    aim = bpy.data.objects.new("aim", None)
    bpy.context.collection.objects.link(aim)
    key(aim, 1, location=(0.0, 0.2, 1.45))
    key(aim, CUT - 1, location=(0.05, 0.2, 1.4))
    key(aim, CUT, location=(-0.1, 0.1, 1.5))
    key(aim, CLIP_FRAMES, location=(-0.15, 0.1, 1.6))
    for fc in fcurves(aim):
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"

    def cam(name, lens):
        bpy.ops.object.camera_add()
        c = bpy.context.object
        c.name = name
        c.data.lens = lens
        c.data.dof.use_dof = True
        c.data.dof.aperture_fstop = 2.8
        c.data.dof.focus_object = aim
        t = c.constraints.new("TRACK_TO")
        t.target = aim
        t.track_axis, t.up_axis = "TRACK_NEGATIVE_Z", "UP_Y"
        return c

    c1 = cam("cam_wide", 30)
    key(c1, 1, location=(0.3, -7.3, 1.2))
    key(c1, CUT - 1, location=(0.15, -6.6, 1.2))  # slow push in
    c2 = cam("cam_low", 28)
    key(c2, CUT, location=(0.8, -6.6, 0.8))
    key(c2, CLIP_FRAMES, location=(0.35, -6.0, 0.95))  # gentle follow
    for c in (c1, c2):
        smooth_all(c)
    sc = bpy.context.scene
    m1 = sc.timeline_markers.new("shot1", frame=1)
    m1.camera = c1
    m2 = sc.timeline_markers.new("shot2", frame=CUT)
    m2.camera = c2
    sc.camera = c1


# ----------------------------------------------------------------- render setup
def setup_render(samples, scale):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    try:
        sc.cycles.denoiser = "OPENIMAGEDENOISE"
    except TypeError:
        pass
    sc.cycles.max_bounces = 6
    sc.cycles.diffuse_bounces = 3
    sc.cycles.glossy_bounces = 2
    sc.cycles.transparent_max_bounces = 4
    sc.render.resolution_x = 1080
    sc.render.resolution_y = 1920
    sc.render.resolution_percentage = scale
    sc.render.fps = FPS
    sc.frame_start, sc.frame_end = 1, CLIP_FRAMES
    sc.render.image_settings.file_format = "PNG"
    sc.view_settings.view_transform = "Standard"  # bright cartoon colours
    sc.view_settings.look = "None"
    sc.view_settings.exposure = -2.3
    sc.render.film_transparent = False
    sc.render.use_persistent_data = True




def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/nuni3d")
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=CLIP_FRAMES)
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--scale", type=int, default=100, help="resolution percentage of 1080x1920")
    ap.add_argument("--still", type=int, nargs="*", default=[], help="render only these frames")
    ap.add_argument("--blend", default="", help="also save the .blend scene here")
    a = ap.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    rng = random.Random(7)
    nuni = build_nuni()
    pip = build_bunny()
    bo = build_bear()
    toy = build_world(rng)
    balloons, flies = build_details(rng)
    faces = add_faces()
    animate(nuni, pip, bo, toy, balloons, flies, faces)
    cameras()
    setup_render(a.samples, a.scale)
    if a.blend:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.blend))
    os.makedirs(a.out, exist_ok=True)
    sc = bpy.context.scene
    frames = a.still or range(a.start, a.end + 1)
    for f in frames:
        path = os.path.join(a.out, f"f{f:04d}.png")
        if os.path.exists(path):
            continue
        sc.frame_set(f)
        sc.render.filepath = os.path.abspath(path)
        bpy.ops.render.render(write_still=True)
        print("frame", f, flush=True)


if __name__ == "__main__":
    main()
