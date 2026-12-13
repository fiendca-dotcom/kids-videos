"""Nuni 3D - a free, code-only 3D animation test for the Nuni & Friends channel.

Builds Nuni (the teal baby owl) and a sunny park entirely from Blender primitives, animates a short
vertical clip and renders it with Cycles on the CPU. No AI video service, no paid API, no on-screen text.

    pip install bpy==5.3.1            # Blender as a Python module (needs Python 3.13)
    python anim3d/nuni3d.py --out out/nuni3d --start 1 --end 250 --samples 24
    python anim3d/nuni3d.py --out out/nuni3d --still 120     # one frame, for a quick look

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


def smooth_all(o):
    if o.animation_data and o.animation_data.action:
        act = o.animation_data.action
        curves = []
        for layer in getattr(act, "layers", []):  # Blender 4.4+ layered actions
            for strip in layer.strips:
                for bag in strip.channelbags:
                    curves += list(bag.fcurves)
        curves += list(getattr(act, "fcurves", []) or [])
        for fc in curves:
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


# ----------------------------------------------------------------- animation
def animate(root, hop, head, wings, eyes, toy):
    # shot 1 (1-125): Nuni stands, looks around, blinks, the ball rolls in from the right
    key(root, 1, location=(0, 0, 0), rotation_euler=(0, 0, 0))
    key(head, 1, rotation_euler=(0, 0, 0))
    key(head, 30, rotation_euler=(0, 0.12, math.radians(-25)))   # look left
    key(head, 55, rotation_euler=(0, -0.12, math.radians(25)))   # look right
    key(head, 75, rotation_euler=(0, -0.20, math.radians(28)))   # curious tilt at the ball
    key(head, 100, rotation_euler=(0, 0.05, math.radians(15)))
    # breathing / idle bob
    for f in range(1, CLIP_FRAMES + 1, 12):
        s = 1 + 0.025 * math.sin(f / 12 * math.pi)
        key(hop, f, scale=(1 / math.sqrt(s), 1 / math.sqrt(s), s))
    # ball rolls in and stops near Nuni
    key(toy, 1, location=(5.0, 0.2, 0.35), rotation_euler=(0, 0, 0))
    key(toy, 60, location=(5.0, 0.2, 0.35), rotation_euler=(0, 0, 0))
    key(toy, 100, location=(1.95, -0.4, 0.35), rotation_euler=(0, -8.5, 0))
    key(toy, 112, location=(1.8, -0.42, 0.35), rotation_euler=(0, -9.0, 0))

    # shot 2 (126-250): two happy hops to the ball, wings flapping, then a little spin of joy
    key(root, 126, location=(0, 0, 0), rotation_euler=(0, 0, 0))
    key(root, 138, rotation_euler=(0, 0, math.radians(18)))
    hops = [(140, 0.4), (165, 0.8)]
    for f0, x in hops:
        key(hop, f0 - 4, location=(0, 0, 0), scale=(1.12, 1.12, 0.82))        # crouch
        key(hop, f0 + 2, location=(0, 0, 0.0), scale=(0.9, 0.9, 1.18))        # push off
        key(hop, f0 + 8, location=(0, 0, 0.75), scale=(0.97, 0.97, 1.05))     # top
        key(hop, f0 + 14, location=(0, 0, 0.0), scale=(1.15, 1.15, 0.80))     # land
        key(hop, f0 + 19, location=(0, 0, 0), scale=(1, 1, 1))
        key(root, f0 + 14, location=(x, -0.15, 0))
    key(root, 185, rotation_euler=(0, 0, math.radians(18)))
    key(root, 205, rotation_euler=(0, 0, math.radians(18 + 360)))           # spin
    key(root, 225, rotation_euler=(0, 0, math.radians(360 + 12)))
    key(head, 140, rotation_euler=(0, 0, math.radians(5)))
    key(head, 210, rotation_euler=(0, 0.15, 0))
    key(head, 235, rotation_euler=(0, -0.10, math.radians(-8)))
    # the ball gets a nudge after the second hop
    key(toy, 179, location=(1.8, -0.42, 0.35), rotation_euler=(0, -9.0, 0))
    key(toy, 215, location=(3.4, -1.3, 0.35), rotation_euler=(-3, -13.5, 0))

    # wings: small idle sway, fast happy flaps in shot 2
    for s, w in zip((-1, 1), wings):
        key(w, 1, rotation_euler=(0, 0, 0))
        for f in range(1, 126, 25):
            key(w, f, rotation_euler=(0, s * 0.06 * ((f // 25) % 2), 0))
        for f in range(126, 250, 4):
            up = (f // 4) % 2 == 0 and 136 <= f <= 230
            key(w, f, rotation_euler=(0.2 if up else 0, s * (1.1 if up else 0.15), 0))

    # blinks
    for eye in eyes:
        key(eye, 1, scale=(1, 1, 1))
        for f in (20, 88, 150, 232):
            key(eye, f - 2, scale=(1, 1, 1))
            key(eye, f, scale=(1, 1, 0.08))
            key(eye, f + 3, scale=(1, 1, 1))

    for o in (root, hop, head, toy, *wings, *eyes):
        smooth_all(o)


def cameras(root):
    # the cameras aim at a point that follows Nuni (not the hops), so framing stays steady
    aim = bpy.data.objects.new("aim", None)
    bpy.context.collection.objects.link(aim)
    aim.parent = root
    aim.location = (0, 0, 1.3)

    def cam(name, lens):
        bpy.ops.object.camera_add()
        c = bpy.context.object
        c.name = name
        c.data.lens = lens
        c.data.dof.use_dof = True
        c.data.dof.aperture_fstop = 2.0
        c.data.dof.focus_object = aim
        t = c.constraints.new("TRACK_TO")
        t.target = aim
        t.track_axis, t.up_axis = "TRACK_NEGATIVE_Z", "UP_Y"
        return c

    c1 = cam("cam_wide", 35)
    key(c1, 1, location=(0.8, -8.0, 2.1))
    key(c1, 125, location=(0.3, -6.0, 1.7))  # slow push in
    c2 = cam("cam_side", 32)
    key(c2, 126, location=(3.2, -6.6, 1.1))
    key(c2, 250, location=(2.4, -6.0, 1.3))  # gentle follow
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
    ap.add_argument("--still", type=int, default=0, help="render only this frame")
    ap.add_argument("--blend", default="", help="also save the .blend scene here")
    a = ap.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    rng = random.Random(7)
    root, hop, head, wings, eyes = build_nuni()
    root.location = (0, 0, 0)
    toy = build_world(rng)
    animate(root, hop, head, wings, eyes, toy)
    cameras(root)
    setup_render(a.samples, a.scale)
    if a.blend:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.blend))
    os.makedirs(a.out, exist_ok=True)
    sc = bpy.context.scene
    frames = [a.still] if a.still else range(a.start, a.end + 1)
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
