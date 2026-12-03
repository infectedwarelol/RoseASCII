import math
import os
import queue
import shutil
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np

SEED = 0x50494E4B
FRAME_SECONDS = 1.0 / 60.0
MAX_SUPERSAMPLE = 2
RASTER_WORKERS = max(1, min(4, os.cpu_count() or 1))
SUPERSAMPLE_CELL_LIMIT = 30000
MIN_COLUMNS = 40
MIN_ROWS = 20
MAX_GRID_DIMENSION = 999

GATHER_END = 0.8
CLUSTER_END = 1.3
BUD_END = 1.8
GROW_END = 3.0
BLOOM_END = 5.0
IDLE_BLEND_END = 6.0
STARS_START = 1.0
STARS_FULL = 1.6

PARTICLE_COUNT = 80
CELLS_PER_STAR = 300
MIN_STARS = 24

PETALS_PER_LAYER = (3, 4, 5, 5, 5, 6, 6)
PETAL_GRID = (48, 32)
SEPAL_COUNT = 5
SEPAL_GRID = (16, 8)
STEM_GRID = (48, 12)
LEAF_GRID = (40, 24)
GOLDEN_ANGLE = 2.39996323
STEM_LENGTH = 2.6
STEM_AT_BUD = 0.3
LEAF_ATTACHMENTS = ((0.2, 0.4), (0.42, 0.4 + math.pi + 0.5))

FAR_DISTANCE = 7.5
NEAR_DISTANCE = 2.9
FAR_TARGET_Y = -1.25
NEAR_TARGET_Y = -0.25
BASE_YAW = 0.5
YAW_SWING = 0.44
YAW_PERIOD = 8.0
BASE_PITCH = 0.55
PITCH_SWING = 0.06
PITCH_PERIOD = 11.0
BOB_HEIGHT = 0.04
BOB_PERIOD = 4.5

AMBIENT = 0.1
WRAP = 0.35
SPECULAR_POWER = 28.0
BLOOM_THRESHOLD = 0.22
BLOOM_RADIUS_X = 4
BLOOM_RADIUS_Y = 2
BLOOM_GAIN = 1.8
DIM_LUMA = 0.03
EDGE_TOLERANCE = -1e-4

SURFACE_TEXT = np.frombuffer(b"pink rose ", dtype=np.uint8)
TEXT_ROW_SHIFT = 7
STAR_GLYPHS = np.frombuffer(b"abcdefghijklmnopqrstuvwxyz......", dtype=np.uint8)
SPACE = ord(" ")

PETAL_MATERIAL = 0
GREEN_MATERIAL = 1

SYNC_BEGIN = b"\x1b[?2026h"
SYNC_END = b"\x1b[?2026l"
RECORD_WIDTH = 49
SEGMENT_STARTS = (0, 10, 29, 48)
SEGMENT_LENGTHS = (10, 19, 19, 1)
DIGITS = np.stack([np.arange(1000) // 100, np.arange(1000) // 10 % 10, np.arange(1000) % 10], axis=-1).astype(np.uint8) + 48


def hex_to_linear(value):
    channels = np.array([(value >> 16) & 0xFF, (value >> 8) & 0xFF, value & 0xFF], dtype=np.float64) / 255.0
    return np.where(channels <= 0.04045, channels / 12.92, ((channels + 0.055) / 1.055) ** 2.4)


SRGB_TABLE_SIZE = 4096
GRADIENT_TABLE_SIZE = 1024


def build_srgb_table():
    linear = np.linspace(0.0, 1.0, SRGB_TABLE_SIZE)
    encoded = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1.0 / 2.4) - 0.055)
    return np.rint(encoded * 255.0).astype(np.uint8)


SRGB_TABLE = build_srgb_table()


def linear_to_srgb8(colors):
    indices = (np.clip(colors, 0.0, 1.0) * (SRGB_TABLE_SIZE - 1) + 0.5).astype(np.intp)
    return np.take(SRGB_TABLE, indices)


def hex_to_srgb(value):
    return np.array([(value >> 16) & 0xFF, (value >> 8) & 0xFF, value & 0xFF], dtype=np.float64)


LUMINANCE_STOPS = np.array([0.0, 0.25, 0.55, 0.8, 1.0])
PETAL_BASE_COLORS = np.stack([hex_to_linear(value) for value in (0x1A0320, 0x4A0A4E, 0xB0207A, 0xE86AB0, 0xFBE0F4)])
PETAL_MIDDLE_COLORS = np.stack([hex_to_linear(value) for value in (0x22041A, 0x6A0838, 0xFF2E88, 0xFF7AB8, 0xFFE4F1)])
PETAL_TIP_COLORS = np.stack([hex_to_linear(value) for value in (0x2A0410, 0x7A0E30, 0xFF3C78, 0xFF8A8A, 0xFFEDE4)])
GREEN_BASE_COLORS = np.stack([hex_to_linear(value) for value in (0x021210, 0x06402E, 0x0E7A4A, 0x2FB87A, 0xB8FFD8)])
GREEN_MIDDLE_COLORS = np.stack([hex_to_linear(value) for value in (0x031A0B, 0x0B5A2A, 0x1F9A44, 0x4BFF7A, 0xD8FFC8)])
GREEN_TIP_COLORS = np.stack([hex_to_linear(value) for value in (0x0A1A04, 0x2E5A0C, 0x6AB82A, 0xB8F05A, 0xF4FFC8)])
TONE_LEVELS = 32
PETAL_EXPOSURE = 0.8
PETAL_CONTRAST = 1.35
GREEN_EXPOSURE = 0.8
GREEN_CONTRAST = 1.25
HAZE_COLOR = hex_to_linear(0x3A0A22)
PARTICLE_WHITE = hex_to_srgb(0xFFFFFF)
PARTICLE_TINT = hex_to_srgb(0xFFD0E6)
STAR_COLOR = hex_to_srgb(0xFFF0F6)
LUMA_WEIGHTS = np.array([0.2126, 0.7152, 0.0722])


def normalize(vectors):
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(lengths, 1e-12)


KEY_LIGHT = normalize(np.array([-0.45, 0.65, -0.75]))


def as_float(values):
    array = np.asarray(values)
    return array if array.dtype.kind == "f" else array.astype(np.float64)


def smoothstep(edge0, edge1, x):
    t = np.clip((as_float(x) - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def smootherstep(edge0, edge1, x):
    t = np.clip((as_float(x) - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def mix(a, b, t):
    return a + (b - a) * t


def gradient_table(stops, colors):
    samples = np.linspace(0.0, 1.0, GRADIENT_TABLE_SIZE)
    return np.stack([np.interp(samples, stops, colors[:, channel]) for channel in range(3)], axis=-1).astype(np.float32)


def tone_table(base_colors, middle_colors, tip_colors):
    base = gradient_table(LUMINANCE_STOPS, base_colors)
    middle = gradient_table(LUMINANCE_STOPS, middle_colors)
    tip = gradient_table(LUMINANCE_STOPS, tip_colors)
    tones = np.linspace(0.0, 1.0, TONE_LEVELS)[:, None, None]
    lower = base + (middle - base) * np.clip(tones * 2.0, 0.0, 1.0)
    upper = middle + (tip - middle) * np.clip(tones * 2.0 - 1.0, 0.0, 1.0)
    return np.where(tones < 0.5, lower, upper).reshape(-1, 3).astype(np.float32)


def lookup_tone_gradient(table, tones, values):
    tone_indices = (np.clip(tones, 0.0, 1.0) * (TONE_LEVELS - 1) + 0.5).astype(np.intp)
    value_indices = (np.clip(values, 0.0, 1.0) * (GRADIENT_TABLE_SIZE - 1) + 0.5).astype(np.intp)
    return np.take(table, tone_indices * GRADIENT_TABLE_SIZE + value_indices, axis=0)


PETAL_TABLE = tone_table(PETAL_BASE_COLORS, PETAL_MIDDLE_COLORS, PETAL_TIP_COLORS)


def apply_theme(text, base_colors, middle_colors, tip_colors, haze_color, particle_tint):
    global SURFACE_TEXT, PETAL_TABLE, HAZE_COLOR, PARTICLE_TINT
    SURFACE_TEXT = np.frombuffer(text.encode("ascii"), dtype=np.uint8)
    PETAL_TABLE = tone_table(
        np.stack([hex_to_linear(value) for value in base_colors]),
        np.stack([hex_to_linear(value) for value in middle_colors]),
        np.stack([hex_to_linear(value) for value in tip_colors]),
    )
    HAZE_COLOR = hex_to_linear(haze_color)
    PARTICLE_TINT = hex_to_srgb(particle_tint)
GREEN_TABLE = tone_table(GREEN_BASE_COLORS, GREEN_MIDDLE_COLORS, GREEN_TIP_COLORS)


def cumulative(steps):
    return np.concatenate([np.zeros(steps.shape[:-1] + (1,)), np.cumsum(steps, axis=-1)[..., :-1]], axis=-1)


def box_blur(values, radius, axis):
    moved = np.moveaxis(values, axis, 0)
    padded = np.pad(moved, [(radius + 1, radius)] + [(0, 0)] * (moved.ndim - 1))
    summed = np.cumsum(padded, axis=0)
    width = 2 * radius + 1
    return np.moveaxis((summed[width:] - summed[:-width]) / width, 0, axis)


def rotation_x(angle):
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]])


def rotation_y(angle):
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.array([[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]])


def stem_center(fraction):
    fraction = np.asarray(fraction, dtype=np.float64)
    return np.stack(
        [
            0.07 * np.sin(2.0 * math.pi * fraction),
            -STEM_LENGTH * (1.0 - fraction),
            0.03 * np.sin(math.pi * fraction),
        ],
        axis=-1,
    )


@lru_cache(maxsize=None)
def grid_triangles(batch, samples_u, samples_v):
    corner = (np.arange(samples_u - 1)[:, None] * samples_v + np.arange(samples_v - 1)[None, :]).ravel()
    quads = np.stack(
        [corner, corner + samples_v, corner + samples_v + 1, corner, corner + samples_v + 1, corner + 1], axis=-1
    ).reshape(-1, 3)
    offsets = (np.arange(batch) * samples_u * samples_v)[:, None, None]
    return (quads[None] + offsets).reshape(-1, 3)


class SceneState:
    def __init__(self, seconds):
        self.mesh_fade = float(smootherstep(CLUSTER_END, BUD_END, seconds))
        if seconds < BUD_END:
            self.stem_grow = STEM_AT_BUD * float(smootherstep(CLUSTER_END, BUD_END, seconds))
        else:
            self.stem_grow = STEM_AT_BUD + (1.0 - STEM_AT_BUD) * float(smootherstep(BUD_END, GROW_END, seconds))
        self.head_scale = (
            0.45
            + 0.3 * float(smootherstep(CLUSTER_END, GROW_END, seconds))
            + 0.25 * float(smootherstep(GROW_END, BLOOM_END, seconds))
        )
        self.leaf_grow = (
            float(smootherstep(CLUSTER_END, BUD_END + 0.1, seconds)),
            float(smootherstep(BUD_END + 0.1, GROW_END, seconds)),
        )
        self.openness = min(1.0, max(0.0, (seconds - GROW_END) / (BLOOM_END - GROW_END)))
        dolly = float(smootherstep(GROW_END, BLOOM_END, seconds))
        self.distance = mix(FAR_DISTANCE, NEAR_DISTANCE, dolly)
        self.target_y = mix(FAR_TARGET_Y, NEAR_TARGET_Y, dolly)
        idle = float(smootherstep(BLOOM_END, IDLE_BLEND_END, seconds))
        idle_time = max(0.0, seconds - BLOOM_END)
        self.yaw = BASE_YAW + idle * YAW_SWING * math.sin(2.0 * math.pi * idle_time / YAW_PERIOD)
        self.pitch = BASE_PITCH + idle * PITCH_SWING * math.sin(2.0 * math.pi * idle_time / PITCH_PERIOD)
        self.bob = idle * BOB_HEIGHT * math.sin(2.0 * math.pi * idle_time / BOB_PERIOD)
        self.head_position = stem_center(self.stem_grow)


class PetalSet:
    def __init__(self, generator):
        layers, counts, angles = [], [], []
        for layer, count in enumerate(PETALS_PER_LAYER):
            for index in range(count):
                layers.append(layer)
                counts.append(count)
                angles.append(index * 2.0 * math.pi / count + layer * GOLDEN_ANGLE)
        total = len(layers)
        self.layer = np.array(layers, dtype=np.float32)
        self.count = np.array(counts, dtype=np.float32)
        self.angle = (np.array(angles) + generator.uniform(-0.08, 0.08, total)).astype(np.float32)
        self.length_scale = (1.0 + generator.uniform(-0.06, 0.06, total)).astype(np.float32)
        self.width_scale = (1.0 + generator.uniform(-0.07, 0.07, total)).astype(np.float32)
        self.twist = generator.uniform(-0.1, 0.1, total).astype(np.float32)
        self.tilt_offset = generator.uniform(-0.05, 0.05, total).astype(np.float32)
        self.tone_offset = generator.uniform(-0.12, 0.12, total).astype(np.float32)


class ParticleSet:
    def __init__(self, generator):
        self.start_x = generator.uniform(0.25, 0.75, PARTICLE_COUNT)
        self.start_y = generator.uniform(0.5, 0.85, PARTICLE_COUNT)
        self.phase = generator.uniform(0.0, 2.0 * math.pi, PARTICLE_COUNT)
        self.cluster_radius = generator.uniform(0.3, 1.0, PARTICLE_COUNT)


class StarSet:
    def __init__(self, generator, count):
        self.x = generator.random(count)
        self.y = generator.random(count)
        self.drift = generator.uniform(-0.004, 0.004, count)
        self.rate = generator.uniform(1.0, 4.0, count)
        self.phase = generator.uniform(0.0, 2.0 * math.pi, count)
        self.glyph = STAR_GLYPHS[generator.integers(0, len(STAR_GLYPHS), count)]


class MeshBuilder:
    def __init__(self):
        self.positions = []
        self.normals = []
        self.occlusion = []
        self.edge = []
        self.tone = []
        self.triangles = []
        self.materials = []
        self.vertex_count = 0

    def add(self, positions, occlusion, edge, tone, material):
        positions = positions.astype(np.float32)
        grid_shape = positions.shape[:3]
        batch, samples_u, samples_v = grid_shape
        normals = normalize(np.cross(np.gradient(positions, axis=1), np.gradient(positions, axis=2)))
        triangles = grid_triangles(batch, samples_u, samples_v) + self.vertex_count
        self.positions.append(positions.reshape(-1, 3))
        self.normals.append(normals.reshape(-1, 3))
        self.occlusion.append(np.broadcast_to(np.asarray(occlusion, dtype=np.float32), grid_shape).reshape(-1))
        self.edge.append(np.broadcast_to(np.asarray(edge, dtype=np.float32), grid_shape).reshape(-1))
        self.tone.append(np.broadcast_to(np.asarray(tone, dtype=np.float32), grid_shape).reshape(-1))
        self.triangles.append(triangles)
        self.materials.append(np.full(len(triangles), material, dtype=np.uint8))
        self.vertex_count += batch * samples_u * samples_v

    def build(self):
        return (
            np.concatenate(self.positions),
            np.concatenate(self.normals),
            np.concatenate(self.occlusion),
            np.concatenate(self.edge),
            np.concatenate(self.tone),
            np.concatenate(self.triangles),
            np.concatenate(self.materials),
        )


def build_petals(builder, state, petals):
    samples_u, samples_v = PETAL_GRID
    last_layer = len(PETALS_PER_LAYER) - 1
    layer = petals.layer[:, None]
    layer_fraction = layer / last_layer
    delay = (1.0 - layer_fraction) * 0.35
    openness = smootherstep(0.0, 1.0, (state.openness - delay) / 0.65).astype(np.float32)
    u = np.linspace(0.0, 1.0, samples_u, dtype=np.float32)[None, :]

    closed_bend = 0.06 + 0.05 * layer + 0.7 * (0.6 + 0.4 * layer_fraction) * (0.6 - 1.5 * u)
    open_bend = 0.1 + 0.8 * layer_fraction + (0.25 + 0.6 * layer_fraction) * u ** 1.3
    rollback = openness * (0.2 + 0.8 * layer_fraction) * smoothstep(0.65, 1.0, u) ** 1.5
    bend = mix(closed_bend, open_bend, openness) + rollback + petals.tilt_offset[:, None]
    bend = np.clip(bend, -1.3, 3.0)
    length = (0.28 + 0.11 * layer) * petals.length_scale[:, None] * (0.9 + 0.1 * openness)
    step = length / (samples_u - 1)
    radial = cumulative(np.sin(bend) * step)
    height = cumulative(np.cos(bend) * step)

    u3 = u[:, :, None]
    v = np.linspace(-1.0, 1.0, samples_v, dtype=np.float32)[None, None, :]
    width = np.clip(np.sin(math.pi * (0.08 + 0.9 * u3)), 0.0, None) ** 0.55
    across = v * width
    across_squared = across * across
    open3 = openness[:, :, None]
    length3 = length[:, :, None]
    half_angle = (math.pi / petals.count * petals.width_scale)[:, None, None] * mix(1.45, 1.15, open3)
    theta = petals.angle[:, None, None] + across * half_angle + petals.twist[:, None, None] * u3
    cup = mix(0.5, 0.25, open3)
    base_radius = (0.02 + 0.025 * layer)[:, :, None]
    radius = (
        base_radius
        + radial[:, :, None] * (1.0 - cup * 0.35 * across_squared)
        + open3 * 0.1 * length3 * across_squared * u3 * u3
    )
    radius = np.maximum(radius, 0.004)
    elevation = (
        height[:, :, None]
        + cup * 0.06 * length3 * across_squared * u3
        - open3 * 0.05 * length3 * across_squared * u3 * u3
    )
    positions = np.stack([radius * np.cos(theta), elevation, radius * np.sin(theta)], axis=-1)
    positions = positions * state.head_scale + state.head_position.astype(np.float32)

    occlusion = (
        (0.5 + 0.5 * layer_fraction)[:, :, None]
        * mix(0.35, 1.0, smoothstep(0.0, 0.45, u3))
        * (1.0 - 0.35 * v * v * (1.0 - u3))
    )
    edge = np.maximum(smoothstep(0.82, 1.0, u3), smoothstep(0.85, 1.0, np.abs(v))) * (0.3 + 0.7 * open3)
    tone = np.clip(0.05 + 0.95 * u3 ** 1.3 - 0.2 * (1.0 - layer_fraction)[:, :, None] + petals.tone_offset[:, None, None] + 0.12 * np.abs(v), 0.0, 1.0)
    builder.add(positions, occlusion, edge, tone, PETAL_MATERIAL)


def build_sepals(builder, state, angles):
    samples_u, samples_v = SEPAL_GRID
    u = np.linspace(0.0, 1.0, samples_u)
    bend = 1.75 + 0.6 * u
    step = 0.42 / (samples_u - 1)
    radial = cumulative(np.sin(bend) * step)[:, None]
    height = cumulative(np.cos(bend) * step)[:, None]
    u2 = u[:, None]
    v = np.linspace(-1.0, 1.0, samples_v)[None, :]
    across = v * np.sqrt(np.clip(1.0 - u2, 0.0, None)) * np.clip(u2 * 5.0, 0.0, 1.0)
    theta = angles[:, None, None] + across[None] * 0.28
    radius = 0.035 + radial[None]
    elevation = np.broadcast_to(-0.01 + height + 0.02 * across * across, theta.shape)
    positions = np.stack([radius * np.cos(theta), elevation, radius * np.sin(theta)], axis=-1)
    positions = positions * state.head_scale + state.head_position
    occlusion = (0.4 + 0.6 * smoothstep(0.0, 0.5, u2))[None]
    builder.add(positions, occlusion, 0.0, (0.2 + 0.6 * u2)[None], GREEN_MATERIAL)


def build_stem(builder, state):
    if state.stem_grow < 0.005:
        return
    samples_u, samples_v = STEM_GRID
    fraction = state.stem_grow * np.linspace(0.0, 1.0, samples_u)[:, None]
    angle = np.linspace(0.0, 2.0 * math.pi, samples_v)[None, :]
    radius = mix(0.05, 0.032, fraction)
    ring = np.stack([np.cos(angle) * radius, np.zeros(np.broadcast_shapes(fraction.shape, angle.shape)), np.sin(angle) * radius], axis=-1)
    positions = (stem_center(fraction) + ring)[None]
    occlusion = (0.6 + 0.4 * fraction)[None]
    builder.add(positions, occlusion, 0.0, (0.25 + 0.35 * fraction)[None], GREEN_MATERIAL)


def build_leaf(builder, state, attach_fraction, yaw, grow):
    scale = grow * min(1.0, max(0.0, (state.stem_grow - attach_fraction) * 5.0))
    if scale < 0.02:
        return
    samples_u, samples_v = LEAF_GRID
    base = stem_center(attach_fraction)
    direction = normalize(np.array([math.cos(yaw), 0.45, math.sin(yaw)]))
    side = normalize(np.cross(direction, np.array([0.0, 1.0, 0.0])))
    lift = normalize(np.cross(side, direction))
    length = 0.7 * scale
    width = 0.28 * scale
    s = np.linspace(0.0, 1.0, samples_u)[:, None]
    across = np.linspace(-1.0, 1.0, samples_v)[None, :]
    outline = (
        np.clip(np.sin(math.pi * s), 0.0, None) ** 0.7
        * (1.0 + 0.07 * np.abs(np.sin(s * math.pi * 11.0)))
        * smoothstep(0.08, 0.2, s)
    )
    offset = across * outline * width
    droop = np.broadcast_to(-0.45 * s * s * length, offset.shape)
    positions = (
        base
        + direction * (np.broadcast_to(s, offset.shape) * length)[..., None]
        + side * offset[..., None]
        + lift * (np.abs(offset) * 0.5)[..., None]
        + np.array([0.0, 1.0, 0.0]) * droop[..., None]
    )[None]
    occlusion = (0.45 + 0.55 * smoothstep(0.0, 0.35, s))[None]
    builder.add(positions, occlusion, 0.0, (0.15 + 0.75 * s + 0.1 * np.abs(across))[None], GREEN_MATERIAL)


class RoseRenderer:
    def __init__(self):
        generator = np.random.default_rng(SEED)
        self.petals = PetalSet(generator)
        self.particles = ParticleSet(generator)
        self.sepal_angles = np.arange(SEPAL_COUNT) * 2.0 * math.pi / SEPAL_COUNT + 0.3
        self.columns = 0
        self.rows = 0
        self.cached_geometry_key = None
        self.cached_mesh = None
        self.raster_pool = ThreadPoolExecutor(max_workers=RASTER_WORKERS)

    def resize(self, columns, rows):
        if (columns, rows) == (self.columns, self.rows):
            return False
        self.columns = columns
        self.rows = rows
        cell_count = columns * rows
        self.supersample = MAX_SUPERSAMPLE if cell_count <= SUPERSAMPLE_CELL_LIMIT else 1
        self.sub_width = columns * self.supersample
        self.sub_height = rows * self.supersample
        self.focal = min(rows, columns / 2.0)
        sub_y, sub_x = np.divmod(np.arange(self.sub_width * self.sub_height), self.sub_width)
        self.cell_of_subpixel = (sub_y // self.supersample) * columns + sub_x // self.supersample
        row_index, column_index = np.divmod(np.arange(cell_count), columns)
        text_glyphs = SURFACE_TEXT[(row_index * TEXT_ROW_SHIFT + column_index) % len(SURFACE_TEXT)]
        self.surface_glyphs = np.where(text_glyphs == SPACE, ord("."), text_glyphs).astype(np.uint8)
        self.stars = StarSet(np.random.default_rng(SEED + columns * 1000 + rows), max(MIN_STARS, cell_count // CELLS_PER_STAR))
        self.encoder = FrameEncoder(row_index, column_index)
        return True

    def render(self, seconds):
        state = SceneState(seconds)
        cell_count = self.columns * self.rows
        self.prepare_camera(state)

        cell_linear = np.zeros((cell_count, 3))
        coverage = np.zeros(cell_count)
        if state.mesh_fade > 0.001:
            cell_linear, coverage = self.render_mesh(state)
        drawn = coverage > 0.0

        background_linear = self.bloom(cell_linear, drawn)
        foreground = linear_to_srgb8(cell_linear)
        background = linear_to_srgb8(background_linear)
        glyphs = np.where(drawn, self.surface_glyphs, SPACE).astype(np.uint8)

        self.draw_stars(seconds, foreground, glyphs, drawn)
        self.draw_particles(seconds, state, foreground, glyphs, drawn)
        return self.encoder, foreground, background, glyphs, drawn

    def prepare_camera(self, state):
        self.normal_rotation = (rotation_x(-state.pitch) @ rotation_y(state.yaw)).astype(np.float32)
        camera_target = np.array([0.0, state.target_y, 0.0])
        self.view_translation = (
            np.array([0.0, state.bob, state.distance]) - rotation_x(-state.pitch) @ camera_target
        ).astype(np.float32)

    def to_view(self, positions):
        return positions.astype(np.float32) @ self.normal_rotation.T + self.view_translation

    def project_cells(self, view):
        depth = np.maximum(view[..., 2], 1e-3)
        cell_x = self.columns * 0.5 + view[..., 0] / depth * 2.0 * self.focal
        cell_y = self.rows * 0.5 - view[..., 1] / depth * self.focal
        return cell_x, cell_y

    def render_mesh(self, state):
        geometry_key = (state.stem_grow, state.head_scale, state.leaf_grow, state.openness)
        if geometry_key != self.cached_geometry_key:
            builder = MeshBuilder()
            build_stem(builder, state)
            for (attach_fraction, yaw), grow in zip(LEAF_ATTACHMENTS, state.leaf_grow):
                build_leaf(builder, state, attach_fraction, yaw, grow)
            build_sepals(builder, state, self.sepal_angles)
            build_petals(builder, state, self.petals)
            self.cached_mesh = builder.build()
            self.cached_geometry_key = geometry_key
        positions, normals, occlusion, edge, tone, triangles, materials = self.cached_mesh

        view = self.to_view(positions)
        view_normals = normals @ self.normal_rotation.T
        cell_x, cell_y = self.project_cells(view)
        pixels, triangle_ids, weights = self.rasterize(
            (cell_x * self.supersample).astype(np.float32),
            (cell_y * self.supersample).astype(np.float32),
            view[:, 2].astype(np.float32),
            triangles,
        )
        cell_count = self.columns * self.rows
        if len(pixels) == 0:
            return np.zeros((cell_count, 3)), np.zeros(cell_count)

        corners = np.take(triangles, triangle_ids, axis=0)
        color = self.shade(view, view_normals, occlusion, edge, tone, corners, weights, materials[triangle_ids])
        color *= state.mesh_fade

        cells = self.cell_of_subpixel[pixels]
        counts = np.bincount(cells, minlength=cell_count).astype(np.float64)
        sums = np.stack([np.bincount(cells, weights=color[:, channel], minlength=cell_count) for channel in range(3)], axis=-1)
        samples_per_cell = self.supersample * self.supersample
        average = sums / np.maximum(counts, 1.0)[:, None]
        cell_linear = average * (0.55 + 0.45 * counts / samples_per_cell)[:, None]
        return cell_linear, counts / samples_per_cell

    def rasterize(self, screen_x, screen_y, depth, triangles):
        bounds = np.linspace(0, len(triangles), RASTER_WORKERS + 1).astype(np.int64)
        parts = list(
            self.raster_pool.map(
                lambda index: self.rasterize_part(screen_x, screen_y, depth, triangles, bounds[index], bounds[index + 1]),
                range(RASTER_WORKERS),
            )
        )
        pixel = np.concatenate([part[0] for part in parts])
        fragment_depth = np.concatenate([part[1] for part in parts])
        triangle_ids = np.concatenate([part[2] for part in parts])
        weights = np.concatenate([part[3] for part in parts])
        covered, fragments = self.resolve_depth(pixel, fragment_depth)
        return covered, triangle_ids[fragments], weights[fragments]

    def resolve_depth(self, pixel, fragment_depth):
        depth_buffer = np.full(self.sub_width * self.sub_height, np.inf, dtype=np.float32)
        np.minimum.at(depth_buffer, pixel, fragment_depth)
        nearest = np.nonzero(fragment_depth <= depth_buffer[pixel])[0]
        winner = np.full(self.sub_width * self.sub_height, -1, dtype=np.int64)
        winner[pixel[nearest]] = nearest
        covered = np.nonzero(winner >= 0)[0]
        return covered, winner[covered]

    def rasterize_part(self, screen_x, screen_y, depth, all_triangles, first_triangle, end_triangle):
        triangles = all_triangles[first_triangle:end_triangle]
        first, second, third = triangles[:, 0], triangles[:, 1], triangles[:, 2]
        first_x, first_y = screen_x[first], screen_y[first]
        second_x, second_y = screen_x[second], screen_y[second]
        third_x, third_y = screen_x[third], screen_y[third]

        min_x = np.maximum(np.ceil(np.minimum(np.minimum(first_x, second_x), third_x) - 0.5), 0).astype(np.int32)
        max_x = np.minimum(np.floor(np.maximum(np.maximum(first_x, second_x), third_x) - 0.5), self.sub_width - 1).astype(np.int32)
        min_y = np.maximum(np.ceil(np.minimum(np.minimum(first_y, second_y), third_y) - 0.5), 0).astype(np.int32)
        max_y = np.minimum(np.floor(np.maximum(np.maximum(first_y, second_y), third_y) - 0.5), self.sub_height - 1).astype(np.int32)
        area = (second_x - first_x) * (third_y - first_y) - (second_y - first_y) * (third_x - first_x)
        vertex_in_front = depth > 0.05
        in_front = vertex_in_front[first] & vertex_in_front[second] & vertex_in_front[third]
        candidates = np.nonzero(in_front & (min_x <= max_x) & (min_y <= max_y) & (np.abs(area) > 1e-9))[0]

        empty = (
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.int64),
            np.zeros((0, 3), dtype=np.float32),
        )
        if len(candidates) == 0:
            return empty
        origin_x = min_x[candidates].astype(np.float32) + 0.5
        origin_y = min_y[candidates].astype(np.float32) + 0.5
        ax, ay = first_x[candidates] - origin_x, first_y[candidates] - origin_y
        bx, by = second_x[candidates] - origin_x, second_y[candidates] - origin_y
        cx, cy = third_x[candidates] - origin_x, third_y[candidates] - origin_y
        inverse_area = 1.0 / area[candidates]
        depth_a, depth_b, depth_c = depth[first[candidates]], depth[second[candidates]], depth[third[candidates]]
        first_slope_x, first_slope_y = (by - cy) * inverse_area, (cx - bx) * inverse_area
        first_offset = (bx * cy - by * cx) * inverse_area
        second_slope_x, second_slope_y = (cy - ay) * inverse_area, (ax - cx) * inverse_area
        second_offset = (cx * ay - cy * ax) * inverse_area
        depth_from_first = depth_a - depth_c
        depth_from_second = depth_b - depth_c
        coefficients = np.empty((len(candidates), 9), dtype=np.float32)
        coefficients[:, 0] = first_slope_x
        coefficients[:, 1] = first_slope_y
        coefficients[:, 2] = first_offset
        coefficients[:, 3] = second_slope_x
        coefficients[:, 4] = second_slope_y
        coefficients[:, 5] = second_offset
        coefficients[:, 6] = depth_from_first * first_slope_x + depth_from_second * second_slope_x
        coefficients[:, 7] = depth_from_first * first_slope_y + depth_from_second * second_slope_y
        coefficients[:, 8] = depth_c + depth_from_first * first_offset + depth_from_second * second_offset

        span_x = max_x[candidates] - min_x[candidates] + 1
        span_y = max_y[candidates] - min_y[candidates] + 1
        counts = span_x * span_y
        owner = np.repeat(np.arange(len(candidates), dtype=np.int32), counts)
        local = np.arange(owner.size, dtype=np.int32) - np.repeat((np.cumsum(counts) - counts).astype(np.int32), counts)
        local_y, local_x = np.divmod(local, span_x[owner])
        sample_x = local_x.astype(np.float32)
        sample_y = local_y.astype(np.float32)

        row = np.take(coefficients, owner, axis=0)
        weight_first = row[:, 0] * sample_x + row[:, 1] * sample_y + row[:, 2]
        weight_second = row[:, 3] * sample_x + row[:, 4] * sample_y + row[:, 5]
        weight_third = 1.0 - weight_first - weight_second
        inside = np.nonzero(
            (weight_first >= EDGE_TOLERANCE) & (weight_second >= EDGE_TOLERANCE) & (weight_third >= EDGE_TOLERANCE)
        )[0]
        row = np.take(row, inside, axis=0)
        sample_x = sample_x[inside]
        sample_y = sample_y[inside]
        owner = owner[inside]
        fragment_depth = row[:, 6] * sample_x + row[:, 7] * sample_y + row[:, 8]
        base_pixel = (min_y[candidates] * self.sub_width + min_x[candidates]).astype(np.int64)
        pixel = base_pixel[owner] + local_y[inside] * self.sub_width + local_x[inside]

        covered, fragments = self.resolve_depth(pixel, fragment_depth)
        won = np.take(row, fragments, axis=0)
        won_x = sample_x[fragments]
        won_y = sample_y[fragments]
        weight_first = won[:, 0] * won_x + won[:, 1] * won_y + won[:, 2]
        weight_second = won[:, 3] * won_x + won[:, 4] * won_y + won[:, 5]
        weights = np.stack([weight_first, weight_second, 1.0 - weight_first - weight_second], axis=-1)
        return covered, fragment_depth[fragments], candidates[owner[fragments]] + first_triangle, weights

    @staticmethod
    def shade(view, view_normals, occlusion, edge, tone, corners, weights, materials):
        def interpolate(values):
            return (
                np.take(values, corners[:, 0], axis=0) * weights[:, 0:1]
                + np.take(values, corners[:, 1], axis=0) * weights[:, 1:2]
                + np.take(values, corners[:, 2], axis=0) * weights[:, 2:3]
            )

        position = interpolate(view)
        normal = normalize(interpolate(view_normals))
        pixel_occlusion = interpolate(occlusion[:, None])[:, 0]
        pixel_edge = interpolate(edge[:, None])[:, 0]
        pixel_tone = interpolate(tone[:, None])[:, 0]
        to_camera = normalize(-position)
        facing = np.einsum("ij,ij->i", normal, to_camera)
        normal = normal * np.where(facing < 0.0, -1.0, 1.0)[:, None]
        facing = np.abs(facing)

        light_dot = normal @ KEY_LIGHT
        wrapped = np.clip((light_dot + WRAP) / (1.0 + WRAP), 0.0, 1.0)
        rim = (1.0 - np.clip(facing, 0.0, 1.0)) ** 3
        half_vector = normalize(KEY_LIGHT + to_camera)
        specular = np.clip(np.einsum("ij,ij->i", normal, half_vector), 0.0, 1.0) ** SPECULAR_POWER

        petal_luminance = (
            (AMBIENT + 0.85 * wrapped + 0.25 * rim * wrapped) * pixel_occlusion
            + pixel_edge * 0.35 * wrapped
            + specular * (0.2 + 0.6 * pixel_edge)
        )
        green_luminance = (AMBIENT + 0.9 * wrapped) * pixel_occlusion + 0.15 * rim + specular * 0.15
        is_petal = materials == PETAL_MATERIAL
        return np.where(
            is_petal[:, None],
            lookup_tone_gradient(PETAL_TABLE, pixel_tone, np.clip(petal_luminance * PETAL_EXPOSURE, 0.0, 1.0) ** PETAL_CONTRAST),
            lookup_tone_gradient(GREEN_TABLE, pixel_tone, np.clip(green_luminance * GREEN_EXPOSURE, 0.0, 1.0) ** GREEN_CONTRAST),
        )

    def bloom(self, cell_linear, drawn):
        luma = cell_linear @ LUMA_WEIGHTS
        source = np.where(drawn, np.clip((luma - BLOOM_THRESHOLD) / (1.0 - BLOOM_THRESHOLD), 0.0, 1.0), 0.0)
        source = source.reshape(self.rows, self.columns)
        glow = box_blur(box_blur(source, BLOOM_RADIUS_X, 1), BLOOM_RADIUS_Y, 0).ravel()
        hazed = ~drawn | (luma < DIM_LUMA)
        strength = np.where(hazed, np.minimum(1.0, glow * BLOOM_GAIN), 0.0)
        return strength[:, None] * HAZE_COLOR

    def draw_stars(self, seconds, foreground, glyphs, drawn):
        alpha = float(smootherstep(STARS_START, STARS_FULL, seconds))
        if alpha <= 0.0:
            return
        stars = self.stars
        twinkle = 0.5 + 0.5 * np.sin(stars.rate * seconds + stars.phase)
        brightness = (0.12 + 0.7 * twinkle * twinkle) * alpha
        column = (np.mod(stars.x + stars.drift * seconds, 1.0) * self.columns).astype(np.int64)
        row = (stars.y * self.rows).astype(np.int64)
        cell = np.clip(row * self.columns + column, 0, self.columns * self.rows - 1)
        free = ~drawn[cell]
        cell = cell[free]
        foreground[cell] = np.rint(STAR_COLOR * brightness[free][:, None]).astype(np.uint8)
        glyphs[cell] = stars.glyph[free]
        drawn[cell] = True

    def draw_particles(self, seconds, state, foreground, glyphs, drawn):
        alpha = float(smootherstep(0.0, 0.25, seconds)) * (1.0 - float(smootherstep(CLUSTER_END, BUD_END, seconds)))
        if alpha <= 0.01:
            return
        particles = self.particles
        bud = state.head_position + np.array([0.0, 0.12 * state.head_scale, 0.0])
        target_x, target_y = self.project_cells(self.to_view(bud[None]))
        start_x = particles.start_x * self.columns
        start_y = particles.start_y * self.rows
        drift = 0.35 * float(smootherstep(0.0, GATHER_END, seconds))
        gather = float(smootherstep(GATHER_END, CLUSTER_END, seconds))
        fraction = drift + (1.0 - drift) * gather * 0.94
        swirl = particles.phase + 4.0 * seconds
        x = start_x + (target_x[0] - start_x) * fraction + np.cos(swirl) * 1.6 * gather * particles.cluster_radius
        y = start_y + (target_y[0] - start_y) * fraction + np.sin(swirl) * 0.8 * gather * particles.cluster_radius
        twinkle = 0.55 + 0.45 * np.sin(11.0 * seconds + particles.phase)
        inside = (x >= 0.0) & (x < self.columns) & (y >= 0.0) & (y < self.rows)
        cell = y[inside].astype(np.int64) * self.columns + x[inside].astype(np.int64)
        base_color = PARTICLE_WHITE + (PARTICLE_TINT - PARTICLE_WHITE) * gather
        foreground[cell] = np.rint(np.clip(base_color * (twinkle[inside] * alpha)[:, None], 0.0, 255.0)).astype(np.uint8)
        clustered = gather > 0.5
        glyphs[cell] = np.where(
            clustered & (twinkle[inside] > 0.8), ord("*"), np.where(clustered, ord("+"), ord("."))
        ).astype(np.uint8)
        drawn[cell] = True

class FrameEncoder:
    def __init__(self, row_index, column_index):
        record = np.zeros((len(row_index), RECORD_WIDTH), dtype=np.uint8)
        record[:, 0:2] = np.frombuffer(b"\x1b[", dtype=np.uint8)
        record[:, 2:5] = DIGITS[row_index + 1]
        record[:, 5:10] = np.frombuffer(b";001H", dtype=np.uint8)
        record[:, 10:17] = np.frombuffer(b"\x1b[48;2;", dtype=np.uint8)
        record[:, 29:36] = np.frombuffer(b"\x1b[38;2;", dtype=np.uint8)
        for position in (20, 24, 39, 43):
            record[:, position] = ord(";")
        for position in (28, 47):
            record[:, position] = ord("m")
        self.record = record
        self.row_starts = column_index == 0
        self.cell_numbers = np.arange(len(row_index))
        cell_offsets = self.cell_numbers.astype(np.int64)[:, None] * RECORD_WIDTH
        self.segment_starts = (cell_offsets + np.array(SEGMENT_STARTS)).ravel()
        self.segment_lengths = np.tile(np.array(SEGMENT_LENGTHS, dtype=np.int64), len(row_index))

    def encode(self, foreground, background, glyphs, drawn):
        record = self.record
        record[:, 48] = glyphs

        background_packed = (background[:, 0].astype(np.int32) << 16) | (background[:, 1].astype(np.int32) << 8) | background[:, 2]
        foreground_packed = (foreground[:, 0].astype(np.int32) << 16) | (foreground[:, 1].astype(np.int32) << 8) | foreground[:, 2]
        background_changed = np.concatenate([[True], background_packed[1:] != background_packed[:-1]])
        last_drawn = np.maximum.accumulate(np.where(drawn, self.cell_numbers, -1))
        previous_drawn = np.concatenate([[-1], last_drawn[:-1]])
        foreground_changed = drawn & (
            (previous_drawn < 0) | (foreground_packed[np.maximum(previous_drawn, 0)] != foreground_packed)
        )

        background_cells = np.nonzero(background_changed)[0]
        for start, channel in ((17, 0), (21, 1), (25, 2)):
            record[background_cells, start : start + 3] = np.take(DIGITS, background[background_cells, channel], axis=0)
        foreground_cells = np.nonzero(foreground_changed)[0]
        for start, channel in ((36, 0), (40, 1), (44, 2)):
            record[foreground_cells, start : start + 3] = np.take(DIGITS, foreground[foreground_cells, channel], axis=0)

        selected = np.stack(
            [self.row_starts, background_changed, foreground_changed, np.ones_like(drawn)], axis=-1
        ).ravel()
        segment_starts = self.segment_starts[selected]
        segment_lengths = self.segment_lengths[selected]
        output_offsets = np.cumsum(segment_lengths) - segment_lengths
        byte_positions = np.repeat(segment_starts - output_offsets, segment_lengths) + np.arange(
            int(segment_lengths.sum()), dtype=np.int64
        )
        return np.take(record.reshape(-1), byte_positions).tobytes()


class Terminal:
    ENTER = b"\x1b]11;#000000\x07\x1b[?1049h\x1b[?25l\x1b[0m\x1b[48;2;0;0;0m\x1b[2J"
    LEAVE = b"\x1b[?2026l\x1b[0m\x1b[2J\x1b[?25h\x1b[?1049l\x1b]111\x07"

    def __enter__(self):
        self.windows = os.name == "nt"
        self.saved_attributes = None
        self.saved_console_mode = None
        if self.windows:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            self.console_handle = kernel32.GetStdHandle(-11)
            mode = ctypes.c_uint32()
            if kernel32.GetConsoleMode(self.console_handle, ctypes.byref(mode)):
                self.saved_console_mode = mode.value
                kernel32.SetConsoleMode(self.console_handle, mode.value | 0x0001 | 0x0004)
        elif sys.stdin.isatty():
            import termios
            import tty

            self.input_descriptor = sys.stdin.fileno()
            self.saved_attributes = termios.tcgetattr(self.input_descriptor)
            tty.setcbreak(self.input_descriptor)
        self.write(self.ENTER)
        return self

    def __exit__(self, *_):
        self.write(self.LEAVE)
        if self.windows and self.saved_console_mode is not None:
            import ctypes

            ctypes.windll.kernel32.SetConsoleMode(self.console_handle, self.saved_console_mode)
        elif self.saved_attributes is not None:
            import termios

            termios.tcsetattr(self.input_descriptor, termios.TCSADRAIN, self.saved_attributes)
        return False

    @staticmethod
    def write(data):
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()

    @staticmethod
    def size():
        columns, rows = shutil.get_terminal_size((120, 40))
        return (
            min(MAX_GRID_DIMENSION, max(MIN_COLUMNS, columns)),
            min(MAX_GRID_DIMENSION, max(MIN_ROWS, rows)),
        )

    def exit_requested(self):
        if self.windows:
            import msvcrt

            while msvcrt.kbhit():
                if msvcrt.getwch() in ("\x1b", "q", "Q"):
                    return True
            return False
        if self.saved_attributes is None:
            return False
        import select

        if not select.select([self.input_descriptor], [], [], 0.0)[0]:
            return False
        pressed = os.read(self.input_descriptor, 64)
        return b"\x1b" in pressed or b"q" in pressed or b"Q" in pressed


class FrameWriter:
    def __init__(self, terminal):
        self.terminal = terminal
        self.frames = queue.Queue(maxsize=1)
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        while (frame := self.frames.get()) is not None:
            if not isinstance(frame, bytes):
                encoder, *cells = frame
                frame = encoder.encode(*cells)
            self.terminal.write(SYNC_BEGIN + frame + SYNC_END)

    def submit(self, frame):
        self.frames.put(frame)

    def close(self):
        self.frames.put(None)
        self.thread.join()


def handle_termination(*_):
    raise SystemExit(0)


def main():
    signal.signal(signal.SIGTERM, handle_termination)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, handle_termination)
    renderer = RoseRenderer()
    try:
        with Terminal() as terminal:
            writer = FrameWriter(terminal)
            try:
                start = time.perf_counter()
                next_frame = start
                while not terminal.exit_requested():
                    if renderer.resize(*terminal.size()):
                        writer.submit(b"\x1b[0m\x1b[48;2;0;0;0m\x1b[2J")
                    writer.submit(renderer.render(time.perf_counter() - start))
                    next_frame += FRAME_SECONDS
                    remaining = next_frame - time.perf_counter()
                    if remaining > 0.0:
                        time.sleep(remaining)
                    else:
                        next_frame = time.perf_counter()
            finally:
                writer.close()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
