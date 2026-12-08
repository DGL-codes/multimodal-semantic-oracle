"""Video encoding and manifests shared by the reference and variant generators."""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


PACKAGE = Path(__file__).resolve().parents[1]
DEMO = "video_demo.json"
DYN_TEX_DATASET_ID = "DynTexVideo"
CDNET_DATASET_ID = "CDnet2014Video"
AGENTS = tuple(f"agent-{number}" for number in range(1, 51))
FPS = 25
REFERENCE_FRAMES = 10 * FPS
RESOLUTIONS = ((720, 576), (600, 480), (480, 384))
CRF_RANGE = (18, 24)
MAX_OFFSET_FRAMES = 5
MAX_BRIGHTNESS_LEVELS = 5  # 5 / 255 is within the requested 0.02.
BAD_RATIOS = (10, 20, 30, 40, 50)
MODES = ("num", "trend")
TREND_SPLIT_SECONDS = (4, 5, 6)
TREND_FADE_FRAMES = 0
TREND_FRAMES = REFERENCE_FRAMES
TREND_MIN_OFFSET_LEVELS = 18.0
TREND_MIN_GAP_LEVELS = 2.0 * TREND_MIN_OFFSET_LEVELS


class VideoFrameCountError(ValueError):
    pass


@dataclass(frozen=True)
class VideoProfile:
    width: int
    height: int
    crf: int
    brightness_levels: int
    start_offset_frames: int

    @property
    def frame_count(self) -> int:
        return REFERENCE_FRAMES - self.start_offset_frames


def video_profile(seed: int, batch_index: int, agent: str) -> VideoProfile:
    rng = random.Random(f"dyntex:honest:{seed}:{batch_index}:{agent}")
    width, height = rng.choice(RESOLUTIONS)
    return VideoProfile(width, height, rng.randint(*CRF_RANGE),
                        rng.randint(-MAX_BRIGHTNESS_LEVELS, MAX_BRIGHTNESS_LEVELS),
                        rng.randint(0, MAX_OFFSET_FRAMES))


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_video_manifest(path: Path, agents: tuple[str, ...], limit: int | None = None) -> dict:
    data = read_json(path)
    batches = data["job"]["batches"]
    indices = [batch["batchIndex"] for batch in batches]
    if (not batches or any(type(index) is not int or index < 1 for index in indices)
            or len(set(indices)) != len(indices)):
        raise ValueError(f"Expected unique positive batchIndex values in {path}")
    if limit is not None and not 1 <= limit <= len(batches):
        raise ValueError(f"--batches must be between 1 and {len(batches)}")

    batches = sorted(batches, key=lambda batch: batch["batchIndex"])[:limit]
    expected = set(agents)
    responses = set()
    for batch in batches:
        items = batch["items"]
        if (batch["itemCount"] != len(agents) or len(items) != len(agents)
                or {item["agent"] for item in items} != expected
                or len({item["object"] for item in items}) != 1):
            raise ValueError(f"Batch {batch['batchIndex']} must contain one object and one report per expected Agent")
        for item in items:
            raw = item["response"]
            response = PurePosixPath(raw)
            if (len(response.parts) != 3 or response.parts[:2] != ("videos", item["agent"])
                    or response.suffix != ".mp4" or "\\" in raw or ":" in raw):
                raise ValueError(f"Invalid video response path in {path}: {raw}")
            if response in responses or not (path.parent / response).is_file():
                raise ValueError(f"Duplicate or missing video in {path}: {response}")
            responses.add(response)
    data["job"]["batches"] = batches
    return data


def link_or_copy(source: Path, target: Path) -> None:
    """Keep complete dataset subdirectories without duplicating unchanged files when possible."""
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        if target.exists():
            raise
        shutil.copyfile(source, target)


def find_ffmpeg(explicit: str | None) -> str:
    executable = explicit or shutil.which("ffmpeg")
    if executable is None:
        try:
            from imageio_ffmpeg import get_ffmpeg_exe
        except ImportError as exc:
            raise ValueError("FFmpeg not found. Install imageio-ffmpeg or pass --ffmpeg PATH.") from exc
        executable = get_ffmpeg_exe()
    result = subprocess.run([executable, "-hide_banner", "-encoders"], capture_output=True,
                            text=True, encoding="utf-8", errors="replace", check=False)
    if result.returncode or not any("libx264" in line.split() for line in result.stdout.splitlines()):
        raise ValueError(f"FFmpeg must provide the libx264 encoder: {executable}")
    return executable


def _encode(ffmpeg: str, source: Path, target: Path, filters: str, crf: int, frame_count: int,
            *, input_options: tuple[str, ...] = ()) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    args = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-n", *input_options, "-i", str(source),
            "-filter_complex_threads", "1", "-filter_complex", filters, "-map", "[out]",
            "-map_metadata", "-1", "-an", "-c:v", "libx264", "-preset", "veryfast",
            "-threads", "2", "-pix_fmt", "yuv420p", "-crf", str(crf), "-r", str(FPS),
            "-movflags", "+faststart", "-progress", "pipe:1", "-nostats", str(target)]
    result = subprocess.run(args, capture_output=True, text=True, encoding="utf-8",
                            errors="replace", check=False)
    if result.returncode:
        raise ValueError(f"FFmpeg failed for {source}: {result.stderr.strip()}")
    frames = [int(line.split("=", 1)[1]) for line in result.stdout.splitlines() if line.startswith("frame=")]
    if not frames or frames[-1] != frame_count:
        target.unlink(missing_ok=True)
        raise VideoFrameCountError(f"Expected {frame_count} decoded frames from {source}, got {frames[-1] if frames else 0}")


def encode_reference(ffmpeg: str, source: Path, target: Path) -> None:
    filters = f"[0:v:0]trim=end_frame={REFERENCE_FRAMES},scale=720:576,settb=1/{FPS},setpts=N[out]"
    _encode(ffmpeg, source, target, filters, 0, REFERENCE_FRAMES)


def encode_frame_reference(ffmpeg: str, pattern: Path, first_frame: int, target: Path) -> None:
    """Assign a 25 fps playback timeline to 250 consecutive reference images."""
    filters = f"[0:v:0]trim=end_frame={REFERENCE_FRAMES},scale=720:576,settb=1/{FPS},setpts=N[out]"
    _encode(ffmpeg, pattern, target, filters, 0, REFERENCE_FRAMES,
            input_options=("-f", "image2", "-framerate", str(FPS), "-start_number", str(first_frame),
                           "-start_number_range", "1"))


def reference_frame_luma_means(ffmpeg: str, source: Path) -> list[float]:
    """解码独立无损参考前 250 帧的逐帧平均灰度亮度（0–255）。"""
    width, height = 90, 72
    frame_bytes = width * height
    args = [
        ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error",
        "-i", str(source), "-map", "0:v:0", "-an", "-sn", "-dn",
        "-vf", f"trim=end_frame={REFERENCE_FRAMES},scale={width}:{height}:flags=area,format=gray",
        "-pix_fmt", "gray", "-f", "rawvideo", "pipe:1",
    ]
    result = subprocess.run(args, capture_output=True, check=False)
    if result.returncode:
        stderr = result.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"FFmpeg failed reading reference luma {source}: {stderr}")
    expected_bytes = REFERENCE_FRAMES * frame_bytes
    if len(result.stdout) != expected_bytes:
        got_frames = len(result.stdout) // frame_bytes
        raise VideoFrameCountError(
            f"Expected {REFERENCE_FRAMES} reference frames from {source}, got {got_frames}"
        )
    raw = result.stdout
    return [sum(raw[idx * frame_bytes:(idx + 1) * frame_bytes]) / frame_bytes for idx in range(REFERENCE_FRAMES)]


def choose_trend_windows_and_offsets(frame_means: list[float], seed: int, batch_index: int) -> dict:
    """在参考视频中段随机选取切分点划分为前后两段，并计算零均值对称亮度反转偏移。"""
    if len(frame_means) < REFERENCE_FRAMES:
        raise ValueError(f"Expected at least {REFERENCE_FRAMES} reference luma values, got {len(frame_means)}")
    split_s = random.Random(f"video:trend:{seed}:{batch_index}").choice(TREND_SPLIT_SECONDS)
    split_frame = split_s * FPS
    first_level = sum(frame_means[:split_frame]) / split_frame
    second_level = sum(frame_means[split_frame:REFERENCE_FRAMES]) / (REFERENCE_FRAMES - split_frame)
    diff = first_level - second_level
    # 原本前亮后暗或相等（diff >= 0）改为前暗后亮；原本前暗后亮（diff < 0）改为前亮后暗。
    magnitude = max(abs(diff), TREND_MIN_GAP_LEVELS)
    target_diff = -magnitude if diff >= 0.0 else magnitude
    first_offset = (target_diff - diff) / 2.0
    second_offset = -first_offset
    return {
        "split_second": split_s,
        "split_frame": split_frame,
        "reference_windows_s": [[0, split_s], [split_s, REFERENCE_FRAMES // FPS]],
        "reference_windows_frames": [[0, split_frame], [split_frame, REFERENCE_FRAMES]],
        "levels_before": [first_level, second_level],
        "target_difference": target_diff,
        "offset_levels_by_window": [first_offset, second_offset],
        "fade_frames": TREND_FADE_FRAMES,
    }


def _lutrgb_filter(offset: float, enable: str | None = None) -> str:
    """构造单次 RGB 亮度偏移滤镜（可附加逐帧 enable 条件）。"""
    expr = f"'clip(val{offset:+.6f},0,255)'"
    base = f"lutrgb=r={expr}:g={expr}:b={expr}"
    return f"{base}:enable='{enable}'" if enable is not None else base


def _report_suffix_filter(profile: VideoProfile) -> str:
    """构造与诚实报告完全一致的裁剪、缩放、亮度偏移与时间戳后缀滤镜。"""
    brightness = f"'clip(val{profile.brightness_levels:+d},0,255)'"
    return (f"trim=start_frame={profile.start_offset_frames}:end_frame={REFERENCE_FRAMES},"
            f"scale={profile.width}:{profile.height},format=rgb24,"
            f"lutrgb=r={brightness}:g={brightness}:b={brightness},settb=1/{FPS},setpts=N[out]")


def _trend_brightness_filter(profile: VideoProfile,
                             windows_frames: tuple[tuple[int, int], tuple[int, int]],
                             offsets: tuple[float, float]) -> str:
    """构造前后两段式亮度趋势反转滤镜链（无淡入淡出，合并基础亮度偏移，每帧仅命中一次）。"""
    (ref_s1, ref_e1), (ref_s2, ref_e2) = windows_frames
    if not (ref_s1 == 0 and profile.start_offset_frames < ref_e1 == ref_s2 < ref_e2 == REFERENCE_FRAMES):
        raise ValueError(f"Invalid two-segment trend windows on reference axis: {windows_frames}")

    # trim(start_frame=offset) 之后帧号 n 从 0 开始，需减去 start_offset_frames 对齐。
    local_split = ref_e1 - profile.start_offset_frames
    base_bri = float(profile.brightness_levels)
    return ",".join([
        _lutrgb_filter(base_bri + float(offsets[0]), f"lt(n,{local_split})"),
        _lutrgb_filter(base_bri + float(offsets[1]), f"gte(n,{local_split})"),
    ])


def encode_report(ffmpeg: str, source: Path, target: Path, profile: VideoProfile) -> None:
    """从独立无损参考单次编码生成诚实候选视频。"""
    graph = f"[0:v:0]{_report_suffix_filter(profile)}"
    _encode(ffmpeg, source, target, graph, profile.crf, profile.frame_count)


def encode_polluted_report(ffmpeg: str, source: Path, target: Path, profile: VideoProfile,
                           *, mode: str, trend_start: int | None = None,
                           trend_windows: tuple[tuple[int, int], tuple[int, int]] | None = None,
                           trend_offsets: tuple[float, float] | None = None) -> None:
    """从独立无损参考一步编码生成污染视频，消除二次有损重编码差异。"""
    del trend_start  # 保留参数签名以兼容旧调用方；trend 模式采用双窗口亮度趋势反转。
    if mode == "num":
        # 720×576 参考帧半宽/半高均为偶数，在 yuv420 域精确互换左上与右下象限。
        edit = ("[0:v:0]split=3[canvas][tl_in][br_in];"
                "[tl_in]crop=iw/2:ih/2:0:0[tl];"
                "[br_in]crop=iw/2:ih/2:iw/2:ih/2[br];"
                "[canvas][tl]overlay=x=main_w/2:y=main_h/2:format=yuv420:shortest=1[step1];"
                "[step1][br]overlay=x=0:y=0:format=yuv420:shortest=1[edited];")
        graph = f"{edit}[edited]{_report_suffix_filter(profile)}"
    elif mode == "trend":
        if trend_windows is None or trend_offsets is None or len(trend_windows) != 2 or len(trend_offsets) != 2:
            raise ValueError("trend mode requires two reference windows and two offset levels")
        trend_filter = _trend_brightness_filter(profile, trend_windows, trend_offsets)
        graph = (f"[0:v:0]trim=start_frame={profile.start_offset_frames}:end_frame={REFERENCE_FRAMES},"
                 f"scale={profile.width}:{profile.height},format=rgb24,"
                 f"{trend_filter},settb=1/{FPS},setpts=N[out]")
    else:
        raise ValueError(f"Unknown video pollution mode: {mode}")

    _encode(ffmpeg, source, target, graph, profile.crf, profile.frame_count)
