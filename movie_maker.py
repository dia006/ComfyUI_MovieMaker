#!/usr/bin/env python3
"""MiniMax H3 chained image-to-video movie maker for ComfyUI Desktop.

Workflow: inputs/<scene>/start.* + script.json  ->  segments/  ->  output/<scene>.mp4
"""
from __future__ import annotations

import argparse, copy, hashlib, json, os, random, re, shutil, subprocess, sys, time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None  # type: ignore
try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None  # type: ignore

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def die(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr); raise SystemExit(1)


def find_ffmpeg(explicit: str | None = None) -> str | None:
    if explicit:
        return explicit if Path(explicit).exists() else shutil.which(explicit)
    return shutil.which("ffmpeg")


@dataclass
class Segment:
    index: int
    prompt: str
    duration: float = 10.0
    seed: int | None = None
    start_image: str | None = None
    continuity_prefix: str = ""

    @property
    def start_time(self) -> float:
        return 0.0  # computed by Scene after sorting

    @property
    def slug(self) -> str:
        words = re.findall(r"[a-z0-9]+", self.prompt.lower())
        return "-".join(words[:4])[:32] or f"seg{self.index+1:03d}"

    def clip_prefix(self) -> str:
        return f"movie_maker/{self.slug}_{self.index+1:03d}"


@dataclass
class Scene:
    name: str
    root: Path
    start_image: Path
    segments: list[Segment] = field(default_factory=list)
    duration_per_segment: float = 10.0
    base_seed: int = 42
    seed_increment: int = 1
    steps_dir: Path = Path('steps')
    frames_dir: Path = Path('steps/frames')

    @property
    def total_duration(self) -> float:
        return sum(s.duration for s in self.segments)


# ---------------------------------------------------------------------------
# Script parsing
# ---------------------------------------------------------------------------

def _require(cond: bool, msg: str) -> None:
    if not cond:
        die(msg)


def _seg_from_mapping(m: dict, idx: int, scene: Scene) -> Segment:
    prompt = m.get("prompt") or m.get("text") or m.get("description")
    _require(isinstance(prompt, str) and prompt.strip(),
             f"segment {idx}: missing 'prompt'")
    dur = float(m.get("duration", m.get("seconds", scene.duration_per_segment)))
    _require(dur > 0, f"segment {idx}: duration must be > 0")
    return Segment(index=idx, prompt=prompt.strip(), duration=dur,
                   seed=m.get("seed"), start_image=m.get("start_image"))


def _seg_from_string(line: str, idx: int, scene: Scene) -> Segment:
    m = re.match(r"^\s*\[(\d+(?:\.\d+)?)\s*[-\u2013]\s*(\d+(?:\.\d+)?)\s*s?\]\s*(.*)$", line)
    if m:
        return Segment(index=idx, prompt=m.group(3).strip(),
                       duration=max(float(m.group(2)) - float(m.group(1)), 0.1))
    m = re.match(r"^\s*\[(\d+(?:\.\d+)?)\s*s\]\s*(.*)$", line)
    if m:
        return Segment(index=idx, prompt=m.group(2).strip(), duration=max(float(m.group(1)), 0.1))
    m = re.match(r"^\s*(?:\d+[.):]\s*)?(.*)$", line)
    return Segment(index=idx, prompt=m.group(1).strip(), duration=scene.duration_per_segment)


def parse_script(path: Path, scene: Scene) -> list[Segment]:
    if not path.exists():
        die(f"script not found: {path}")
    if path.suffix.lower() == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            die(f"invalid JSON in {path}: {e}")
        if isinstance(data, dict):
            for key in ("duration_per_segment", "segment_duration"):
                if key in data:
                    scene.duration_per_segment = float(data[key])
            for key in ("base_seed", "seed"):
                if key in data:
                    scene.base_seed = int(data[key])
            if "seed_increment" in data:
                scene.seed_increment = int(data["seed_increment"])
            if "start_image" in data and data["start_image"]:
                scene.start_image = scene.root / str(data["start_image"])
            raw = data.get("segments") or data.get("shots") or data.get("script")
            if raw is None:
                raw = data.get("prompts")
                if isinstance(raw, list):
                    raw = [{"prompt": p} for p in raw]
            _require(isinstance(raw, list) and raw, "script JSON needs non-empty 'segments' list")
            return [_seg_from_mapping(x, i, scene) if isinstance(x, dict)
                    else _seg_from_string(str(x), i, scene) for i, x in enumerate(raw)]
        if isinstance(data, list) and data:
            return [_seg_from_mapping(x, i, scene) if isinstance(x, dict)
                    else _seg_from_string(str(x), i, scene) for i, x in enumerate(data)]
        die("script JSON must be an object or list")
    # .txt / .md: one segment per non-empty line
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()
             if ln.strip() and not ln.strip().startswith("#")]
    _require(bool(lines), f"script is empty: {path}")
    return [_seg_from_string(ln, i, scene) for i, ln in enumerate(lines)]


def discover_scene(scene_dir: Path) -> Scene:
    _require(scene_dir.is_dir(), f"scene folder not found: {scene_dir}")
    scripts = sorted(p for p in scene_dir.iterdir() if p.suffix.lower() in {".json", ".txt", ".md"})
    _require(bool(scripts), f"no script (.json/.txt/.md) in {scene_dir}")
    script = scripts[0]
    starts = sorted(p for p in scene_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    _require(bool(starts), f"no starting image in {scene_dir}")
    scene = Scene(name=scene_dir.name, root=scene_dir, start_image=starts[0])
    scene.segments = parse_script(script, scene)
    _require(scene.start_image.exists(), f"start image not found: {scene.start_image}")
    return scene


def discover_all(inputs: Path) -> list[Scene]:
    if not inputs.is_dir():
        die(f"inputs folder not found: {inputs}")
    scenes = []
    for d in sorted(p for p in inputs.iterdir() if p.is_dir()):
        try:
            scenes.append(discover_scene(d))
        except SystemExit:
            log(f"skipping {d.name}: missing script or start image")
    _require(bool(scenes), f"no usable scene folders under {inputs}")
    return scenes



# ---------------------------------------------------------------------------
# Config, ComfyUI client, ffmpeg helpers
# ---------------------------------------------------------------------------

def resolve_workflow(explicit):
    if explicit:
        q = Path(explicit)
        _require(q.is_file(), f"workflow not found: {q}")
        return q
    for cand in ("video_minimax_h3_i2v_api.json", "workflow_api.json", "workflow.json"):
        if Path(cand).is_file():
            return Path(cand)
    die("API workflow not found: pass --workflow <file> or place video_minimax_h3_i2v_api.json next to movie_maker.py")


@dataclass
class Config:
    server: str = "127.0.0.1:8188"
    workflow: str | None = None
    width: int = 864
    height: int = 480
    turbo: bool = False
    steps: int = 20
    turbo_steps: int = 8
    fps: int = 24
    poll_interval: float = 3.0
    timeout: float = 3600.0
    resume: bool = False
    dry_run: bool = False
    force_assembly: bool = False
    output_dir: Path = Path("output")
    steps_root: Path = Path("steps")
    global_prompt_prefix: str = ""
    ffmpeg: str | None = None

    def __post_init__(self):
        if not self.dry_run:
            self.ffmpeg = find_ffmpeg(self.ffmpeg) or die("ffmpeg not found on PATH (required)")


class ComfyClient:
    """Minimal ComfyUI HTTP client: upload, queue API workflow, poll, download."""

    def __init__(self, cfg):
        if requests is None:
            die("requests is required: pip install requests Pillow")
        self.cfg = cfg
        self.base = "http://" + cfg.server.rstrip("/")
        self.workflow_path = resolve_workflow(cfg.workflow)

    def ensure_reachable(self):
        try:
            r = requests.get(self.base + "/system_stats", timeout=10)
            r.raise_for_status()
        except Exception as exc:
            die(f"cannot reach ComfyUI at {self.base} ({exc}). Is ComfyUI Desktop running?")

    def upload_image(self, path):
        with path.open("rb") as fh:
            r = requests.post(self.base + "/upload/image",
                              files={"image": (path.name, fh)},
                              data={"overwrite": "true"}, timeout=120)
        r.raise_for_status()
        info = r.json()
        return (info["subfolder"] + "/" + info["name"]) if info.get("subfolder") else info["name"]

    @staticmethod
    def _set(wf, node, key, value):
        if node in wf and isinstance(wf[node].get("inputs"), dict):
            wf[node]["inputs"][key] = value

    def build_prompt(self, *, prompt_text, uploaded, duration, seed, filename_prefix):
        wf = copy.deepcopy(json.loads(self.workflow_path.read_text(encoding="utf-8")))
        self._set(wf, "114", "image", uploaded)
        self._set(wf, "105:104", "prompt", prompt_text)
        self._set(wf, "105:104", "width", self.cfg.width)
        self._set(wf, "105:104", "height", self.cfg.height)
        self._set(wf, "105:111", "value", duration)
        self._set(wf, "105:15", "noise_seed", seed)
        self._set(wf, "105:91", "fps", self.cfg.fps)
        self._set(wf, "105:126", "value", self.cfg.turbo)
        self._set(wf, "105:124", "value", self.cfg.steps)
        self._set(wf, "105:125", "value", self.cfg.turbo_steps)
        self._set(wf, "92", "filename_prefix", filename_prefix)
        return wf

    def run_segment(self, *, prompt_text, first_frame, duration, seed, width, height,
                    turbo, steps, turbo_steps, filename_prefix, poll_interval, timeout):
        uploaded = self.upload_image(first_frame)
        wf = self.build_prompt(prompt_text=prompt_text, uploaded=uploaded, duration=duration,
                               seed=seed, filename_prefix=filename_prefix)
        r = requests.post(self.base + "/prompt", json={"prompt": wf}, timeout=120)
        r.raise_for_status()
        prompt_id = r.json()["prompt_id"]
        log(f"    queued {prompt_id} ({duration:g}s, seed {seed}, {width}x{height})")
        deadline = time.time() + timeout
        while time.time() < deadline:
            hist = requests.get(self.base + "/history/" + prompt_id, timeout=30).json()
            if prompt_id in hist:
                entry = hist[prompt_id]
                if entry.get("status", {}).get("status_str") == "error":
                    die(f"ComfyUI error for {prompt_id}: {entry.get('status')}")
                for node_out in entry.get("outputs", {}).values():
                    for vid in node_out.get("videos", node_out.get("images", [])):
                        dest = self.cfg.steps_root / "_downloads" / (prompt_id + "_" + vid["filename"])
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dl = requests.get(self.base + "/view", params={
                            "filename": vid["filename"], "subfolder": vid.get("subfolder", ""),
                            "type": vid.get("type", "output")}, timeout=600)
                        dl.raise_for_status()
                        dest.write_bytes(dl.content)
                        return dest
            time.sleep(poll_interval)
        die(f"timed out after {timeout}s waiting for {prompt_id}")

    def local_path(self, rel):
        return Path(rel)

def extract_last_frame(clip, out, fps=24):
    ffmpeg = find_ffmpeg()
    _require(bool(ffmpeg), "ffmpeg not found on PATH")
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg, "-y", "-sseof", "-0.04", "-i", str(clip),
           "-frames:v", "1", "-q:v", "2", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    _require(r.returncode == 0 and out.is_file(),
             f"ffmpeg last-frame extraction failed for {clip}: {r.stderr[-500:]}")
    return out


def assemble(clips_dir, clips, final, cfg):
    ffmpeg = find_ffmpeg(cfg.ffmpeg)
    _require(bool(ffmpeg), "ffmpeg not found on PATH")
    existing = [c for c in clips if c.is_file()]
    missing = [c for c in clips if not c.is_file()]
    if missing:
        if not cfg.force_assembly:
            die(f"cannot assemble {final}: missing clips {missing} (re-run, or use --force-assembly)")
        log(f"  warning: assembling without missing clips: {missing}")
    _require(bool(existing), f"no clips to assemble in {clips_dir}")
    final.parent.mkdir(parents=True, exist_ok=True)
    list_file = clips_dir / "_concat.txt"
    list_file.write_text("".join(f"file '{c.resolve().as_posix()}'\n" for c in existing), encoding="utf-8")
    cmd = [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(list_file), "-c", "copy", str(final)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not final.is_file():
        log("  concat copy failed, re-encoding...")
        r = subprocess.run([ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(list_file),
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(cfg.fps), "-c:a", "aac",
                            str(final)], capture_output=True, text=True)
    _require(r.returncode == 0 and final.is_file(), f"assembly failed: {r.stderr[-500:]}")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def process_scene(scene: Scene, cfg: Config, client: ComfyClient) -> None:
    frames_dir = scene.frames_dir
    frames_dir.mkdir(parents=True, exist_ok=True)
    work_dir = scene.steps_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    clips_dir = scene.steps_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    prev_image = scene.start_image
    seed_base = random.randrange(1, 2**31 - 1)
    for idx, seg in enumerate(scene.segments, 1):
        out_clip = clips_dir / f"{idx:03d}_{seg.slug}.mp4"
        state_path = frames_dir / f"{idx:03d}_end.json"
        if cfg.resume and out_clip.exists() and state_path.exists():
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
                end = frames_dir / state["end_image"]
                if end.exists():
                    log(f"  [{scene.name}] segment {idx} already done ({out_clip.name}); resuming")
                    prev_image = end
                    continue
            except Exception as exc:
                log(f"  warning: unreadable state {state_path}: {exc}")

        if cfg.dry_run:
            log(f"  [{scene.name}] dry-run: segment {idx}/{len(scene.segments)}  {seg.duration:g}s  '{seg.prompt[:80]}...' (simulated)")
            continue
        log(f"\n  [{scene.name}] segment {idx}/{len(scene.segments)}  {seg.duration:g}s  '{seg.prompt[:80]}...'")
        prompt_text = f"{cfg.global_prompt_prefix.strip()} {seg.prompt}".strip()
        try:
            video_rel = client.run_segment(
                prompt_text=prompt_text,
                first_frame=prev_image,
                duration=seg.duration,
                seed=(seed_base + idx * 7919) % (2**63 - 1),
                width=cfg.width, height=cfg.height,
                turbo=cfg.turbo, steps=cfg.steps, turbo_steps=cfg.turbo_steps,
                filename_prefix=seg.clip_prefix(),
                poll_interval=cfg.poll_interval, timeout=cfg.timeout,
            )
            clip_src = client.local_path(video_rel)
            # Copy clip into the steps folder (single source of truth).
            if clip_src.resolve() != out_clip.resolve():
                shutil.copy2(clip_src, out_clip)
            # Extract last frame from the copy, and keep it as the next start.
            end_image = extract_last_frame(out_clip, frames_dir / f"{idx:03d}_end.png", fps=cfg.fps)
            frames_dir.joinpath(f"{idx:03d}_start.png").write_bytes(prev_image.read_bytes())
            state_path.write_text(json.dumps({
                "segment": idx, "clip": str(out_clip), "end_image": end_image.name,
                "prompt": seg.prompt, "duration": seg.duration,
            }, indent=2), encoding="utf-8")
            prev_image = end_image
        except Exception as exc:
            if cfg.dry_run:
                log(f"  dry-run: segment {idx} simulated (no ComfyUI call)")
                continue
            die(f"[{scene.name}] segment {idx} failed: {exc}")

    if cfg.dry_run:
        log(f"  [{scene.name}] dry-run: skipped final assembly")
        return
    # Keep a copy of the finished chain for reference.
    (frames_dir / "chain_manifest.json").write_text(json.dumps([
        {"segment": i, "clip": str(clips_dir / f"{i:03d}_{seg.slug}.mp4"), "end_image": f"{i:03d}_end.png"}
        for i, seg in enumerate(scene.segments, 1)], indent=2), encoding="utf-8")
    final = cfg.output_dir / f"{scene.name}.mp4"
    assemble(clips_dir, [clips_dir / f"{i:03d}_{seg.slug}.mp4" for i, seg in enumerate(scene.segments, 1)], final, cfg)
    log(f"  [{scene.name}] DONE -> {final}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Chain MiniMax H3 (ComfyUI) 10s clips into a full scene movie.")
    ap.add_argument("--inputs", default="inputs")
    ap.add_argument("--output", default="output")
    ap.add_argument("--steps", default="steps")
    ap.add_argument("--server", default="127.0.0.1:8188")
    ap.add_argument("--workflow", default=None, help="API workflow JSON (auto-discovered if omitted)")
    ap.add_argument("--width", type=int, default=864)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--turbo", action="store_true", help="Enable the turbo LoRA / fewer steps")
    ap.add_argument("--steps-sampling", type=int, default=20, dest="steps")
    ap.add_argument("--turbo-steps", type=int, default=8)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--poll-interval", type=float, default=3.0)
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Validate inputs / script only, no ComfyUI calls")
    ap.add_argument("--force-assembly", action="store_true", help="Re-assemble even if some clips are missing")
    args = ap.parse_args(argv)

    cfg = Config(
        server=args.server, workflow=args.workflow,
        width=args.width, height=args.height,
        turbo=args.turbo, steps=args.steps, turbo_steps=args.turbo_steps,
        fps=args.fps, poll_interval=args.poll_interval, timeout=args.timeout,
        resume=args.resume, dry_run=args.dry_run, force_assembly=args.force_assembly,
        output_dir=Path(args.output), steps_root=Path(args.steps),
    )
    scenes = discover_all(Path(args.inputs))
    log(f"Found {len(scenes)} scene(s) under {args.inputs}")
    client = None
    if not cfg.dry_run:
        client = ComfyClient(cfg)
        client.ensure_reachable()
        log(f"ComfyUI reachable at {cfg.server}")
    for scene in scenes:
        scene.steps_dir = cfg.steps_root / scene.name
        scene.frames_dir = scene.steps_dir / "frames"
        process_scene(scene, cfg, client)
    log("All scenes complete.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except BrokenPipeError:
        sys.exit(1)
