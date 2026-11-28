#!/usr/bin/env node
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const LEGACY_MEDIA_BASE_URL =
  "https://raw.githubusercontent.com/hasaneyldrm/exercises-dataset/main";

function parseArgs(argv) {
  const opts = {
    dataset: "public/data/exercises.json",
    outDir: "dist-media",
    mode: "ai", // "ai" | "ffmpeg"
    size: 720,
    limit: 0,
    shard: null, // e.g. "0/14"
    overwrite: false,
    dryCheck: false,
    realesrganBin: process.env.REALESRGAN_BIN || "realesrgan-ncnn-vulkan",
    realesrganModel: process.env.REALESRGAN_MODEL || "realesr-animevideov3-x4",
    ffmpegBin: process.env.FFMPEG_BIN || "ffmpeg",
    ffprobeBin: process.env.FFPROBE_BIN || "ffprobe",
  };

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--dataset" && argv[i + 1]) opts.dataset = argv[++i];
    else if (arg === "--outDir" && argv[i + 1]) opts.outDir = argv[++i];
    else if (arg === "--mode" && argv[i + 1]) opts.mode = argv[++i];
    else if (arg === "--size" && argv[i + 1]) opts.size = Number(argv[++i]) || 720;
    else if (arg === "--limit" && argv[i + 1]) opts.limit = Number(argv[++i]) || 0;
    else if (arg === "--shard" && argv[i + 1]) opts.shard = argv[++i];
    else if (arg === "--overwrite") opts.overwrite = true;
    else if (arg === "--dry-check") opts.dryCheck = true;
    else if (arg === "--realesrganBin" && argv[i + 1]) opts.realesrganBin = argv[++i];
    else if (arg === "--realesrganModel" && argv[i + 1]) opts.realesrganModel = argv[++i];
  }
  return opts;
}

function runCmd(bin, args) {
  const res = spawnSync(bin, args, { encoding: "utf8", maxBuffer: 32 * 1024 * 1024 });
  if (res.error) throw res.error;
  if (res.status !== 0) {
    throw new Error(`${bin} exited ${res.status}: ${res.stderr || res.stdout}`);
  }
  return res;
}

async function downloadToFile(url, destPath) {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} downloading ${url}`);
  }
  const ab = await res.arrayBuffer();
  fs.writeFileSync(destPath, Buffer.from(ab));
}

function probeMedia(ffprobeBin, filePath) {
  const res = runCmd(ffprobeBin, [
    "-v",
    "error",
    "-count_frames",
    "-select_streams",
    "v:0",
    "-show_entries",
    "stream=width,height,nb_read_frames",
    "-show_entries",
    "format=duration",
    "-of",
    "json",
    filePath,
  ]);
  const parsed = JSON.parse(res.stdout || "{}");
  const stream = parsed.streams?.[0] ?? {};
  const width = Number(stream.width) || 180;
  const height = Number(stream.height) || 180;
  const frames = Number(stream.nb_read_frames) || 1;
  const duration = Number(parsed.format?.duration) || 0;
  const fps = duration > 0.05 && frames > 1 ? Math.max(4, Math.min(30, frames / duration)) : 10;
  return { width, height, frames, fps };
}

/**
 * Computes conservative non-white bounding box across all frames of an individual asset.
 * Uses strict threshold (limit=6 after negate so only >249 pure white trims) plus 10%
 * safety margin, squared symmetrically on a white canvas so extremities never clip.
 */
function detectUnifiedSquareFilter(ffmpegBin, inputPath, width, height) {
  const res = spawnSync(
    ffmpegBin,
    ["-y", "-i", inputPath, "-vf", "negate,cropdetect=limit=6:round=2:reset=0", "-f", "null", "-"],
    { encoding: "utf8", maxBuffer: 32 * 1024 * 1024 },
  );
  const stderr = res.stderr || "";
  const matches = [...stderr.matchAll(/crop=(\d+):(\d+):(\d+):(\d+)/g)];
  const last = matches.at(-1);

  if (!last) {
    const side = Math.max(width, height);
    return `pad=${side}:${side}:(ow-iw)/2:(oh-ih)/2:color=white`;
  }

  const cw = Math.max(40, Math.min(width, Number(last[1])));
  const ch = Math.max(40, Math.min(height, Number(last[2])));
  const cx = Math.max(0, Math.min(width - cw, Number(last[3])));
  const cy = Math.max(0, Math.min(height - ch, Number(last[4])));

  const margin = Math.max(10, Math.round(Math.max(cw, ch) * 0.1));
  const squareSide = Math.max(cw, ch) + margin * 2;
  return `crop=${cw}:${ch}:${cx}:${cy},pad=${squareSide}:${squareSide}:(ow-iw)/2:(oh-ih)/2:color=white`;
}

function getStem(relPath) {
  const normalized = String(relPath || "").replace(/\\/g, "/");
  const base = path.posix.basename(normalized);
  return base.replace(/\.[^.]+$/, "");
}

function processSingleExercise({ exercise, opts, tempRoot, outImagesDir, outVideosDir }) {
  const imgStem = getStem(exercise.image);
  const vidStem = getStem(exercise.gif_url);
  if (!imgStem && !vidStem) return null;

  const outImagePath = imgStem ? path.join(outImagesDir, `${imgStem}.webp`) : null;
  const outVideoPath = vidStem ? path.join(outVideosDir, `${vidStem}.webp`) : null;

  if (
    !opts.overwrite &&
    (!outImagePath || fs.existsSync(outImagePath)) &&
    (!outVideoPath || fs.existsSync(outVideoPath))
  ) {
    return { id: exercise.id, skipped: true };
  }

  const workDir = path.join(tempRoot, exercise.id);
  fs.mkdirSync(workDir, { recursive: true });

  return { workDir, imgStem, vidStem, outImagePath, outVideoPath };
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  const rawList = JSON.parse(fs.readFileSync(opts.dataset, "utf8"));

  let items = rawList;
  if (opts.shard) {
    const [idxStr, totalStr] = opts.shard.split("/");
    const idx = Number(idxStr);
    const total = Number(totalStr);
    if (!Number.isInteger(idx) || !Number.isInteger(total) || idx < 0 || idx >= total) {
      throw new Error(`Invalid --shard format "${opts.shard}", expected e.g. 0/14`);
    }
    const chunkSize = Math.ceil(rawList.length / total);
    items = rawList.slice(idx * chunkSize, (idx + 1) * chunkSize);
  }
  if (opts.limit > 0) {
    items = items.slice(0, opts.limit);
  }

  const outImagesDir = path.join(opts.outDir, "images");
  const outVideosDir = path.join(opts.outDir, "videos");
  const tempRoot = path.join(opts.outDir, ".tmp-work");
  fs.mkdirSync(outImagesDir, { recursive: true });
  fs.mkdirSync(outVideosDir, { recursive: true });
  fs.mkdirSync(tempRoot, { recursive: true });

  console.log(
    `[media-pipeline] mode=${opts.mode} size=${opts.size}x${opts.size} count=${items.length} outDir=${opts.outDir}`,
  );

  const processed = [];
  for (let i = 0; i < items.length; i++) {
    const ex = items[i];
    const plan = processSingleExercise({ exercise: ex, opts, tempRoot, outImagesDir, outVideosDir });
    if (!plan) continue;
    if (plan.skipped) {
      processed.push({ id: ex.id, skipped: true });
      continue;
    }

    const { workDir, outImagePath, outVideoPath } = plan;
    try {
      const stillSrc = path.join(workDir, "still.jpg");
      const gifSrc = path.join(workDir, "anim.gif");

      if (ex.image) await downloadToFile(`${LEGACY_MEDIA_BASE_URL}/${ex.image}`, stillSrc);
      if (ex.gif_url) await downloadToFile(`${LEGACY_MEDIA_BASE_URL}/${ex.gif_url}`, gifSrc);

      const hasStill = Boolean(outImagePath && fs.existsSync(stillSrc));
      const hasGif = Boolean(outVideoPath && fs.existsSync(gifSrc));
      const stillProbe = hasStill ? probeMedia(opts.ffprobeBin, stillSrc) : null;
      const gifProbe = hasGif ? probeMedia(opts.ffprobeBin, gifSrc) : null;

      const stillCropFilter = stillProbe
        ? detectUnifiedSquareFilter(opts.ffmpegBin, stillSrc, stillProbe.width, stillProbe.height)
        : "";
      const gifCropFilter = gifProbe
        ? detectUnifiedSquareFilter(opts.ffmpegBin, gifSrc, gifProbe.width, gifProbe.height)
        : "";

      if (opts.mode === "ai") {
        // Extract safely-cropped white-squared frames, upscale 4x via Real-ESRGAN, then encode WebP
        if (hasStill && stillProbe) {
          const sqDir = path.join(workDir, "sq-img");
          const upDir = path.join(workDir, "up-img");
          fs.mkdirSync(sqDir, { recursive: true });
          fs.mkdirSync(upDir, { recursive: true });
          runCmd(opts.ffmpegBin, [
            "-y",
            "-i",
            stillSrc,
            "-vf",
            stillCropFilter,
            path.join(sqDir, "frame_0001.png"),
          ]);
          runCmd(opts.realesrganBin, [
            "-i",
            sqDir,
            "-o",
            upDir,
            "-n",
            opts.realesrganModel,
            "-s",
            "4",
            "-f",
            "png",
          ]);
          runCmd(opts.ffmpegBin, [
            "-y",
            "-i",
            path.join(upDir, "frame_0001.png"),
            "-vf",
            `scale=${opts.size}:${opts.size}:flags=lanczos`,
            "-c:v",
            "libwebp",
            "-q:v",
            "88",
            outImagePath,
          ]);
        }

        if (hasGif && gifProbe) {
          const sqDir = path.join(workDir, "sq-vid");
          const upDir = path.join(workDir, "up-vid");
          fs.mkdirSync(sqDir, { recursive: true });
          fs.mkdirSync(upDir, { recursive: true });
          runCmd(opts.ffmpegBin, [
            "-y",
            "-i",
            gifSrc,
            "-vf",
            gifCropFilter,
            path.join(sqDir, "frame_%04d.png"),
          ]);
          runCmd(opts.realesrganBin, [
            "-i",
            sqDir,
            "-o",
            upDir,
            "-n",
            opts.realesrganModel,
            "-s",
            "4",
            "-f",
            "png",
          ]);
          runCmd(opts.ffmpegBin, [
            "-y",
            "-framerate",
            gifProbe.fps.toFixed(2),
            "-i",
            path.join(upDir, "frame_%04d.png"),
            "-vf",
            `scale=${opts.size}:${opts.size}:flags=lanczos`,
            "-c:v",
            "libwebp",
            "-loop",
            "0",
            "-preset",
            "drawing",
            "-q:v",
            "82",
            "-compression_level",
            "6",
            outVideoPath,
          ]);
        }
      } else {
        // Local fast ffmpeg fallback: safe square crop + edge-sharpened Lanczos 720x720 WebP
        if (hasStill) {
          runCmd(opts.ffmpegBin, [
            "-y",
            "-i",
            stillSrc,
            "-vf",
            `${stillCropFilter},scale=${opts.size}:${opts.size}:flags=lanczos+accurate_rnd,unsharp=5:5:0.75:3:3:0.35`,
            "-c:v",
            "libwebp",
            "-q:v",
            "88",
            outImagePath,
          ]);
        }
        if (hasGif) {
          runCmd(opts.ffmpegBin, [
            "-y",
            "-i",
            gifSrc,
            "-vf",
            `${gifCropFilter},scale=${opts.size}:${opts.size}:flags=lanczos+accurate_rnd,unsharp=5:5:0.75:3:3:0.35`,
            "-c:v",
            "libwebp",
            "-loop",
            "0",
            "-preset",
            "drawing",
            "-q:v",
            "82",
            "-compression_level",
            "6",
            outVideoPath,
          ]);
        }
      }

      const imgProbe = outImagePath && fs.existsSync(outImagePath) ? fs.statSync(outImagePath).size : 0;
      const vidProbe = outVideoPath && fs.existsSync(outVideoPath) ? fs.statSync(outVideoPath).size : 0;
      processed.push({ id: ex.id, imgBytes: imgProbe, vidBytes: vidProbe });
      console.log(
        `[${i + 1}/${items.length}] ${ex.id} -> img=${Math.round(imgProbe / 1024)}KB anim=${Math.round(vidProbe / 1024)}KB`,
      );
    } finally {
      fs.rmSync(workDir, { recursive: true, force: true });
    }
  }

  fs.rmSync(tempRoot, { recursive: true, force: true });

  if (!opts.dryCheck && !opts.shard) {
    fs.writeFileSync(
      path.join(opts.outDir, "manifest.json"),
      JSON.stringify(
        {
          generatedAt: new Date().toISOString(),
          mode: opts.mode,
          resolution: `${opts.size}x${opts.size}`,
          count: processed.length,
        },
        null,
        2,
      ),
    );
  }
}

main().catch((err) => {
  console.error("[media-pipeline] Fatal error:", err);
  process.exit(1);
});
