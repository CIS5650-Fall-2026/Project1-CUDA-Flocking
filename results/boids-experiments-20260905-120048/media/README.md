# Actual Boids visualization

- `boids-screenshot.png`: actual OpenGL framebuffer, 1280 × 720, simulation step 376. RGB pixels are identical to the selected source PPM frame; PNG encoding is lossless.
- `boids-fixed-camera.gif`: actual frames from simulation steps 301–450, 150 distinct frames at 1280 × 720, fixed camera. GIF palette encoding is required by the format; no dithering, scene edits, overlays, or generated content were added.
- `capture-metadata.json`: configuration, capture sequence, file hashes, and validation details.

Configuration: Coherent grid, 5,000 boids, 8 neighboring cells, block size 128, seed 1, dt 0.2. The original camera, point size, shaders, particle data, and background are preserved. The first 300 simulation steps were run before capture. Each captured frame advances the real simulation by one step.

The GIF plays at **25 fps for 6 seconds** (40 ms per frame). This is the encoded playback rate and is **not a measured performance result**. Timing experiments were already finished before this capture began; capture and encoding results must not be used as benchmark FPS evidence.

First, middle, and last original frames were visually inspected. All 150 GIF frames are distinct; dimensions, frame duration and total duration were verified. The screenshot is the original middle frame.

The finished PNG/GIF and capture metadata are retained here. Temporary capture tools and logs are excluded from the report directory; their original versions remain in the local pre-cleanup backup under `build/results-cleanup-backup`. Raw PPM frames remain under `build/boids-media-capture/frames`. Neither local build directory is required to view the report.