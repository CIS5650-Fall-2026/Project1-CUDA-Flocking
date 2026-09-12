#!/usr/bin/env bash
# Convert the viewer's real framebuffer captures into README assets.
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
    printf 'Usage: %s CAPTURE_DIRECTORY [OUTPUT_DIRECTORY]\n' "$0" >&2
    exit 2
fi

capture_dir="$1"
output_dir="${2:-images}"
command -v ffmpeg >/dev/null || {
    printf 'ffmpeg is required to encode the captured frames.\n' >&2
    exit 1
}
shopt -s nullglob
frames=("${capture_dir}"/*.ppm)
if [[ ${#frames[@]} -lt 2 ]]; then
    printf 'At least two PPM framebuffer captures are required.\n' >&2
    exit 1
fi
mkdir -p "${output_dir}"

# Resample the five-second capture to a compact README animation. The PNG below
# retains the full framebuffer resolution.
ffmpeg -hide_banner -loglevel warning -y \
    -framerate 30 -pattern_type glob -i "${capture_dir}/*.ppm" \
    -filter_complex \
    '[0:v]fps=20,scale=640:-1:flags=lanczos,split[frames][colors];[colors]palettegen=max_colors=128:reserve_transparent=0[palette];[frames][palette]paletteuse=dither=bayer:bayer_scale=3' \
    -loop 0 "${output_dir}/flocking.gif"

middle=$(( ${#frames[@]} / 2 ))
ffmpeg -hide_banner -loglevel warning -y -i "${frames[${middle}]}" \
    -frames:v 1 -update 1 "${output_dir}/flocking.png"
printf 'Created %s/flocking.gif and %s/flocking.png from %s captured frames.\n' \
    "${output_dir}" "${output_dir}" "${#frames[@]}"
