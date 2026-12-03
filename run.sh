#!/usr/bin/env sh
set -eu

script_directory=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
font_size=${ROSE_FONT_SIZE:-4}
python_binary=$(command -v python3 || command -v python)
variant=${1:-}
if [ -n "$variant" ]; then
    rose_script="$script_directory/rose_$variant.py"
else
    rose_script="$script_directory/rose.py"
fi
if [ ! -f "$rose_script" ]; then
    echo "unknown variant: $variant (pick: purple, white, light_blue, midnight)" >&2
    exit 1
fi

if command -v ghostty >/dev/null 2>&1; then
    exec ghostty \
        --font-size="$font_size" \
        --background=000000 \
        --background-opacity=1 \
        --background-blur=false \
        --window-padding-x=0 \
        --window-padding-y=0 \
        --fullscreen=true \
        --confirm-close-surface=false \
        -e "$python_binary" "$rose_script"
fi

if command -v kitty >/dev/null 2>&1; then
    exec kitty \
        -o font_size="$font_size" \
        -o background=#000000 \
        -o background_opacity=1.0 \
        -o window_padding_width=0 \
        --start-as=fullscreen \
        "$python_binary" "$rose_script"
fi

exec "$python_binary" "$rose_script"
