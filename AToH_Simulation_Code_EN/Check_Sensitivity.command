#!/bin/zsh -f
# Use an installed Python environment without downloading files or packages.
set -u
base="${0:A:h}"
for py in "$base/.venv/bin/python3" \
          "$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3" \
          /opt/homebrew/anaconda3/bin/python3 /opt/homebrew/bin/python3 \
          /usr/local/bin/python3 /usr/bin/python3; do
    [[ -x "$py" ]] || continue
    if "$py" -I -B -c 'import sys, numpy; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then
        echo "Python executable  $py"
        exec "$py" -B -E -s "$base/check_sensitivity.py" "$@"
    fi
done
echo "Python 3.11 or later with NumPy is required. See page 2 of the guide in this folder." >&2
exit 1
