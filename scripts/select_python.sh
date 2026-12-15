# Source from the project root. A supported interpreter is required before venv creation.
select_python() {
  local candidate
  for candidate in "${PYTHON_BIN:-}" python3.11 python3.12 python3; do
    [ -n "$candidate" ] || continue
    if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; assert (3,11) <= sys.version_info[:2] < (3,13)' >/dev/null 2>&1; then
      PYTHON_SELECTED="$candidate"; return 0
    fi
  done
  echo 'DOCWISE requires Python 3.11 or 3.12. On macOS: brew install python@3.11' >&2
  return 1
}
ensure_venv() {
  local envdir="$1"
  if [ -e "$envdir" ]; then
    if ! "$envdir/bin/python" -c 'import sys; assert (3,11) <= sys.version_info[:2] < (3,13)' >/dev/null 2>&1; then
      echo "Existing $envdir uses an unsupported Python or is broken. Rename it before rerunning (e.g. mv $envdir ${envdir}.old)." >&2; return 1
    fi
  else
    select_python
    "$PYTHON_SELECTED" -m venv "$envdir"
  fi
}
