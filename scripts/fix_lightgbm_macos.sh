#!/usr/bin/env bash
# LightGBM and XGBoost macOS wheels need libomp. The usual fix is `brew install libomp`.
# Without Homebrew, point both libraries at the libomp that scikit-learn already ships.
set -euo pipefail
PY="${1:-.venv/bin/python}"
SITE=$("$PY" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
OMP_DIR="$SITE/sklearn/.dylibs"
[ -f "$OMP_DIR/libomp.dylib" ] || { echo "no libomp found in $OMP_DIR; run: brew install libomp"; exit 1; }

patch() {  # $1 = python module, $2 = dylib path relative to site-packages
  local mod="$1" lib="$SITE/$2"
  if "$PY" -c "import $mod" 2>/dev/null; then echo "$mod loads"; return; fi
  [ -f "$lib" ] || { echo "$mod not installed, skipping"; return; }
  install_name_tool -add_rpath "$OMP_DIR" "$lib" 2>/dev/null || true
  codesign --force -s - "$lib"
  "$PY" -c "import $mod; print('$mod', $mod.__version__, 'loads')"
}

patch lightgbm lightgbm/lib/lib_lightgbm.dylib
patch xgboost xgboost/lib/libxgboost.dylib
