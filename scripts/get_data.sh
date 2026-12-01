#!/usr/bin/env bash
# Raw OmniBench shards -> $DATA_ROOT/raw/{Lee,Lazizbek}/episodes (800 episodes, ~6 GB). Downloads the two shard tars from
# Google Drive by default; LEE_TAR / LAZIZBEK_TAR override them with another link, a Drive file id or a local .tar.
#   bash scripts/get_data.sh
# Shards that are already extracted are kept. To regenerate the shards instead, see data_generation/.
source "$(dirname "$0")/env.sh"
LEE_TAR="${LEE_TAR:-https://drive.google.com/file/d/1zsm-UuLovJfIR4_LxqJ7f0Q9VcLFNZZX/view?usp=sharing}"
LAZIZBEK_TAR="${LAZIZBEK_TAR:-https://drive.google.com/file/d/1DJtEeGLXfFq6eiiNVe_dj_ji4b207h1c/view?usp=sharing}"
fetch() {  # fetch <source> <owner>
  local src="$1" owner="$2" tar="$DATA_ROOT/raw/$2.tar"
  if [ -d "$DATA_ROOT/raw/$owner/episodes" ]; then log "$owner: already extracted"; return; fi
  if [ -f "$src" ]; then
    tar="$src"
  elif [ ! -s "$tar" ]; then
    case "$src" in
      *drive.google.com*)   # share link -> file id; gdown handles the large-file confirmation page
        id="$(echo "$src" | sed -E 's#.*/d/([^/?]+).*#\1#; s#.*[?&]id=([^&]+).*#\1#')"
        "$PY_LIMITED" -m gdown "$id" -O "$tar.part" ;;
      http*) curl -L --fail -o "$tar.part" "$src" ;;
      *) "$PY_LIMITED" -m gdown "$src" -O "$tar.part" ;;          # a bare Drive file id
    esac
    mv "$tar.part" "$tar"
  fi
  tar -xf "$tar" -C "$DATA_ROOT/raw"
  log "$owner: $(ls "$DATA_ROOT/raw/$owner/episodes" | wc -l) episodes"
}
fetch "$LEE_TAR" Lee
fetch "$LAZIZBEK_TAR" Lazizbek
