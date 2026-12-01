#!/usr/bin/env bash
# Raw OmniBench shards -> $DATA_ROOT/raw/{Lee,Lazizbek}/episodes (800 episodes, ~6 GB).
# Either regenerate them with data_generation/ (two Colab notebooks), or download the two shard tars:
#   LEE_TAR=<url | Google Drive file id | local .tar> LAZIZBEK_TAR=<...> bash scripts/get_data.sh
# Shards that are already extracted are kept.
source "$(dirname "$0")/env.sh"
fetch() {  # fetch <source> <owner>
  local src="$1" owner="$2" tar="$DATA_ROOT/raw/$2.tar"
  if [ -d "$DATA_ROOT/raw/$owner/episodes" ]; then log "$owner: already extracted"; return; fi
  if [ -f "$src" ]; then
    tar="$src"
  elif [ ! -s "$tar" ]; then
    case "$src" in
      http*) curl -L --fail -o "$tar.part" "$src" ;;
      *) "$PY_LIMITED" -m gdown "$src" -O "$tar.part" ;;
    esac
    mv "$tar.part" "$tar"
  fi
  tar -xf "$tar" -C "$DATA_ROOT/raw"
  log "$owner: $(ls "$DATA_ROOT/raw/$owner/episodes" | wc -l) episodes"
}
fetch "${LEE_TAR:?set LEE_TAR (url, Drive file id or .tar path)}" Lee
fetch "${LAZIZBEK_TAR:?set LAZIZBEK_TAR (url, Drive file id or .tar path)}" Lazizbek
