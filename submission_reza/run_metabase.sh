#!/usr/bin/env sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

if ! command -v docker >/dev/null 2>&1; then
  echo "Docker tidak ditemukan. Instal dan jalankan Docker terlebih dahulu." >&2
  exit 1
fi

if [ ! -f "$SCRIPT_DIR/metabase.db.mv.db" ]; then
  echo "File metabase.db.mv.db tidak ditemukan di folder submission." >&2
  exit 1
fi

if [ ! -f "$SCRIPT_DIR/dashboard/hr_attrition.sqlite" ]; then
  echo "File dashboard/hr_attrition.sqlite tidak ditemukan." >&2
  exit 1
fi

if [ ! -f "$SCRIPT_DIR/plugins/sqlite.metabase-driver.jar" ]; then
  echo "Driver plugins/sqlite.metabase-driver.jar tidak ditemukan." >&2
  exit 1
fi

if docker container inspect metabase >/dev/null 2>&1; then
  echo "Container bernama 'metabase' sudah ada. Hapus dengan: docker rm -f metabase" >&2
  exit 1
fi

docker run -d \
  -p 3000:3000 \
  --name metabase \
  -v "$SCRIPT_DIR/metabase.db.mv.db:/metabase-data/metabase.db.mv.db" \
  -v "$SCRIPT_DIR/dashboard:/app/dashboard" \
  -v "$SCRIPT_DIR/plugins/sqlite.metabase-driver.jar:/plugins/sqlite.metabase-driver.jar" \
  -e MB_DB_TYPE=h2 \
  -e MB_DB_FILE=/metabase-data/metabase.db \
  metabase/metabase:v0.49.20

echo "Metabase sedang dijalankan. Buka http://localhost:3000 setelah proses startup selesai."
