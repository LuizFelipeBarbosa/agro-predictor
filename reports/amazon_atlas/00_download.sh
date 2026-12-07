#!/usr/bin/env bash
# Fetch the external boundary and reference datasets into raw/ (resumable, retried).
set -u
RAW_DIR="$(dirname "$0")/../../output/amazon-report/raw"
mkdir -p "$RAW_DIR"
cd "$RAW_DIR"
IBGE=https://geoftp.ibge.gov.br
TB=https://terrabrasilis.dpi.inpe.br/download/dataset
urls=(
  "$IBGE/organizacao_do_territorio/estrutura_territorial/amazonia_legal/2024/Limites_Amazonia_Legal_2024_shp.zip"
  "$IBGE/organizacao_do_territorio/estrutura_territorial/amazonia_legal/2024/Sedes_Mun_Amazonia_Legal_2024_shp.zip"
  "$IBGE/informacoes_ambientais/estudos_ambientais/biomas/vetores/Biomas_250mil.zip"
  "$TB/legal-amz-aux/vector/indigenous_area_legal_amazon.zip"
  "$TB/legal-amz-aux/vector/conservation_units_legal_amazon.zip"
  "$IBGE/organizacao_do_territorio/estrutura_territorial/amazonia_legal/2024/Mun_Amazonia_Legal_2024_shp.zip"
  "$TB/legal-amz-prodes/raster/prodes_amazonia_legal_2025_v20260408.zip"
)
for url in "${urls[@]}"; do
  name=$(basename "$url")
  want=$(curl -sIL --http1.1 -m 60 "$url" | tr -d '\r' | awk 'tolower($1)=="content-length:"{v=$2} END{print v}')
  for attempt in $(seq 1 30); do
    have=$(stat -f%z "$name" 2>/dev/null || echo 0)
    if [[ -n "$want" && "$have" == "$want" ]]; then break; fi
    curl -sL --http1.1 --retry 5 --retry-delay 5 --connect-timeout 30 -C - -o "$name" "$url" || sleep 10
  done
  have=$(stat -f%z "$name" 2>/dev/null || echo 0)
  echo "$(date '+%H:%M:%S') $name have=$have want=$want"
done
echo DONE
