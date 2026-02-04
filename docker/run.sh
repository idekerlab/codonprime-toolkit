#!/usr/bin/env bash
set -euo pipefail

cx2=0
args=()
for arg in "$@"; do
  if [[ "$arg" == "--cx2" ]]; then
    cx2=1
  else
    args+=("$arg")
  fi
done

if [[ "$cx2" -eq 0 ]]; then
  exec /opt/miniconda/envs/base310/bin/codonprime-cli.py "${args[@]}"
fi

out_dir=""
next_is_output=0
for arg in "${args[@]}"; do
  if [[ "$next_is_output" -eq 1 ]]; then
    out_dir="$arg"
    next_is_output=0
    continue
  fi
  if [[ "$arg" == --output=* ]]; then
    out_dir="${arg#--output=}"
    continue
  fi
  if [[ "$arg" == "--output" ]]; then
    next_is_output=1
  fi
done

if [[ -z "$out_dir" ]]; then
  out_dir="$(mktemp -d /tmp/codonprime-out.XXXXXX)"
  args+=("--output" "$out_dir")
fi

/opt/miniconda/envs/base310/bin/codonprime-cli.py "${args[@]}" 1>&2

full_gz="$out_dir/pegRNA_full_predictions.csv.gz"
summary="$out_dir/pegRNA_summary.csv"

if [[ ! -f "$full_gz" ]]; then
  echo "Missing $full_gz" >&2
  exit 1
fi

if [[ ! -f "$summary" ]]; then
  echo "Missing $summary" >&2
  exit 1
fi

python - "$full_gz" "$summary" <<'PY'
import json
import os
import sys
import csv
import gzip

full_gz = sys.argv[1]
summary = sys.argv[2]

def read_csv_records(path, gz=False):
    opener = gzip.open if gz else open
    with opener(path, "rt", newline="") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or []
        rows = [row for row in reader]
    return {"columns": columns, "records": rows}

full_payload = read_csv_records(full_gz, gz=True)
summary_payload = read_csv_records(summary, gz=False)

cx = [
      {'CXVersion': '2.0', 'hasFragments': False},
      {'metaData': [{'elementCount': 1, 'name': 'attributeDeclarations'},
                    {'elementCount': 1, 'name': 'networkAttributes'},
                    {'elementCount': 2, 'name': 'nodes'}]},
      {'attributeDeclarations': [{'networkAttributes': {'name': {'d': 'string'}},
                                  'nodes': {'color': {'d': 'string'},
                                            'name': {'d': 'string'}}}]},
      {'networkAttributes': [{'name': 'CodonPrime pegRNA predictions'}]},
      {'nodes': [{'id': 0, 'v': {'color': 'red', 'name': 'node0'}},
                 {'id': 1, 'v': {'color': 'blue', 'name': 'new name for node1'}}]},
      {'edges': []},
      {
          "pegRNA_full_predictions": [
              {
                  "filename": os.path.basename(full_gz),
                  "format": "csv-records",
                  **full_payload,
              }
          ]
      },
      {
          "pegRNA_summary": [
              {
                  "filename": os.path.basename(summary),
                  "format": "csv-records",
                  **summary_payload,
              }
          ]
      },
      {"status": [{"success": True, "error": ""}]},
]

cyweb_res = [ { "action": "addNetworks",
                "data": cx}]

payload = json.dumps(cyweb_res, separators=(",", ":"))
# Validate that the CX2 payload is parseable JSON before emitting.
json.loads(payload)
sys.stdout.write(payload)
PY
