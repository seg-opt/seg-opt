#!/usr/bin/env bash
#
# Open an SSH session on the PCSS Eagle login host.
#
# Reads USERNAME and CLUSTER_ADDRESS, and optionally SSH_KEY and CLUSTER_IP,
# from .env.test, or from .env when there is no .env.test.
# See docs/cluster/connection.md.
set -euo pipefail

# Resolve the repo root (this script lives in <root>/scripts) so the env file is
# found no matter where the script is invoked from.
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root_dir=$(cd "$script_dir/.." && pwd)

env_file="$root_dir/.env.test"
[[ -f "$env_file" ]] || env_file="$root_dir/.env"
if [[ ! -f "$env_file" ]]; then
  echo "error: neither .env.test nor .env found in $root_dir" >&2
  exit 1
fi

# Load the env file, stripping any CR so Windows-edited files work too.
set -a
# The ignored dotenv path is resolved above and intentionally dynamic.
# shellcheck disable=SC1090
. <(tr -d '\r' < "$env_file")
set +a

: "${USERNAME:?USERNAME is not set in $env_file}"
: "${CLUSTER_ADDRESS:?CLUSTER_ADDRESS is not set in $env_file}"

ssh_options=(-o ServerAliveInterval=60)

# Without SSH_KEY, ssh uses ssh-agent and the default keys.
if [[ -n ${SSH_KEY:-} ]]; then
  key=$(mktemp)
  trap 'rm -f "$key"' EXIT
  chmod 600 "$key"
  printf '%s\n' "$SSH_KEY" > "$key"
  ssh_options+=(-i "$key" -o IdentitiesOnly=yes)
fi

# Some networks' name servers do not know the login host. CLUSTER_IP is used
# only then; the host key is still checked against CLUSTER_ADDRESS.
if [[ -n ${CLUSTER_IP:-} ]] && ! getent hosts "$CLUSTER_ADDRESS" >/dev/null; then
  echo "$CLUSTER_ADDRESS does not resolve here; connecting to $CLUSTER_IP" >&2
  ssh_options+=(-o "HostName=$CLUSTER_IP" -o "HostKeyAlias=$CLUSTER_ADDRESS")
fi

ssh "${ssh_options[@]}" "$USERNAME@$CLUSTER_ADDRESS"
