#!/usr/bin/env bash
# Prometheus and Grafana for this server, as systemd services of this user like
# the Prophet core (docs/server.md, Monitoring). Official builds at the versions
# below, checked by sha256, in ~/.local/share/monitoring; no root, no Docker.
# Safe to run again: it installs a version that changed and restarts the services.
# deploy/update.sh runs it on every deploy once it has been run by hand.
set -euo pipefail

PROMETHEUS=2.55.1
PROMETHEUS_SHA256_amd64=19700bdd42ec31ee162e4079ebda4cd0a44432df4daa637141bdbea4b1cd8927
PROMETHEUS_SHA256_arm64=af43368bc6379c3c8bd5ac0b82208060bba22267bf01ad3ab5df56ad5725bf88
GRAFANA=11.3.1  # checked against the .sha256 Grafana publishes beside it

repo="$(cd "$(dirname "$0")/../.." && pwd)"
data=~/.local/share/monitoring
opt="${data}/opt"
case "$(uname -m)" in
  x86_64) arch=amd64 ;;
  aarch64 | arm64) arch=arm64 ;;
  *) echo "monitoring: no builds for $(uname -m)" >&2; exit 1 ;;
esac

key=~/.config/prophet/telemetry.key
if [ ! -s "${key}" ]; then
  echo "${key} is missing. In Omniscient: Settings, Telemetry, Make a key;" >&2
  echo "save the key there and run this again." >&2
  exit 1
fi
chmod 600 "${key}"

fetch() {  # url, sha256, folder to unpack into
  local tmp; tmp="$(mktemp -d)"
  curl -fsSL -o "${tmp}/pkg.tar.gz" "$1"
  echo "$2  ${tmp}/pkg.tar.gz" | sha256sum -c --quiet
  mkdir -p "$3.part"
  tar -xzf "${tmp}/pkg.tar.gz" -C "$3.part" --strip-components=1
  mv "$3.part" "$3"
  rm -rf "${tmp}"
}

mkdir -p "${opt}" "${data}/prometheus" "${data}/grafana/plugins" ~/.config/monitoring/targets
chmod 700 ~/.config/monitoring "${data}"
changed=""

if [ ! -x "${opt}/prometheus-${PROMETHEUS}/prometheus" ]; then
  echo "monitoring: Prometheus ${PROMETHEUS}"
  sha="PROMETHEUS_SHA256_${arch}"
  fetch "https://github.com/prometheus/prometheus/releases/download/v${PROMETHEUS}/prometheus-${PROMETHEUS}.linux-${arch}.tar.gz" \
    "${!sha}" "${opt}/prometheus-${PROMETHEUS}"
  changed=1
fi
ln -sfn "prometheus-${PROMETHEUS}" "${opt}/prometheus"

if [ ! -x "${opt}/grafana-${GRAFANA}/bin/grafana" ]; then
  echo "monitoring: Grafana ${GRAFANA}"
  url="https://dl.grafana.com/oss/release/grafana-${GRAFANA}.linux-${arch}.tar.gz"
  fetch "${url}" "$(curl -fsSL "${url}.sha256" | cut -d' ' -f1)" "${opt}/grafana-${GRAFANA}"
  changed=1
fi
ln -sfn "grafana-${GRAFANA}" "${opt}/grafana"

pass=~/.config/monitoring/grafana.env
if [ ! -f "${pass}" ]; then
  password="$(head -c 18 /dev/urandom | base64 | tr -d '/+=')"
  (umask 077 && echo "GF_SECURITY_ADMIN_PASSWORD=${password}" > "${pass}")
  echo "Grafana: user admin, password ${password} (kept in ${pass})"
fi

sed "s|@HOME@|${HOME}|g" "${repo}/deploy/monitoring/prometheus.yml" > ~/.config/monitoring/prometheus.yml
mkdir -p ~/.config/systemd/user
for unit in monitoring-prometheus.service monitoring-grafana.service; do
  sed "s|@REPO@|${repo}|g" "${repo}/deploy/monitoring/${unit}" > ~/.config/systemd/user/${unit}
done
systemctl --user daemon-reload
systemctl --user enable --quiet monitoring-prometheus monitoring-grafana
if [ -n "${changed}" ]; then
  systemctl --user restart monitoring-prometheus monitoring-grafana
else
  systemctl --user start monitoring-prometheus monitoring-grafana
  systemctl --user reload monitoring-prometheus  # a changed prometheus.yml
  systemctl --user try-restart monitoring-grafana  # changed dashboards or units
fi
echo "monitoring: Grafana on http://$(hostname):3000 (dashboard Prophet / Machines)"
