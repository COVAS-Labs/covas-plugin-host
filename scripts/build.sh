#!/usr/bin/env bash

set -euo pipefail

pyinstaller ./CovasPluginHost.spec -y
