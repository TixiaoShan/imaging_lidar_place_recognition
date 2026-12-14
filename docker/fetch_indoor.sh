#!/bin/bash
# Download the paper's Indoor dataset (authors' Google Drive, 3.3 GB 7z -> 10.8 GB bag)
# into <data_dir>/indoor_registered.bag. Needs curl and 7z (p7zip-full) on the host.
set -euo pipefail
DIR=${1:?usage: fetch_indoor.sh <data_dir>}
ID=139o313f0geLePcJ_uQZbVBS5rVgZSLxj
mkdir -p "$DIR"
cd "$DIR"
if [ ! -f indoor_registered.bag ]; then
    [ -f indoor_registered.7z ] || curl -L -o indoor_registered.7z \
        "https://drive.usercontent.google.com/download?id=${ID}&export=download&confirm=t"
    7z x -y indoor_registered.7z
fi
ls -l "$DIR"/indoor_registered.bag
