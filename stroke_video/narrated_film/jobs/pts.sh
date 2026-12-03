#!/bin/bash
# Frame timestamps of every source clip (video stream packets), one csv per clip, packed into pts/pts.tar.gz
set -u
D="$TMP/pts"; mkdir -p "$D"
cd "$SRC"
find 20261128 20261130/F2 20261130/F4 -name '*.MOV' | sort > "$D/_files.txt"
while read -r f; do
  n=$(echo "$f" | tr '/ ' '__')
  ffprobe -v error -select_streams v:0 -show_entries packet=pts -of csv=p=0 "$f" < /dev/null > "$D/$n.csv"
  ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,duration,time_base,start_time:stream_tags=rotate -of default=nw=1 "$f" < /dev/null > "$D/$n.info"
done < "$D/_files.txt"
mkdir -p "$CUTS/pts"
tar -C "$TMP" -czf "$TMP/pts.tar.gz" pts && mv "$TMP/pts.tar.gz" "$CUTS/pts/pts.tar.gz"
