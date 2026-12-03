set -u
SRC="${STROKE_CLIPS:-$HOME/clips}"
OUT="$SRC/film-cuts/wall28"
mkdir -p "$OUT"
T0=$(date +%s)
done_n=0; skip=0
while IFS='|' read -r name rel ss nf; do
  [ -z "$name" ] && continue
  o="$OUT/$name.mp4"
  if [ -s "$o" ]; then skip=$((skip+1)); continue; fi
  now=$(date +%s); if [ $((now-T0)) -gt 140 ]; then break; fi
  ffmpeg -v error -y -ss "$ss" -i "$SRC/$rel" -frames:v "$nf" -vsync 0 -an -vf "scale=iw/2:ih/2" -c:v libx264 -preset veryfast -crf 26 -pix_fmt yuv420p "$HOME/tmp/$name.mp4" && mv "$HOME/tmp/$name.mp4" "$o" && done_n=$((done_n+1))
done <<'EOF'
stop_01|20261128/side-a-stop/stop-1/IMG_1015.MOV|6.75484|1200
stop_02|20261128/side-a-stop/stop-2/IMG_1016.MOV|10.03535|1200
stop_03|20261128/side-a-stop/stop-3/IMG_1019.MOV|5.83782|1200
stop_04|20261128/side-a-stop/stop-4/IMG_1020.MOV|8.33896|1200
stop_05|20261128/side-a-stop/stop-5/IMG_1021.MOV|6.08800|1200
stop_06|20261128/side-a-stop/stop-6/IMG_1023.MOV|9.57274|1200
stop_07|20261128/side-a-stop/stop-7/IMG_1024.MOV|8.29304|1200
stop_08|20261128/side-a-stop/stop-8/IMG_1025.MOV|10.13973|1200
stop_09|20261128/side-a-stop/stop-9/IMG_1026.MOV|9.98533|1200
stop_10|20261128/side-a-stop/stop-10/IMG_1027.MOV|7.70529|1200
stop_11|20261128/side-a-stop/stop-11/IMG_1028.MOV|11.46941|1200
stop_12|20261128/side-a-stop/stop-12/IMG_1029.MOV|6.59236|1200
stop_13|20261128/side-a-stop/stop-13/IMG_1030.MOV|5.95032|1200
stop_14|20261128/side-a-stop/stop-14/IMG_0999.MOV|3.35352|1200
stop_15|20261128/side-a-stop/stop-15/IMG_1033.MOV|6.61742|1200
adraw_01|20261128/side-a-draw/IMG_1034.MOV|7.21762|1200
adraw_02|20261128/side-a-draw/IMG_1035.MOV|10.26465|1200
adraw_03|20261128/side-a-draw/IMG_1036.MOV|5.04579|1200
adraw_04|20261128/side-a-draw/IMG_1037.MOV|8.55144|1200
adraw_05|20261128/side-a-draw/IMG_1038.MOV|13.05336|1200
adraw_06|20261128/side-a-draw/IMG_1039.MOV|12.19461|1200
adraw_07|20261128/side-a-draw/IMG_1040.MOV|14.40797|1200
adraw_08|20261128/side-a-draw/IMG_1041.MOV|12.29054|1200
adraw_09|20261128/side-a-draw/IMG_1042.MOV|12.56977|1200
adraw_10|20261128/side-a-draw/IMG_1043.MOV|11.17757|1200
adraw_11|20261128/side-a-draw/IMG_1045.MOV|5.00000|1200
adraw_12|20261128/side-a-draw/IMG_1046.MOV|6.71316|1200
adraw_13|20261128/side-a-draw/IMG_1047.MOV|7.88027|1200
adraw_14|20261128/side-a-draw/IMG_1048.MOV|6.48398|1200
adraw_15|20261128/side-a-draw/IMG_1049.MOV|8.05961|1200
afollow_01|20261128/side-a-slow-follow/IMG_1050.MOV|6.70488|1200
afollow_02|20261128/side-a-slow-follow/IMG_1051.MOV|7.33850|1200
afollow_03|20261128/side-a-slow-follow/IMG_1052.MOV|6.82162|1200
afollow_04|20261128/side-a-slow-follow/IMG_1053.MOV|8.41806|1200
afollow_05|20261128/side-a-slow-follow/IMG_1054.MOV|7.68035|1200
afollow_06|20261128/side-a-slow-follow/IMG_1055.MOV|6.95073|1200
afollow_07|20261128/side-a-slow-follow/IMG_1056.MOV|11.85276|1200
afollow_08|20261128/side-a-slow-follow/IMG_1057.MOV|8.87673|1200
afollow_09|20261128/side-a-slow-follow/IMG_1058.MOV|12.08217|1200
afollow_10|20261128/side-a-slow-follow/IMG_1059.MOV|13.06175|1200
dstop_01|20261128/side-d-stop/IMG_1062.MOV|2.57815|1200
dstop_02|20261128/side-d-stop/IMG_1063.MOV|5.37930|1200
dstop_03|20261128/side-d-stop/IMG_1064.MOV|3.22842|1200
dstop_04|20261128/side-d-stop/IMG_1065.MOV|2.87001|1200
dstop_05|20261128/side-d-stop/IMG_1066.MOV|3.99548|1200
dstop_06|20261128/side-d-stop/IMG_1067.MOV|1.51939|1200
dstop_07|20261128/side-d-stop/IMG_1068.MOV|4.61234|1200
dstop_08|20261128/side-d-stop/IMG_1069.MOV|6.06711|1200
dstop_09|20261128/side-d-stop/IMG_1070.MOV|6.46311|1200
dstop_10|20261128/side-d-stop/IMG_1071.MOV|4.20389|1200
dfollow_01|20261128/side-d-follow/IMG_1072.MOV|5.70453|1200
dfollow_02|20261128/side-d-follow/IMG_1073.MOV|4.20807|1200
dfollow_03|20261128/side-d-follow/IMG_1074.MOV|5.56693|1200
dfollow_04|20261128/side-d-follow/IMG_1075.MOV|6.02538|1200
dfollow_05|20261128/side-d-follow/IMG_1076.MOV|7.22176|1200
dfollow_06|20261128/side-d-follow/IMG_1077.MOV|4.64983|1200
dfollow_07|20261128/side-d-follow/IMG_1078.MOV|6.00873|1200
dfollow_08|20261128/side-d-follow/IMG_1079.MOV|5.02914|1200
dfollow_09|20261128/side-d-follow/IMG_1080.MOV|5.22924|1200
dfollow_10|20261128/side-d-follow/IMG_1081.MOV|4.39149|1200
ddraw_01|20261128/side-d-draw/IMG_1082.MOV|6.12122|1200
ddraw_02|20261128/side-d-draw/IMG_1083.MOV|5.11250|1200
ddraw_03|20261128/side-d-draw/IMG_1084.MOV|3.82446|1200
ddraw_04|20261128/side-d-draw/IMG_1085.MOV|5.81693|1200
ddraw_05|20261128/side-d-draw/IMG_1086.MOV|8.92664|1200
ddraw_06|20261128/side-d-draw/IMG_1087.MOV|4.27055|1200
ddraw_07|20261128/side-d-draw/IMG_1088.MOV|7.80957|1200
ddraw_08|20261128/side-d-draw/IMG_1089.MOV|6.16710|1200
ddraw_09|20261128/side-d-draw/IMG_1090.MOV|6.53822|1200
ddraw_10|20261128/side-d-draw/IMG_1091.MOV|6.77154|1200
rear_01|20261128/rear-fast-follow/IMG_1094.MOV|7.08012|1200
rear_02|20261128/rear-fast-follow/IMG_1095.MOV|9.23923|1200
rear_03|20261128/rear-fast-follow/IMG_1096.MOV|10.45644|1200
rear_04|20261128/rear-fast-follow/IMG_1097.MOV|10.07716|1200
rear_05|20261128/rear-fast-follow/IMG_1098.MOV|10.46486|1200
rear_06|20261128/rear-fast-follow/IMG_1099.MOV|11.87777|1200
rear_07|20261128/rear-fast-follow/IMG_1100.MOV|10.51484|1200
rear_08|20261128/rear-fast-follow/IMG_1101.MOV|10.27724|1200
rear_09|20261128/rear-fast-follow/IMG_1102.MOV|12.91163|1200
rear_10|20261128/rear-fast-follow/IMG_1103.MOV|13.08243|1200
cut_01|20261128/front-cut/IMG_1107.MOV|7.56840|1200
cut_02|20261128/front-cut/IMG_1108.MOV|7.11400|1200
cut_03|20261128/front-cut/IMG_1109.MOV|8.88997|1200
cut_04|20261128/front-cut/IMG_1110.MOV|7.87259|1200
cut_05|20261128/front-cut/IMG_1111.MOV|11.02431|1200
cut_06|20261128/front-cut/IMG_1112.MOV|8.04354|1200
cut_07|20261128/front-cut/IMG_1113.MOV|20.92913|1200
cut_08|20261128/front-cut/IMG_1114.MOV|7.81836|1200
cut_09|20261128/front-cut/IMG_1115.MOV|10.30303|1200
cut_10|20261128/front-cut/IMG_1116.MOV|6.35938|1200
EOF
echo "made $done_n skipped $skip total $(ls "$OUT" | wc -l) of 90"; du -sh "$OUT" | cut -f1
