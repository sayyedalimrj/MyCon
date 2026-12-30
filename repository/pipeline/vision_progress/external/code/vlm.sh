set -eu
export LD_LIBRARY_PATH="$PWD/llama:${LD_LIBRARY_PATH:-}"
for i in 094 264;do
 ffmpeg -loglevel error -y -i frames/$i.jpg -vf scale=672:378 video_out/small$i.jpg
 llama/llama-mtmd-cli -m Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf --mmproj mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf --image video_out/small$i.jpg -p 'Inspect only this construction image. List visible building elements, likely materials and visible evidence. Mention uncertainty. Do not infer progress, dates or hidden work. Use at most 65 words.' -t 4 -ngl 0 -c 3072 -n 160 --temp 0 >video_out/vlm$i.txt 2>video_out/log$i.txt
done
