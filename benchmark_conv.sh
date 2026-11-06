set -euo pipefail
export CUDNN_FRONTEND_ENABLE_FROST_ENGINES=1
config=CONFIG_sm100_128x256x128_128x256x32_cluster2x1_2ctamma

# Each shape is N,C,D,H,W,K,T,R,S, ordered ID1 through ID11.
shapes=(
    1,256,1,288,288,128,1,3,3
)
for benchmark in benchmark_conv.py; do
    for shape in "${shapes[@]}"; do
        python -u "benchmark/conv/frost/$benchmark" \
            --shape "$shape" \
            --pre-padding 0,1,1 --post-padding 0,1,1 \
            --stride 1,1,1 --dilation 1,1,1 \
            --configs "$config" \
            --warmup 10 --iters 100 --rotate-buffers auto
    done
done
