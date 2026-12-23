## How to install
#
# cd benchmarks
# git clone -b core_v0.19.2 https://github.com/nvidia/megatron-lm

DIST_OPTS=""
if [ "$SLURM_NNODES" -gt 1 ]; then
    export RDZV_HOST=$(hostname)
    export RDZV_PORT=29400
    DIST_OPTS="--rdzv_id=$SLURM_JOB_ID --rdzv_backend=c10d --rdzv_endpoint=$RDZV_HOST:$RDZV_PORT"
fi

if [ "$SLURM_NTASKS" -ne "$SLURM_NNODES" ]; then
    echo "ERROR: this script needs to be run as one task per node."
    echo "SLURM_NNODES = $SLURM_NNODES != SLURM_NTASKS = $SLURM_NTASKS"
    exit 1
fi

## Example adapted from: https://docs.nvidia.com/megatron/training-examples

export CUDA_DEVICE_MAX_CONNECTIONS=1

## Debugging flags
# export CUDNN_LOGERR_DBG=1
# export CUDNN_LOGDEST_DBG=stderr
# export NVTE_DEBUG=1
# export NVTE_DEBUG_LEVEL=2
# export NVTE_FUSED_ATTN=1

PRETRAIN_GPT=benchmarks/megatron-lm/pretrain_gpt.py
NUM_LAYERS=32
HIDDEN_SIZE=4096
NUM_ATTENTION_HEADS=32
SEQ_LENGTH=8192
MICRO_BATCH_SIZE=2

TENSOR_MODEL_PARALLEL_SIZE=2
PIPELINE_MODEL_PARALLEL_SIZE=1

srun torchrun $DIST_OPTS --nnodes=$SLURM_NNODES --nproc_per_node=$NUM_GPUS \
     $PRETRAIN_GPT \
     --tensor-model-parallel-size $TENSOR_MODEL_PARALLEL_SIZE \
     --pipeline-model-parallel-size $PIPELINE_MODEL_PARALLEL_SIZE \
     --use-distributed-optimizer \
     --num-workers 10 \
     --num-layers $NUM_LAYERS \
     --hidden-size $HIDDEN_SIZE \
     --num-attention-heads $NUM_ATTENTION_HEADS \
     --seq-length $SEQ_LENGTH \
     --max-position-embeddings $SEQ_LENGTH \
     --micro-batch-size $MICRO_BATCH_SIZE \
     --global-batch-size $(( MICRO_BATCH_SIZE * SLURM_NNODES * NUM_GPUS )) \
     --train-iters 1000 \
     --lr 1.5e-4 \
     --min-lr 1.0e-5 \
     --lr-decay-style cosine \
     --lr-warmup-iters 10 \
     --weight-decay 0.1 \
     --clip-grad 1.0 \
     --bf16 \
     --mock-data \
     --log-interval 10 \
     --eval-interval 1000 \
     --log-throughput \
     --overlap-grad-reduce --overlap-param-gather
