# Machine learning benchmarks

Collection of various machine learning benchmarks together with Slurm scripts
for CSC's supercomputers.

The benchmarks themselves (Python code) can be found in the `benchmarks`
directory. Main run scripts are in the root directory as `*.sh` files. The Slurm
settings have been separated into their own scripts in the `slurm` directory.

Typical usage would be to first select a benchmark (e.g., PyTorch synthetic) and
then appropriate Slurm settings (e.g., Mahti with 4 GPUs on Mahti, single node,
no MPI). The command would then be:

```bash
sbatch slurm/mahti-gpu4.sh pytorch-synthetic.sh
```

## Available run scripts

Slurm run scripts can be found in the `slurm` directory, these are named as
`[puhti|mahti]-[cpu|gpu]N.sh` where `N` is the number of CPUs or GPUs reserved.

Scripts are all single-node, single MPI task unless it ends with `-mpi.sh`.
Tasks with the `-mpi.sh` ending launch a separate MPI task for each GPU,
assuming 4 GPUs per node. For example `mahti-gpu8-mpi.sh` reserves two nodes,
with 4 GPUs (and thus 4 MPI tasks) per node, giving a total of 8 GPUs (and 8 MPI
tasks).


## Available benchmarks

| Benchmark             | Script name                | Data               |
|-----------------------|----------------------------|--------------------|
| PyTorch DDP           | `pytorch-ddp.sh`           | synthetic/ImageNet |
| PyTorch DDP Lightning | `pytorch-ddp-lightning.sh` | synthetic/ImageNet |
| PyTorch DeepSpeed     | `pytorch-deepspeed.sh`     | synthetic/ImageNet |
| run_clm               | `pytorch-clm.sh`           | WikiText-2         |
| Megatron-LM           | `megatron-lm.sh`           | synthetic          |
| TensorFlow CNN        | `tensorflow-cnn.sh`        | synthetic/ImageNet |
| TensorFlow Dist       | `tensorflow-dist.sh`       | synthetic          |

The different benchmarks are described below in more detail. 


## PyTorch DDP

PyTorch benchmark using Distributed Data Parallel for handling
multiple GPUs.

![PyTorch DDP results chart](pytorch_ddp_synthetic.png)

Run example with 4 GPUs on Puhti using synthetic data:

```bash
sbatch slurm/puhti-gpu4.sh pytorch-ddp.sh
```

Run example with 8 GPUs (on 2 nodes) using real ImageNet data:

```bash
sbatch slurm/puhti-gpu8.sh pytorch-ddp.sh --data
```

Run example with 8 GPUs (2 nodes) with fp16:

```bash
sbatch slurm/puhti-gpu8.sh pytorch-ddp.sh --fp16
```


## PyTorch DDP with Lightning

PyTorch Lightning example using DDP. Runs with "resnet50" model by
default, but also supports "inception_v3" and other [models from
torchvision.models][2].

![PyTorch DDP Lightning results chart](pytorch_ddp_lightning_synthetic.png)

DDP on Lightning (as of PyTorch 1.13) needs to be run as single task per GPU:

```bash
sbatch slurm/puhti-gpu4-mpi.sh pytorch-ddp-lightning.sh  # single node
sbatch slurm/puhti-gpu8-mpi.sh pytorch-ddp-lightning.sh  # two nodes
```

The scripts supports `--data` option to use real ImageNet data instead
of synthetic data and `--fp16` to enable 16-bit precision for some
operations.

## PyTorch DeepSpeed

![PyTorch deepspeed results chart](pytorch_deepspeed_synthetic.png)

DeepSpeed example, 4 GPUs with synthetic data (note: one node = one task):

```bash
sbatch slurm/puhti-gpu4.sh pytorch-deepspeed.sh
```

8 GPUs, 2 nodes with ImageNet data (note one GPU = one task):

```bash
sbatch slurm/puhti-gpu8-mpi.sh pytorch-deepspeed.sh --data
```

## run_clm

Fine-tuning GPT-like model on WikiText-2, directly from [Huggingface
Language modeling
examples](https://github.com/huggingface/transformers/tree/main/examples/pytorch/language-modeling).

![PyTorch run_clm results chart](pytorch_run_clm_synthetic.png)

Run example with a full node GPUs (in this case 8 GPUs on LUMI):

```bash
sbatch slurm/lumi-gpu8.sh pytorch-clm.sh
```

Run example with two full nodes GPUs (in this case 16 GPUs on LUMI):

```bash
sbatch slurm/lumi-gpu16.sh pytorch-clm.sh
```

## Megatron-LM

Runs LLM model training with Megatron-LM, adapted from the [Megatron
training
examples](https://docs.nvidia.com/megatron/training-examples).

The first time you need to clone Megatron-LM:

```bash
cd benchmarks
git clone -b core_v0.19.2 https://github.com/nvidia/megatron-lm
cd ..
```

Run example with a full node on Roihu:

```bash
sbatch slurm/roihu-gpu4.sh megatron-lm.sh
```

Run example with two nodes on Roihu:

```bash
sbatch slurm/roihu-gpu8.sh megatron-lm.sh
```

Check the throughput per GPU value `throughput per GPU
(TFLOP/s/GPU)`. On 23.12.2026, we got around 376 on a single node and
340 on two nodes on Roihu using the `python-pytorch/2.13` module.

## TensorFlow CNN

Uses [`tf_cnn_benchmarks.py`][3] directly from TensorFlow's GitHub (as
a git submodule here). **Note:** this benchmark has been deprecated
and doesn't work with newer versions of TensorFlow.

Run example:

```bash
sbatch slurm/mahti-gpu1.sh tensorflow-cnn.sh
```

Horovod:

```bash
sbatch slurm/mahti-gpu8-mpi.sh tensorflow-cnn.sh
```

With real data:

```bash
sbatch slurm/mahti-gpu1.sh tensorflow-cnn.sh --data
```

Horovod with real data:
```bash
sbatch slurm/mahti-gpu8-mpi.sh tensorflow-cnn.sh --data
```

## TensorFlow Dist

An AI generated simple conversion of the PyTorch DDP script. It supports only synthetic data, and currently supports only single node jobs. Created by Marlon Tobaben using Claude Opus 4.8. The code was briefly reviewed and the version seems to be slower than PyTorch.

Run examples:

```bash
sbatch slurm/roihu-gpu1.sh tensorflow-dist.sh
```

```bash
sbatch slurm/roihu-gpu4.sh tensorflow-dist.sh
```


[1]: https://github.com/horovod/horovod/blob/master/examples/pytorch/pytorch_synthetic_benchmark.py
[2]: https://pytorch.org/vision/stable/models.html
[3]: https://github.com/tensorflow/benchmarks/blob/master/scripts/tf_cnn_benchmarks/tf_cnn_benchmarks.py
