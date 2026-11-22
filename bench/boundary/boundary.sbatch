#!/bin/bash
# Boundary microbenchmark on one GPU. About 3 minutes of GPU time; needs under 16 GB of GPU memory.
#
# Submit from the repository root. Account and partition are site-specific, so pass them here:
#
#   sbatch -A <allocation> -p <gpu partition> bench/boundary/boundary.sbatch
#
# If the site selects GPU types by constraint or typed gres, add e.g.
#   --gres=gpu:h200:1     or     -C h200
# On a cluster with no gres configured (athena), add --gres=none.
# If nvcc is not on PATH inside jobs, name the module:
#   sbatch --export=ALL,CUDA_MODULE=cuda/12.8 ... bench/boundary/boundary.sbatch
#
# Output: results/boundary-<gpu>-<host>-<jobid>/ (summary.txt is the table to read),
# job log in boundary-<jobid>.out.
#SBATCH --job-name=vcore-boundary
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --output=boundary-%j.out

cd "${SLURM_SUBMIT_DIR:-.}" || exit 1
[ -x bench/boundary/run.sh ] || { echo "submit this from the repository root" >&2; exit 1; }
exec bench/boundary/run.sh "$@"
