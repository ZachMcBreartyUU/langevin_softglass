#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --threads-per-core=1
#SBATCH --nodes=1
#SBATCH --job-name "KM datagen"
# #SBATCH --mem=110G
#SBATCH --exclusive                      
module purge                                                                                             
/usr/bin/time -v uv run do_km_h5.py "$@"
