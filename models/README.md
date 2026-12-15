# A2Mamba Models

## Implementations

There are two implementations of A2Mamba:

- **`a2mamba.py`**: the original implementation, all results in the paper are produced with it.
- **`mass.py`**: the plug-and-play version of the token mixer from A2Mamba.
- **`a2mamba_fast.py`**: an AI-assisted implementation accelerated with Triton, providing faster inference and training with numerically equivalent outputs.
- **`mass_fast.py`**: the fast implementation of the MASS token mixer.

💡**Note**: 
- Please run `pip install triton==2.3.1` before using the fast implementations.    
- The fast implementations provide faster inference and produce outputs identical to those of the original implementation. However, we have not extensively benchmarked these implementations for training. If you encounter any issues during training, please switch back to the original implementation. Once training is complete, you can load the trained weights into the fast implementation for accelerated inference.




## Speed Evaluations

All numbers are measured on a single H100 GPU. For every table cell, the original and the fast implementation run alternately on the same model weights and the same input, and the cell is the median of three timed runs; it reports the latency of the original implementation divided by the latency of the fast one.

### A2Mamba-Fast:

> Input Size: 3×224×224

- FP32

| Model | bs=1 | bs=2 | bs=4 | bs=8 | bs=16 | bs=32 | bs=64 | bs=128 |
|---|---|---|---|---|---|---|---|---|
| A2Mamba-N | 1.96× | 2.01× | 2.06× | 2.07× | 2.04× | 2.22× | 2.46× | 1.90× |
| A2Mamba-T | 1.98× | 2.04× | 2.06× | 2.06× | 2.09× | 2.22× | 1.67× | 1.58× |
| A2Mamba-S | 1.96× | 2.01× | 2.06× | 2.03× | 2.08× | 2.14× | 1.72× | 1.66× |
| A2Mamba-B | 1.90× | 1.97× | 2.05× | 2.02× | 2.24× | 1.71× | 1.53× | 1.49× |
| A2Mamba-L | 1.91× | 1.97× | 2.01× | 2.08× | 1.99× | 1.57× | 1.48× | 1.50× |

- AMP (FP32 + FP16)

| Model | bs=1 | bs=2 | bs=4 | bs=8 | bs=16 | bs=32 | bs=64 | bs=128 |
|---|---|---|---|---|---|---|---|---|
| A2Mamba-N | 2.15× | 2.18× | 2.19× | 2.19× | 2.16× | 2.33× | 2.71× | 1.99× |
| A2Mamba-T | 2.19× | 2.20× | 2.23× | 2.22× | 2.22× | 2.43× | 1.85× | 1.62× |
| A2Mamba-S | 2.21× | 2.52× | 2.21× | 2.21× | 2.20× | 2.41× | 1.75× | 1.65× |
| A2Mamba-B | 2.18× | 2.22× | 2.22× | 2.21× | 2.39× | 1.89× | 1.58× | 1.51× |
| A2Mamba-L | 2.15× | 2.18× | 2.18× | 2.20× | 2.23× | 1.63× | 1.47× | 1.44× |

### MASS-Fast:

> Input Size: 128×64×64

- FP32

| Model | bs=1 | bs=2 | bs=4 | bs=8 | bs=16 | bs=32 | bs=64 | bs=128 |
|---|---|---|---|---|---|---|---|---|
| MASS | 3.25× | 4.02× | 4.06× | 4.35× | 4.02× | 4.03× | 4.02× | 4.02× |

- AMP (FP32 + FP16)

| Model | bs=1 | bs=2 | bs=4 | bs=8 | bs=16 | bs=32 | bs=64 | bs=128 |
|---|---|---|---|---|---|---|---|---|
| MASS | 4.24× | 4.32× | 4.39× | 3.69× | 3.55× | 3.55× | 3.55× | 3.54× |
