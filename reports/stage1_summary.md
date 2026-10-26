# Stage 1 status: stopped after reproduction check

## Step 0: checkpoint recovery and weight audit

The AceCoder f16 GGUF was pinned at revision `3c66f4f4` with SHA256
`d5e9f7b2a1134e881478d85e191c272cd880d7b29b16893910dcea7bd52039dc`,
converted to bf16 safetensors, and structurally checked against the Qwen base.
All 339 tensor names and shapes match. Every defined tokenizer ID matches; the
GGUF's remaining 399 entries are explicitly named padding slots.

Mean tensor-wise relative Frobenius change was `6.17e-4` for AZR and `1.69e-4`
for AceCoder. AceCoder's changes are distributed across attention and MLP
weights and are substantially smaller than AZR's. Nine LayerNorm tensors round
exactly back to the base in bf16; the other 330 tensors are nonzero. The
functional check produced fluent outputs, and mean absolute teacher-forced NLL
difference from the base was only `0.0072`.

Outputs:
- `outputs/stage1/weight_diff.csv`
- `outputs/stage1/weight_diff_{azr,acecoder}_heatmap.png`
- `outputs/stage1/acecoder_functional_check.json`

## Step 1: published-number reproduction

| model    | benchmark     |   n |   reported_accuracy |   observed_accuracy |   difference_points |   truncation_rate |   extraction_failure_rate |   mean_output_tokens |
|:---------|:--------------|----:|--------------------:|--------------------:|--------------------:|------------------:|--------------------------:|---------------------:|
| acecoder | math500       | 500 |              62.800 |              48.400 |             -14.400 |             0.020 |                     0.016 |              702.852 |
| azr      | math500       | 500 |              72.600 |              74.400 |               1.800 |             0.006 |                     0.004 |              686.160 |
| base     | math500       | 500 |              54.000 |              40.800 |             -13.200 |             0.046 |                     0.038 |             1096.696 |
| acecoder | olympiadbench | 675 |              27.400 |              19.111 |              -8.289 |             0.059 |                     0.059 |             1579.861 |
| azr      | olympiadbench | 675 |              38.200 |              36.296 |              -1.904 |             0.018 |                     0.019 |             1204.462 |
| base     | olympiadbench | 675 |              21.900 |              18.815 |              -3.085 |             0.087 |                     0.092 |             2035.676 |

- Revised AZR reproduction criterion: **PASS**.
- AceCoder is retained in all later steps.

### Gains over the shared-prompt base

| model    | benchmark     |   observed_gain |   paper_gain |
|:---------|:--------------|----------------:|-------------:|
| azr      | math500       |          33.600 |       18.600 |
| acecoder | math500       |           7.600 |        8.800 |
| azr      | olympiadbench |          17.481 |       16.300 |
| acecoder | olympiadbench |           0.296 |        5.500 |

AceCoder's MATH-500 gain (+7.6) is close to the paper's +8.8. Its OlympiadBench gain (+0.3) is below the paper's +5.5; this is a caveat, not a fallback trigger.

### Failure-label shares

| model    | benchmark     | failure_label   |   share |
|:---------|:--------------|:----------------|--------:|
| acecoder | math500       | wrong           |  0.4960 |
| acecoder | math500       | correct         |  0.4840 |
| acecoder | math500       | truncated       |  0.0200 |
| acecoder | olympiadbench | wrong           |  0.7467 |
| acecoder | olympiadbench | correct         |  0.1911 |
| acecoder | olympiadbench | truncated       |  0.0593 |
| acecoder | olympiadbench | no_answer       |  0.0030 |
| azr      | math500       | correct         |  0.7440 |
| azr      | math500       | wrong           |  0.2500 |
| azr      | math500       | truncated       |  0.0060 |
| azr      | olympiadbench | wrong           |  0.6163 |
| azr      | olympiadbench | correct         |  0.3630 |
| azr      | olympiadbench | truncated       |  0.0178 |
| azr      | olympiadbench | no_answer       |  0.0030 |
| base     | math500       | wrong           |  0.5460 |
| base     | math500       | correct         |  0.4080 |
| base     | math500       | truncated       |  0.0460 |
| base     | olympiadbench | wrong           |  0.7126 |
| base     | olympiadbench | correct         |  0.1881 |
| base     | olympiadbench | truncated       |  0.0874 |
| base     | olympiadbench | no_answer       |  0.0119 |

The paper does not state which prompts were used for its baseline rows. Per-model prompt choices are the likely explanation for the absolute base and AceCoder discrepancies. The official `run.sh` entry for `andrewzh2/Absolute_Zero_Reasoner-Base-7b` is another AZR-trained model, not evidence of how the Qwen baseline was prompted.

## Prompt elicitation on MATH-500

The second prompt is copied byte-for-byte from the official AZR evaluation `PROMPT_TEMPLATES["qwen-boxed"]`. The shared prompt for later stages remains `azr_boxed`.

| model    | prompt     |   accuracy |   mean_output_tokens |   correct_share |   wrong_share |   no_answer_share |   truncated_share |
|:---------|:-----------|-----------:|---------------------:|----------------:|--------------:|------------------:|------------------:|
| acecoder | azr_boxed  |     0.4840 |             702.8520 |          0.4840 |        0.4960 |            0.0000 |            0.0200 |
| acecoder | qwen-boxed |     0.6140 |             914.7500 |          0.6120 |        0.3540 |            0.0060 |            0.0280 |
| azr      | azr_boxed  |     0.7440 |             686.1600 |          0.7440 |        0.2500 |            0.0000 |            0.0060 |
| azr      | qwen-boxed |     0.7120 |            1060.6120 |          0.7120 |        0.2580 |            0.0000 |            0.0300 |
| base     | azr_boxed  |     0.4080 |            1096.6960 |          0.4080 |        0.5460 |            0.0000 |            0.0460 |
| base     | qwen-boxed |     0.5400 |            1311.1200 |          0.5380 |        0.4020 |            0.0040 |            0.0560 |

- Elicitation share: **0.393**.
- Base accuracy change: **+13.20 points**.
- AZR accuracy change: **-3.20 points** (drops under the Qwen prompt).
