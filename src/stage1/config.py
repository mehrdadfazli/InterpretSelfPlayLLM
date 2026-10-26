from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_ROOT = PROJECT_ROOT.parent / ".upstream" / "Absolute-Zero-Reasoner"
AZR_EVAL_ROOT = UPSTREAM_ROOT / "evaluation" / "math_eval" / "eval"
AZR_DATA_ROOT = AZR_EVAL_ROOT / "data"
STAGE1_OUTPUT = PROJECT_ROOT / "outputs" / "stage1"

BASE_REPO = "Qwen/Qwen2.5-Coder-7B"
BASE_REVISION = "0396a76181e127dfc13e5c5ec48a8cee09938b02"
AZR_REPO = "andrewzh/Absolute_Zero_Reasoner-Coder-7b"
AZR_REVISION = "17dc88673738c515f5c399c007dcdcbac44949d5"
ACE_GGUF_REPO = "mradermacher/AceCoder-Qwen2.5-Coder-7B-Base-Rule-GGUF"
ACE_GGUF_REVISION = "3c66f4f4898082f5acacfb0ded01109e967dfebc"
ACE_GGUF_FILE = "AceCoder-Qwen2.5-Coder-7B-Base-Rule.f16.gguf"
ACE_GGUF_SHA256 = "d5e9f7b2a1134e881478d85e191c272cd880d7b29b16893910dcea7bd52039dc"
ACE_GGUF_DIR = Path("/scratch/mfazli/gguf/acecoder")
ACE_MODEL_DIR = Path("/scratch/mfazli/models/acecoder-base-rule-bf16")

MODEL_SPECS = {
    "base": {"path": BASE_REPO, "revision": BASE_REVISION},
    "azr": {"path": AZR_REPO, "revision": AZR_REVISION},
    "acecoder": {"path": str(ACE_MODEL_DIR), "revision": ACE_GGUF_REVISION},
}

AZR_BOXED_TEMPLATE = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant solves it. "
    "The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. "
    "The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, "
    "i.e., <think> reasoning process here </think> <answer> answer here </answer>. "
    "And your final answer will be extracted automatically by the \\boxed{{}} tag. "
    "User: {input}\nAssistant:"
)

# Verbatim PROMPT_TEMPLATES["qwen-boxed"] from the official AZR math eval.
QWEN_BOXED_TEMPLATE = (
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\n{input}\nPlease reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n"
    "<|im_start|>assistant\n"
)

